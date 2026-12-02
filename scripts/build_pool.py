"""Build data/external_pool.parquet from a structure list (e.g. COCONUT 2.0 CSV).

Run once on your PC (needs RDKit + pyarrow), then upload the parquet as a
versioned Kaggle dataset and attach it to the notebook.

  python scripts/build_pool.py --input coconut_csv_lite.csv
  python scripts/build_pool.py --input coconut.csv --smiles-col canonical_smiles --workers 8

Output columns: inchikey14, normalized_smiles, molecular_formula, mass, source
Per structure: largest fragment, neutralised, neutral formal charge,
organic elements only, monoisotopic mass 100-1500 Da, deduplicated on InChIKey14.
"""

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ALLOWED = {"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Si", "B", "Se"}
SMILES_CANDIDATES = ["canonical_smiles", "smiles", "SMILES", "Smiles", "isomeric_smiles",
                     "absolute_smiles", "CANONICAL_SMILES"]


def _init():
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")


def convert(smiles):
    """SMILES -> (ik14, smiles, formula, mass) or None."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    if not isinstance(smiles, str) or not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        mol = rdMolStandardize.LargestFragmentChooser().choose(mol)
        mol = rdMolStandardize.Uncharger().uncharge(mol)
        if Chem.GetFormalCharge(mol) != 0:
            return None
        if any(a.GetSymbol() not in ALLOWED for a in mol.GetAtoms()):
            return None
        mass = Descriptors.ExactMolWt(mol)
        if not 100.0 <= mass <= 1500.0:
            return None
        ik = Chem.MolToInchiKey(mol)
        if not ik:
            return None
        return ik[:14], Chem.MolToSmiles(mol), rdMolDescriptors.CalcMolFormula(mol), mass
    except Exception:
        return None


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="CSV (or .csv.gz) with a SMILES column")
    p.add_argument("--smiles-col", default=None)
    p.add_argument("--source", default="coconut")
    p.add_argument("--out", default=str(ROOT / "data" / "external_pool.parquet"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--chunk", type=int, default=50_000)
    p.add_argument("--limit", type=int, default=0, help="stop after N input rows (testing)")
    a = p.parse_args(argv)

    head = pd.read_csv(a.input, nrows=5)
    col = a.smiles_col or next((c for c in SMILES_CANDIDATES if c in head.columns), None)
    if col is None:
        sys.exit(f"no SMILES column found; columns are: {list(head.columns)} (use --smiles-col)")
    print(f"reading {a.input}, SMILES column '{col}'")

    t0, n_in, rows = time.time(), 0, []
    with Pool(a.workers, initializer=_init) as pool:
        for chunk in pd.read_csv(a.input, usecols=[col], chunksize=a.chunk):
            smi = chunk[col].tolist()
            n_in += len(smi)
            rows.extend(r for r in pool.map(convert, smi, chunksize=500) if r)
            print(f"  {n_in:,} read, {len(rows):,} kept ({time.time() - t0:.0f}s)")
            if a.limit and n_in >= a.limit:
                break
    df = pd.DataFrame(rows, columns=["inchikey14", "normalized_smiles", "molecular_formula", "mass"])
    df = df.drop_duplicates("inchikey14").reset_index(drop=True)
    df["source"] = a.source
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"wrote {out} ({len(df):,} unique structures from {n_in:,} rows, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
