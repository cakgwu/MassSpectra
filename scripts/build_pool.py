"""Build data/external_pool.parquet from a structure list (e.g. COCONUT 2.0 CSV).

Run once on your PC (needs RDKit + pyarrow), then upload the parquet as a
versioned Kaggle dataset and attach it to the notebook.

  python scripts/build_pool.py --input coconut_csv_lite.csv
  python scripts/build_pool.py --input coconut_csv_lite.csv --input PubChemLite_exposomics.csv --workers 8
  python scripts/build_pool.py --split --input coconut_csv_lite.csv          # -> data/pool_coconut.parquet
  python scripts/build_pool.py --split --input PubChemLite_exposomics.csv    # -> data/pool_pubchemlite.parquet

--split writes one file per source (recommended: rebuild sources independently,
and publish each as its own Kaggle dataset under its own license).

Each --input is tagged with a source (from the file name, or --source).
Output columns: inchikey14, normalized_smiles, molecular_formula, mass, source
(+ np_pathway when an input carries an NP Classifier pathway column)
(source lists every input holding the structure, e.g. "coconut|pubchemlite").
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
# Elements kept; structures with metals or other unusual atoms are dropped.
ALLOWED = {"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Si", "B", "Se"}
# Natural-product pathway column (NP Classifier), carried into the pool as
# `np_pathway` when an input has one (COCONUT does); used to tag benchmarks.
PATHWAY_CANDIDATES = ["np_classifier_pathway", "np_pathway", "NPclassifier_pathway",
                      "np_classifier_pathways"]

# Column names tried, in order, when --smiles-col is not given.
SMILES_CANDIDATES = ["canonical_smiles", "smiles", "SMILES", "Smiles", "isomeric_smiles",
                     "absolute_smiles", "CANONICAL_SMILES"]


def _init():
    """Worker initialiser: silence RDKit parse warnings in each process."""
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")


def convert(smiles):
    """SMILES -> (InChIKey14, SMILES, formula, monoisotopic mass), or None if rejected.

    Runs in worker processes, so RDKit is imported inside the function.
    """
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    if not isinstance(smiles, str) or not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        # Salts / mixtures: keep the largest fragment, then neutralise acids and bases
        mol = rdMolStandardize.LargestFragmentChooser().choose(mol)
        mol = rdMolStandardize.Uncharger().uncharge(mol)
        if Chem.GetFormalCharge(mol) != 0:          # permanent charges (e.g. quaternary N)
            return None
        if any(a.GetSymbol() not in ALLOWED for a in mol.GetAtoms()):
            return None
        mass = Descriptors.ExactMolWt(mol)          # monoisotopic mass of the neutral molecule
        if not 100.0 <= mass <= 1500.0:             # covers the test set (157-1,159 Da)
            return None
        ik = Chem.MolToInchiKey(mol)
        if not ik:
            return None
        # First InChIKey block = 2D skeleton, the same key the competition compares
        return ik[:14], Chem.MolToSmiles(mol), rdMolDescriptors.CalcMolFormula(mol), mass
    except Exception:                               # any RDKit failure -> skip the row
        return None


def source_name(path):
    """Source tag from the file name: coconut / pubchemlite / surechembl / mcule / else the file stem."""
    stem = Path(path).name.lower()
    for tag in ("coconut", "pubchemlite", "surechembl", "mcule"):
        if tag in stem:
            return tag
    return Path(path).stem.split(".")[0]


def read_one(path, smiles_col, pool, a, tag):
    """Convert one CSV; return a DataFrame of kept structures tagged with `tag`."""
    # Find the SMILES column from the first rows
    head = pd.read_csv(path, nrows=5)
    col = smiles_col or next((c for c in SMILES_CANDIDATES if c in head.columns), None)
    if col is None:
        sys.exit(f"{path}: no SMILES column found; columns are: {list(head.columns)} "
                 f"(use --smiles-col)")
    pcol = next((c for c in PATHWAY_CANDIDATES if c in head.columns), None)
    print(f"reading {path} as '{tag}', SMILES column '{col}'"
          + (f", pathway column '{pcol}'" if pcol else ""))
    # Stream the CSV in chunks; each chunk is converted in parallel worker processes
    t0, n_in, rows = time.time(), 0, []
    usecols = [col] + ([pcol] if pcol else [])
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=a.chunk):
        smi = chunk[col].tolist()
        paths = chunk[pcol].tolist() if pcol else [None] * len(smi)
        n_in += len(smi)
        for r, pw in zip(pool.map(convert, smi, chunksize=500), paths):
            if r:
                rows.append(r + (pw if isinstance(pw, str) else None,))
        print(f"  {n_in:,} read, {len(rows):,} kept ({time.time() - t0:.0f}s)")
        if a.limit and n_in >= a.limit:
            break
    df = pd.DataFrame(rows, columns=["inchikey14", "normalized_smiles", "molecular_formula", "mass",
                                     "np_pathway"])
    # Stereoisomers share an InChIKey14 -> keep one row per 2D structure
    df = df.drop_duplicates("inchikey14").reset_index(drop=True)
    df["source"] = tag
    print(f"  {tag}: {len(df):,} unique structures from {n_in:,} rows")
    return df


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--input", action="append", required=True,
                   help="CSV (or .csv.gz) with a SMILES column; repeat for several sources")
    p.add_argument("--source", action="append", default=None,
                   help="source tag per --input (default: from the file name)")
    p.add_argument("--smiles-col", default=None, help="SMILES column name (default: auto)")
    p.add_argument("--out", default=str(ROOT / "data" / "external_pool.parquet"),
                   help="combined output file (without --split)")
    p.add_argument("--split", action="store_true",
                   help="write one file per source, data/pool_<source>.parquet (recommended: "
                        "each Kaggle dataset then keeps its own license)")
    p.add_argument("--out-dir", default=str(ROOT / "data"), help="folder for --split files")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--chunk", type=int, default=50_000)
    p.add_argument("--limit", type=int, default=0, help="stop after N rows per input (testing)")
    a = p.parse_args(argv)
    tags = a.source or [source_name(x) for x in a.input]
    if len(tags) != len(a.input):
        sys.exit("give one --source per --input, or none")

    t0 = time.time()
    with Pool(a.workers, initializer=_init) as pool:
        frames = [read_one(path, a.smiles_col, pool, a, tag) for path, tag in zip(a.input, tags)]
    if a.split:
        # One file per source; MassSpectra merges them when it loads the pool
        out_dir = Path(a.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for tag, f in zip(tags, frames):
            if "np_pathway" in f and f["np_pathway"].isna().all():
                f = f.drop(columns=["np_pathway"])
            path = out_dir / f"pool_{tag}.parquet"
            f.to_parquet(path, index=False)
            print(f"wrote {path} ({len(f):,} structures)")
        print(f"done in {time.time() - t0:.0f}s. Remove any old combined external_pool.parquet "
              f"in {out_dir} if it should no longer be used.")
        return
    df = pd.concat(frames, ignore_index=True)
    # A structure found in several sources keeps the first source's row and
    # lists every source, e.g. "coconut|pubchemlite"
    src = df.groupby("inchikey14", sort=False)["source"].agg(lambda x: "|".join(sorted(set(x))))
    # Pathway: first non-empty label among the sources holding the structure
    pw = df.dropna(subset=["np_pathway"]).drop_duplicates("inchikey14").set_index("inchikey14")["np_pathway"]
    df = df.drop_duplicates("inchikey14").reset_index(drop=True)
    df["source"] = df["inchikey14"].map(src)
    df["np_pathway"] = df["inchikey14"].map(pw)
    if df["np_pathway"].isna().all():
        df = df.drop(columns=["np_pathway"])
    else:
        print(f"  np_pathway labelled: {df['np_pathway'].notna().sum():,} structures")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"wrote {out} ({len(df):,} unique structures, {time.time() - t0:.0f}s)")
    for tag in tags:
        n_tag = df["source"].str.split("|").map(lambda s: tag in s).sum()
        print(f"  {tag}: {n_tag:,} structures")


if __name__ == "__main__":      # required on Windows for multiprocessing
    main()
