"""Build data/spectra_<source>.parquet from MGF or MSP spectral libraries (V1.5).

Converts public MS/MS libraries (MSnLib, GNPS, MoNA, MassBank ...) into the
column layout of train.parquet, so MassSpectra uses them like training
spectra: direct matching (class 2 -> class 1 for covered compounds) and the
analog index. Run once on your PC (needs RDKit + pyarrow); upload the result
as a versioned Kaggle dataset and attach it to the notebook.

  python scripts/build_spectra.py --input data/msnlib --source msnlib --workers 14
  python scripts/build_spectra.py --input a.mgf --input b.mgf --source msnlib
  python scripts/build_spectra.py --input MoNA-export-LC-MS-MS_Spectra.msp --source mona

--input takes files or folders (every *.mgf / *.msp inside). All inputs of one
run form one source and one output file.

Per spectrum kept: MS level 2, a precursor m/z, a parseable adduct, an ion
mode, >= --min-peaks peaks, and a structure (SMILES, else InChIKey) that
passes the same RDKit standardisation as the structure pools
(scripts/build_pool.py: largest fragment, neutralised, organic elements,
100-1500 Da). Intensities are rescaled to a base peak of 1.0.

MSnLib MS2 files also hold merged "pseudo MS2" spectra built from whole MSn
trees (SPECTYPE ALL_MSN_TO_PSEUDO_MS2); they contain higher-stage fragments
and are dropped unless --keep-pseudo. Counts per SPECTYPE are printed.

With --data-dir (folder holding train.parquet) the script also reports how
many structures have no training spectra, and --new-only keeps just those.
"""

import argparse
import re
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))                    # massspectra package
sys.path.insert(0, str(Path(__file__).resolve().parent))   # build_pool helpers

from build_pool import _init, convert             # noqa: E402  same standardisation as pools
from massspectra.chem import parse_adduct          # noqa: E402

# Header keys (upper case, spaces/underscores removed) -> field. MGF and MSP
# writers name the same thing differently; the first match wins.
KEYS = {
    "precursor_mz": ["PRECURSORMZ", "PEPMASS", "PRECURSOR_MZ"],
    "adduct": ["ADDUCT", "PRECURSORTYPE", "IONTYPE"],
    "ion_mode": ["IONMODE", "POLARITY", "IONIZATIONMODE", "ION_MODE"],
    "smiles": ["SMILES"],
    "inchikey": ["INCHIKEY", "INCHIAUX"],
    "name": ["NAME", "COMPOUNDNAME", "TITLE"],
    "ms_level": ["MSLEVEL", "SPECTRUMTYPE", "MSTYPE"],
    "spectype": ["SPECTYPE"],
    "instrument": ["INSTRUMENTTYPE", "INSTRUMENT", "SOURCEINSTRUMENT"],
    "collision_energy": ["COLLISIONENERGY", "COLLISION_ENERGY"],
    "charge": ["CHARGE"],
}
_NORM = {v.replace("_", ""): k for k, vs in KEYS.items() for v in vs}
_NUM = re.compile(r"^[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?$")
_SMILES_IN_COMMENT = re.compile(r'"?SMILES=([^"\s]+)"?', re.I)   # MoNA MSP comments


def _field(key):
    """Map a raw header key to a field name, or None."""
    return _NORM.get(re.sub(r"[\s_]", "", key.upper()))


def _put(rec, key, val):
    f = _field(key)
    if f and f not in rec and val.strip() not in ("", "N/A", "NA", "None", "nan"):
        rec[f] = val.strip()
    elif key.strip().upper() == "COMMENTS" and "smiles" not in rec:
        m = _SMILES_IN_COMMENT.search(val)
        if m:
            rec["smiles"] = m.group(1)


def _peaks_line(line):
    """(mz, intensity) from a peak line, or None."""
    parts = line.replace(",", " ").replace(";", " ").split()
    if len(parts) >= 2 and _NUM.match(parts[0]) and _NUM.match(parts[1]):
        return float(parts[0]), float(parts[1])
    return None


def read_mgf(path):
    """Yield one dict per BEGIN IONS ... END IONS block."""
    rec, mz, it = None, [], []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if line == "BEGIN IONS":
                rec, mz, it = {}, [], []
            elif line == "END IONS":
                if rec is not None:
                    rec["mz"], rec["int"] = mz, it
                    yield rec
                rec = None
            elif rec is not None and line:
                pk = _peaks_line(line)
                if pk:
                    mz.append(pk[0]); it.append(pk[1])
                elif "=" in line:
                    k, v = line.split("=", 1)
                    _put(rec, k, v)


def read_msp(path):
    """Yield one dict per MSP record (records end at a blank line)."""
    rec, mz, it = {}, [], []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in list(fh) + [""]:
            line = line.strip()
            if not line:
                if rec or mz:
                    rec["mz"], rec["int"] = mz, it
                    yield rec
                rec, mz, it = {}, [], []
                continue
            pk = _peaks_line(line)
            if pk and ":" not in line.split()[0]:
                mz.append(pk[0]); it.append(pk[1])
            elif ":" in line:
                k, v = line.split(":", 1)
                if k.strip().upper() != "NUM PEAKS":
                    _put(rec, k, v)


def input_files(inputs):
    files = []
    for x in inputs:
        p = Path(x)
        if p.is_dir():
            files += sorted(list(p.glob("*.mgf")) + list(p.glob("*.msp")))
        elif p.exists():
            files.append(p)
        else:
            sys.exit(f"input not found: {p}")
    if not files:
        sys.exit("no .mgf or .msp files found")
    return files


def ion_mode(rec):
    """'positive' / 'negative' / None from the ion-mode field, adduct or charge."""
    v = str(rec.get("ion_mode", "")).lower()
    if v.startswith("p") or v == "+":
        return "positive"
    if v.startswith("n") or v == "-":
        return "negative"
    for s in (rec.get("adduct", ""), rec.get("charge", "")):
        s = str(s).strip()
        if s.endswith("+"):
            return "positive"
        if s.endswith("-"):
            return "negative"
    return None


def adduct(rec, mode):
    """Bracketed adduct string ("[M+H]+") or None. Bare "M+H" gets brackets and charge."""
    a = str(rec.get("adduct", "")).strip().replace(" ", "")
    if not a or not mode:
        return None
    if not a.startswith("["):
        sign = "+" if mode == "positive" else "-"
        a = f"[{a.rstrip('+-')}]{sign}"
    return a if parse_adduct(a) else None


def precursor(rec):
    v = str(rec.get("precursor_mz", "")).split()
    try:
        x = float(v[0])
        return x if x > 0 else None
    except (ValueError, IndexError):
        return None


def energy(rec):
    m = re.search(r"[-+]?\d*\.?\d+", str(rec.get("collision_energy", "")))
    return float(m.group(0)) if m else np.nan


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--input", action="append", required=True, help="MGF/MSP file or folder")
    p.add_argument("--source", required=True, help="source tag -> data/spectra_<source>.parquet")
    p.add_argument("--out-dir", default=str(ROOT / "data"))
    p.add_argument("--data-dir", default=None,
                   help="folder with train.parquet: report (and with --new-only drop) "
                        "structures that already have training spectra")
    p.add_argument("--new-only", action="store_true",
                   help="keep only structures with no training spectra (needs --data-dir)")
    p.add_argument("--keep-pseudo", action="store_true", help="keep MSnLib pseudo-MS2 spectra")
    p.add_argument("--min-peaks", type=int, default=3)
    p.add_argument("--test-adducts-only", action="store_true",
                   help="keep only the ten adducts used in the hidden test set")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    if a.new_only and not a.data_dir:
        sys.exit("--new-only needs --data-dir")

    t0 = time.time()
    why = Counter()                                   # rejection reasons
    types = Counter()                                 # SPECTYPE counts (MSnLib)
    rows = []
    for f in input_files(a.input):
        reader = read_msp if f.suffix.lower() == ".msp" else read_mgf
        n0 = len(rows)
        for rec in reader(f):
            st = rec.get("spectype", "")
            types[st or "(none)"] += 1
            lvl = str(rec.get("ms_level", "2")).upper().replace("MS", "")
            if lvl not in ("2", ""):
                why["ms level"] += 1; continue
            if "PSEUDO" in st.upper() and not a.keep_pseudo:
                why["pseudo MS2"] += 1; continue
            mode = ion_mode(rec)
            if mode is None:
                why["ion mode"] += 1; continue
            pmz = precursor(rec)
            if pmz is None:
                why["precursor m/z"] += 1; continue
            add = adduct(rec, mode)
            if add is None:
                why["adduct"] += 1; continue
            mz = np.asarray(rec["mz"], float)
            it = np.asarray(rec["int"], float)
            ok = (it > 0) & (mz > 0)
            mz, it = mz[ok], it[ok]
            if len(mz) < a.min_peaks:
                why["too few peaks"] += 1; continue
            o = np.argsort(mz)
            rows.append({"smiles": rec.get("smiles"), "inchikey": rec.get("inchikey"),
                         "name": rec.get("name"), "precursor_mz": pmz, "adduct": add,
                         "ionization_mode": mode, "instrument_type": rec.get("instrument"),
                         "collision_energy_ev": energy(rec), "spectype": st or None,
                         "ms2_mzs": mz[o], "ms2_normalized_intensities": it[o] / it.max()})
        print(f"{f.name}: {len(rows) - n0:,} spectra kept ({time.time() - t0:.0f}s)")
    if not rows:
        sys.exit(f"no spectra kept; rejections: {dict(why)}")
    df = pd.DataFrame(rows)
    if a.test_adducts_only:
        from massspectra.chem import TEST_ADDUCTS
        k = df["adduct"].isin(TEST_ADDUCTS)
        why["not a test adduct"] += int((~k).sum())
        df = df[k].reset_index(drop=True)

    # Structures: RDKit standardisation, once per unique SMILES (parallel)
    smi = df["smiles"].dropna().unique().tolist()
    print(f"standardising {len(smi):,} unique SMILES with RDKit ...")
    with Pool(a.workers, initializer=_init) as pool:
        conv = dict(zip(smi, pool.map(convert, smi, chunksize=200)))
    res = df["smiles"].map(lambda s: conv.get(s) if isinstance(s, str) else None)
    df["inchikey14"] = [r[0] if r else None for r in res]
    df["normalized_smiles"] = [r[1] if r else None for r in res]
    df["molecular_formula"] = [r[2] if r else None for r in res]
    # No SMILES: no formula, so the structure cannot get a mass -> dropped
    bad = df["inchikey14"].isna()
    why["no usable structure"] += int(bad.sum())
    df = df[~bad].reset_index(drop=True)

    if a.data_dir:
        import pyarrow.parquet as pq
        train = pq.read_table(Path(a.data_dir) / "train.parquet", columns=["inchikey14"])
        known = set(train.column("inchikey14").to_pylist())
        new = ~df["inchikey14"].isin(known)
        print(f"structures: {df['inchikey14'].nunique():,}; "
              f"without training spectra: {df.loc[new, 'inchikey14'].nunique():,} "
              f"({int(new.sum()):,} spectra)")
        if a.new_only:
            why["structure already in training"] += int((~new).sum())
            df = df[new].reset_index(drop=True)

    df["ingest_lib"] = a.source
    cols = ["inchikey14", "normalized_smiles", "molecular_formula", "ms2_mzs",
            "ms2_normalized_intensities", "precursor_mz", "adduct", "ionization_mode",
            "instrument_type", "collision_energy_ev", "ingest_lib", "name", "spectype"]
    df = df[cols]
    out = Path(a.out_dir) / f"spectra_{a.source}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    print("SPECTYPE counts (read):", dict(types.most_common()))
    print("rejected:", dict(why.most_common()))
    print("kept by adduct:", df["adduct"].value_counts().head(10).to_dict())
    print(f"wrote {out}: {len(df):,} spectra, {df['inchikey14'].nunique():,} structures, "
          f"positive {int((df['ionization_mode'] == 'positive').sum()):,} / "
          f"negative {int((df['ionization_mode'] == 'negative').sum()):,} "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
