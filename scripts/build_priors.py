"""Build data/prior_pubchemlite.parquet: literature counts per InChIKey14 (V1.7).

PubChemLite's CSV already carries the InChIKey first block (`FirstBlock`)
and, per compound, how often it appears in PubMed (`PubMed_Count`) and in
patents (`Patent_Count`). MassSpectra uses log(1 + count) as a "how well
known is it" bonus (w_pubmed, w_patent), as MetFrag's reference score does.
No RDKit needed: the key comes straight from the file.

  python scripts/build_priors.py --input E:\\...\\PubChemLite_exposomics_20260925.csv

Several CIDs can share one first block (stereoisomers, salts): the largest
count is kept. Output columns: inchikey14, pubmed, patents, annotypes.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
COLUMNS = {"FirstBlock": "inchikey14", "PubMed_Count": "pubmed",
           "Patent_Count": "patents", "AnnoTypeCount": "annotypes"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--input", required=True, help="PubChemLite CSV")
    p.add_argument("--source", default="pubchemlite", help="tag -> data/prior_<source>.parquet")
    p.add_argument("--out-dir", default=str(ROOT / "data"))
    a = p.parse_args(argv)

    head = pd.read_csv(a.input, nrows=2)
    missing = [c for c in COLUMNS if c not in head.columns]
    if "FirstBlock" in missing or ("PubMed_Count" in missing and "Patent_Count" in missing):
        sys.exit(f"{a.input}: needs FirstBlock and PubMed_Count / Patent_Count; "
                 f"columns are {list(head.columns)}")
    use = [c for c in COLUMNS if c in head.columns]
    df = pd.read_csv(a.input, usecols=use).rename(columns=COLUMNS)
    n_in = len(df)
    df = df.dropna(subset=["inchikey14"])
    for c in ("pubmed", "patents", "annotypes"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    df = df.groupby("inchikey14", as_index=False).max()
    out = Path(a.out_dir) / f"prior_{a.source}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"wrote {out}: {len(df):,} structures from {n_in:,} rows")
    for c in ("pubmed", "patents"):
        if c in df:
            q = df[c].quantile([0.5, 0.9, 0.99]).astype(int).tolist()
            print(f"  {c}: share > 0 {float((df[c] > 0).mean()):.1%}; "
                  f"median / 90th / 99th percentile {q[0]:,} / {q[1]:,} / {q[2]:,}")


if __name__ == "__main__":
    main()
