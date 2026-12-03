"""Extract a natural-product slice of SureChEMBL for the external pool.

SureChEMBL holds ~31 M compounds mined from patents, mostly synthetic. Adding
all of it would bury every answer under decoys (see README Findings), so this
keeps only compounds that appear in patents about natural products:

1. patents        keep those whose CPC codes start with a given prefix
                  (default A61K36: preparations from plants, algae, fungi, lichens)
2. patent_compound_map
                  keep compounds those patents mention in the chosen fields
                  (default: Claims, Abstract, Title), streamed in batches
3. compounds      write their SMILES to a CSV (one row per compound)
4. optional       RDKit natural-product-likeness filter (--np-score-min)

Then add the CSV to the pool as a third source:

  python scripts/extract_surechembl.py --bulk-dir E:\\data\\surechembl\\2026-11-03
  python scripts/build_pool.py --input coconut.csv --input PubChemLite.csv --input surechembl_np.csv

Download from ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/bulk_data/<date>/
only the four tables used here: compounds, patents, patent_compound_map, fields.
Each may be one .parquet file or a folder of part files; this script finds them
by name. Needs pyarrow (and RDKit for --np-score-min).
"""

import argparse
import glob
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

# CPC prefixes for natural-product patents (spaces ignored when matching).
DEFAULT_CPC = ["A61K36"]
# Patent fields whose mentions count. The 2026 `fields` table stores short
# codes (abst, clms, desc, image, molattachment, ttl); full names are mapped.
DEFAULT_FIELDS = ["Claims", "Abstract", "Title"]
FIELD_CODES = {"claims": "clms", "abstract": "abst", "title": "ttl", "description": "desc",
               "image": "image", "mol": "molattachment", "molattachment": "molattachment"}


# ---------------------------------------------------------------------------
# Locating and streaming the bulk tables
# ---------------------------------------------------------------------------

def find_table(bulk_dir, name):
    """Parquet file(s) for one table: <name>.parquet, <name>*.parquet or a <name>/ folder."""
    d = Path(bulk_dir)
    hits = (sorted(glob.glob(str(d / f"{name}.parquet")))
            or sorted(glob.glob(str(d / name / "*.parquet")))
            or sorted(glob.glob(str(d / f"{name}*.parquet"))))
    if not hits:
        sys.exit(f"table '{name}' not found in {d} (expected {name}.parquet or {name}/*.parquet)")
    return hits


def table_columns(files):
    """Column names of a table (from its first file's schema)."""
    import pyarrow.parquet as pq
    return list(pq.ParquetFile(files[0]).schema_arrow.names)


def iter_arrow(files, columns, batch_size=2_000_000):
    """Yield Arrow record batches of `columns` (no pandas conversion)."""
    import pyarrow.parquet as pq
    for f in files:
        yield from pq.ParquetFile(f).iter_batches(batch_size=batch_size, columns=columns)


def iter_batches(files, columns, batch_size=2_000_000):
    """Yield pandas DataFrames of `columns` from parquet files, batch by batch."""
    import pyarrow.parquet as pq
    for f in files:
        pf = pq.ParquetFile(f)
        cols = [c for c in columns if c in pf.schema_arrow.names]
        missing = set(columns) - set(cols)
        if missing:
            sys.exit(f"{f}: missing columns {sorted(missing)}; has {pf.schema_arrow.names}")
        for b in pf.iter_batches(batch_size=batch_size, columns=cols):
            yield b.to_pandas()


# ---------------------------------------------------------------------------
# Selection steps (pure pandas, so they can be tested without the real files)
# ---------------------------------------------------------------------------

def cpc_pattern(prefixes):
    """Regex matching any CPC code that starts with one of the prefixes."""
    norm = [re.escape(p.replace(" ", "").upper()) for p in prefixes]
    return re.compile(r"(?:^|[^A-Z0-9])(?:" + "|".join(norm) + ")")


def _cpc_text(v):
    """One string per patent, whether `cpc` is stored as text or as a list."""
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    try:
        return " ".join(map(str, list(v)))          # list / numpy array of codes
    except TypeError:
        return str(v)


def select_patents(df, pattern):
    """Patent ids whose CPC codes match. `cpc` may be a string or a list per row."""
    text = df["cpc"].map(_cpc_text).str.upper().str.replace(" ", "", regex=False)
    return set(df.loc[text.str.contains(pattern), "id"])


def select_patents_arrow(batch, prefixes):
    """Fast path when `cpc` is an Arrow list of codes (SureChEMBL 2026 layout).

    Flattens every patent's codes into one array, matches the prefixes on all
    codes at once inside Arrow, then maps matching codes back to patent ids.
    Returns None if `cpc` is not a list column (use select_patents then).
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    ids = batch.column(batch.schema.get_field_index("id"))
    cpc = batch.column(batch.schema.get_field_index("cpc"))
    if not (pa.types.is_list(cpc.type) or pa.types.is_large_list(cpc.type)):
        return None
    flat = pc.list_flatten(cpc)                        # all codes of all patents
    parents = pc.list_parent_indices(cpc)              # row of each code
    norm = pc.utf8_upper(pc.replace_substring(flat, " ", ""))
    pat = "^(?:" + "|".join(re.escape(x.replace(" ", "").upper()) for x in prefixes) + ")"
    hit = pc.match_substring_regex(norm, pattern=pat)  # code starts with a prefix
    rows = pc.unique(pc.filter(parents, hit))          # nulls are dropped
    return set(pc.take(ids, rows).to_pylist())


def select_field_ids(fields_df, names):
    """Field ids for `names`, given as full names (Claims) or codes (clms).

    Matching is exact on the code, or a substring of a long name, so 2026's
    short codes and the documented long names both work.
    """
    want = set()
    for n in names:
        n = n.strip().lower()
        want.add(FIELD_CODES.get(n, n))
        want.add(n)
    col = "field_name" if "field_name" in fields_df else "fieldname"   # 2026 files: field_name
    vals = fields_df[col].astype(str).str.lower()
    hit = vals.map(lambda v: v in want or any(len(w) > 4 and w in v for w in want))
    return set(fields_df.loc[hit, "id"])


def select_mentions(map_df, patent_ids, field_ids):
    """compound_id -> number of matching patents, for one map batch."""
    m = map_df["patent_id"].isin(patent_ids)
    if field_ids:
        m &= map_df["field_id"].isin(field_ids)
    return map_df.loc[m].groupby("compound_id")["patent_id"].nunique()


# ---------------------------------------------------------------------------
# Optional natural-product-likeness (Ertl et al. 2008, RDKit Contrib NP_Score)
# ---------------------------------------------------------------------------

def np_scorer():
    """Return a function SMILES -> NP-likeness score (about -5 synthetic .. +5 natural)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import RDConfig
    RDLogger.DisableLog("rdApp.*")
    sys.path.append(os.path.join(RDConfig.RDContribDir, "NP_Score"))
    try:
        import npscorer
    except ImportError:
        sys.exit("RDKit Contrib NP_Score not found in this RDKit install; drop --np-score-min")
    model = npscorer.readNPModel()

    def score(smi):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        return npscorer.scoreMol(mol, model) if mol is not None else float("nan")
    return score


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--bulk-dir", required=True, help="folder with the SureChEMBL parquet tables")
    p.add_argument("--cpc", action="append", default=None,
                   help="CPC prefix to keep (repeatable); default A61K36")
    p.add_argument("--fields", default=",".join(DEFAULT_FIELDS),
                   help="patent fields that count, comma list; '' = all fields")
    p.add_argument("--min-patents", type=int, default=1,
                   help="keep compounds mentioned in at least this many matching patents")
    p.add_argument("--np-score-min", type=float, default=None,
                   help="optional NP-likeness threshold (e.g. 0); needs RDKit Contrib")
    p.add_argument("--out", default=str(ROOT / "data" / "surechembl_np.csv"))
    a = p.parse_args(argv)
    t0 = time.time()

    # 1) patents with natural-product CPC codes
    prefixes = a.cpc or DEFAULT_CPC
    pattern = cpc_pattern(prefixes)
    patent_ids = set()
    n_pat = 0
    for batch in iter_arrow(find_table(a.bulk_dir, "patents"), ["id", "cpc"]):
        n_pat += batch.num_rows
        got = select_patents_arrow(batch, prefixes)
        if got is None:                                 # cpc stored as text: pandas path
            got = select_patents(batch.to_pandas(), pattern)
        patent_ids |= got
        print(f"  {n_pat:,} patents read, {len(patent_ids):,} match ({time.time() - t0:.0f}s)")
    print(f"[surechembl] {len(patent_ids):,} patents match CPC {a.cpc or DEFAULT_CPC} "
          f"({time.time() - t0:.0f}s)")

    # 2) which fields count
    field_ids = set()
    names = [x.strip() for x in a.fields.split(",") if x.strip()]
    if names:
        ffiles = find_table(a.bulk_dir, "fields")
        fcol = "field_name" if "field_name" in table_columns(ffiles) else "fieldname"
        fields = pd.concat(iter_batches(ffiles, ["id", fcol]))
        print(f"[surechembl] field names: {sorted(fields[fcol].astype(str))}")
        field_ids = select_field_ids(fields, names)
        print(f"[surechembl] fields {names} -> ids {sorted(field_ids)}")
        if not field_ids:
            # Never fall back silently to every field (descriptions, images)
            sys.exit(f"no field matched {names}; available: {sorted(fields[fcol].astype(str))}. "
                     f"Use codes, e.g. --fields clms,abst,ttl, or --fields '' for all fields")

    # 3) compounds mentioned by those patents (streamed: the map table is huge)
    counts = pd.Series(dtype="int64")
    n_rows = 0
    for df in iter_batches(find_table(a.bulk_dir, "patent_compound_map"),
                           ["patent_id", "compound_id", "field_id"]):
        n_rows += len(df)
        c = select_mentions(df, patent_ids, field_ids)
        counts = counts.add(c, fill_value=0)
        print(f"  {n_rows:,} map rows read, {len(counts):,} compounds so far "
              f"({time.time() - t0:.0f}s)")
    keep = set(counts[counts >= a.min_patents].index)
    print(f"[surechembl] {len(keep):,} compounds in >= {a.min_patents} matching patent(s)")

    # 4) their SMILES
    parts = []
    for df in iter_batches(find_table(a.bulk_dir, "compounds"), ["id", "smiles"]):
        parts.append(df[df["id"].isin(keep)])
    out = pd.concat(parts, ignore_index=True).rename(columns={"id": "surechembl_id"})
    out["n_patents"] = out["surechembl_id"].map(counts).astype(int)
    if a.np_score_min is not None:
        sc = np_scorer()
        out["np_score"] = out["smiles"].map(sc)
        before = len(out)
        out = out[out["np_score"] >= a.np_score_min]
        print(f"[surechembl] NP-likeness >= {a.np_score_min}: {len(out):,} of {before:,} kept")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"wrote {a.out} ({len(out):,} compounds, {time.time() - t0:.0f}s). "
          f"Next: add it to build_pool.py as another --input")


if __name__ == "__main__":
    main()
