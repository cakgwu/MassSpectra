"""Locate competition files and read them efficiently.

Two "source" classes expose the same small interface used by the rest of the
package:

* ParquetSource - streams a parquet file batch by batch, so only the rows
  needed are held in memory (train.parquet is ~2.5 M rows / ~3 GB).
* FrameSource   - wraps an in-memory DataFrame; used by the synthetic tests.

Interface: ``columns``, ``num_rows``, ``read(columns)``,
``read_filtered(columns, key, values)`` and ``iter_frames(columns)``.

train.parquet has no ``spectrum_id`` column. Both sources then supply the
0-based row number as ``spectrum_id``; file order is fixed, so it is stable.
"""

import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

# Project root = folder that holds main.py (one level above this package).
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Columns of test.parquet (also read from train.parquet for validation queries).
TEST_COLUMNS = [
    "molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities",
    "base_peak_intensity", "adduct", "ionization_mode", "instrument_type",
    "precursor_mz", "collision_energy_ev", "collision_energy_orig",
    "collision_energy_orig_units",
]
# Columns needed to score library spectra against queries.
SPECTRUM_COLUMNS = [
    "spectrum_id", "inchikey14", "ms2_mzs", "ms2_normalized_intensities",
    "precursor_mz", "ionization_mode", "adduct",
]
# Columns needed to build the structure pool (no peak lists -> cheap to read).
STRUCTURE_COLUMNS = ["spectrum_id", "inchikey14", "normalized_smiles", "molecular_formula"]

# Required columns of external_pool.parquet (built by scripts/build_pool.py).
EXTERNAL_COLUMNS = ["inchikey14", "normalized_smiles", "molecular_formula", "mass"]


def find_data_dir(explicit=None):
    """Return the folder holding test.parquet and train.parquet.

    Search order: --data-dir, $MASSSPECTRA_DATA, <project>/data,
    <project>, then anywhere under /kaggle/input (Kaggle notebooks).
    """
    tries = [explicit, os.environ.get("MASSSPECTRA_DATA"),
             PROJECT_ROOT / "data", PROJECT_ROOT]
    for t in tries:
        if t and (Path(t) / "test.parquet").exists():
            return Path(t)
    hits = sorted(glob.glob("/kaggle/input/**/test.parquet", recursive=True))
    if hits:
        return Path(hits[0]).parent
    raise FileNotFoundError(
        "test.parquet not found. Unzip the competition data into "
        f"{PROJECT_ROOT / 'data'} or {PROJECT_ROOT}, or pass --data-dir.")


class ParquetSource:
    """Batch-streaming reader for one parquet file.

    If the file has no ``spectrum_id`` column, the 0-based row number is
    added as ``spectrum_id`` (stable because file order never changes).
    """

    def __init__(self, path):
        self.path = Path(path)
        import pyarrow.parquet as pq          # imported lazily: tests run without pyarrow
        self._pq = pq
        self._file = pq.ParquetFile(self.path)
        self._real = list(self._file.schema_arrow.names)   # columns physically in the file
        self._synth_id = "spectrum_id" not in self._real   # True -> supply row numbers

    @property
    def columns(self):
        """Columns available to callers (real columns + synthetic spectrum_id)."""
        return self._real + (["spectrum_id"] if self._synth_id else [])

    @property
    def num_rows(self):
        return self._file.metadata.num_rows

    def read(self, columns):
        """Read whole columns (use only for light columns: no peak lists)."""
        want = [c for c in dict.fromkeys(columns) if c in self.columns]
        # pyarrow needs at least one real column even if only spectrum_id is wanted
        real = [c for c in want if c in self._real] or self._real[:1]
        df = self._pq.read_table(self.path, columns=real).to_pandas()
        if self._synth_id and "spectrum_id" in want:
            df.insert(0, "spectrum_id", np.arange(len(df), dtype=np.int64))
        return df[want]

    def _batches(self, cols, batch_size):
        """Yield Arrow record batches in file order, adding row-number IDs if needed."""
        import pyarrow as pa
        real = [c for c in cols if c in self._real] or self._real[:1]
        add_id = self._synth_id and "spectrum_id" in cols
        offset = 0                                     # global row number of the batch start
        for batch in self._file.iter_batches(batch_size=batch_size, columns=real):
            n = batch.num_rows
            if add_id:
                ids = pa.array(np.arange(offset, offset + n, dtype=np.int64))
                batch = pa.RecordBatch.from_arrays(
                    list(batch.columns) + [ids], names=list(batch.schema.names) + ["spectrum_id"])
            offset += n
            yield batch

    def iter_frames(self, columns, batch_size=250_000):
        """Yield the whole file as DataFrames of `batch_size` rows (full passes)."""
        cols = [c for c in dict.fromkeys(columns) if c in self.columns]
        for batch in self._batches(cols, batch_size):
            yield batch.to_pandas()[cols]

    def read_filtered(self, columns, key, values, batch_size=250_000):
        """Return only rows whose `key` column is in `values`.

        Filtering happens in Arrow per batch, so the full file (with its peak
        lists) is never held in memory at once.
        """
        import pyarrow as pa
        import pyarrow.compute as pc
        cols = [c for c in dict.fromkeys(list(columns) + [key]) if c in self.columns]
        value_set = pa.array(sorted(set(values)))
        cast_cache = {}                                # value_set cast once per column type
        parts = []
        for batch in self._batches(cols, batch_size):
            col = batch.column(batch.schema.get_field_index(key))
            if pa.types.is_dictionary(col.type):       # dictionary-encoded strings -> plain
                col = col.cast(col.type.value_type)
            if col.type not in cast_cache:             # e.g. string vs large_string, int types
                cast_cache[col.type] = value_set.cast(col.type)
            mask = pc.is_in(col, value_set=cast_cache[col.type])
            sub = batch.filter(mask)
            if sub.num_rows:
                parts.append(sub)
        if not parts:
            return pd.DataFrame(columns=cols)
        return pa.Table.from_batches(parts).to_pandas()[cols]


class FrameSource:
    """Same interface as ParquetSource over an in-memory DataFrame (tests)."""

    def __init__(self, df):
        if "spectrum_id" not in df.columns:            # mirror ParquetSource row-number IDs
            df = df.reset_index(drop=True)
            df.insert(0, "spectrum_id", np.arange(len(df), dtype=np.int64))
        self.df = df

    @property
    def columns(self):
        return list(self.df.columns)

    @property
    def num_rows(self):
        return len(self.df)

    def read(self, columns):
        return self.df[[c for c in columns if c in self.df.columns]].copy()

    def read_filtered(self, columns, key, values, batch_size=None):
        cols = [c for c in dict.fromkeys(list(columns) + [key]) if c in self.df.columns]
        return self.df.loc[self.df[key].isin(set(values)), cols].reset_index(drop=True)

    def iter_frames(self, columns, batch_size=250_000):
        cols = [c for c in dict.fromkeys(columns) if c in self.df.columns]
        for s in range(0, len(self.df), batch_size):
            yield self.df.iloc[s:s + batch_size][cols].reset_index(drop=True)


# File names recognised as external pools: one file per source (V1.4.3,
# e.g. pool_coconut.parquet) and/or the older single combined file.
POOL_PATTERNS = ["pool_*.parquet", "external_pool.parquet"]


def _pool_files_in(folder):
    """Pool files directly inside one folder, sorted for a stable merge order."""
    hits = []
    for pat in POOL_PATTERNS:
        hits.extend(sorted(Path(folder).glob(pat)))
    return hits


def find_external_pools(setting="auto", data_dir=None):
    """Return the list of pool files to load (empty list = no pool).

    setting: 'auto' uses the first of <data_dir>, <project>/data, <project>
    that holds pool files, else every pool file under /kaggle/input (one
    attached dataset per source); '' disables the pool; otherwise a file,
    a folder, or a comma list of files and folders.
    """
    if not setting:
        return []
    if setting != "auto":
        files = []
        for part in [x.strip() for x in setting.split(",") if x.strip()]:
            p = Path(part)
            if not p.exists():
                raise FileNotFoundError(f"external pool not found: {p}")
            files.extend(_pool_files_in(p) if p.is_dir() else [p])
        return files
    for folder in [data_dir, PROJECT_ROOT / "data", PROJECT_ROOT]:
        if folder and Path(folder).is_dir():
            files = _pool_files_in(folder)
            if files:
                return files
    hits = []
    for pat in POOL_PATTERNS:
        hits.extend(sorted(glob.glob(f"/kaggle/input/**/{pat}", recursive=True)))
    return [Path(h) for h in hits]


def _read_pool(path):
    """Read one pool file (swapped for pickle in the tests)."""
    return pd.read_parquet(path)


def merge_pools(frames):
    """Union of pool tables, one row per InChIKey14.

    The first file's row wins for SMILES, formula and mass; `source` lists
    every source holding the structure (e.g. "coconut|pubchemlite"); the
    first non-empty `np_pathway` is kept.
    """
    df = pd.concat(frames, ignore_index=True)
    dup = df["inchikey14"].duplicated(keep=False)
    if not dup.any():
        return df.reset_index(drop=True)
    # Only structures present in several files need their sources merged
    d = df.loc[dup]
    src = d.groupby("inchikey14", sort=False)["source"].agg(
        lambda x: "|".join(sorted({t for v in x for t in str(v).split("|")})))
    out = df.drop_duplicates("inchikey14").reset_index(drop=True)
    m = out["inchikey14"].isin(src.index)
    out.loc[m, "source"] = out.loc[m, "inchikey14"].map(src)
    if "np_pathway" in df:
        pw = df.dropna(subset=["np_pathway"]).drop_duplicates("inchikey14") \
               .set_index("inchikey14")["np_pathway"]
        out["np_pathway"] = out["inchikey14"].map(pw)
    return out


def load_external_pool(setting="auto", data_dir=None, log=print, sources=""):
    """Load and merge every external pool file; None if there are none.

    sources: '' keeps every row; a comma list (e.g. "coconut") keeps rows whose
    `source` field names at least one listed source.
    """
    files = find_external_pools(setting, data_dir)
    if not files:
        log("[external] no pool files (pool_*.parquet / external_pool.parquet) - "
            "training structures only")
        return None
    frames = []
    for p in files:
        df = _read_pool(p)
        missing = [c for c in EXTERNAL_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"{p} lacks columns {missing}")
        if "source" not in df.columns:
            df["source"] = Path(p).stem.replace("pool_", "") or "external"
        log(f"[external] {len(df):,} structures from {p}")
        frames.append(df)
    if len(files) > 1 and any(Path(f).name == "external_pool.parquet" for f in files):
        log("[external] note: both a combined external_pool.parquet and per-source "
            "files were found; they are merged (duplicates removed)")
    df = merge_pools(frames)
    per = df["source"].str.split("|").explode().value_counts()
    log(f"[external] merged: {len(df):,} unique structures ("
        + ", ".join(f"{k}: {v:,}" for k, v in per.items()) + ")")
    if sources:
        want = {x.strip() for x in sources.split(",") if x.strip()}
        keep = df["source"].str.split("|").map(lambda s: bool(want & set(s)))
        df = df[keep].reset_index(drop=True)
        log(f"[external] external_sources={sources}: {len(df):,} structures kept")
    return df


def open_sources(data_dir=None):
    """Return (data_dir, train_source, test_source)."""
    d = find_data_dir(data_dir)
    return d, ParquetSource(d / "train.parquet"), ParquetSource(d / "test.parquet")
