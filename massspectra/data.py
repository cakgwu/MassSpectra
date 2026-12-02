"""Locate competition files and read them.

ParquetSource reads train.parquet in batches so only the rows you need
are pulled into memory. FrameSource wraps an in-memory DataFrame (tests).
"""

import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TEST_COLUMNS = [
    "molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities",
    "base_peak_intensity", "adduct", "ionization_mode", "instrument_type",
    "precursor_mz", "collision_energy_ev", "collision_energy_orig",
    "collision_energy_orig_units",
]
SPECTRUM_COLUMNS = [
    "spectrum_id", "inchikey14", "ms2_mzs", "ms2_normalized_intensities",
    "precursor_mz", "ionization_mode", "adduct",
]
STRUCTURE_COLUMNS = ["spectrum_id", "inchikey14", "normalized_smiles", "molecular_formula"]


def find_data_dir(explicit=None):
    """Search: --data-dir, $MASSSPECTRA_DATA, ./data, project root, /kaggle/input."""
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
    """train.parquet has no spectrum_id column. When it is missing, the
    0-based row number is used as spectrum_id (stable: file order)."""

    def __init__(self, path):
        self.path = Path(path)
        import pyarrow.parquet as pq
        self._pq = pq
        self._file = pq.ParquetFile(self.path)
        self._real = list(self._file.schema_arrow.names)
        self._synth_id = "spectrum_id" not in self._real

    @property
    def columns(self):
        return self._real + (["spectrum_id"] if self._synth_id else [])

    @property
    def num_rows(self):
        return self._file.metadata.num_rows

    def read(self, columns):
        want = [c for c in dict.fromkeys(columns) if c in self.columns]
        real = [c for c in want if c in self._real] or self._real[:1]
        df = self._pq.read_table(self.path, columns=real).to_pandas()
        if self._synth_id and "spectrum_id" in want:
            df.insert(0, "spectrum_id", np.arange(len(df), dtype=np.int64))
        return df[want]

    def _batches(self, cols, batch_size):
        """Arrow record batches in file order, with row-number spectrum_id if needed."""
        import pyarrow as pa
        real = [c for c in cols if c in self._real] or self._real[:1]
        add_id = self._synth_id and "spectrum_id" in cols
        offset = 0
        for batch in self._file.iter_batches(batch_size=batch_size, columns=real):
            n = batch.num_rows
            if add_id:
                ids = pa.array(np.arange(offset, offset + n, dtype=np.int64))
                batch = pa.RecordBatch.from_arrays(
                    list(batch.columns) + [ids], names=list(batch.schema.names) + ["spectrum_id"])
            offset += n
            yield batch

    def iter_frames(self, columns, batch_size=250_000):
        """Whole file as a sequence of DataFrames (full-pass builds)."""
        cols = [c for c in dict.fromkeys(columns) if c in self.columns]
        for batch in self._batches(cols, batch_size):
            yield batch.to_pandas()[cols]

    def read_filtered(self, columns, key, values, batch_size=250_000):
        """Rows where `key` is in `values`, read batch by batch."""
        import pyarrow as pa
        import pyarrow.compute as pc
        cols = [c for c in dict.fromkeys(list(columns) + [key]) if c in self.columns]
        value_set = pa.array(sorted(set(values)))
        cast_cache = {}
        parts = []
        for batch in self._batches(cols, batch_size):
            col = batch.column(batch.schema.get_field_index(key))
            if pa.types.is_dictionary(col.type):
                col = col.cast(col.type.value_type)
            if col.type not in cast_cache:
                cast_cache[col.type] = value_set.cast(col.type)
            mask = pc.is_in(col, value_set=cast_cache[col.type])
            sub = batch.filter(mask)
            if sub.num_rows:
                parts.append(sub)
        if not parts:
            return pd.DataFrame(columns=cols)
        return pa.Table.from_batches(parts).to_pandas()[cols]


class FrameSource:
    """Same interface as ParquetSource over a DataFrame."""

    def __init__(self, df):
        if "spectrum_id" not in df.columns:      # mirror ParquetSource row-number ids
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


EXTERNAL_COLUMNS = ["inchikey14", "normalized_smiles", "molecular_formula", "mass"]


def find_external_pool(setting="auto", data_dir=None):
    """Path to external_pool.parquet, or None. setting: 'auto', '' (off) or a path."""
    if not setting:
        return None
    if setting != "auto":
        p = Path(setting)
        if not p.exists():
            raise FileNotFoundError(f"external pool not found: {p}")
        return p
    tries = [Path(data_dir) / "external_pool.parquet" if data_dir else None,
             PROJECT_ROOT / "data" / "external_pool.parquet",
             PROJECT_ROOT / "external_pool.parquet"]
    for t in tries:
        if t and t.exists():
            return t
    hits = sorted(glob.glob("/kaggle/input/**/external_pool.parquet", recursive=True))
    return Path(hits[0]) if hits else None


def load_external_pool(setting="auto", data_dir=None, log=print):
    p = find_external_pool(setting, data_dir)
    if p is None:
        log("[external] no external_pool.parquet found - training structures only")
        return None
    df = pd.read_parquet(p)
    missing = [c for c in EXTERNAL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{p} lacks columns {missing}")
    log(f"[external] {len(df):,} structures from {p}")
    return df


def open_sources(data_dir=None):
    d = find_data_dir(data_dir)
    return d, ParquetSource(d / "train.parquet"), ParquetSource(d / "test.parquet")
