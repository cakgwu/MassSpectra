"""Locate competition files and read them.

ParquetSource reads train.parquet in batches so only the rows you need
are pulled into memory. FrameSource wraps an in-memory DataFrame (tests).
"""

import glob
import os
from pathlib import Path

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
    def __init__(self, path):
        self.path = Path(path)
        import pyarrow.parquet as pq
        self._pq = pq
        self._file = pq.ParquetFile(self.path)

    @property
    def columns(self):
        return list(self._file.schema_arrow.names)

    @property
    def num_rows(self):
        return self._file.metadata.num_rows

    def read(self, columns):
        cols = [c for c in columns if c in self.columns]
        return self._pq.read_table(self.path, columns=cols).to_pandas()

    def read_filtered(self, columns, key, values, batch_size=250_000):
        """Rows where `key` is in `values`, read batch by batch."""
        import pyarrow as pa
        import pyarrow.compute as pc
        cols = [c for c in dict.fromkeys(list(columns) + [key]) if c in self.columns]
        value_set = pa.array(sorted(set(values)))
        cast_cache = {}
        parts = []
        for batch in self._file.iter_batches(batch_size=batch_size, columns=cols):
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
        return pa.Table.from_batches(parts).to_pandas()


class FrameSource:
    """Same interface as ParquetSource over a DataFrame."""

    def __init__(self, df):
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


def open_sources(data_dir=None):
    d = find_data_dir(data_dir)
    return d, ParquetSource(d / "train.parquet"), ParquetSource(d / "test.parquet")
