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

MultiSource (V1.5) chains train.parquet with external spectral libraries
(spectra_<source>.parquet, built by scripts/build_spectra.py). Training rows
keep their IDs; each later file's IDs are offset past the previous files, and
every row carries ``spectral_source`` ("train", "msnlib", ...).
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


# Notability priors (V1.7): per-structure counts used as ranking evidence.
PRIOR_COLUMNS = ["n_db", "pubmed", "patents"]
PRIOR_PATTERN = "prior_*.parquet"


def find_priors(setting="auto", data_dir=None):
    """Prior files (prior_*.parquet, scripts/build_priors.py) to load; [] = none."""
    if not setting:
        return []
    if setting != "auto":
        files = []
        for part in [x.strip() for x in setting.split(",") if x.strip()]:
            q = Path(part)
            if not q.exists():
                raise FileNotFoundError(f"prior file not found: {q}")
            files.extend(sorted(q.glob(PRIOR_PATTERN)) if q.is_dir() else [q])
        return files
    for folder in [data_dir, PROJECT_ROOT / "data", PROJECT_ROOT]:
        if folder and Path(folder).is_dir():
            files = sorted(Path(folder).glob(PRIOR_PATTERN))
            if files:
                return files
    return [Path(h) for h in sorted(glob.glob(f"/kaggle/input/**/{PRIOR_PATTERN}",
                                              recursive=True))]


def load_priors(setting="auto", data_dir=None, log=print):
    """Literature counts per InChIKey14 (max over files and duplicate keys), or None."""
    files = find_priors(setting, data_dir)
    if not files:
        return None
    frames = []
    for f in files:
        d = _read_pool(f)
        frames.append(d[[c for c in ["inchikey14", "pubmed", "patents"] if c in d]])
        log(f"[priors] {len(d):,} structures from {f}")
    return pd.concat(frames, ignore_index=True).groupby("inchikey14").max().reset_index()


def load_external_pool(setting="auto", data_dir=None, log=print, sources="", priors="auto"):
    """Load and merge every external pool file; None if there are none.

    sources: '' keeps every row; a comma list (e.g. "coconut") keeps rows whose
    `source` field names at least one listed source.

    V1.7 adds prior columns to every row: `n_db`, the number of pool sources
    holding the structure - counted over ALL loaded files, before the
    `sources` filter, so a source left out of the candidates still counts as
    evidence - and `pubmed` / `patents` from prior_*.parquet files (`priors`
    setting as for pools; '' disables).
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
    df["n_db"] = df["source"].str.split("|").map(len).astype(float)
    pri = load_priors(priors, data_dir, log=log)
    if pri is not None:
        df = df.merge(pri, on="inchikey14", how="left")
        log(f"[priors] literature counts for {int(df['pubmed'].notna().sum()):,} pool structures")
    for c in ("pubmed", "patents"):
        df[c] = df[c].fillna(0).astype(float) if c in df else 0.0
    if sources:
        want = {x.strip() for x in sources.split(",") if x.strip()}
        keep = df["source"].str.split("|").map(lambda s: bool(want & set(s)))
        df = df[keep].reset_index(drop=True)
        log(f"[external] external_sources={sources}: {len(df):,} structures kept")
    return df


class MultiSource:
    """Several sources read as one: training first, then external spectra.

    Global spectrum_id = file offset + row number within the file, so training
    IDs (offset 0) are unchanged and saved test sets stay valid. ``primary`` is
    the training source: queries and benchmark molecules are sampled from it
    only, never from external spectra.
    """

    def __init__(self, parts):
        self.parts = list(parts)                       # [(tag, source), ...], training first
        self.primary = self.parts[0][1]
        self.offsets, off = [], 0
        for _, src in self.parts:
            self.offsets.append(off)
            off += src.num_rows

    @property
    def columns(self):
        cols = []
        for _, src in self.parts:
            cols.extend(c for c in src.columns if c not in cols)
        return cols + ["spectral_source"]

    @property
    def num_rows(self):
        return sum(src.num_rows for _, src in self.parts)

    def _fix(self, df, cols, tag, off):
        """Offset IDs, tag the source, and add columns this file lacks."""
        df = df.copy()
        if "spectrum_id" in df:
            df["spectrum_id"] = df["spectrum_id"].astype(np.int64) + off
        for c in cols:
            if c == "spectral_source":
                df[c] = tag
            elif c not in df:
                df[c] = None
        return df[cols]

    def read(self, columns):
        cols = [c for c in dict.fromkeys(columns) if c in self.columns]
        frames = [self._fix(src.read(cols), cols, tag, off)
                  for (tag, src), off in zip(self.parts, self.offsets)]
        return pd.concat(frames, ignore_index=True)

    def iter_frames(self, columns, batch_size=250_000):
        cols = [c for c in dict.fromkeys(columns) if c in self.columns]
        for (tag, src), off in zip(self.parts, self.offsets):
            for df in src.iter_frames(cols, batch_size):
                yield self._fix(df, cols, tag, off)

    def read_filtered(self, columns, key, values, batch_size=250_000):
        cols = [c for c in dict.fromkeys(list(columns) + [key]) if c in self.columns]
        frames = []
        for (tag, src), off in zip(self.parts, self.offsets):
            vals = values
            if key == "spectrum_id":                   # global IDs -> this file's row numbers
                vals = [int(v) - off for v in values if off <= int(v) < off + src.num_rows]
                if not vals:
                    continue
            elif key == "spectral_source":
                continue
            frames.append(self._fix(src.read_filtered(cols, key, vals, batch_size), cols, tag, off))
        if not frames:
            return pd.DataFrame(columns=cols)
        return pd.concat(frames, ignore_index=True)


def primary_source(source):
    """The training-only part of a source (queries are sampled from it)."""
    return getattr(source, "primary", source)


# External spectral libraries (V1.5): one file per source, spectra_<source>.parquet.
SPECTRA_PATTERN = "spectra_*.parquet"


def find_external_spectra(setting="auto", data_dir=None):
    """Return the spectral-library files to load (empty list = none).

    setting: 'auto' uses the first of <data_dir>, <project>/data, <project>
    holding spectra_*.parquet, else every such file under /kaggle/input;
    '' disables; otherwise a file, a folder, or a comma list of them.
    """
    if not setting:
        return []
    if setting != "auto":
        files = []
        for part in [x.strip() for x in setting.split(",") if x.strip()]:
            p = Path(part)
            if not p.exists():
                raise FileNotFoundError(f"external spectra not found: {p}")
            files.extend(sorted(p.glob(SPECTRA_PATTERN)) if p.is_dir() else [p])
        return files
    for folder in [data_dir, PROJECT_ROOT / "data", PROJECT_ROOT]:
        if folder and Path(folder).is_dir():
            files = sorted(Path(folder).glob(SPECTRA_PATTERN))
            if files:
                return files
    return [Path(h) for h in sorted(glob.glob(f"/kaggle/input/**/{SPECTRA_PATTERN}",
                                              recursive=True))]


def add_external_spectra(train, setting="auto", data_dir=None, sources="", log=print,
                         opener=None):
    """Return `train` chained with external spectral libraries (or `train` if none).

    sources: '' loads every file found; else a comma list of source tags
    (file name spectra_<tag>.parquet), e.g. "msnlib".
    """
    files = find_external_spectra(setting, data_dir)
    want = {x.strip() for x in sources.split(",") if x.strip()} if sources else None
    parts = [("train", train)]
    for f in files:
        tag = Path(f).stem.replace("spectra_", "", 1) or "external"
        if want is not None and tag not in want:
            continue
        src = (opener or ParquetSource)(f)
        log(f"[spectra] {src.num_rows:,} external spectra ({tag}) from {f}")
        parts.append((tag, src))
    if len(parts) == 1:
        if files:
            log(f"[spectra] external_spectra_sources={sources}: no file kept")
        return train
    return MultiSource(parts)


def open_sources(data_dir=None):
    """Return (data_dir, train_source, test_source)."""
    d = find_data_dir(data_dir)
    return d, ParquetSource(d / "train.parquet"), ParquetSource(d / "test.parquet")
