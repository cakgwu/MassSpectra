"""Global spectral index for the analog channel.

The direct channel only compares a query with the spectra of same-mass
candidates. The analog channel asks a different question: "which library
structures, at ANY mass, have spectra that look like this query?" Those
neighbours are usually close analogs (shared scaffold, shared fragments).
Same-mass candidates that are structurally similar to them (fingerprint
Tanimoto, see pipeline.prepare) are then promoted - which works even for
candidates with no spectra of their own (class 2).

The index keeps up to `index_per_structure` spectra per (structure, polarity)
with `index_max_peaks` peaks each: ~718 k spectra, ~25 M peaks, built in one
streamed pass over train.parquet.
"""

import copy
import time

import numpy as np
import pandas as pd
from scipy import sparse

from .spectra import vectorize

# Columns streamed from train.parquet to build the index.
INDEX_COLUMNS = ["spectrum_id", "inchikey14", "ms2_mzs", "ms2_normalized_intensities",
                 "precursor_mz", "ionization_mode"]


def is_positive(modes):
    """Boolean array: True for positive ionisation mode, False for negative."""
    return np.array([not str(m).lower().startswith("n") for m in modes], dtype=bool)


class AnalogIndex:
    """Transposed sparse peak matrices plus per-row structure and polarity."""

    def __init__(self, LfT, LnT, lib_idx, pos, lib_keys):
        self.LfT, self.LnT = LfT, LnT        # (bins, rows) csr: fragment / neutral-loss vectors
        self.lib_idx = lib_idx               # row -> position in the build-time Library
        self.pos = pos                       # row polarity (True = positive)
        self.lib_keys = lib_keys             # build-time Library position -> InChIKey14
        self.key_index = pd.Index(lib_keys)  # InChIKey14 -> build-time position

    @property
    def n_rows(self):
        return len(self.lib_idx)

    @classmethod
    def build(cls, train_source, library, cfg, exclude_spectrum_ids=None, log=print):
        """Stream train.parquet once and index a capped sample of spectra.

        exclude_spectrum_ids: held-out validation spectra, never indexed.
        """
        t0 = time.time()
        icfg = copy.copy(cfg)
        icfg.max_peaks = cfg.index_max_peaks          # fewer peaks -> smaller index
        excl = set(exclude_spectrum_ids) if exclude_spectrum_ids is not None else set()
        counts = {}                                   # (ik14 + polarity) -> spectra indexed so far
        F, N, L, P = [], [], [], []                   # per-batch fragment, NL, positions, polarity
        seen = 0
        for df in train_source.iter_frames(INDEX_COLUMNS, cfg.batch_size):
            seen += len(df)
            if excl:
                df = df[~df["spectrum_id"].isin(excl)].reset_index(drop=True)
            pos = is_positive(df["ionization_mode"])
            # Key per spectrum: structure + polarity (each polarity indexed separately)
            key = df["inchikey14"].astype(str) + pd.Series(np.where(pos, "+", "-"))
            # Running rank of this spectrum within its key, across all batches so far
            rank = key.groupby(key).cumcount().to_numpy() + key.map(counts).fillna(0).to_numpy()
            keep = rank < cfg.index_per_structure
            for k, c in key[keep].value_counts().items():
                counts[k] = counts.get(k, 0) + int(c)
            sub = df[keep]
            if sub.empty:
                continue
            # Map each kept spectrum to its structure's Library position
            lib_idx = library.key_index.get_indexer(sub["inchikey14"])
            ok = lib_idx >= 0                         # structures absent from the pool are skipped
            sub = sub[ok]
            f, n = vectorize(sub["ms2_mzs"], sub["ms2_normalized_intensities"],
                             sub["precursor_mz"].to_numpy(float), icfg, spread=False)
            F.append(f); N.append(n); L.append(lib_idx[ok]); P.append(pos[keep][ok])
            log(f"[index] {seen:,} rows read, {sum(len(x) for x in L):,} indexed "
                f"({time.time() - t0:.0f}s)")
        Lf = sparse.vstack(F).tocsr()
        Ln = sparse.vstack(N).tocsr()
        # Store transposed (bins x rows): query (q x bins) @ LT gives (q x rows) directly
        idx = cls(Lf.T.tocsr(), Ln.T.tocsr(), np.concatenate(L), np.concatenate(P),
                  library.ik14)
        log(f"[index] {idx.n_rows:,} spectra, {Lf.nnz + Ln.nnz:,} peaks "
            f"({time.time() - t0:.0f}s)")
        return idx

    def neighbours(self, Qf, Qn, q_pos, cfg, exclude_ik14_idx=None):
        """Top library structures whose spectra best match one molecule's spectra.

        Qf, Qn: the molecule's query rows (fragment / neutral-loss csr).
        q_pos: polarity per query row.
        exclude_ik14_idx: build-time positions never returned (held-out structures).
        Returns (InChIKey14 array, scores), best first, at most cfg.analog_neighbors.
        """
        wsum = cfg.w_frag + cfg.w_nl
        # Cosine of every query spectrum against every indexed spectrum (sparse result)
        S = ((cfg.w_frag * (Qf @ self.LfT) + cfg.w_nl * (Qn @ self.LnT)) / wsum).tocsr()
        nq = S.shape[0]
        per_q = []                                    # one Series per query: position -> best score
        for q in range(nq):
            lo, hi = S.indptr[q], S.indptr[q + 1]
            cols, vals = S.indices[lo:hi], S.data[lo:hi]
            m = self.pos[cols] == q_pos[q]            # same polarity only
            cols, vals = cols[m], vals[m]
            if len(vals) > cfg.index_top_rows:        # keep only the strongest rows
                top = np.argpartition(vals, -cfg.index_top_rows)[-cfg.index_top_rows:]
                cols, vals = cols[top], vals[top]
            lib = self.lib_idx[cols]
            if exclude_ik14_idx is not None and len(exclude_ik14_idx):
                m = ~np.isin(lib, exclude_ik14_idx)
                lib, vals = lib[m], vals[m]
            # Best score per structure: sort descending, keep first occurrence
            order = np.argsort(-vals, kind="stable")
            lib, vals = lib[order], vals[order]
            _, first = np.unique(lib, return_index=True)
            per_q.append(pd.Series(vals[first], index=lib[first]))
        if not per_q:
            return np.zeros(0, dtype=object), np.zeros(0)
        # Structures x query spectra table; missing = 0, then max/mean blend
        tab = pd.concat(per_q, axis=1).fillna(0.0)
        M, keys = tab.to_numpy(), tab.index.to_numpy()
        score = cfg.w_max * M.max(1) + (1 - cfg.w_max) * M.mean(1)
        order = np.argsort(-score, kind="stable")[: cfg.analog_neighbors]
        return self.lib_keys[keys[order].astype(np.int64)], score[order]
