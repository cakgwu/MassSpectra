"""Global spectral index for the analog channel.

Holds up to `index_per_structure` spectra per (structure, polarity) from the
whole training set. For a query molecule it returns the library structures
whose spectra match best, at any mass. Candidates are then scored by
fingerprint similarity to those neighbours (class 2: known structure, no spectra).
"""

import copy
import time

import numpy as np
import pandas as pd
from scipy import sparse

from .spectra import vectorize

INDEX_COLUMNS = ["spectrum_id", "inchikey14", "ms2_mzs", "ms2_normalized_intensities",
                 "precursor_mz", "ionization_mode"]


def is_positive(modes):
    return np.array([not str(m).lower().startswith("n") for m in modes], dtype=bool)


class AnalogIndex:
    def __init__(self, LfT, LnT, lib_idx, pos, lib_keys):
        self.LfT, self.LnT = LfT, LnT        # (bins, rows) csr
        self.lib_idx = lib_idx               # row -> position in the build-time Library
        self.pos = pos                       # row polarity (True = positive)
        self.lib_keys = lib_keys             # build-time Library position -> InChIKey14
        self.key_index = pd.Index(lib_keys)

    @property
    def n_rows(self):
        return len(self.lib_idx)

    @classmethod
    def build(cls, train_source, library, cfg, exclude_spectrum_ids=None, log=print):
        t0 = time.time()
        icfg = copy.copy(cfg)
        icfg.max_peaks = cfg.index_max_peaks
        excl = set(exclude_spectrum_ids) if exclude_spectrum_ids is not None else set()
        counts = {}
        F, N, L, P = [], [], [], []
        seen = 0
        for df in train_source.iter_frames(INDEX_COLUMNS, cfg.batch_size):
            seen += len(df)
            if excl:
                df = df[~df["spectrum_id"].isin(excl)].reset_index(drop=True)
            pos = is_positive(df["ionization_mode"])
            key = df["inchikey14"].astype(str) + pd.Series(np.where(pos, "+", "-"))
            rank = key.groupby(key).cumcount().to_numpy() + key.map(counts).fillna(0).to_numpy()
            keep = rank < cfg.index_per_structure
            for k, c in key[keep].value_counts().items():
                counts[k] = counts.get(k, 0) + int(c)
            sub = df[keep]
            if sub.empty:
                continue
            lib_idx = library.key_index.get_indexer(sub["inchikey14"])
            ok = lib_idx >= 0
            sub = sub[ok]
            f, n = vectorize(sub["ms2_mzs"], sub["ms2_normalized_intensities"],
                             sub["precursor_mz"].to_numpy(float), icfg, spread=False)
            F.append(f); N.append(n); L.append(lib_idx[ok]); P.append(pos[keep][ok])
            log(f"[index] {seen:,} rows read, {sum(len(x) for x in L):,} indexed "
                f"({time.time() - t0:.0f}s)")
        Lf = sparse.vstack(F).tocsr()
        Ln = sparse.vstack(N).tocsr()
        idx = cls(Lf.T.tocsr(), Ln.T.tocsr(), np.concatenate(L), np.concatenate(P),
                  library.ik14)
        log(f"[index] {idx.n_rows:,} spectra, {Lf.nnz + Ln.nnz:,} peaks "
            f"({time.time() - t0:.0f}s)")
        return idx

    def neighbours(self, Qf, Qn, q_pos, cfg, exclude_ik14_idx=None):
        """Top library structures for one molecule.

        Qf, Qn: query rows (csr). Returns (lib_positions, scores) best first.
        """
        wsum = cfg.w_frag + cfg.w_nl
        S = ((cfg.w_frag * (Qf @ self.LfT) + cfg.w_nl * (Qn @ self.LnT)) / wsum).tocsr()
        nq = S.shape[0]
        per_q = []
        for q in range(nq):
            lo, hi = S.indptr[q], S.indptr[q + 1]
            cols, vals = S.indices[lo:hi], S.data[lo:hi]
            m = self.pos[cols] == q_pos[q]
            cols, vals = cols[m], vals[m]
            if len(vals) > cfg.index_top_rows:
                top = np.argpartition(vals, -cfg.index_top_rows)[-cfg.index_top_rows:]
                cols, vals = cols[top], vals[top]
            lib = self.lib_idx[cols]
            if exclude_ik14_idx is not None and len(exclude_ik14_idx):
                m = ~np.isin(lib, exclude_ik14_idx)
                lib, vals = lib[m], vals[m]
            order = np.argsort(-vals, kind="stable")
            lib, vals = lib[order], vals[order]
            _, first = np.unique(lib, return_index=True)
            per_q.append(pd.Series(vals[first], index=lib[first]))
        if not per_q:
            return np.zeros(0, dtype=object), np.zeros(0)
        tab = pd.concat(per_q, axis=1).fillna(0.0)
        M, keys = tab.to_numpy(), tab.index.to_numpy()
        score = cfg.w_max * M.max(1) + (1 - cfg.w_max) * M.mean(1)
        order = np.argsort(-score, kind="stable")[: cfg.analog_neighbors]
        return self.lib_keys[keys[order].astype(np.int64)], score[order]
