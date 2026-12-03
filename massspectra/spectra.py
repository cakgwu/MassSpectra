"""Spectrum vectorisation and similarity.

Two representations of each MS/MS peak list:

1. Cosine vectors (vectorize): peaks binned at `bin_width`, intensities
   raised to `intensity_power`, rows L2-normalised, so a sparse dot product is
   the cosine similarity. Two vectors per spectrum: fragment m/z and neutral
   loss (precursor m/z - fragment m/z); neutral losses stay comparable across
   adducts that shift every fragment.
2. Entropy vectors (entropy_vectors): peaks binned at `ent_bin_width`,
   rows L1-normalised (a probability distribution), with the low-entropy
   intensity weighting of Li et al. (2021). entropy_similarity computes the
   spectral entropy similarity between such rows.
"""

import numpy as np
from scipy import sparse


def _clean(mzs, ints, precursor, cfg):
    """Return cleaned (mz, intensity) arrays for one spectrum.

    Drops: weak peaks (< min_rel_intensity of the base peak), the precursor
    region (peaks within precursor_window below the precursor), and all but
    the max_peaks most intense peaks.
    """
    mz = np.asarray(mzs if mzs is not None else [], dtype=np.float64)
    it = np.asarray(ints if ints is not None else [], dtype=np.float64)
    n = min(len(mz), len(it))                    # guard against ragged input
    mz, it = mz[:n], it[:n]
    if n == 0:
        return mz, it
    keep = (it >= cfg.min_rel_intensity) & (mz > 0)
    if precursor and np.isfinite(precursor):
        keep &= mz < precursor - cfg.precursor_window
    mz, it = mz[keep], it[keep]
    if len(mz) > cfg.max_peaks:
        top = np.argsort(it)[-cfg.max_peaks:]
        mz, it = mz[top], it[top]
    return mz, it


def vectorize(mz_lists, int_lists, precursors, cfg, spread=False):
    """Return (fragment_csr, neutral_loss_csr), one L2-normalised row per spectrum.

    spread=True (query side) also writes each peak into the nearer
    neighbouring bin, so a peak that lands just across a bin edge from its
    library counterpart still matches.
    """
    n_bins = int(np.ceil(cfg.max_mz / cfg.bin_width)) + 2
    rows_f, cols_f, vals_f = [], [], []          # COO triplets: fragment vectors
    rows_n, cols_n, vals_n = [], [], []          # COO triplets: neutral-loss vectors
    for i, (mzs, ints, prec) in enumerate(zip(mz_lists, int_lists, precursors)):
        mz, it = _clean(mzs, ints, prec, cfg)
        if len(mz) == 0:
            continue                             # empty row -> similarity 0 to everything
        w = it ** cfg.intensity_power
        # Same binning for both representations; neutral loss needs a precursor
        for target_rows, target_cols, target_vals, x in (
            (rows_f, cols_f, vals_f, mz),
            (rows_n, cols_n, vals_n, (prec - mz) if prec and np.isfinite(prec) else None),
        ):
            if x is None:
                continue
            ok = (x > 0) & (x < cfg.max_mz)
            xs, ws = x[ok], w[ok]
            pos = xs / cfg.bin_width             # fractional bin position
            b = np.floor(pos).astype(np.int64)
            target_rows.append(np.full(len(b), i))
            target_cols.append(b)
            target_vals.append(ws)
            if spread:
                # nearer neighbour: right bin if in the upper half, else left bin
                nb = np.where(pos - b >= 0.5, b + 1, b - 1)
                target_rows.append(np.full(len(nb), i))
                target_cols.append(np.clip(nb, 0, n_bins - 1))
                target_vals.append(ws)
    shape = (len(mz_lists), n_bins)
    return _build(rows_f, cols_f, vals_f, shape), _build(rows_n, cols_n, vals_n, shape)


def _build(rows, cols, vals, shape):
    """COO triplets -> CSR with duplicates summed and rows L2-normalised."""
    if rows:
        r, c, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    else:
        r = c = np.zeros(0, dtype=np.int64)
        v = np.zeros(0)
    m = sparse.csr_matrix((v, (r, c)), shape=shape, dtype=np.float32)
    m.sum_duplicates()                           # peaks sharing a bin are merged
    norms = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0                      # leave empty rows as zeros
    return sparse.diags(1.0 / norms).dot(m).tocsr().astype(np.float32)


# ---------------------------------------------------------------------------
# Spectral entropy similarity (Li et al. 2021, weighted variant)
# ---------------------------------------------------------------------------

LN4 = np.log(4.0)   # normaliser: entropy similarity of identical spectra = ln 4 / ln 4 = 1


def entropy_vectors(mz_lists, int_lists, precursors, cfg):
    """Return a CSR matrix whose rows are peak distributions summing to 1.

    Weighting (Li et al. 2021): if a spectrum's entropy S < 3, intensities
    are raised to the power 0.25 + 0.25*S, which lifts minor peaks in spectra
    dominated by a few large ones.
    """
    n_bins = int(np.ceil(cfg.max_mz / cfg.ent_bin_width)) + 2
    R, C, V = [], [], []
    for i, (mzs, ints, prec) in enumerate(zip(mz_lists, int_lists, precursors)):
        mz, it = _clean(mzs, ints, prec, cfg)
        ok = (mz > 0) & (mz < cfg.max_mz) & (it > 0)
        mz, it = mz[ok], it[ok]
        if len(mz) == 0:
            continue
        p = it / it.sum()                        # intensities -> probabilities
        s = -(p * np.log(p)).sum()               # Shannon entropy of the spectrum
        if s < 3.0:
            p = p ** (0.25 + 0.25 * s)           # entropy-based weighting
        R.append(np.full(len(mz), i))
        C.append(np.floor(mz / cfg.ent_bin_width).astype(np.int64))
        V.append(p)
    shape = (len(mz_lists), n_bins)
    if R:
        m = sparse.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))),
                              shape=shape, dtype=np.float64)
    else:
        m = sparse.csr_matrix(shape, dtype=np.float64)
    m.sum_duplicates()                           # merge peaks in the same bin
    sums = np.asarray(m.sum(axis=1)).ravel()
    sums[sums == 0] = 1.0
    return sparse.diags(1.0 / sums).dot(m).tocsr()   # renormalise rows to sum 1


def entropy_similarity(Q, L):
    """Dense (nq, nl) entropy similarity in [0, 1] between L1-normalised rows.

    Definition: S = 1 - (2 H((A+B)/2) - H(A) - H(B)) / ln 4.
    Peaks present in only one spectrum cancel out of that expression, so it
    reduces to a sum over shared bins:

        S = sum_shared [ (a+b) ln(a+b) - a ln a - b ln b ] / ln 4

    For each query row, its values are scattered into a dense buffer; every
    library peak then reads its partner value with one gather, and the
    per-row sums come from a single bincount (no Python loop over pairs).
    """
    nq, nl = Q.shape[0], L.shape[0]
    out = np.zeros((nq, nl), dtype=np.float32)
    if nl == 0 or L.nnz == 0:
        return out
    row_ids = np.repeat(np.arange(nl), np.diff(L.indptr))   # library row of each stored peak
    b = L.data                                              # library peak values
    cols = L.indices                                        # library peak bins
    blnb = b * np.log(b)                                    # b ln b, computed once
    buf = np.zeros(Q.shape[1])                              # dense scratch for one query row
    for i in range(nq):
        lo, hi = Q.indptr[i], Q.indptr[i + 1]
        if lo == hi:
            continue
        qc, qv = Q.indices[lo:hi], Q.data[lo:hi]
        buf[qc] = qv
        a = buf[cols]                                       # query value at each library peak's bin
        m = a > 0                                           # shared bins only
        if m.any():
            aa, bb = a[m], b[m]
            ab = aa + bb
            g = ab * np.log(ab) - aa * np.log(aa) - blnb[m]
            out[i] = np.bincount(row_ids[m], weights=g, minlength=nl) / LN4
        buf[qc] = 0.0                                       # reset scratch for the next query
    return out
