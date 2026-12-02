"""Peak lists -> L2-normalised sparse vectors (fragment and neutral-loss)."""

import numpy as np
from scipy import sparse


def _clean(mzs, ints, precursor, cfg):
    mz = np.asarray(mzs if mzs is not None else [], dtype=np.float64)
    it = np.asarray(ints if ints is not None else [], dtype=np.float64)
    n = min(len(mz), len(it))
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
    """Return (fragment_csr, neutral_loss_csr), one row per spectrum."""
    n_bins = int(np.ceil(cfg.max_mz / cfg.bin_width)) + 2
    rows_f, cols_f, vals_f = [], [], []
    rows_n, cols_n, vals_n = [], [], []
    for i, (mzs, ints, prec) in enumerate(zip(mz_lists, int_lists, precursors)):
        mz, it = _clean(mzs, ints, prec, cfg)
        if len(mz) == 0:
            continue
        w = it ** cfg.intensity_power
        for target_rows, target_cols, target_vals, x in (
            (rows_f, cols_f, vals_f, mz),
            (rows_n, cols_n, vals_n, (prec - mz) if prec and np.isfinite(prec) else None),
        ):
            if x is None:
                continue
            ok = (x > 0) & (x < cfg.max_mz)
            xs, ws = x[ok], w[ok]
            pos = xs / cfg.bin_width
            b = np.floor(pos).astype(np.int64)
            target_rows.append(np.full(len(b), i))
            target_cols.append(b)
            target_vals.append(ws)
            if spread:
                # also fill the nearer neighbour bin to soften bin-edge splits
                nb = np.where(pos - b >= 0.5, b + 1, b - 1)
                target_rows.append(np.full(len(nb), i))
                target_cols.append(np.clip(nb, 0, n_bins - 1))
                target_vals.append(ws)
    shape = (len(mz_lists), n_bins)
    return _build(rows_f, cols_f, vals_f, shape), _build(rows_n, cols_n, vals_n, shape)


def _build(rows, cols, vals, shape):
    if rows:
        r, c, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    else:
        r = c = np.zeros(0, dtype=np.int64)
        v = np.zeros(0)
    m = sparse.csr_matrix((v, (r, c)), shape=shape, dtype=np.float32)
    m.sum_duplicates()
    norms = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return sparse.diags(1.0 / norms).dot(m).tocsr().astype(np.float32)


# --- spectral entropy similarity (Li et al. 2021, weighted variant) ---------

LN4 = np.log(4.0)


def entropy_vectors(mz_lists, int_lists, precursors, cfg):
    """Rows sum to 1. Low-entropy spectra get intensity**(0.25 + 0.25*S), as in Li et al. (2021)."""
    n_bins = int(np.ceil(cfg.max_mz / cfg.ent_bin_width)) + 2
    R, C, V = [], [], []
    for i, (mzs, ints, prec) in enumerate(zip(mz_lists, int_lists, precursors)):
        mz, it = _clean(mzs, ints, prec, cfg)
        ok = (mz > 0) & (mz < cfg.max_mz) & (it > 0)
        mz, it = mz[ok], it[ok]
        if len(mz) == 0:
            continue
        p = it / it.sum()
        s = -(p * np.log(p)).sum()
        if s < 3.0:
            p = p ** (0.25 + 0.25 * s)
        R.append(np.full(len(mz), i))
        C.append(np.floor(mz / cfg.ent_bin_width).astype(np.int64))
        V.append(p)
    shape = (len(mz_lists), n_bins)
    if R:
        m = sparse.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))),
                              shape=shape, dtype=np.float64)
    else:
        m = sparse.csr_matrix(shape, dtype=np.float64)
    m.sum_duplicates()
    sums = np.asarray(m.sum(axis=1)).ravel()
    sums[sums == 0] = 1.0
    return sparse.diags(1.0 / sums).dot(m).tocsr()


def entropy_similarity(Q, L):
    """Dense (nq, nl) entropy similarity in [0, 1] between L1-normalised rows.

    S = sum over shared bins [(a+b)ln(a+b) - a ln a - b ln b] / ln 4
    (equivalent to 1 - (2 H(AB) - H(A) - H(B)) / ln 4).
    """
    nq, nl = Q.shape[0], L.shape[0]
    out = np.zeros((nq, nl), dtype=np.float32)
    if nl == 0 or L.nnz == 0:
        return out
    row_ids = np.repeat(np.arange(nl), np.diff(L.indptr))
    b = L.data
    cols = L.indices
    blnb = b * np.log(b)
    buf = np.zeros(Q.shape[1])
    for i in range(nq):
        lo, hi = Q.indptr[i], Q.indptr[i + 1]
        if lo == hi:
            continue
        qc, qv = Q.indices[lo:hi], Q.data[lo:hi]
        buf[qc] = qv
        a = buf[cols]
        m = a > 0
        if m.any():
            aa, bb = a[m], b[m]
            ab = aa + bb
            g = ab * np.log(ab) - aa * np.log(aa) - blnb[m]
            out[i] = np.bincount(row_ids[m], weights=g, minlength=nl) / LN4
        buf[qc] = 0.0
    return out
