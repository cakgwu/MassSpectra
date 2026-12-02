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
