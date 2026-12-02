"""Predict (test -> ranked SMILES) and local validation (held-out training structures)."""

import time

import numpy as np
import pandas as pd

from .chem import TEST_ADDUCTS, neutral_mass
from .data import SPECTRUM_COLUMNS, TEST_COLUMNS
from .library import Library
from .metric import mrr_at_k
from .spectra import vectorize


def _is_positive(modes):
    return np.array([not str(m).lower().startswith("n") for m in modes], dtype=bool)


def molecule_masses(test_df):
    nm = np.array([
        neutral_mass(p, a, m) for p, a, m in zip(
            test_df["precursor_mz"], test_df["adduct"], test_df["ionization_mode"])
    ], dtype=float)
    return pd.Series(nm, index=test_df.index).groupby(test_df["molecule_id"]).median()


def predict(test_df, train_source, cfg, exclude_spectrum_ids=None, library=None, log=print):
    """Return (submission_df, {molecule_id: [ik14, ...]})."""
    t0 = time.time()
    lib = library or Library.build(train_source, exclude_spectrum_ids, log=log)
    test_df = test_df.reset_index(drop=True)
    masses = molecule_masses(test_df)

    # 1) candidate structures per molecule
    cands = {mol: lib.candidates(m, cfg) for mol, m in masses.items()}
    need = set()
    for idx, _ in cands.values():
        need.update(lib.ik14[idx[lib.n_spectra[idx] > 0]])
    n_c = np.array([len(v[0]) for v in cands.values()])
    log(f"[predict] {len(masses)} molecules, candidates/molecule median {np.median(n_c):.0f}, "
        f"{len(need):,} structures need spectra")

    # 2) library spectra for those candidates only
    spec = train_source.read_filtered(SPECTRUM_COLUMNS, "inchikey14", need, cfg.batch_size)
    if exclude_spectrum_ids is not None and len(exclude_spectrum_ids):
        spec = spec[~spec["spectrum_id"].isin(set(exclude_spectrum_ids))]
    spec = (spec.sort_values("inchikey14", kind="mergesort")
                .groupby("inchikey14", sort=False).head(cfg.max_lib_spectra)
                .reset_index(drop=True))
    log(f"[predict] {len(spec):,} library spectra loaded ({time.time() - t0:.0f}s)")
    Lf, Ln = vectorize(spec["ms2_mzs"], spec["ms2_normalized_intensities"],
                       spec["precursor_mz"].to_numpy(float), cfg, spread=False)
    lib_pos = _is_positive(spec["ionization_mode"])
    keys = spec["inchikey14"].to_numpy()
    bounds = {}
    if len(keys):
        change = np.flatnonzero(keys[1:] != keys[:-1]) + 1
        starts = np.r_[0, change]
        ends = np.r_[change, len(keys)]
        bounds = {keys[s]: (s, e) for s, e in zip(starts, ends)}

    # 3) query spectra
    Qf, Qn = vectorize(test_df["ms2_mzs"], test_df["ms2_normalized_intensities"],
                       test_df["precursor_mz"].to_numpy(float), cfg, spread=cfg.query_spread)
    q_pos = _is_positive(test_df["ionization_mode"])
    groups = test_df.groupby("molecule_id", sort=False).indices

    max_n = max(1, int(lib.n_spectra.max()) if len(lib.n_spectra) else 1)
    wsum = cfg.w_frag + cfg.w_nl
    rows_out, ranked = [], {}
    for mol, qi in groups.items():
        idx, ppm = cands.get(mol, (np.zeros(0, int), np.zeros(0)))
        sim = np.zeros(len(idx))
        has, rows, starts = [], [], []
        for j, k in enumerate(lib.ik14[idx]):
            b = bounds.get(k)
            if b:
                has.append(j)
                starts.append(len(rows))
                rows.extend(range(b[0], b[1]))
        if has:
            rows = np.asarray(rows)
            S = (cfg.w_frag * (Qf[qi] @ Lf[rows].T).toarray()
                 + cfg.w_nl * (Qn[qi] @ Ln[rows].T).toarray()) / wsum
            S[q_pos[qi][:, None] != lib_pos[rows][None, :]] = 0.0
            best = np.maximum.reduceat(S, np.asarray(starts), axis=1)
            sim[has] = cfg.w_max * best.max(0) + (1 - cfg.w_max) * best.mean(0)
        score = (sim
                 + cfg.w_ppm * np.exp(-(ppm / cfg.ppm_tol) ** 2)
                 + cfg.w_prior * np.log1p(lib.n_spectra[idx]) / np.log1p(max_n))
        order = np.argsort(-score, kind="stable")[: cfg.top_k]
        sel = idx[order]
        ranked[mol] = list(lib.ik14[sel])
        smi = [s for s in lib.smiles[sel] if isinstance(s, str) and s]
        rows_out.append((mol, ";".join(smi) if smi else "C"))
    sub = pd.DataFrame(rows_out, columns=["molecule_id", "smiles"])
    log(f"[predict] done in {time.time() - t0:.0f}s")
    return sub, ranked


def make_validation(train_source, n_mols=300, seed=42, instrument="timsTOF",
                    ingest_lib=None, max_spectra=16, log=print):
    """Sample held-out structures that look like the test set.

    Returns (query_df, truth, query_spectrum_ids, all_spectrum_ids_of_structures).
    """
    cols = ["spectrum_id", "inchikey14", "adduct", "instrument_type", "ingest_lib"]
    meta = train_source.read(cols)
    ok = meta["adduct"].isin(TEST_ADDUCTS)
    if instrument and "instrument_type" in meta and (meta["instrument_type"] == instrument).any():
        ok &= meta["instrument_type"] == instrument
    if ingest_lib and "ingest_lib" in meta:
        ok &= meta["ingest_lib"] == ingest_lib
    # Structures need >= 2 spectra so 'library' mode can leave one behind.
    total = meta.groupby("inchikey14").size()
    pool = meta.loc[ok & meta["inchikey14"].map(total).ge(2).to_numpy()]
    keys = pool["inchikey14"].unique()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(keys, size=min(n_mols, len(keys)), replace=False)
    q = pool[pool["inchikey14"].isin(set(chosen))].sample(frac=1.0, random_state=seed)
    q["_r"] = q.groupby("inchikey14").cumcount()
    cap = np.minimum(max_spectra, q["inchikey14"].map(total).to_numpy() - 1)
    q = q[q["_r"].to_numpy() < cap]
    qids = set(q["spectrum_id"])
    all_ids = set(meta.loc[meta["inchikey14"].isin(set(chosen)), "spectrum_id"])
    query = train_source.read_filtered(TEST_COLUMNS + ["inchikey14"], "spectrum_id", qids)
    query["molecule_id"] = "v_" + query["inchikey14"].astype(str)
    truth = dict(zip(query["molecule_id"], query["inchikey14"]))
    log(f"[validate] {len(truth)} molecules, {len(query)} spectra "
        f"(pool: {len(keys):,} structures after filters)")
    return query.drop(columns=["inchikey14"]), truth, qids, all_ids


def validate(train_source, cfg, n_mols=300, mode="both", instrument="timsTOF",
             ingest_lib=None, log=print):
    """mode: 'library' (other spectra of the structure stay in the library),
    'unseen' (all its spectra removed, structure kept in the candidate pool), or 'both'."""
    query, truth, qids, all_ids = make_validation(
        train_source, n_mols, cfg.seed, instrument, ingest_lib, log=log)
    results = {}
    for m in (("library", "unseen") if mode == "both" else (mode,)):
        excl = qids if m == "library" else all_ids
        _, ranked = predict(query, train_source, cfg, exclude_spectrum_ids=excl, log=log)
        results[m] = mrr_at_k(ranked, truth, cfg.top_k)
        log(f"[validate:{m}] " + "  ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in results[m].items()))
    return results
