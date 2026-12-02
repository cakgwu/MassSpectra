"""Predict (test -> ranked SMILES) and local validation (held-out training structures).

prepare() does the expensive work once: candidates, direct spectral
similarity, analog neighbours and fingerprints. rank() turns those features
into a ranked list with the scoring weights, so weight sweeps are cheap.
"""

import time

import numpy as np
import pandas as pd

from .analog import AnalogIndex, is_positive
from .chem import TEST_ADDUCTS, neutral_mass
from .data import SPECTRUM_COLUMNS, TEST_COLUMNS
from .fingerprints import fingerprints, resolve_method, tanimoto
from .library import Library
from .metric import mrr_at_k
from .spectra import entropy_similarity, entropy_vectors, vectorize


def molecule_masses(test_df):
    nm = np.array([
        neutral_mass(p, a, m) for p, a, m in zip(
            test_df["precursor_mz"], test_df["adduct"], test_df["ionization_mode"])
    ], dtype=float)
    return pd.Series(nm, index=test_df.index).groupby(test_df["molecule_id"]).median()


_FP_CACHE = {}   # InChIKey14 -> fingerprint row, shared across prepare() calls


def _fingerprints_for(lib, positions, cfg):
    keys = lib.ik14[positions]
    todo = [i for i, k in enumerate(keys) if (k, cfg.fp_method, cfg.fp_bits) not in _FP_CACHE]
    if todo:
        fps = fingerprints(lib.smiles[positions[todo]], cfg.fp_method, cfg.fp_bits)
        for j, i in enumerate(todo):
            _FP_CACHE[(keys[i], cfg.fp_method, cfg.fp_bits)] = fps[j]
    return np.array([_FP_CACHE[(k, cfg.fp_method, cfg.fp_bits)] for k in keys]).reshape(
        len(keys), cfg.fp_bits)


def prepare(test_df, train_source, cfg, exclude_spectrum_ids=None, exclude_ik14=None,
            library=None, index=None, external=None, drop_ik14=None, log=print):
    """Return a context dict with per-molecule feature arrays."""
    t0 = time.time()
    lib = library or Library.build(train_source, exclude_spectrum_ids, external, drop_ik14, log=log)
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
    Le = entropy_vectors(spec["ms2_mzs"], spec["ms2_normalized_intensities"],
                         spec["precursor_mz"].to_numpy(float), cfg)
    lib_pos = is_positive(spec["ionization_mode"])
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
    Qe = entropy_vectors(test_df["ms2_mzs"], test_df["ms2_normalized_intensities"],
                         test_df["precursor_mz"].to_numpy(float), cfg)
    q_pos = is_positive(test_df["ionization_mode"])
    groups = test_df.groupby("molecule_id", sort=False).indices

    # 4) direct channel: query vs each candidate's own library spectra
    wsum = cfg.w_frag + cfg.w_nl
    feats = {}
    for mol, qi in groups.items():
        idx, ppm = cands.get(mol, (np.zeros(0, int), np.zeros(0)))
        direct = np.zeros(len(idx))
        direct_ent = np.zeros(len(idx))
        has = np.zeros(len(idx), dtype=bool)
        cols, rows, starts = [], [], []
        for j, k in enumerate(lib.ik14[idx]):
            b = bounds.get(k)
            if b:
                cols.append(j)
                starts.append(len(rows))
                rows.extend(range(b[0], b[1]))
        if cols:
            rows = np.asarray(rows)
            S = (cfg.w_frag * (Qf[qi] @ Lf[rows].T).toarray()
                 + cfg.w_nl * (Qn[qi] @ Ln[rows].T).toarray()) / wsum
            E = entropy_similarity(Qe[qi], Le[rows])
            pol = q_pos[qi][:, None] != lib_pos[rows][None, :]
            S[pol] = 0.0
            E[pol] = 0.0
            st = np.asarray(starts)
            best = np.maximum.reduceat(S, st, axis=1)
            best_e = np.maximum.reduceat(E, st, axis=1)
            direct[cols] = cfg.w_max * best.max(0) + (1 - cfg.w_max) * best.mean(0)
            direct_ent[cols] = cfg.w_max * best_e.max(0) + (1 - cfg.w_max) * best_e.mean(0)
            has[cols] = True
        feats[mol] = {"idx": idx, "ppm": ppm, "direct_cos": direct, "direct_ent": direct_ent,
                      "has_spec": has, "analog": np.zeros(len(idx))}
    log(f"[predict] direct channel done ({time.time() - t0:.0f}s)")

    # 5) analog channel: neighbours from the global index, fingerprint Tanimoto
    if cfg.use_analog:
        if index is None:
            index = AnalogIndex.build(train_source, lib, cfg, exclude_spectrum_ids, log=log)
        excl = None
        if exclude_ik14 is not None and len(exclude_ik14):
            e = index.key_index.get_indexer(list(exclude_ik14))
            excl = np.unique(e[e >= 0])
        neigh = {}
        for mol, qi in groups.items():
            keys_n, sc = index.neighbours(Qf[qi], Qn[qi], q_pos[qi], cfg, excl)
            pos_n = lib.key_index.get_indexer(keys_n)
            neigh[mol] = (pos_n[pos_n >= 0].astype(np.int64), sc[pos_n >= 0])
        needed = np.unique(np.concatenate(
            [f["idx"] for f in feats.values()] + [n[0] for n in neigh.values()]
            + [np.zeros(0, dtype=np.int64)]).astype(np.int64))
        method = resolve_method(cfg.fp_method)
        fps = _fingerprints_for(lib, needed, cfg)
        row_of = {int(k): i for i, k in enumerate(needed)}
        log(f"[analog] fingerprints: {len(needed):,} structures, method={method} "
            f"({time.time() - t0:.0f}s)")
        for mol, f in feats.items():
            n_idx, n_score = neigh.get(mol, (np.zeros(0, int), np.zeros(0)))
            if len(n_idx) == 0 or len(f["idx"]) == 0:
                continue
            A = fps[[row_of[int(i)] for i in f["idx"]]]
            B = fps[[row_of[int(i)] for i in n_idx]]
            w = np.maximum(n_score, 0) ** cfg.analog_power
            if w.sum() > 0:
                f["analog"] = (tanimoto(A, B) @ w) / w.sum()
            f["neighbours"] = (n_idx, n_score)
    log(f"[predict] features done in {time.time() - t0:.0f}s")
    max_n = max(1, int(lib.n_spectra.max()) if len(lib.n_spectra) else 1)
    return {"lib": lib, "feats": feats, "order": list(groups), "max_n": max_n}


def direct_score(f, cfg):
    return (1 - cfg.w_ent) * f["direct_cos"] + cfg.w_ent * f["direct_ent"]


def score(f, ctx, cfg):
    lib = ctx["lib"]
    return (direct_score(f, cfg)
            + cfg.w_analog * f["analog"]
            + cfg.w_ppm * np.exp(-(f["ppm"] / cfg.ppm_tol) ** 2)
            + cfg.w_prior * np.log1p(lib.n_spectra[f["idx"]]) / np.log1p(ctx["max_n"])
            + cfg.w_nospec * (~f["has_spec"]))


def rank(ctx, cfg):
    """Return (submission_df, {molecule_id: [ik14, ...]})."""
    lib = ctx["lib"]
    rows_out, ranked = [], {}
    for mol in ctx["order"]:
        f = ctx["feats"][mol]
        order = np.argsort(-score(f, ctx, cfg), kind="stable")[: cfg.top_k]
        sel = f["idx"][order]
        ranked[mol] = list(lib.ik14[sel])
        smi = [s for s in lib.smiles[sel] if isinstance(s, str) and s]
        rows_out.append((mol, ";".join(smi) if smi else "C"))
    return pd.DataFrame(rows_out, columns=["molecule_id", "smiles"]), ranked


def predict(test_df, train_source, cfg, exclude_spectrum_ids=None, exclude_ik14=None,
            library=None, index=None, external=None, log=print):
    ctx = prepare(test_df, train_source, cfg, exclude_spectrum_ids, exclude_ik14,
                  library, index, external, log=log)
    return rank(ctx, cfg)


def make_validation(train_source, n_mols=300, seed=42, instrument="timsTOF",
                    ingest_lib=None, max_spectra=16, log=print):
    """Sample held-out structures that look like the test set.

    Returns (query_df, truth, query_spectrum_ids, all_spectrum_ids_of_structures, chosen_ik14).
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
    return query.drop(columns=["inchikey14"]), truth, qids, all_ids, set(chosen)


MODES = {"both": ("library", "unseen"), "all": ("library", "unseen", "novel")}


def validation_contexts(train_source, cfg, n_mols=300, mode="both", instrument="timsTOF",
                        ingest_lib=None, external=None, log=print):
    """Prepared contexts per validation mode.

    library: held-out spectra only; the structure keeps other spectra       ~ class 1
    unseen : all its spectra removed, structure kept in the pool (no spectra).
             Without an external pool it is nearly the only spectrum-less
             candidate, so w_nospec leaks the answer there.
    novel  : all its spectra removed AND the structure dropped from the
             training-derived pool; it is a candidate only if the external
             pool holds it                                                  ~ class 2
    """
    modes = MODES.get(mode, (mode,))
    query, truth, qids, all_ids, chosen = make_validation(
        train_source, n_mols, cfg.seed, instrument, ingest_lib, log=log)
    if external is not None:
        cov = len(set(chosen) & set(external["inchikey14"]))
        log(f"[validate] {cov}/{len(chosen)} held-out structures are in the external pool")
    lib0 = Library.build(train_source, qids, external, log=log)
    index = AnalogIndex.build(train_source, lib0, cfg, qids, log=log) if cfg.use_analog else None
    ctxs = {}
    for m in modes:
        excl = qids if m == "library" else all_ids
        ctxs[m] = prepare(query, train_source, cfg, exclude_spectrum_ids=excl,
                          exclude_ik14=None if m == "library" else chosen,
                          library=lib0 if m == "library" else None,
                          index=index, external=external,
                          drop_ik14=chosen if m == "novel" else None, log=log)
    return ctxs, truth


def validate(train_source, cfg, n_mols=300, mode="both", instrument="timsTOF",
             ingest_lib=None, external=None, log=print):
    ctxs, truth = validation_contexts(train_source, cfg, n_mols, mode, instrument,
                                      ingest_lib, external, log)
    results = {}
    for m, ctx in ctxs.items():
        _, ranked = rank(ctx, cfg)
        results[m] = mrr_at_k(ranked, truth, cfg.top_k)
        log(f"[validate:{m}] " + "  ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in results[m].items()))
    return results, ctxs, truth
