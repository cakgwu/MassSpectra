"""Prediction (test spectra -> ranked SMILES) and local validation.

Work is split in two so weight sweeps are cheap:

* prepare() - the expensive part, done once: candidates per molecule,
  direct spectral similarity (cosine and entropy), analog neighbours and
  fingerprint similarity. Returns a "context" of per-molecule features.
* rank()    - combines those features with the scoring weights and writes
  the top-25 list. Changing any w_* weight only needs rank() again.

Validation holds out training structures and scores them in three modes
(see validation_contexts) to approximate the competition's novelty classes.
"""

import time

import numpy as np
import pandas as pd

from .analog import AnalogIndex, is_positive
from .chem import TEST_ADDUCTS, neutral_mass
from .data import SPECTRUM_COLUMNS, TEST_COLUMNS, primary_source
from .fingerprints import fingerprints, resolve_method, tanimoto
from .library import Library
from .metric import mrr_at_k
from .spectra import entropy_similarity, entropy_vectors, vectorize


def molecule_masses(test_df):
    """Neutral monoisotopic mass per molecule: median over its spectra.

    Each spectrum gives M from its precursor m/z and adduct; the median is
    robust to a mislabelled adduct on one spectrum.
    """
    nm = np.array([
        neutral_mass(p, a, m) for p, a, m in zip(
            test_df["precursor_mz"], test_df["adduct"], test_df["ionization_mode"])
    ], dtype=float)
    return pd.Series(nm, index=test_df.index).groupby(test_df["molecule_id"]).median()


# Fingerprints are deterministic per structure, so cache them across prepare()
# calls (validation runs prepare() once per mode on largely the same candidates).
_FP_CACHE = {}   # (InChIKey14, method, bits) -> fingerprint row (bool array)


def _fingerprints_for(lib, positions, cfg):
    """Fingerprint matrix for Library positions, computing only uncached ones."""
    keys = lib.ik14[positions]
    todo = [i for i, k in enumerate(keys) if (k, cfg.fp_method, cfg.fp_bits) not in _FP_CACHE]
    if todo:
        fps = fingerprints(lib.smiles[positions[todo]], cfg.fp_method, cfg.fp_bits)
        for j, i in enumerate(todo):
            _FP_CACHE[(keys[i], cfg.fp_method, cfg.fp_bits)] = fps[j]
    return np.array([_FP_CACHE[(k, cfg.fp_method, cfg.fp_bits)] for k in keys]).reshape(
        len(keys), cfg.fp_bits)


def prepare(test_df, train_source, cfg, exclude_spectrum_ids=None, exclude_ik14=None,
            library=None, index=None, external=None, drop_ik14=None, combiner=None, log=print):
    """Compute all per-molecule features. Returns a context dict for rank().

    test_df: query spectra (test.parquet rows, or validation queries).
    exclude_spectrum_ids: library spectra that must not be used (hold-outs).
    exclude_ik14: structures the analog channel may not use as neighbours.
    library / index: pre-built Library / AnalogIndex to reuse (else built here).
    external: external candidate pool DataFrame (or None).
    drop_ik14: training structures removed from the pool ('novel' mode).
    combiner: pre-built combine.Combiner (V1.6); with cfg.use_enum and none
              given, one is built from the fragment table for this library.
    """
    t0 = time.time()
    lib = library or Library.build(train_source, exclude_spectrum_ids, external, drop_ik14, log=log)
    test_df = test_df.reset_index(drop=True)
    masses = molecule_masses(test_df)

    # --- 1) candidate structures per molecule (mass window) ---
    cands = {mol: lib.candidates(m, cfg) for mol, m in masses.items()}
    need = set()                       # structures whose library spectra must be loaded
    for idx, _ in cands.values():
        need.update(lib.ik14[idx[lib.n_spectra[idx] > 0]])
    n_c = np.array([len(v[0]) for v in cands.values()])
    log(f"[predict] {len(masses)} molecules, candidates/molecule median {np.median(n_c):.0f}, "
        f"{len(need):,} structures need spectra")

    # --- 2) library spectra of those candidates only (streamed, filtered read) ---
    spec = train_source.read_filtered(SPECTRUM_COLUMNS, "inchikey14", need, cfg.batch_size)
    if exclude_spectrum_ids is not None and len(exclude_spectrum_ids):
        spec = spec[~spec["spectrum_id"].isin(set(exclude_spectrum_ids))]
    # Group rows by structure (contiguous) and cap spectra per structure
    spec = (spec.sort_values("inchikey14", kind="mergesort")
                .groupby("inchikey14", sort=False).head(cfg.max_lib_spectra)
                .reset_index(drop=True))
    log(f"[predict] {len(spec):,} library spectra loaded ({time.time() - t0:.0f}s)")
    prec = spec["precursor_mz"].to_numpy(float)
    Lf, Ln = vectorize(spec["ms2_mzs"], spec["ms2_normalized_intensities"], prec, cfg,
                       spread=False)                                  # cosine vectors
    Le = entropy_vectors(spec["ms2_mzs"], spec["ms2_normalized_intensities"], prec, cfg)
    lib_pos = is_positive(spec["ionization_mode"])
    # bounds[ik14] = (first_row, end_row) of that structure's library spectra
    keys = spec["inchikey14"].to_numpy()
    bounds = {}
    if len(keys):
        change = np.flatnonzero(keys[1:] != keys[:-1]) + 1
        starts = np.r_[0, change]
        ends = np.r_[change, len(keys)]
        bounds = {keys[s]: (s, e) for s, e in zip(starts, ends)}

    # --- 3) query spectra vectors ---
    qprec = test_df["precursor_mz"].to_numpy(float)
    Qf, Qn = vectorize(test_df["ms2_mzs"], test_df["ms2_normalized_intensities"], qprec, cfg,
                       spread=cfg.query_spread)
    Qe = entropy_vectors(test_df["ms2_mzs"], test_df["ms2_normalized_intensities"], qprec, cfg)
    q_pos = is_positive(test_df["ionization_mode"])
    groups = test_df.groupby("molecule_id", sort=False).indices   # molecule -> query rows

    # --- 4) direct channel: each molecule's spectra vs each candidate's spectra ---
    wsum = cfg.w_frag + cfg.w_nl
    feats = {}
    for mol, qi in groups.items():
        idx, ppm = cands.get(mol, (np.zeros(0, int), np.zeros(0)))
        direct = np.zeros(len(idx))          # cosine-based score per candidate
        direct_ent = np.zeros(len(idx))      # entropy-based score per candidate
        has = np.zeros(len(idx), dtype=bool) # candidate has usable library spectra
        # Concatenate all candidates' library rows; `starts` marks each candidate's block
        cols, rows, starts = [], [], []
        for j, k in enumerate(lib.ik14[idx]):
            b = bounds.get(k)
            if b:
                cols.append(j)
                starts.append(len(rows))
                rows.extend(range(b[0], b[1]))
        if cols:
            rows = np.asarray(rows)
            # (query spectra x library rows) similarity matrices
            S = (cfg.w_frag * (Qf[qi] @ Lf[rows].T).toarray()
                 + cfg.w_nl * (Qn[qi] @ Ln[rows].T).toarray()) / wsum
            E = entropy_similarity(Qe[qi], Le[rows])
            # Spectra of opposite polarity are not comparable
            pol = q_pos[qi][:, None] != lib_pos[rows][None, :]
            S[pol] = 0.0
            E[pol] = 0.0
            # Best library spectrum per candidate, for every query spectrum
            st = np.asarray(starts)
            best = np.maximum.reduceat(S, st, axis=1)
            best_e = np.maximum.reduceat(E, st, axis=1)
            # Combine over the molecule's spectra: weighted max + mean
            direct[cols] = cfg.w_max * best.max(0) + (1 - cfg.w_max) * best.mean(0)
            direct_ent[cols] = cfg.w_max * best_e.max(0) + (1 - cfg.w_max) * best_e.mean(0)
            has[cols] = True
        feats[mol] = {"idx": idx, "ppm": ppm, "direct_cos": direct, "direct_ent": direct_ent,
                      "has_spec": has, "analog": np.zeros(len(idx))}
    log(f"[predict] direct channel done ({time.time() - t0:.0f}s)")

    # --- 5) analog channel: global neighbours, then fingerprint Tanimoto ---
    if cfg.use_analog:
        if index is None:
            index = AnalogIndex.build(train_source, lib, cfg, exclude_spectrum_ids, log=log)
        # Held-out structures must not serve as their own neighbours
        excl = None
        if exclude_ik14 is not None and len(exclude_ik14):
            e = index.key_index.get_indexer(list(exclude_ik14))
            excl = np.unique(e[e >= 0])
        neigh = {}
        for mol, qi in groups.items():
            keys_n, sc = index.neighbours(Qf[qi], Qn[qi], q_pos[qi], cfg, excl)
            pos_n = lib.key_index.get_indexer(keys_n)          # map keys to this Library
            neigh[mol] = (pos_n[pos_n >= 0].astype(np.int64), sc[pos_n >= 0])
        # V1.6: building-block recombination of the neighbours -> extra candidates
        if cfg.use_enum:
            from .combine import add_enumerated, get_combiner
            comb = combiner or get_combiner(train_source, lib, cfg, log=log)
            if comb is not None:
                lib = add_enumerated(lib, feats, neigh, masses, comb, cfg, log=log)
        # V1.8: CandidateGenerator - neighbours with plant modifications added / removed
        if cfg.use_mod:
            from .modify import add_modified
            lib = add_modified(lib, feats, neigh, masses, cfg, log=log)
        # V2.0: FPNet - fingerprint probabilities per molecule from its spectra
        fp_model, fp_logits = None, None
        if cfg.use_fpnet:
            from .fpnet import load_model, molecule_logits
            fp_model = load_model(cfg, log=log)
            if fp_model is not None:
                fp_logits = molecule_logits(test_df, groups, fp_model)
        # V1.9: PubChem channel - mass-window structures from the ~106 M PubChem tier,
        # chosen by FPNet when it is loaded (else by analog similarity)
        if cfg.use_pubchem:
            from .pubchem import add_pubchem, load_tier
            lib = add_pubchem(lib, feats, neigh, masses, cfg, load_tier(cfg, log=log), log=log,
                              fp_logits=fp_logits, fp_model=fp_model)
        # V2.0: FPNet score for every candidate (pool, PubChem, generated)
        if fp_logits is not None:
            from .fpnet import add_fp_scores
            add_fp_scores(lib, feats, fp_logits, fp_model.bits, fp_model.radius, log=log)
        # Fingerprints for every candidate and neighbour (computed once each)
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
            A = fps[[row_of[int(i)] for i in f["idx"]]]        # candidates
            B = fps[[row_of[int(i)] for i in n_idx]]           # neighbours
            w = np.maximum(n_score, 0) ** cfg.analog_power     # sharpen: strong matches dominate
            if w.sum() > 0:
                # Analog score = match-weighted mean Tanimoto to the neighbours
                f["analog"] = (tanimoto(A, B) @ w) / w.sum()
            f["neighbours"] = (n_idx, n_score)
    log(f"[predict] features done in {time.time() - t0:.0f}s")
    max_n = max(1, int(lib.n_spectra.max()) if len(lib.n_spectra) else 1)
    return {"lib": lib, "feats": feats, "order": list(groups), "max_n": max_n,
            "queries": query_summary(test_df, groups, masses)}


def query_summary(test_df, groups, masses, n_peaks=8):
    """Readable description of each query molecule for the results tables.

    n_spectra, adducts, median precursor m/z, neutral mass, and the n_peaks
    most intense peaks of its richest spectrum as "m/z:intensity; ...".
    """
    out = {}
    for mol, qi in groups.items():
        rows = test_df.iloc[qi]
        sizes = [len(x) if x is not None else 0 for x in rows["ms2_mzs"]]
        best = rows.iloc[int(np.argmax(sizes))] if len(rows) else None
        peaks = ""
        if best is not None and sizes and max(sizes):
            mz = np.asarray(best["ms2_mzs"], float)
            it = np.asarray(best["ms2_normalized_intensities"], float)
            n = min(len(mz), len(it))
            top = np.argsort(-it[:n])[:n_peaks]
            peaks = "; ".join(f"{mz[j]:.3f}:{100 * it[j] / max(it[:n].max(), 1e-12):.0f}" for j in top)
        out[mol] = {
            "n_spectra": len(rows),
            "adducts": "|".join(sorted(set(map(str, rows["adduct"])))),
            "precursor_mz": float(np.median(rows["precursor_mz"].astype(float))),
            "neutral_mass": float(masses.get(mol, np.nan)),
            "top_peaks": peaks,
        }
    return out


def direct_score(f, cfg):
    """Blend of the cosine and entropy direct scores (w_ent = entropy share)."""
    return (1 - cfg.w_ent) * f["direct_cos"] + cfg.w_ent * f["direct_ent"]


def score(f, ctx, cfg):
    """Final score per candidate of one molecule (higher = better)."""
    s = _base_score(f, ctx, cfg)
    if cfg.pc_mode == "slots" and "pc_slot" in f:
        s = place_slots(s, f["pc_slot"])                                 # V2.1 PubChem slots
    return s


def place_slots(s, slot):
    """Scores that put slotted candidates at fixed ranks (V2.1).

    slot: 0 for ordinary candidates, else the 1-based rank wanted (e.g. 4, 8,
    12, ...). The final order is built explicitly - ordinary candidates in
    their score order (stable), slotted ones inserted at their ranks (best
    slot first; past the end they go last) - and returned as scores
    (-position), so any stable argsort reproduces it, ties included.
    """
    slot = np.asarray(slot)
    pc = slot > 0
    if not pc.any():
        return s
    s = np.asarray(s, float)
    ordinary = list(np.flatnonzero(~pc)[np.argsort(-s[~pc], kind="stable")])
    final = list(ordinary)
    for j in np.flatnonzero(pc)[np.argsort(slot[pc], kind="stable")]:
        final.insert(min(int(slot[j]) - 1, len(final)), int(j))
    out = np.empty(len(s))
    out[np.asarray(final, int)] = -np.arange(len(final), dtype=float)
    return out


def _base_score(f, ctx, cfg):
    lib = ctx["lib"]
    return (direct_score(f, cfg)
            + cfg.w_analog * f["analog"]                                     # analog evidence
            + cfg.w_ppm * np.exp(-(f["ppm"] / cfg.ppm_tol) ** 2)             # mass accuracy
            + cfg.w_prior * np.log1p(lib.n_spectra[f["idx"]]) / np.log1p(ctx["max_n"])  # popularity
            + cfg.w_nospec * (~f["has_spec"])                                # spectrum-less bonus
            + _enum_terms(f, cfg)                                            # V1.6 products
            + _prior_terms(f, lib, cfg))                                     # V1.7 notability


def _prior_terms(f, lib, cfg):
    """Notability bonus: databases holding the candidate, literature counts.

    n_db is scaled by the most databases any structure is in; PubMed and patent
    counts as log(1 + count) scaled to the molecule's best candidate.
    """
    idx = f["idx"]
    t = np.zeros(len(idx))
    if cfg.w_db and getattr(lib, "max_db", 0):
        t += cfg.w_db * lib.n_db[idx] / lib.max_db
    for w, arr in ((cfg.w_pubmed, getattr(lib, "pubmed", None)),
                   (cfg.w_patent, getattr(lib, "patents", None))):
        if w and arr is not None and len(idx):
            r = np.log1p(arr[idx])
            if r.max() > 0:
                t += w * r / r.max()
    return t


def _enum_terms(f, cfg):
    """Extra terms: V1.6 recombination, V1.8 modifications, V1.9 PubChem, V2.0 FPNet."""
    t = 0.0
    if "enum" in f:
        t = t + cfg.w_enum * f["enum"] + cfg.w_enum_prior * f["enum_prior"]
    if "mod" in f:
        t = t + cfg.w_mod * f["mod"] + cfg.w_mod_prior * f["mod_prior"]
    if "pc" in f:
        t = t + cfg.w_pc * f["pc"] + cfg.w_pc_prior * f["pc_prior"]
    if "fp" in f:
        t = t + cfg.w_fp * f["fp"]                                   # V2.0 FPNet
    return t


def rank(ctx, cfg):
    """Rank candidates with the current weights.

    Returns (submission DataFrame [molecule_id, smiles], {molecule_id: [ik14, ...]}).
    """
    lib = ctx["lib"]
    rows_out, ranked = [], {}
    for mol in ctx["order"]:
        f = ctx["feats"][mol]
        order = np.argsort(-score(f, ctx, cfg), kind="stable")[: cfg.top_k]
        sel = f["idx"][order]
        ranked[mol] = list(lib.ik14[sel])
        smi = [s for s in lib.smiles[sel] if isinstance(s, str) and s]
        # A row must never be empty (submission rule); "C" is a harmless placeholder
        rows_out.append((mol, ";".join(smi) if smi else "C"))
    return pd.DataFrame(rows_out, columns=["molecule_id", "smiles"]), ranked


def predict(test_df, train_source, cfg, exclude_spectrum_ids=None, exclude_ik14=None,
            library=None, index=None, external=None, log=print):
    """prepare() + rank() in one call."""
    ctx = prepare(test_df, train_source, cfg, exclude_spectrum_ids, exclude_ik14,
                  library, index, external, log=log)
    return rank(ctx, cfg)


def make_validation(train_source, n_mols=300, seed=42, instrument="timsTOF",
                    ingest_lib=None, max_spectra=16, restrict_ik14=None, log=print):
    """Sample held-out training structures that resemble the test set.

    Filters: test-set adducts, the given instrument (timsTOF by default) and,
    optionally, one source library. restrict_ik14 limits sampling to a set of
    structures (e.g. those also in the external pool); if the instrument
    filter then leaves fewer than n_mols, it is dropped.

    Returns (query_df, truth, query_spectrum_ids, all_spectrum_ids_of_chosen, chosen_ik14,
    truth_smiles).
    """
    train_source = primary_source(train_source)        # queries: training spectra only
    cols = ["spectrum_id", "inchikey14", "adduct", "instrument_type", "ingest_lib"]
    meta = train_source.read(cols)
    ok = meta["adduct"].isin(TEST_ADDUCTS)
    if ingest_lib and "ingest_lib" in meta:
        ok &= meta["ingest_lib"] == ingest_lib
    if restrict_ik14 is not None:
        ok &= meta["inchikey14"].isin(restrict_ik14)
    # Structures need >= 2 spectra so 'library' mode can leave one behind.
    total = meta.groupby("inchikey14").size()
    ok &= meta["inchikey14"].map(total).ge(2).to_numpy()
    if instrument and "instrument_type" in meta and (meta["instrument_type"] == instrument).any():
        with_inst = ok & (meta["instrument_type"] == instrument)
        # With a restricted set, fall back to all instruments if too few qualify
        if restrict_ik14 is not None and meta.loc[with_inst, "inchikey14"].nunique() < n_mols:
            log(f"[validate] fewer than {n_mols} restricted structures on {instrument}; "
                f"using all instruments")
        else:
            ok = with_inst
    pool = meta.loc[ok]
    keys = pool["inchikey14"].unique()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(keys, size=min(n_mols, len(keys)), replace=False)
    # Query spectra: up to max_spectra per structure, always leaving >= 1 behind
    q = pool[pool["inchikey14"].isin(set(chosen))].sample(frac=1.0, random_state=seed)
    q["_r"] = q.groupby("inchikey14").cumcount()
    cap = np.minimum(max_spectra, q["inchikey14"].map(total).to_numpy() - 1)
    q = q[q["_r"].to_numpy() < cap]
    qids = set(q["spectrum_id"])
    all_ids = set(meta.loc[meta["inchikey14"].isin(set(chosen)), "spectrum_id"])
    query = train_source.read_filtered(TEST_COLUMNS + ["inchikey14", "normalized_smiles"],
                                       "spectrum_id", qids)
    query["molecule_id"] = "v_" + query["inchikey14"].astype(str)   # one molecule per structure
    truth = dict(zip(query["molecule_id"], query["inchikey14"]))
    truth_smiles = dict(zip(query["molecule_id"], query["normalized_smiles"]))
    log(f"[validate] {len(truth)} molecules, {len(query)} spectra "
        f"(pool: {len(keys):,} structures after filters)")
    return (query.drop(columns=["inchikey14", "normalized_smiles"]), truth, qids, all_ids,
            set(chosen), truth_smiles)


# Shorthand mode groups for --mode.
MODES = {"both": ("library", "unseen"), "all": ("library", "unseen", "novel")}


def validation_contexts(train_source, cfg, n_mols=300, mode="both", instrument="timsTOF",
                        ingest_lib=None, external=None, sample_from="train", log=print):
    """Prepared contexts per validation mode (reused by validate and sweep).

    library: held-out spectra only; the structure keeps other spectra     ~ class 1
    unseen : all its spectra removed; the structure stays in the pool with no
             spectra. Without an external pool it is nearly the only
             spectrum-less candidate, so w_nospec leaks the answer.
    novel  : all its spectra removed AND the structure dropped from the
             training-derived pool; it is a candidate only if the external
             pool holds it                                                ~ class 2

    sample_from: 'train' samples any matching training structure;
                 'external' samples only structures also in the external pool,
                 so 'novel' has natural products to find.
    """
    modes = MODES.get(mode, (mode,))
    restrict = None
    if sample_from == "external":
        if external is None:
            raise ValueError("--sample-from external needs an external pool")
        restrict = set(external["inchikey14"])
    query, truth, qids, all_ids, chosen, truth_smiles = make_validation(
        train_source, n_mols, cfg.seed, instrument, ingest_lib, restrict_ik14=restrict, log=log)
    if external is not None:
        cov = len(set(chosen) & set(external["inchikey14"]))
        log(f"[validate] {cov}/{len(chosen)} held-out structures are in the external pool")
    # One Library + one analog index (both exclude only the query spectra) shared by modes
    lib0 = Library.build(train_source, qids, external, log=log)
    index = AnalogIndex.build(train_source, lib0, cfg, qids, log=log) if cfg.use_analog else None
    ctxs = {}
    for m in modes:
        excl = qids if m == "library" else all_ids     # unseen/novel: hide all its spectra
        ctxs[m] = prepare(query, train_source, cfg, exclude_spectrum_ids=excl,
                          exclude_ik14=None if m == "library" else chosen,
                          library=lib0 if m == "library" else None,
                          index=index, external=external,
                          drop_ik14=chosen if m == "novel" else None, log=log)
    for ctx in ctxs.values():
        ctx["truth_smiles"] = truth_smiles          # for the results table
    return ctxs, truth


def validate(train_source, cfg, n_mols=300, mode="both", instrument="timsTOF",
             ingest_lib=None, external=None, sample_from="train", log=print):
    """Score each validation mode. Returns (results, contexts, truth)."""
    ctxs, truth = validation_contexts(train_source, cfg, n_mols, mode, instrument,
                                      ingest_lib, external, sample_from, log)
    results = {}
    for m, ctx in ctxs.items():
        _, ranked = rank(ctx, cfg)
        results[m] = mrr_at_k(ranked, truth, cfg.top_k)
        log(f"[validate:{m}] " + "  ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in results[m].items()))
    return results, ctxs, truth
