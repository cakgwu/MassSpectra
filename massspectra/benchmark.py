"""Fixed local benchmarks built from known compounds (V1.4).

make_testset() carves a Kaggle-shaped test set out of the training data and
saves it to testsets/<name>/:

    test.parquet   same columns as Kaggle's test.parquet; answers removed
    answers.csv    molecule_id, novelty class, true SMILES / InChIKey14, slice tags
    hidden.json    what must be hidden from the library when scoring it
    meta.json      how it was built (sizes, mix, seed, version)

Each held-out molecule is assigned a novelty class, mimicking Kaggle's:

    1  known, with spectra   only its test spectra are hidden; its other
                             spectra stay in the library
    2  known, no spectra     all its spectra hidden and the structure removed
                             from the training pool; findable only through
                             the external pool (where it is guaranteed to be)
    3  new compound          all its spectra hidden and the structure removed
                             from every pool: it cannot be named

Molecules are drawn from training structures that are also in the external
pool (natural-product-like, like Enveda's test set) whenever a pool is given.
Spectra per molecule follow the real test file's distribution, and spectra
are drawn with weights that reproduce its adduct mix.

evaluate_context() scores a saved test set exactly as the Kaggle notebook
scores the hidden set, with the hidden spectra and structures removed.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import VERSION
from .analog import AnalogIndex, is_positive
from .chem import TEST_ADDUCTS, formula_mass
from .data import PROJECT_ROOT, TEST_COLUMNS, primary_source
from .diagnostics import _source
from .library import Library
from .metric import mrr_at_k
from .pipeline import prepare, score

TESTSETS_DIR = PROJECT_ROOT / "testsets"


# ---------------------------------------------------------------------------
# Small I/O helpers (parquet in real use; tests swap these for pickle)
# ---------------------------------------------------------------------------

def _write_table(df, path):
    df.to_parquet(path, index=False)


def _read_table(path):
    return pd.read_parquet(path)


# ---------------------------------------------------------------------------
# Building a test set
# ---------------------------------------------------------------------------

def _mass_bin(m):
    return "<200 Da" if m < 200 else (">800 Da" if m > 800 else "200-800 Da")


def _spectra_bin(n):
    return "1" if n == 1 else ("2-4" if n <= 4 else "5+")


def make_testset(train_source, test_source, cfg, name, n_mols=400, mix=(0.25, 0.5, 0.25),
                 external=None, seed=42, instrument="timsTOF", out_root=TESTSETS_DIR,
                 ingest_lib=None, log=print):
    """Create testsets/<name>/ and return its folder.

    mix: shares of novelty classes 1, 2, 3 (normalised to sum to 1).
    Without an external pool, class 2 cannot be findable, so all
    non-class-1 molecules become class 3 and a warning is logged.

    ingest_lib (V1.6): draw molecules and their query spectra from one
    training library (e.g. "enveda-np-examples", Enveda's natural-product
    examples) instead of from structures in the external pool. Class 2 then means "structure
    hidden from training": findable only through the pool or through
    building-block recombination (combine.py), never through its own spectra.
    """
    train_source = primary_source(train_source)        # molecules: training spectra only
    rng = np.random.default_rng(seed)
    mix = np.asarray(mix, float) / np.sum(mix)

    # --- the real test set's shape: spectra per molecule and adduct shares ---
    tmeta = test_source.read(["molecule_id", "adduct"])
    spm = tmeta.groupby("molecule_id").size().to_numpy()             # spectra per molecule
    test_share = tmeta["adduct"].value_counts(normalize=True)

    # --- training spectra eligible as queries ---
    cols = ["spectrum_id", "inchikey14", "adduct", "instrument_type", "ionization_mode",
            "ingest_lib"]
    meta = train_source.read(cols)
    total = meta.groupby("inchikey14").size()                          # all spectra per structure
    ok = meta["adduct"].isin(TEST_ADDUCTS).to_numpy().copy()
    if ingest_lib:
        # Query spectra come from this library only. A structure may also have
        # spectra in other libraries: those stay in the library for class 1 and
        # are hidden with the rest for class 2/3 (all spectra of the structure).
        in_lib = (meta["ingest_lib"].astype(str) == ingest_lib).to_numpy()
        ok &= in_lib
        log(f"[testset] library '{ingest_lib}': "
            f"{meta.loc[in_lib, 'inchikey14'].nunique():,} structures, {int(in_lib.sum()):,} spectra")
        pool_keys = None
    else:
        pool_keys = set(external["inchikey14"]) if external is not None else None
    if pool_keys is not None:
        ok &= meta["inchikey14"].isin(pool_keys).to_numpy()            # natural-product-like
    elig = meta.loc[ok]
    n_elig = elig.groupby("inchikey14").size()

    # Class 1 needs >= 2 spectra in total (one stays behind in the library)
    keys_all = n_elig.index.to_numpy()
    keys_c1 = keys_all[total.reindex(keys_all).to_numpy() >= 2]
    n_class = np.floor(mix * n_mols).astype(int)
    n_class[0] += n_mols - n_class.sum()                               # rounding remainder
    if external is None and not ingest_lib and n_class[1]:
        log("[testset] no external pool: class-2 molecules cannot be findable; "
            "counting them as class 3")
        n_class[2] += n_class[1]
        n_class[1] = 0
    if len(keys_c1) < n_class[0] or len(keys_all) < n_mols:
        raise ValueError(f"not enough eligible structures ({len(keys_all):,}) for {n_mols} molecules")
    c1 = rng.choice(keys_c1, size=n_class[0], replace=False)
    rest = np.setdiff1d(keys_all, c1)
    c23 = rng.choice(rest, size=n_class[1] + n_class[2], replace=False)
    classes = {k: 1 for k in c1}
    classes.update({k: 2 for k in c23[:n_class[1]]})
    classes.update({k: 3 for k in c23[n_class[1]:]})
    log(f"[testset] {n_mols} molecules: class 1 {n_class[0]}, class 2 {n_class[1]}, "
        f"class 3 {n_class[2]} (from {len(keys_all):,} eligible structures)")

    # --- choose each molecule's query spectra ---
    pool_share = elig["adduct"].value_counts(normalize=True)
    w_adduct = (test_share / pool_share).reindex(elig["adduct"]).fillna(0).to_numpy()
    w_inst = np.where(elig["instrument_type"].to_numpy() == instrument, 2.0, 1.0)
    elig = elig.assign(_w=w_adduct * w_inst + 1e-9)
    chosen_ids, mol_of = [], {}
    by_key = elig[elig["inchikey14"].isin(classes)].groupby("inchikey14")
    for i, (key, grp) in enumerate(sorted(by_key, key=lambda kv: kv[0])):
        want = int(rng.choice(spm))
        cap = len(grp) if classes[key] != 1 else min(len(grp), int(total[key]) - 1)
        k = max(1, min(want, cap))
        p = grp["_w"].to_numpy() / grp["_w"].sum()
        ids = rng.choice(grp["spectrum_id"].to_numpy(), size=k, replace=False, p=p)
        chosen_ids.extend(ids.tolist())
        for sid in ids:
            mol_of[sid] = key

    # --- query rows in Kaggle's format, molecule ids that reveal nothing ---
    q = train_source.read_filtered(TEST_COLUMNS + ["inchikey14", "normalized_smiles",
                                                   "molecular_formula"],
                                   "spectrum_id", set(chosen_ids))
    order = rng.permutation(sorted(classes))
    mid = {key: f"bm_{j + 1:04d}" for j, key in enumerate(order)}
    q["molecule_id"] = q["inchikey14"].map(mid)
    q = q.sort_values(["molecule_id", "spectrum_id"]).reset_index(drop=True)

    # --- answers with slice tags ---
    ext_info = (external.set_index("inchikey14") if external is not None else pd.DataFrame())
    ans = []
    for key, grp in q.groupby("inchikey14"):
        pos = is_positive(grp["ionization_mode"])
        mass = float(ext_info["mass"].get(key, np.nan)) if len(ext_info) else np.nan
        row = {
            "molecule_id": mid[key], "novelty_class": classes[key],
            "true_ik14": key, "true_smiles": grp["normalized_smiles"].iloc[0],
            "molecular_formula": grp["molecular_formula"].iloc[0],
            "n_spectra": len(grp), "spectra_bin": _spectra_bin(len(grp)),
            "polarity": "positive" if pos.mean() >= 0.5 else "negative",
            "adducts": "|".join(sorted(set(grp["adduct"]))),
            "median_peaks": int(np.median([len(x) if x is not None else 0 for x in grp["ms2_mzs"]])),
        }
        if len(ext_info):
            row["truth_source"] = str(ext_info["source"].get(key, "training only")) \
                if "source" in ext_info else "external"
            if "np_pathway" in ext_info:
                v = ext_info["np_pathway"].get(key, None)
                row["np_pathway"] = v if isinstance(v, str) and v else "unlabelled"
        else:
            row["truth_source"] = "training only"
        fm = formula_mass(row["molecular_formula"])
        row["mass_bin"] = _mass_bin(fm if np.isfinite(fm) else mass)
        ans.append(row)
    answers = pd.DataFrame(ans).sort_values("molecule_id").reset_index(drop=True)

    # --- what to hide when scoring ---
    c23_keys = [k for k, c in classes.items() if c in (2, 3)]
    hidden_ids = set(q.loc[q["inchikey14"].map(classes) == 1, "spectrum_id"])
    hidden_ids |= set(meta.loc[meta["inchikey14"].isin(c23_keys), "spectrum_id"])
    hidden = {
        "exclude_spectrum_ids": sorted(int(x) if isinstance(x, (np.integer, int)) else x
                                       for x in hidden_ids),
        "drop_training_ik14": sorted(c23_keys),
        "drop_external_ik14": sorted(k for k, c in classes.items() if c == 3),
    }

    out = Path(out_root) / name
    out.mkdir(parents=True, exist_ok=True)
    _write_table(q[[c for c in TEST_COLUMNS if c in q.columns]], out / "test.parquet")
    answers.to_csv(out / "answers.csv", index=False)
    (out / "hidden.json").write_text(json.dumps(hidden))
    (out / "meta.json").write_text(json.dumps({
        "name": name, "version": VERSION, "created": time.strftime("%Y-%m-%d %H:%M"),
        "n_mols": int(n_mols), "mix": [float(x) for x in mix], "seed": seed,
        "instrument_preference": instrument, "n_spectra": int(len(q)),
        "external_pool": external is not None, "ingest_lib": ingest_lib,
        "classes": {str(c): int(n) for c, n in zip((1, 2, 3), n_class)},
    }, indent=2))
    log(f"[testset] wrote {out} ({len(q)} spectra, {len(answers)} molecules)")
    return out


# ---------------------------------------------------------------------------
# Scoring a test set
# ---------------------------------------------------------------------------

def load_testset(name, root=TESTSETS_DIR):
    """Return (test_df, answers, hidden, meta) for testsets/<name>/."""
    d = Path(root) / name
    if not d.exists():
        raise FileNotFoundError(f"test set not found: {d}")
    test_df = _read_table(d / "test.parquet")
    answers = pd.read_csv(d / "answers.csv")
    hidden = json.loads((d / "hidden.json").read_text())
    meta = json.loads((d / "meta.json").read_text())
    return test_df, answers, hidden, meta


def evaluate_context(train_source, cfg, name, external=None, root=TESTSETS_DIR, log=print):
    """Prepare a test set for ranking with its hidden data removed.

    Returns (ctx, truth, answers, meta); rank(ctx, cfg) then gives guesses.
    """
    test_df, answers, hidden, meta = load_testset(name, root)
    excl_ids = set(hidden["exclude_spectrum_ids"])
    drop_train = set(hidden["drop_training_ik14"])
    drop_ext = set(hidden["drop_external_ik14"])
    ext = external
    if ext is not None and drop_ext:
        ext = ext[~ext["inchikey14"].isin(drop_ext)]           # class 3: gone everywhere
    lib = Library.build(train_source, excl_ids, ext, drop_train, log=log)
    index = AnalogIndex.build(train_source, lib, cfg, excl_ids, log=log) if cfg.use_analog else None
    ctx = prepare(test_df, train_source, cfg, exclude_spectrum_ids=excl_ids,
                  exclude_ik14=drop_train, library=lib, index=index, log=log)
    truth = dict(zip(answers["molecule_id"], answers["true_ik14"]))
    ctx["truth_smiles"] = dict(zip(answers["molecule_id"], answers["true_smiles"]))
    return ctx, truth, answers, meta


SLICE_COLUMNS = ["novelty_class", "np_pathway", "isomer_bin", "polarity", "mass_bin",
                 "spectra_bin", "truth_source", "truth_found_as", "truth_n_db"]


def benchmark_results(ctx, answers, cfg):
    """One row per molecule: answers + slice tags + guess, rank and reciprocal rank."""
    lib = ctx["lib"]
    rows = []
    for _, a in answers.iterrows():
        mol = a["molecule_id"]
        f = ctx["feats"].get(mol)
        r = a.to_dict()
        if f is None or len(f["idx"]) == 0:
            r.update(guess_smiles="", guess_score=np.nan, guess_source="", true_rank=0,
                     reciprocal_rank=0.0, correct=False, n_candidates=0, n_isomers=0)
            rows.append(r)
            continue
        s = score(f, ctx, cfg)
        order = np.argsort(-s, kind="stable")
        keys = lib.ik14[f["idx"][order]]
        hit = np.flatnonzero(keys[: cfg.top_k] == a["true_ik14"])
        rank = int(hit[0]) + 1 if len(hit) else 0
        g = f["idx"][order[0]]
        n_iso = int((f["ppm"] < 1.0).sum())                     # same-formula competitors
        # Where the true structure sits among the candidates, if anywhere (V1.6)
        at = np.flatnonzero(lib.ik14[f["idx"]] == a["true_ik14"])
        found = _source(lib, f["idx"][at[0]]) if len(at) else "not a candidate"
        n_db = int(lib.n_db[f["idx"][at[0]]]) if len(at) and hasattr(lib, "n_db") else -1
        r.update(guess_smiles=lib.smiles[g], guess_ik14=lib.ik14[g],
                 guess_score=round(float(s[order[0]]), 4),
                 guess_source=_source(lib, g), truth_found_as=found,
                 truth_n_db=str(n_db) if n_db >= 0 else "n/a",
                 true_rank=rank, reciprocal_rank=1.0 / rank if rank else 0.0,
                 correct=rank == 1, n_candidates=len(f["idx"]), n_isomers=n_iso,
                 isomer_bin="1-9" if n_iso < 10 else ("10-49" if n_iso < 50 else "50+"))
        rows.append(r)
    return pd.DataFrame(rows)


def slice_report(res):
    """MRR@25, top-1 and count for every value of every slice column."""
    out = [{"slice": "all", "value": "all", "n": len(res),
            "mrr@25": res["reciprocal_rank"].mean(), "top1": res["correct"].mean()}]
    for col in SLICE_COLUMNS:
        if col not in res:
            continue
        for v, g in res.groupby(col):
            out.append({"slice": col, "value": v, "n": len(g),
                        "mrr@25": g["reciprocal_rank"].mean(), "top1": g["correct"].mean()})
    return pd.DataFrame(out)


def benchmark_score(ctx, answers, cfg):
    """Overall MRR@25 only (used by sweep)."""
    lib = ctx["lib"]
    ranked = {}
    for mol, f in ctx["feats"].items():
        order = np.argsort(-score(f, ctx, cfg), kind="stable")[: cfg.top_k]
        ranked[mol] = list(lib.ik14[f["idx"][order]])
    truth = dict(zip(answers["molecule_id"], answers["true_ik14"]))
    return mrr_at_k(ranked, truth, cfg.top_k)


def estimate_kaggle(res, mix):
    """Estimated Kaggle MRR@25 from per-class benchmark MRR.

    mix: "w1,w2,w3" (Config.kaggle_mix) - effective weights of classes 1-3,
    fitted from Kaggle submissions; they absorb both the class shares and
    any difficulty gap between local hold-outs and Enveda's hidden spectra.
    """
    w = [float(x) for x in str(mix).split(",")]
    by = res.groupby("novelty_class")["reciprocal_rank"].mean()
    return float(sum(wk * by.get(k, 0.0) for k, wk in zip((1, 2, 3), w)))


def blind_sources(res, external):
    """Pool sources that supply no answer in this test set.

    A test set draws its class-2 answers from the pool sources present when it
    was made (see `truth_source`). A source added later can only add decoys
    here, never a correct answer, so the benchmark measures its cost but not
    its gain. Returns the sorted list of such sources (empty if none).
    """
    if external is None or "source" not in external:
        return []
    pool = {t for s in external["source"].dropna().astype(str) for t in s.split("|")}
    truth = {t for s in res.get("truth_source", pd.Series(dtype=str)).dropna().astype(str)
             for t in s.split("|")}
    return sorted(pool - truth)
