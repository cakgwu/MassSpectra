"""Tests on synthetic data (no parquet, pyarrow or RDKit needed).

What is checked:
* adduct and formula mass arithmetic against hand-computed values;
* entropy similarity identities (identical = 1, disjoint = 0);
* the full validate pipeline: library mode finds structures with spectra,
  the analog channel beats mass-only ranking on unseen structures;
* the external pool and 'novel' mode: a truth can only be found if the
  external pool holds it, and w_nospec no longer leaks the answer.

Synthetic structures come in scaffold "families": members share fragment
peaks and SMILES substrings, like real analog series.

  python -m pytest tests     or     python tests/test_synthetic.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from massspectra.chem import neutral_mass, formula_mass, parse_adduct, PROTON, TEST_ADDUCTS
from massspectra.config import Config
from massspectra.data import FrameSource
from massspectra.pipeline import predict, validate
from massspectra.submission import check_submission

# m/z shift (ion - neutral) for the adducts used in the synthetic spectra.
ADDUCT_SHIFT = {"[M+H]+": PROTON, "[M+Na]+": 22.989218, "[M-H]-": -PROTON}


def test_adduct_math():
    """Neutral mass from m/z for every adduct form used by the test set."""
    m = formula_mass("C9H8O4")                       # aspirin 180.042259
    assert abs(m - 180.042259) < 1e-5
    assert abs(neutral_mass(m + PROTON, "[M+H]+") - m) < 1e-6
    assert abs(neutral_mass(m - PROTON, "[M-H]-") - m) < 1e-6
    assert abs(neutral_mass(m + 22.989218, "[M+Na]+") - m) < 1e-5
    assert abs(neutral_mass(m + 34.969402, "[M+Cl]-") - m) < 1e-5
    assert abs(neutral_mass(m - 18.010565 + PROTON, "[M-H2O+H]+") - m) < 1e-5
    assert abs(neutral_mass(m + 46.005479 - PROTON, "[M+CH2O2-H]-") - m) < 1e-5
    assert abs(neutral_mass(m + 18.033823, "[M+NH4]+") - m) < 1e-5
    assert abs(neutral_mass((2 * m + PROTON), "[2M+H]+") - m) < 1e-6
    for a in TEST_ADDUCTS:
        assert parse_adduct(a) is not None, a


# Scaffold SMILES; each synthetic structure belongs to one family.
SCAFFOLDS = ["c1ccc2ccccc2c1", "C1CCC(CC1)N", "O=C1C=CC(=O)C=C1", "c1ccncc1", "OC1COC(O)C(O)C1O",
             "C=CC(=O)O", "c1ccc(cc1)O", "CC(C)CC(N)C(=O)O"]


def synth(n_struct=400, seed=0):
    """Structures come in families: same scaffold -> shared fragments + SMILES substrings."""
    rng = np.random.default_rng(seed)
    rows = []
    # formulas shared by several "isomers" so mass alone is ambiguous
    formulas = [f"C{c}H{h}O{o}N{n}" for c, h, o, n in
                rng.integers([8, 8, 1, 0], [30, 40, 10, 4], size=(n_struct // 4, 4))]
    fam_frags = [np.sort(rng.uniform(50, 150, 10)) for _ in SCAFFOLDS]
    sid = 0
    for s in range(n_struct):
        f = formulas[s % len(formulas)]
        m = formula_mass(f)
        # family assignment mixes isomers (same formula) across families
        fam = s % len(SCAFFOLDS) if (s // len(formulas)) % 2 == 0 else (s * 7 + 3) % len(SCAFFOLDS)
        own = rng.uniform(150, m - 5, size=rng.integers(4, 12))   # structure-specific peaks
        frags = np.sort(np.r_[fam_frags[fam], own])
        base_int = rng.uniform(0.05, 1, len(frags))
        for _ in range(rng.integers(2, 8)):                      # 2-7 spectra per structure
            add = rng.choice(list(ADDUCT_SHIFT))
            prec = m + ADDUCT_SHIFT[add]
            mz = frags + rng.normal(0, 0.002, len(frags)) + (ADDUCT_SHIFT[add] - PROTON)
            it = np.clip(base_int * rng.uniform(0.6, 1.4, len(frags)), 0, None)
            it = it / it.max()
            rows.append(dict(
                spectrum_id=f"s{sid}", inchikey14=f"IK{s:012d}",
                normalized_smiles=SCAFFOLDS[fam] + "C" * (s % 5) + "N" * (s % 3) + "O" * (s % 4),
                molecular_formula=f, ms2_mzs=mz.tolist(), ms2_normalized_intensities=it.tolist(),
                precursor_mz=prec + rng.normal(0, prec * 3e-6), adduct=add,
                ionization_mode="negative" if add.endswith("-") else "positive",
                instrument_type="timsTOF", ingest_lib="synthetic", base_peak_intensity=1e5,
                collision_energy_ev=[20.0], collision_energy_orig="20", collision_energy_orig_units="eV"))
            sid += 1
    return pd.DataFrame(rows)


def test_end_to_end():
    """validate() on synthetic data; analog channel must beat mass-only ranking."""
    df = synth().drop(columns=["spectrum_id"])   # real train.parquet has no spectrum_id
    src = FrameSource(df)
    cfg = Config()
    res, ctxs, truth = validate(src, cfg, n_mols=60, mode="both", log=lambda *a: None)
    assert res["library"]["mrr@25"] > 0.7, res
    assert res["unseen"]["hit@25"] > 0.5, res
    # analog channel must beat mass-only ranking on unseen structures
    from massspectra.pipeline import rank
    from massspectra.metric import mrr_at_k
    # (w_nospec=0 on both arms: without an external pool it would leak the answer)
    off = Config().update(["w_analog=0", "w_nospec=0"])
    on = Config().update(["w_nospec=0"])
    base = mrr_at_k(rank(ctxs["unseen"], off)[1], truth)["mrr@25"]
    with_analog = mrr_at_k(rank(ctxs["unseen"], on)[1], truth)["mrr@25"]
    print(f"unseen mrr@25: analog off {base:.4f} -> on {with_analog:.4f}")
    assert with_analog > base, (base, with_analog)
    from massspectra.diagnostics import diagnose, summarize
    print(summarize(diagnose(ctxs["library"], truth, cfg)))
    test = df[df["inchikey14"].isin(df["inchikey14"].unique()[:30])].copy()
    test["molecule_id"] = "m_" + test["inchikey14"].str[-4:]
    test["spectrum_id"] = "t" + test.index.astype(str)
    sub, _ = predict(test.drop(columns=["inchikey14", "normalized_smiles"]), src, cfg, log=lambda *a: None)
    assert check_submission(sub, test["molecule_id"].unique()) == []
    return res


def test_entropy_identity():
    """Identical spectra score 1, disjoint spectra 0."""
    from massspectra.spectra import entropy_vectors, entropy_similarity
    E = entropy_vectors([[100.0, 150.0], [100.0, 150.0], [300.0]], [[1, .4], [1, .4], [1]], [400] * 3, Config())
    S = entropy_similarity(E[:1], E)
    assert abs(S[0, 0] - 1) < 1e-6 and abs(S[0, 1] - 1) < 1e-6 and S[0, 2] == 0




def synth_external(df, seed=1, n_decoys=600):
    # Decoys share training formulas, so they compete with the truth by mass
    """Spectrum-less structures: decoy isomers at the training formulas + half the real structures."""
    rng = np.random.default_rng(seed)
    forms = df["molecular_formula"].unique()
    dec = pd.DataFrame({
        "inchikey14": [f"EXT{i:011d}" for i in range(n_decoys)],
        "normalized_smiles": [SCAFFOLDS[i % len(SCAFFOLDS)] + "S" * (i % 4) + "Cl" * (i % 2)
                              for i in range(n_decoys)],
        "molecular_formula": rng.choice(forms, n_decoys),
    })
    real = df.drop_duplicates("inchikey14")[["inchikey14", "normalized_smiles", "molecular_formula"]]
    real = real.sample(frac=0.5, random_state=seed)
    ext = pd.concat([dec, real], ignore_index=True)
    ext["mass"] = ext["molecular_formula"].map(formula_mass)
    return ext


def test_external_and_novel():
    """External pool merges in; 'novel' is capped by pool coverage; no w_nospec leak."""
    from massspectra.pipeline import rank
    from massspectra.metric import mrr_at_k
    df = synth().drop(columns=["spectrum_id"])
    src = FrameSource(df)
    ext = synth_external(df)
    res, ctxs, truth = validate(src, Config(), n_mols=60, mode="all", external=ext,
                                log=lambda *a: None)
    lib = ctxs["novel"]["lib"]
    assert lib.is_external.sum() > 0
    in_pool = sum(t in set(lib.ik14) for t in truth.values())
    # novel: a truth can only be found if the external pool holds it
    assert res["novel"]["hit@25"] <= in_pool / len(truth) + 1e-9, (res["novel"], in_pool)
    # with many spectrum-less decoys, w_nospec no longer hands over the answer
    leak = Config().update(["w_nospec=0.3"])
    m_novel = mrr_at_k(rank(ctxs["novel"], leak)[1], truth)["mrr@25"]
    assert m_novel < 0.9, m_novel
    for k in ("library", "unseen", "novel"):
        print(f"{k:8s} {res[k]}")
    print(f"truth in pool (novel): {in_pool}/{len(truth)}; novel mrr with w_nospec=0.3: {m_novel:.4f}")
    # entropy weight is a pure re-rank (sweepable)
    for w in (0, 0.5, 1):
        c = Config().update([f"w_ent={w}"])
        print(f"w_ent={w}: library {mrr_at_k(rank(ctxs['library'], c)[1], truth)['mrr@25']:.4f}")
    return res




def test_benchmark(tmpdir=None):
    """make_testset -> evaluate: class mix honoured, class 3 never found, slices reported."""
    import tempfile
    import massspectra.benchmark as B
    df = synth().drop(columns=["spectrum_id"])
    src = FrameSource(df)
    ext = synth_external(df)
    ext["np_pathway"] = np.where(ext.index % 2 == 0, "Flavonoids", "Terpenoids")
    test = df.iloc[:200].copy()
    test["molecule_id"] = "t" + (test.index // 3).astype(str)
    tsrc = FrameSource(test)
    B._write_table = lambda d, p: d.to_pickle(p)          # no pyarrow needed in tests
    B._read_table = pd.read_pickle
    root = tmpdir or tempfile.mkdtemp()
    B.make_testset(src, tsrc, Config(), "t", n_mols=40, mix=(0.25, 0.5, 0.25), external=ext,
                   out_root=root, log=lambda *a: None)
    ctx, truth, answers, meta = B.evaluate_context(src, Config(), "t", external=ext, root=root,
                                                   log=lambda *a: None)
    assert answers["novelty_class"].value_counts().to_dict() == {2: 20, 1: 10, 3: 10}
    res = B.benchmark_results(ctx, answers, Config())
    by = res.groupby("novelty_class")["reciprocal_rank"].mean()
    assert by[3] == 0.0                                   # class 3 is unreachable by design
    assert by[1] > by[2] > 0                              # spectra help; pool makes class 2 findable
    rep = B.slice_report(res)
    assert {"novelty_class", "np_pathway", "isomer_bin", "polarity"} <= set(rep["slice"])
    print(rep.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return root




def test_split_pools():
    """Per-source pool files load, merge and filter like one combined file."""
    import tempfile
    from pathlib import Path
    import massspectra.data as D
    d = Path(tempfile.mkdtemp())
    a = pd.DataFrame({"inchikey14": ["AAA", "BBB", "CCC"], "normalized_smiles": ["C", "CC", "CCC"],
                      "molecular_formula": ["CH4", "C2H6", "C3H8"], "mass": [16.0, 30.0, 44.0],
                      "source": "coconut", "np_pathway": ["Terpenoids", None, "Alkaloids"]})
    b = pd.DataFrame({"inchikey14": ["BBB", "DDD"], "normalized_smiles": ["CC", "CCCC"],
                      "molecular_formula": ["C2H6", "C4H10"], "mass": [30.0, 58.0],
                      "source": "pubchemlite"})
    a.to_pickle(d / "pool_coconut.parquet")
    b.to_pickle(d / "pool_pubchemlite.parquet")
    D._read_pool = pd.read_pickle
    log = lambda *x: None
    m = D.load_external_pool(str(d), log=log, priors='')
    assert len(m) == 4 and m.set_index("inchikey14")["source"]["BBB"] == "coconut|pubchemlite"
    assert m.set_index("inchikey14")["np_pathway"]["AAA"] == "Terpenoids"
    assert len(D.load_external_pool(str(d), log=log, priors='', sources="pubchemlite")) == 2
    assert len(D.load_external_pool(str(d / "pool_coconut.parquet"), log=log, priors='')) == 3
    assert D.load_external_pool("", log=log, priors='') is None


def test_blind_sources():
    """Sources that supply no test-set answer are reported (V1.4.6)."""
    import pandas as pd
    from massspectra.benchmark import blind_sources
    res = pd.DataFrame({"truth_source": ["coconut", "coconut|pubchemlite", "training only"]})
    ext = pd.DataFrame({"source": ["coconut", "pubchemlite|mcule", "surechembl"]})
    assert blind_sources(res, ext) == ["mcule", "surechembl"]
    assert blind_sources(res, None) == []
    print("blind sources ok")


def test_multisource_ids():
    """MultiSource keeps training IDs and offsets external IDs (V1.5)."""
    from massspectra.data import MultiSource, primary_source
    a = FrameSource(pd.DataFrame({"inchikey14": ["A", "B"], "x": [1, 2]}))
    b = FrameSource(pd.DataFrame({"inchikey14": ["C"], "y": [9]}))
    m = MultiSource([("train", a), ("lib", b)])
    r = m.read(["spectrum_id", "inchikey14", "x", "y"])
    assert list(r["spectrum_id"]) == [0, 1, 2]
    assert list(m.read(["spectral_source"])["spectral_source"]) == ["train", "train", "lib"]
    f = m.read_filtered(["inchikey14"], "spectrum_id", [2])
    assert list(f["inchikey14"]) == ["C"] and int(f["spectrum_id"].iloc[0]) == 2
    assert primary_source(m) is a and primary_source(a) is a
    print("multisource ok")


def test_spectra_parsers(tmp=None):
    """MGF and MSP readers plus ion-mode / adduct normalisation (build_spectra.py)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import build_spectra as bs
    import tempfile
    d = Path(tmp or tempfile.mkdtemp(prefix="ms_parse_")); d.mkdir(exist_ok=True)
    (d / "x.mgf").write_text("BEGIN IONS\nPEPMASS=181.0707\nIONMODE=Positive\n"
                             "ADDUCT=[M+H]+\nSMILES=OC1=CC=CC=C1\nSPECTYPE=SINGLE_BEST_SCAN\n"
                             "MSLEVEL=2\n55.0 10\n77.04 100\nEND IONS\n"
                             "BEGIN IONS\nPEPMASS=1\nSPECTYPE=ALL_MSN_TO_PSEUDO_MS2\nEND IONS\n")
    (d / "y.msp").write_text("Name: phenol\nPrecursor_type: M-H\nIon_mode: N\n"
                             "PrecursorMZ: 93.03\nComments: \"SMILES=Oc1ccccc1\"\n"
                             "Num Peaks: 2\n65.0 50\n93.03 100\n\n")
    m = list(bs.read_mgf(d / "x.mgf"))
    assert len(m) == 2 and m[0]["smiles"] == "OC1=CC=CC=C1" and m[0]["mz"] == [55.0, 77.04]
    assert "PSEUDO" in m[1]["spectype"]
    r = list(bs.read_msp(d / "y.msp"))[0]
    assert r["smiles"] == "Oc1ccccc1" and r["int"] == [50.0, 100.0]
    mode = bs.ion_mode(r)
    assert mode == "negative" and bs.adduct(r, mode) == "[M-H]-"
    assert bs.ion_mode(m[0]) == "positive" and bs.precursor(m[0]) == 181.0707
    print("spectra parsers ok")


def test_external_spectra():
    """Structures absent from training but in an external library become findable.

    Hold out 40 structures: their spectra are split between an external
    library and the queries. With the library loaded, the held-out
    structures have spectra to match, so MRR@25 must rise clearly.
    """
    from massspectra.data import MultiSource
    from massspectra.metric import mrr_at_k
    from massspectra.pipeline import prepare, rank
    df = synth(seed=3).drop(columns=["spectrum_id"])
    keys = df["inchikey14"].unique()
    held = set(np.random.default_rng(1).choice(keys, 40, replace=False))
    train = FrameSource(df[~df["inchikey14"].isin(held)].reset_index(drop=True))
    h = df[df["inchikey14"].isin(held)].copy()
    h["_r"] = h.groupby("inchikey14").cumcount()
    q = h[h["_r"] == 0].drop(columns="_r").reset_index(drop=True)      # one query each
    lib = h[h["_r"] > 0].drop(columns="_r").reset_index(drop=True)     # the rest -> library
    q["molecule_id"] = "m_" + q["inchikey14"]
    truth = dict(zip(q["molecule_id"], q["inchikey14"]))
    # Pool holds the held-out structures (as COCONUT would): class 2 without the library
    s = h.drop_duplicates("inchikey14")
    pool = pd.DataFrame({"inchikey14": s["inchikey14"], "normalized_smiles": s["normalized_smiles"],
                         "molecular_formula": s["molecular_formula"],
                         "mass": s["molecular_formula"].map(formula_mass)})
    cfg = Config(); cfg.w_nospec = 0.0
    quiet = lambda *a: None
    base = mrr_at_k(rank(prepare(q, train, cfg, external=pool, log=quiet), cfg)[1], truth)
    multi = MultiSource([("train", train), ("lib", FrameSource(lib))])
    ctx = prepare(q, multi, cfg, external=pool, log=quiet)
    with_lib = mrr_at_k(rank(ctx, cfg)[1], truth)
    b, w = base["mrr@25"], with_lib["mrr@25"]
    print(f"external spectra: MRR@25 {b:.3f} -> {w:.3f}")
    assert w > b + 0.15, (b, w)
    assert ctx["lib"].n_spectra[ctx["lib"].key_index.get_indexer(sorted(held))].min() > 0


def _fake_table():
    """Fragment table: structures K1..K3 built from acyl blocks A1, A2 and amines B1, B2."""
    m = {"A1": 150.0, "A2": 160.0, "B1": 100.0, "B2": 120.0}
    rows = [("K1", "amide", "A1", "B1"), ("K2", "amide", "A2", "B1"), ("K3", "amide", "A1", "B2")]
    return pd.DataFrame([(k, kind, a, b, m[a], m[b]) for k, kind, a, b in rows],
                        columns=["inchikey14", "kind", "acyl", "amine", "m_acyl", "m_amine"])


def test_combiner_propose():
    """Swapping one block of a neighbour finds the held-out product A2+B2 (V1.6)."""
    from massspectra.combine import Combiner
    comb = Combiner(_fake_table())
    pairs = {(comb.acyl_smi[a], comb.amine_smi[b]) for a, b, _ in
             comb.propose(["K2"], [0.9], 280.0, 0.005)}
    assert ("A2", "B2") in pairs, pairs                      # keep A2, swap B1 -> B2
    # Leak control: if B2's only source (K3) is not in the library, it cannot be used
    comb2 = Combiner(_fake_table(), allowed={"K1", "K2"})
    pairs2 = {(comb2.acyl_smi[a], comb2.amine_smi[b]) for a, b, _ in
              comb2.propose(["K2"], [0.9], 280.0, 0.005)}
    assert ("A2", "B2") not in pairs2
    print("combiner propose ok")


def test_add_enumerated():
    """Products join a molecule's candidates; old positions and scores stay valid."""
    import massspectra.combine as cb
    from massspectra.library import Library
    from massspectra.pipeline import score
    lib = Library(pd.DataFrame({
        "inchikey14": ["K1", "K2", "K3"], "normalized_smiles": ["A1B1", "A2B1", "A1B2"],
        "molecular_formula": ["x", "y", "z"], "mass": [250.0, 260.0, 270.0],
        "n_spectra": [3, 2, 1], "is_external": [False] * 3}))
    old_zip = cb._zip
    cb._zip = lambda a, b: (a + b, "IK_" + a + b, "C1")       # stand-in for RDKit
    cb._ZIP_CACHE.clear()
    try:
        feats = {"m1": {"idx": np.array([1]), "ppm": np.array([5.0]),
                        "direct_cos": np.array([0.5]), "direct_ent": np.array([0.5]),
                        "has_spec": np.array([True]), "analog": np.array([0.1])}}
        neigh = {"m1": (np.array([1]), np.array([0.9]))}
        cfg = Config(); cfg.enum_max = 10
        ext = cb.add_enumerated(lib, feats, neigh, pd.Series({"m1": 280.0}),
                                cb.Combiner(_fake_table()), cfg, log=lambda *a: None)
    finally:
        cb._zip = old_zip
        cb._ZIP_CACHE.clear()
    f = feats["m1"]
    assert list(ext.ik14[:3]) == ["K1", "K2", "K3"] and "IK_A2B2" in ext.key_index
    assert ext.ik14[f["idx"][0]] == "K2" and f["enum"].tolist()[0] == 0
    new = ext.key_index.get_loc("IK_A2B2")
    assert ext.is_enum[new] and ext.n_spectra[new] == 0 and new in f["idx"]
    cfg.w_enum = 0.5
    s = score(f, {"lib": ext, "max_n": 3}, cfg)
    assert len(s) == len(f["idx"])
    print("add enumerated ok")


def test_prepare_with_enum():
    """prepare() with use_enum and an injected fragment table runs and adds products."""
    import massspectra.combine as cb
    from massspectra.pipeline import prepare, rank
    df = synth(seed=5).drop(columns=["spectrum_id"])
    keys = sorted(df["inchikey14"].unique())
    held = set(keys[:20])
    train = FrameSource(df[~df["inchikey14"].isin(held)].reset_index(drop=True))
    q = df[df["inchikey14"].isin(held)].groupby("inchikey14").head(1).copy()
    q["molecule_id"] = "m_" + q["inchikey14"]
    # Fake cuts: each structure = family acyl block + own amine block, masses adding up
    s = df.drop_duplicates("inchikey14")
    mass = s["molecular_formula"].map(formula_mass).to_numpy()
    fam = s["normalized_smiles"].str[:6].to_numpy()
    table = pd.DataFrame({"inchikey14": s["inchikey14"].to_numpy(), "kind": "amide",
                          "acyl": "AC" + fam, "amine": "AM" + s["inchikey14"].to_numpy(),
                          "m_acyl": 100.0, "m_amine": mass - 100.0})
    cfg = Config(); cfg.use_enum = True
    old = dict(cb._TABLES); old_zip = cb._zip
    cb._TABLES[tuple(cfg.enum_libs.split(","))] = table
    cb._zip = lambda a, b: (a + b, "P_" + a + b, "C1")
    cb._ZIP_CACHE.clear()
    try:
        ctx = prepare(q, train, cfg, log=lambda *a: None)
        sub, ranked = rank(ctx, cfg)
    finally:
        cb._TABLES.clear(); cb._TABLES.update(old); cb._zip = old_zip; cb._ZIP_CACHE.clear()
    assert ctx["lib"].is_enum.sum() > 0
    assert len(sub) == q["molecule_id"].nunique()
    print(f"prepare with enum ok ({int(ctx['lib'].is_enum.sum())} products)")


def test_rdkit_cut_zip():
    """Real RDKit: cut masses add up and re-joining gives back the molecule."""
    from massspectra.combine import _cut, _zip, have_rdkit
    if not have_rdkit():
        print("rdkit cut/zip: skipped (no RDKit)")
        return
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    for smi in ["CC(=O)NC1CCCCC1", "Cc1ccc(S(=O)(=O)NCC2CCOC2)cc1",
                "O=C(c1ccccc1F)N(Cc1ccc(F)cc1)C1CCS(=O)(=O)C1"]:
        mol = Chem.MolFromSmiles(smi)
        ik = Chem.MolToInchiKey(mol)[:14]
        cuts = _cut(smi)
        assert cuts, smi
        for kind, acyl, amine, ma, mb in cuts:
            assert abs(ma + mb - Descriptors.ExactMolWt(mol)) < 1e-4, (smi, ma + mb)
            r = _zip(acyl, amine)
            assert r is not None and r[1] == ik, (smi, acyl, amine, r)
    print("rdkit cut/zip ok")


def test_benchmark_ingest_lib():
    """make_testset --ingest-lib: queries from one library; class 2 hides every library's spectra."""
    import json
    import tempfile
    import massspectra.benchmark as B
    df = synth(seed=7).drop(columns=["spectrum_id"])
    keys = sorted(df["inchikey14"].unique())
    np_keys = set(keys[:60])
    # Structures of the "np" library also keep some spectra in another library
    df["ingest_lib"] = "other"
    first = df.groupby("inchikey14").cumcount() < 2
    df.loc[df["inchikey14"].isin(np_keys) & first, "ingest_lib"] = "np"
    src = FrameSource(df)
    test = df.iloc[:200].copy()
    test["molecule_id"] = "t" + (test.index // 3).astype(str)
    B._write_table = lambda d, p: d.to_pickle(p)
    B._read_table = pd.read_pickle
    root = tempfile.mkdtemp()
    B.make_testset(src, FrameSource(test), Config(), "np", n_mols=40, mix=(0.25, 0.75, 0),
                   external=synth_external(df), out_root=root, ingest_lib="np", log=lambda *a: None)
    q = B._read_table(Path(root) / "np" / "test.parquet")
    ans = pd.read_csv(Path(root) / "np" / "answers.csv")
    hidden = json.loads((Path(root) / "np" / "hidden.json").read_text())
    assert set(ans["true_ik14"]) <= np_keys and len(ans) == 40
    assert ans["novelty_class"].value_counts().to_dict() == {2: 30, 1: 10}
    # every spectrum of a class-2 structure is hidden, the 'other' library's too
    meta = src.read(["spectrum_id", "inchikey14"])
    c2 = set(ans.loc[ans["novelty_class"] == 2, "true_ik14"])
    assert set(meta.loc[meta["inchikey14"].isin(c2), "spectrum_id"]) <= set(hidden["exclude_spectrum_ids"])
    assert len(q) > 0
    print("benchmark ingest_lib ok")


def test_priors():
    """n_db counts every loaded source; literature counts join; w_db reorders isomers (V1.7)."""
    import tempfile
    from pathlib import Path
    import massspectra.data as D
    from massspectra.library import Library
    from massspectra.pipeline import score
    d = Path(tempfile.mkdtemp())
    mk = lambda keys, src: pd.DataFrame({"inchikey14": keys, "normalized_smiles": ["C"] * len(keys),
                                          "molecular_formula": ["C10H10O4"] * len(keys),
                                          "mass": [194.0579] * len(keys), "source": src})
    mk(["AAA", "BBB", "CCC"], "coconut").to_pickle(d / "pool_coconut.parquet")
    mk(["BBB"], "chebi").to_pickle(d / "pool_chebi.parquet")
    pri = d / "pri"; pri.mkdir()
    pd.DataFrame({"inchikey14": ["CCC", "CCC", "BBB"], "pubmed": [3, 40, 1],
                  "patents": [0, 5, 2]}).to_pickle(pri / "prior_pubchemlite.parquet")
    D._read_pool = pd.read_pickle
    log = lambda *x: None
    ext = D.load_external_pool(str(d), log=log, sources="coconut", priors=str(pri))
    e = ext.set_index("inchikey14")
    assert len(ext) == 3 and e["n_db"]["BBB"] == 2 and e["n_db"]["AAA"] == 1   # chebi = evidence only
    assert e["pubmed"]["CCC"] == 40 and e["pubmed"]["AAA"] == 0                # max over duplicates
    train = FrameSource(pd.DataFrame({
        "inchikey14": ["TTT"], "normalized_smiles": ["CC"], "molecular_formula": ["C2H6"],
        "spectrum_id": [0], "ms2_mzs": [[10.0]], "ms2_normalized_intensities": [[1.0]]}))
    lib = Library.build(train, external=ext, log=log)
    idx = lib.key_index.get_indexer(["AAA", "BBB", "CCC"])
    f = {"idx": idx, "ppm": np.zeros(3), "direct_cos": np.zeros(3), "direct_ent": np.zeros(3),
         "has_spec": np.zeros(3, bool), "analog": np.zeros(3)}
    cfg = Config()
    ctx = {"lib": lib, "max_n": 1}
    base = score(f, ctx, cfg)
    assert np.allclose(base, base[0])                     # identical without priors
    cfg.w_db = 0.5
    assert np.argmax(score(f, ctx, cfg)) == 1             # BBB: in two databases
    cfg.w_db, cfg.w_pubmed = 0.0, 0.5
    assert np.argmax(score(f, ctx, cfg)) == 2             # CCC: most PubMed references
    print("priors ok")


def test_mod_sequences():
    """Addition masses and sorted sequences for the CandidateGenerator (V1.8)."""
    from massspectra.modify import add_deltas, sequences
    d = add_deltas()
    assert abs(d["hexose"] - 162.05282) < 1e-4 and abs(d["O-methyl"] - 14.01565) < 1e-4
    assert abs(d["hydroxyl"] - 15.99491) < 1e-4 and abs(d["deoxyhexose"] - 146.05791) < 1e-4
    seqs = sequences(["hexose", "O-methyl"], 2)
    assert [s for s, _ in seqs] == [("O-methyl",), ("O-methyl", "O-methyl"), ("hexose",),
                                    ("O-methyl", "hexose"), ("hexose", "hexose")]
    assert all(a[1] <= b[1] for a, b in zip(seqs, seqs[1:]))
    print("mod sequences ok")


def test_add_modified():
    """Generated structures join candidates; V1.6 arrays are padded; scoring works."""
    import massspectra.modify as M
    from massspectra.library import Library
    from massspectra.pipeline import score
    lib = Library(pd.DataFrame({
        "inchikey14": ["K1", "K2"], "normalized_smiles": ["S1", "S2"],
        "molecular_formula": ["x", "y"], "mass": [300.0, 302.0],
        "n_spectra": [3, 2], "is_external": [False, False]}))
    old = (M.have_rdkit, M.generate)
    M.have_rdkit = lambda: True
    M.generate = lambda smi, m, tol, depth, cap=60, seqs=None: [
        ("G1" + smi, "IK_G1" + smi, "C1", m, 1, "+hexose"),
        ("G2" + smi, "IK_G2" + smi, "C1", m + 0.001, 2, "+hexose +O-methyl"),
        ("K1", "K1", "x", 300.0, 1, "-glycoside")]              # existing: skipped
    try:
        feats = {"m1": {"idx": np.array([0]), "ppm": np.array([1.0]),
                        "direct_cos": np.array([0.4]), "direct_ent": np.array([0.4]),
                        "has_spec": np.array([True]), "analog": np.array([0.2]),
                        "enum": np.array([0.0]), "enum_prior": np.array([0.0])}}
        neigh = {"m1": (np.array([1, 0]), np.array([0.9, 0.5]))}
        cfg = Config()
        ext = M.add_modified(lib, feats, neigh, pd.Series({"m1": 462.0}), cfg,
                             log=lambda *a: None)
    finally:
        M.have_rdkit, M.generate = old
    f = feats["m1"]
    n = len(f["idx"])
    assert {"IK_G1S2", "IK_G2S2", "IK_G1S1", "IK_G2S1"} <= set(ext.key_index)
    assert n == 5 and all(len(f[c]) == n for c in ("ppm", "analog", "enum", "mod", "mod_prior"))
    assert f["mod"].tolist() == [0, 1, 1, 1, 1] and f["mod_prior"].max() == 1.0
    best = ext.ik14[f["idx"][1 + int(np.argmax(f["mod_prior"][1:]))]]
    assert best == "IK_G1S2"                    # best neighbour, one step
    cfg.w_mod = 0.3
    assert len(score(f, {"lib": ext, "max_n": 3}, cfg)) == n
    print("add modified ok")


def test_rdkit_generator():
    """Real RDKit: flavonol modifications rebuild known glycosides and methyl ethers."""
    from massspectra.modify import generate, have_rdkit
    if not have_rdkit():
        print("rdkit generator: skipped (no RDKit)")
        return
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    ik = lambda s: Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14]
    mw = lambda s: Descriptors.ExactMolWt(Chem.MolFromSmiles(s))
    quercetin = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    kaempferol = "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"
    isoquercitrin = "OCC1OC(Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)C(O)C(O)C1O"
    isorhamnetin = "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O)ccc1O"
    cases = [(quercetin, isoquercitrin, "+hexose"),        # glycosylation
             (isoquercitrin, quercetin, "-glycoside"),     # deglycosylation
             (isorhamnetin, quercetin, "-O-methyl"),       # demethylation
             (quercetin, isorhamnetin, "+O-methyl"),       # methylation
             (kaempferol, quercetin, "+hydroxyl")]         # aromatic hydroxylation
    for start, want, route in cases:
        m = mw(want)
        got = generate(start, m, m * 30e-6, depth=2)
        keys = {g[1] for g in got}
        assert ik(want) in keys, (route, len(got))
        assert all(abs(g[3] - m) <= m * 30e-6 for g in got)
    print("rdkit generator ok")


def _fake_tier(folder, smiles, masses, n_plus_one=True, lsid=None):
    """Write a tiny PubChem tier in the published layout."""
    folder.mkdir(parents=True, exist_ok=True)
    order = np.argsort(masses, kind="mergesort")
    smiles = [smiles[i] for i in order]
    masses = np.asarray(masses, float)[order]
    raw = [s.encode() for s in smiles]
    off = np.cumsum([0] + [len(r) for r in raw])
    np.save(folder / "pc_mass.npy", masses)
    np.save(folder / "pc_smiles.npy", np.frombuffer(b"".join(raw), dtype=np.uint8))
    np.save(folder / "pc_off.npy", off if n_plus_one else off[:-1])
    if lsid is not None:
        np.save(folder / "pc_lsid.npy", np.asarray(lsid, float)[order])
    return smiles, masses


def test_pubchem_tier():
    """Tier window, SMILES decoding for both offset layouts, popularity (V1.9)."""
    import tempfile
    from massspectra.pubchem import PubChemTier, find_tier
    for n1 in (True, False):
        d = Path(tempfile.mkdtemp()) / "pc"
        smi, m = _fake_tier(d, ["CCO", "c1ccccc1O", "CCCCN", "OCC(O)CO"],
                            [46.0419, 94.0419, 73.0891, 92.0473], n_plus_one=n1, lsid=[1, 2, 3, 4])
        t = PubChemTier(d)
        assert [t.smiles(i) for i in range(4)] == smi
        w = t.window(94.0419, 10)
        assert [t.smiles(int(i)) for i in w] == ["c1ccccc1O"]
        assert len(t.window(80.0, 5e5, limit=2)) == 2                    # capped, nearest first
        assert t.popularity(w).tolist() == [2.0] and find_tier(str(d)) == d
    # Popularity kept beside the tier folder, as in the public dataset
    root = Path(tempfile.mkdtemp())
    _fake_tier(root / "tier", ["CCO", "CCN"], [46.0419, 45.0578])
    np.save(root / "pc_lsid.npy", np.array([0.5, 3.0]))
    t2 = PubChemTier(root / "tier")
    assert t2.popularity(np.array([0, 1])).tolist() == [0.5, 3.0]     # found in the parent folder
    print("pubchem tier ok")


def test_add_pubchem():
    """PubChem rows join candidates: top-K, dedup vs library, gate, scoring (V1.9)."""
    import tempfile
    import massspectra.pubchem as P
    from massspectra.library import Library
    from massspectra.pipeline import score
    d = Path(tempfile.mkdtemp()) / "pc"
    names = ["CCCCCCO", "CCCCCCN", "CCCOCCC", "OCCCCCC", "CCCCCCS", "CCCCCCCl"]
    _fake_tier(d, names, [102.104, 102.1045, 102.1043, 102.1042, 102.1041, 102.1044],
               lsid=[5, 1, 1, 1, 0, 0])
    tier = P.PubChemTier(d)
    lib = Library(pd.DataFrame({
        "inchikey14": ["K1", "IK_OCCCCCC"], "normalized_smiles": ["CCCCCCO", "OCCCCCC"],
        "molecular_formula": ["x", "y"], "mass": [102.104, 102.1042],
        "n_spectra": [3, 0], "is_external": [False, True]}))
    old = (P._ik14, P.have_rdkit)
    P._ik14 = lambda s: ("IK_" + s, "C6H14O", s)
    P.have_rdkit = lambda: True
    try:
        base = lambda cos: {"idx": np.array([0]), "ppm": np.array([1.0]),
                            "direct_cos": np.array([cos]), "direct_ent": np.array([cos]),
                            "has_spec": np.array([True]), "analog": np.array([0.2])}
        feats = {"m1": base(0.3), "m2": base(0.95)}
        neigh = {"m1": (np.array([0]), np.array([0.9])), "m2": (np.array([0]), np.array([0.9]))}
        cfg = Config(); cfg.pc_top = 3; cfg.ppm_tol = 10; cfg.pc_mode = "score"
        ext = P.add_pubchem(lib, feats, neigh, pd.Series({"m1": 102.1042, "m2": 102.1042}),
                            cfg, tier, log=lambda *a: None)
    finally:
        P._ik14, P.have_rdkit = old
    f = feats["m1"]
    new = [ext.ik14[i] for i in f["idx"][1:]]
    assert len(new) == 3 and "IK_OCCCCCC" not in new                 # already in the library
    assert all(ext.is_pc[ext.key_index.get_loc(k)] for k in new)
    assert len(feats["m2"]["idx"]) == 1                              # gated: library match 0.95
    assert f["pc"].tolist() == [0, 1, 1, 1] and len(f["pc_prior"]) == 4
    cfg.w_pc = 0.2
    assert len(score(f, {"lib": ext, "max_n": 3}, cfg)) == 4
    from massspectra.diagnostics import _source
    assert _source(ext, int(f["idx"][1])) == "pubchem"
    print("add pubchem ok")


def test_fpnet_features():
    """Spectrum binning, losses, extras, duplicate bins; dense; log-likelihood (V2.0)."""
    from massspectra import fpnet as F
    i, v = F.featurize([100.05, 100.06, 150.0, 1200.0], [0.25, 1.0, 0.5, 0.9], 200.0,
                       "[M+H]+", "positive", 20.0)
    assert len(i) == len(set(i.tolist())) and np.all(np.diff(i) > 0)          # sorted, unique
    assert v[i.tolist().index(1000)] == 1.0                                   # bin 100.0: max kept
    assert (F.N_FRAG + 500) in i.tolist()                                     # loss 200-150 = 50 Da
    assert 12000 not in i.tolist()                                            # 1200 m/z beyond range
    base = F.N_FRAG + F.N_LOSS
    assert abs(v[i.tolist().index(base)] - 0.2) < 1e-6                        # precursor / 1000
    assert (base + 3 + F.ADDUCTS.index("[M+H]+")) in i.tolist()
    j, _ = F.featurize([], [], 300.0, "[M+Foo]+", "negative", None)
    assert (base + 3 + len(F.ADDUCTS) - 1) in j.tolist() and (base + 1) not in j.tolist()
    X = F.dense([(i, v), (j, _)])
    assert X.shape == (2, F.FEATURE_DIM) and X[0, 1000] == 1.0
    # log-likelihood equals the brute-force Bernoulli sum
    rng = np.random.default_rng(0)
    z = rng.normal(size=32)
    Y = rng.random((5, 32)) < 0.3
    p = 1 / (1 + np.exp(-z))
    brute = (Y * np.log(p) + (~Y) * np.log(1 - p)).sum(1)
    assert np.allclose(F.log_likelihood(Y, z), brute)
    assert abs(F.zscore([1, 2, 3]).mean()) < 1e-12 and F.zscore([2, 2]).tolist() == [0, 0]
    print("fpnet features ok")


class _FakeFP:
    """Stand-in for a trained FPNet: logits favour candidates whose name has 'O'."""
    bits, radius = 64, 2

    def predict(self, feats):
        z = np.full((len(feats), self.bits), -2.0, np.float32)
        z[:, 7] = 4.0                                    # bit 7 = 'has O' in _fake_bits
        return z


def _fake_bits(smiles_list, bits=64, radius=2):
    out = np.zeros((len(smiles_list), bits), bool)
    for r, s in enumerate(smiles_list):
        out[r, 7] = "O" in str(s)
        out[r, (sum(map(ord, str(s))) % 50) + 10] = True
    return out


def test_fpnet_in_pipeline():
    """use_fpnet adds a z-scored `fp` feature to every candidate; w_fp moves ranks (V2.0)."""
    import massspectra.fpnet as F
    from massspectra.pipeline import prepare, rank, score
    df = synth(seed=5).drop(columns=["spectrum_id"])
    keys = sorted(df["inchikey14"].unique())
    held = set(keys[:15])
    train = FrameSource(df[~df["inchikey14"].isin(held)].reset_index(drop=True))
    q = df[df["inchikey14"].isin(held)].groupby("inchikey14").head(2).copy()
    q["molecule_id"] = "m_" + q["inchikey14"]
    cfg = Config(); cfg.use_fpnet = True
    old = (F.load_model, F.morgan_bits)
    F.load_model = lambda cfg, log=print: _FakeFP()
    F.morgan_bits = _fake_bits
    try:
        ctx = prepare(q, train, cfg, external=synth_external(df), log=lambda *a: None)
    finally:
        F.load_model, F.morgan_bits = old
    for f in ctx["feats"].values():
        assert len(f["fp"]) == len(f["idx"])
        if len(f["idx"]) > 1 and f["fp"].std() > 0:
            assert abs(f["fp"].mean()) < 1e-9                      # z-scored per molecule
    f = next(v for v in ctx["feats"].values() if len(v["idx"]) > 3 and v["fp"].std() > 0)
    cfg.w_fp = 50.0
    s = score(f, ctx, cfg)
    assert f["fp"][np.argmax(s)] == f["fp"].max()                  # large w_fp: FPNet decides
    sub, _ = rank(ctx, cfg)
    assert len(sub) == q["molecule_id"].nunique()
    print("fpnet in pipeline ok")


def test_pubchem_uses_fpnet():
    """With FPNet logits the PubChem channel picks by fingerprint fit, not neighbours."""
    import tempfile
    import massspectra.fpnet as F
    import massspectra.pubchem as P
    from massspectra.library import Library
    d = Path(tempfile.mkdtemp()) / "pc"
    names = ["CCCCCCC", "CCCCCCN", "CCCCCCO", "CCCCCCS"]
    _fake_tier(d, names, [100.0, 100.0001, 100.0002, 100.0003])
    tier = P.PubChemTier(d)
    lib = Library(pd.DataFrame({
        "inchikey14": ["K1"], "normalized_smiles": ["CCCCCCC"], "molecular_formula": ["x"],
        "mass": [100.0], "n_spectra": [3], "is_external": [False]}))
    old = (P._ik14, P.have_rdkit, F.morgan_bits)
    P._ik14 = lambda s: ("IK_" + s, "C7H16", s)
    P.have_rdkit = lambda: True
    F.morgan_bits = _fake_bits
    try:
        feats = {"m1": {"idx": np.array([0]), "ppm": np.array([1.0]), "direct_cos": np.array([0.2]),
                        "direct_ent": np.array([0.2]), "has_spec": np.array([True]),
                        "analog": np.array([0.0])}}
        cfg = Config(); cfg.pc_top = 1; cfg.ppm_tol = 10; cfg.pc_mode = "score"
        z = _FakeFP().predict([None])[0]
        ext = P.add_pubchem(lib, feats, {"m1": (np.array([0]), np.array([0.9]))},
                            pd.Series({"m1": 100.0001}), cfg, tier, log=lambda *a: None,
                            fp_logits={"m1": z}, fp_model=_FakeFP())
    finally:
        P._ik14, P.have_rdkit, F.morgan_bits = old
    assert [ext.ik14[i] for i in feats["m1"]["idx"][1:]] == ["IK_CCCCCCO"]   # the 'O' structure
    print("pubchem uses fpnet ok")


def test_place_slots():
    """Slotted candidates land at their ranks; ordinary order is kept (V2.1)."""
    from massspectra.pipeline import place_slots
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 5.0, -3.0])
    slot = np.array([0] * 9 + [4, 8])                 # two proposals, scores ignored
    order = np.argsort(-place_slots(s, slot), kind="stable")
    assert list(order[:9]) == [0, 1, 2, 9, 3, 4, 5, 10, 6]
    # Short list: slots past the end go last; slot 1 leads
    order = np.argsort(-place_slots(np.array([0.5, 0.4, 9.0]), np.array([0, 0, 6])), kind="stable")
    assert list(order) == [0, 1, 2]
    order = np.argsort(-place_slots(np.array([0.5, 0.4, -9.0]), np.array([0, 0, 1])), kind="stable")
    assert list(order) == [2, 0, 1]
    # Ties among ordinary scores still keep the proposal at its rank
    order = np.argsort(-place_slots(np.array([1.0, 1.0, 1.0, 1.0, 0.0]), np.array([0, 0, 0, 0, 2])),
                       kind="stable")
    assert int(np.flatnonzero(order == 4)[0]) == 1
    print("place slots ok")


def test_pubchem_slots_end_to_end():
    """slots mode: best proposals at ranks 4 and 8 of the ranked list (V2.1)."""
    import tempfile
    import massspectra.pubchem as P
    from massspectra.library import Library
    from massspectra.pipeline import rank
    d = Path(tempfile.mkdtemp()) / "pc"
    _fake_tier(d, ["CCO", "CCN", "CCS"], [100.0, 100.0001, 100.0002], lsid=[3, 2, 1])
    tier = P.PubChemTier(d)
    n = 10
    lib = Library(pd.DataFrame({
        "inchikey14": [f"K{i}" for i in range(n)], "normalized_smiles": ["C" * (i + 1) for i in range(n)],
        "molecular_formula": ["x"] * n, "mass": [100.0] * n,
        "n_spectra": [2] * n, "is_external": [False] * n}))
    feats = {"m1": {"idx": np.arange(n), "ppm": np.ones(n),
                    "direct_cos": np.linspace(0.8, 0.1, n), "direct_ent": np.linspace(0.8, 0.1, n),
                    "has_spec": np.ones(n, bool), "analog": np.zeros(n)}}
    old = (P._ik14, P.have_rdkit)
    P._ik14 = lambda s: ("IK_" + s, "x", s)
    P.have_rdkit = lambda: True
    try:
        cfg = Config(); cfg.ppm_tol = 10; cfg.pc_slots = "4,8"
        ext = P.add_pubchem(lib, feats, {"m1": (np.array([0]), np.array([0.9]))},
                            pd.Series({"m1": 100.0001}), cfg, tier, log=lambda *a: None)
    finally:
        P._ik14, P.have_rdkit = old
    ctx = {"lib": ext, "feats": feats, "order": ["m1"], "max_n": 2}
    _, ranked = rank(ctx, cfg)
    r = ranked["m1"]
    assert r[3].startswith("IK_") and r[7].startswith("IK_") and r[0] == "K0" and r[3] != r[7]
    assert sum(k.startswith("IK_") for k in r) == 2          # only len(pc_slots) proposals
    cfg.pc_mode = "score"                                  # same features, old mode: no slots
    _, ranked2 = rank(ctx, cfg)
    assert ranked2["m1"] != r
    print("pubchem slots end to end ok")


if __name__ == "__main__":
    test_adduct_math()
    test_entropy_identity()
    print("adduct math + entropy OK")
    print(test_end_to_end())
    test_external_and_novel()
    test_benchmark()
    test_split_pools()
    print('split pools OK')
    test_blind_sources()
    test_multisource_ids()
    test_spectra_parsers()
    test_external_spectra()
    test_combiner_propose()
    test_add_enumerated()
    test_prepare_with_enum()
    test_rdkit_cut_zip()
    test_benchmark_ingest_lib()
    test_priors()
    test_mod_sequences()
    test_add_modified()
    test_rdkit_generator()
    test_pubchem_tier()
    test_add_pubchem()
    test_fpnet_features()
    test_fpnet_in_pipeline()
    test_pubchem_uses_fpnet()
    test_place_slots()
    test_pubchem_slots_end_to_end()
