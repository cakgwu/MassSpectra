"""End-to-end check on synthetic data (no parquet / pyarrow needed).

  python -m pytest tests  or  python tests/test_synthetic.py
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

ADDUCT_SHIFT = {"[M+H]+": PROTON, "[M+Na]+": 22.989218, "[M-H]-": -PROTON}


def test_adduct_math():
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


def synth(n_struct=400, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    # formulas shared by several "isomers" so mass alone is ambiguous
    formulas = [f"C{c}H{h}O{o}N{n}" for c, h, o, n in
                rng.integers([8, 8, 1, 0], [30, 40, 10, 4], size=(n_struct // 4, 4))]
    sid = 0
    for s in range(n_struct):
        f = formulas[s % len(formulas)]
        m = formula_mass(f)
        frags = np.sort(rng.uniform(50, m - 5, size=rng.integers(8, 25)))
        base_int = rng.uniform(0.05, 1, len(frags))
        for _ in range(rng.integers(2, 8)):
            add = rng.choice(list(ADDUCT_SHIFT))
            prec = m + ADDUCT_SHIFT[add]
            mz = frags + rng.normal(0, 0.002, len(frags)) + (ADDUCT_SHIFT[add] - PROTON)
            it = np.clip(base_int * rng.uniform(0.6, 1.4, len(frags)), 0, None)
            it = it / it.max()
            rows.append(dict(
                spectrum_id=f"s{sid}", inchikey14=f"IK{s:012d}", normalized_smiles=f"C{'C' * (s % 50)}O{s}",
                molecular_formula=f, ms2_mzs=mz.tolist(), ms2_normalized_intensities=it.tolist(),
                precursor_mz=prec + rng.normal(0, prec * 3e-6), adduct=add,
                ionization_mode="negative" if add.endswith("-") else "positive",
                instrument_type="timsTOF", ingest_lib="synthetic", base_peak_intensity=1e5,
                collision_energy_ev=[20.0], collision_energy_orig="20", collision_energy_orig_units="eV"))
            sid += 1
    return pd.DataFrame(rows)


def test_end_to_end():
    df = synth().drop(columns=["spectrum_id"])   # real train.parquet has no spectrum_id
    src = FrameSource(df)
    cfg = Config()
    res = validate(src, cfg, n_mols=60, mode="both", log=lambda *a: None)
    assert res["library"]["mrr@25"] > 0.8, res
    assert res["unseen"]["hit@25"] > 0.5, res
    test = df[df["inchikey14"].isin(df["inchikey14"].unique()[:30])].copy()
    test["molecule_id"] = "m_" + test["inchikey14"].str[-4:]
    test["spectrum_id"] = "t" + test.index.astype(str)
    sub, _ = predict(test.drop(columns=["inchikey14", "normalized_smiles"]), src, cfg, log=lambda *a: None)
    assert check_submission(sub, test["molecule_id"].unique()) == []
    return res


if __name__ == "__main__":
    test_adduct_math()
    print("adduct math OK")
    print(test_end_to_end())
