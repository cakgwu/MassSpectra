"""FPNet: predict a molecular fingerprint from MS/MS spectra (V2.0).

A multi-label network (one sigmoid per fingerprint bit) trained on the
training spectra, each paired with its structure's Morgan fingerprint. For a
test molecule it gives P(bit = 1) for every bit; any candidate - with or
without library spectra, from the pool or from PubChem - is then scored by how
well its own fingerprint fits those probabilities. This is the evidence the
pipeline lacked for spectrum-less candidates (CSI:FingerID / MIST idea).

Input vector per spectrum (FEATURE_DIM values):
  fragments   0-1000 m/z in 0.1 Da bins, sqrt(intensity / base peak)
  losses      precursor - fragment, 0-500 Da in 0.1 Da bins, same values
  extras      precursor m/z / 1000, polarity, collision energy / 100,
              adduct one-hot (the ten test adducts + "other")
Target: Morgan fingerprint, radius 2, FP_BITS bits (RDKit).
Model: MLP FEATURE_DIM -> hidden -> hidden -> FP_BITS (BatchNorm, ReLU, dropout).

Molecule prediction: logits averaged over the molecule's spectra.
Candidate score: Bernoulli log-likelihood of the candidate's bits,
  sum_b [y_b log p_b + (1 - y_b) log(1 - p_b)], z-scored within the molecule
  (feature `fp`), so w_fp weighs it against the other evidence.

Everything except the network itself is numpy, so binning and scoring are
tested without PyTorch; the network needs torch (training on a GPU).
"""

import glob
import json
from pathlib import Path

import numpy as np

from .chem import TEST_ADDUCTS
from .data import PROJECT_ROOT

FRAG_MAX, LOSS_MAX, BIN = 1000.0, 500.0, 0.1
N_FRAG = int(FRAG_MAX / BIN)                       # 10,000
N_LOSS = int(LOSS_MAX / BIN)                       # 5,000
ADDUCTS = list(TEST_ADDUCTS) + ["other"]
N_EXTRA = 3 + len(ADDUCTS)
FEATURE_DIM = N_FRAG + N_LOSS + N_EXTRA
FP_BITS = 4096
FP_RADIUS = 2
MAX_PEAKS = 100


# ---------------------------------------------------------------------------
# Spectrum -> sparse feature vector (numpy)
# ---------------------------------------------------------------------------

def _positive(mode):
    return str(mode).strip().lower()[:1] != "n"


def featurize(mz, intensity, precursor, adduct, mode, ce=None):
    """(indices, values) of one spectrum's non-zero features (sparse, sorted)."""
    mz = np.asarray(mz if mz is not None else [], float)
    it = np.asarray(intensity if intensity is not None else [], float)
    ok = (mz > 0) & (it > 0) & np.isfinite(mz) & np.isfinite(it)
    mz, it = mz[ok], it[ok]
    prec = float(precursor) if precursor is not None and np.isfinite(precursor) else 0.0
    if len(mz):
        if len(mz) > MAX_PEAKS:
            keep = np.argsort(-it)[:MAX_PEAKS]
            mz, it = mz[keep], it[keep]
        v = np.sqrt(it / it.max())
        fb = (mz / BIN).astype(np.int64)
        f_ok = fb < N_FRAG
        loss = prec - mz
        lb = (loss / BIN).astype(np.int64)
        l_ok = (loss > 0.5) & (lb < N_LOSS) & (prec > 0)
        idx = np.r_[fb[f_ok], N_FRAG + lb[l_ok]]
        val = np.r_[v[f_ok], v[l_ok]]
    else:
        idx, val = np.zeros(0, np.int64), np.zeros(0)
    base = N_FRAG + N_LOSS
    a = str(adduct).replace(" ", "")
    ai = ADDUCTS.index(a) if a in ADDUCTS else len(ADDUCTS) - 1
    cev = float(ce) if ce is not None and np.isfinite(ce) else 0.0
    ex_idx = np.array([base, base + 1, base + 2, base + 3 + ai], np.int64)
    ex_val = np.array([prec / 1000.0, 1.0 if _positive(mode) else 0.0, cev / 100.0, 1.0])
    nz = ex_val != 0                                   # zero extras stay implicit (sparse)
    idx, val = np.r_[idx, ex_idx[nz]], np.r_[val, ex_val[nz]]
    # Duplicate bins (two peaks in one 0.1 Da bin): keep the larger value
    order = np.lexsort((-val, idx))
    idx, val = idx[order], val[order]
    first = np.r_[True, idx[1:] != idx[:-1]]
    return idx[first], val[first].astype(np.float32)


def dense(batch):
    """List of (indices, values) -> dense float32 matrix (n, FEATURE_DIM)."""
    X = np.zeros((len(batch), FEATURE_DIM), np.float32)
    for r, (i, v) in enumerate(batch):
        X[r, i] = v
    return X


def _ce(value):
    """Collision energy as a float (lists -> first value; NaN when missing)."""
    if value is None:
        return np.nan
    if isinstance(value, (list, tuple, np.ndarray)):
        return float(value[0]) if len(value) else np.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def featurize_frame(df):
    """Sparse features for every row of a spectra DataFrame (test or train columns)."""
    ce = df["collision_energy_ev"] if "collision_energy_ev" in df else [None] * len(df)
    return [featurize(m, i, p, a, s, _ce(c)) for m, i, p, a, s, c in zip(
        df["ms2_mzs"], df["ms2_normalized_intensities"], df["precursor_mz"],
        df["adduct"], df["ionization_mode"], ce)]


# ---------------------------------------------------------------------------
# Fingerprints (RDKit) and candidate scoring (numpy)
# ---------------------------------------------------------------------------

_GEN = None


def morgan_bits(smiles_list, bits=FP_BITS, radius=FP_RADIUS):
    """(n, bits) boolean Morgan fingerprints; all-zero rows for unparseable SMILES."""
    global _GEN
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    if _GEN is None or _GEN[0] != (bits, radius):
        _GEN = ((bits, radius), rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits))
    out = np.zeros((len(smiles_list), bits), bool)
    for r, s in enumerate(smiles_list):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is not None:
            out[r, list(_GEN[1].GetFingerprint(m).GetOnBits())] = True
    return out


def log_likelihood(Y, logits):
    """Bernoulli log-likelihood of fingerprints Y (n, bits) under per-bit logits (bits,)."""
    logits = np.asarray(logits, np.float64)
    log_p = -np.logaddexp(0.0, -logits)            # log sigmoid(z)
    log_q = -np.logaddexp(0.0, logits)             # log (1 - sigmoid(z))
    Y = np.asarray(Y, bool)
    return Y.astype(np.float64) @ (log_p - log_q) + log_q.sum()


def zscore(x):
    x = np.asarray(x, float)
    s = x.std()
    return (x - x.mean()) / s if s > 0 else np.zeros_like(x)


# ---------------------------------------------------------------------------
# Network (PyTorch, imported lazily)
# ---------------------------------------------------------------------------

def build_model(hidden=2048, dropout=0.3, out_bits=FP_BITS):
    import torch.nn as nn
    return nn.Sequential(
        nn.Linear(FEATURE_DIM, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(hidden, out_bits))


def find_model(setting="auto"):
    """Path of fpnet.pt (setting: 'auto', '' = off, or a file / folder)."""
    if not setting:
        return None
    if setting != "auto":
        p = Path(setting)
        if p.is_dir():
            p = p / "fpnet.pt"
        return p if p.exists() else None
    for p in [PROJECT_ROOT / "data" / "fpnet" / "fpnet.pt", PROJECT_ROOT / "data" / "fpnet.pt"]:
        if p.exists():
            return p
    hits = sorted(glob.glob("/kaggle/input/**/fpnet.pt", recursive=True))
    return Path(hits[0]) if hits else None


class FPNet:
    """Trained network + metadata; predict(list of sparse features) -> logits (n, bits)."""

    def __init__(self, path, device=None):
        import torch
        self.path = Path(path)
        meta_path = self.path.with_name(self.path.stem + "_meta.json")   # fpnet.pt -> fpnet_meta.json
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        if self.meta.get("feature_dim", FEATURE_DIM) != FEATURE_DIM:
            raise ValueError(f"{path}: trained for {self.meta['feature_dim']} features, "
                             f"this code makes {FEATURE_DIM}")
        self.bits = int(self.meta.get("fp_bits", FP_BITS))
        self.radius = int(self.meta.get("fp_radius", FP_RADIUS))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = build_model(self.meta.get("hidden", 2048), 0.0, self.bits)
        state = torch.load(self.path, map_location=self.device)
        self.net.load_state_dict(state)
        self.net.to(self.device).eval()

    def predict(self, feats, batch=2048):
        import torch
        out = []
        with torch.no_grad():
            for s in range(0, len(feats), batch):
                X = torch.from_numpy(dense(feats[s:s + batch])).to(self.device)
                out.append(self.net(X).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.bits), np.float32)


_MODELS = {}


def load_model(cfg, log=print):
    path = find_model(cfg.fpnet_path)
    if path is None:
        log("[fpnet] no fpnet.pt found - channel skipped")
        return None
    if path not in _MODELS:
        try:
            _MODELS[path] = FPNet(path)
        except ImportError:
            log("[fpnet] PyTorch not installed - channel skipped")
            return None
        m = _MODELS[path]
        log(f"[fpnet] {path} ({m.bits} bits, radius {m.radius}, device {m.device}; "
            f"trained: {m.meta.get('summary', 'n/a')})")
    return _MODELS[path]


def molecule_logits(test_df, groups, model):
    """{molecule_id: mean logits over its spectra} from a test-format DataFrame.

    groups: {molecule_id: row positions in test_df}.
    """
    feats = featurize_frame(test_df)
    Z = model.predict(feats)
    return {mol: Z[np.asarray(rows)].mean(0) for mol, rows in groups.items()}


def add_fp_scores(lib, feats, logits, model_bits, model_radius, log=print, fp_cache=None):
    """Feature `fp` per candidate: z-scored log-likelihood of its fingerprint (in place)."""
    import time
    t0 = time.time()
    need = np.unique(np.concatenate([f["idx"] for f in feats.values()]
                                    + [np.zeros(0, np.int64)]).astype(np.int64))
    cache = fp_cache if fp_cache is not None else {}
    todo = [int(i) for i in need if int(i) not in cache]
    if todo:
        B = morgan_bits(list(lib.smiles[todo]), model_bits, model_radius)
        for i, row in zip(todo, B):
            cache[i] = row
    n = 0
    for mol, f in feats.items():
        z = logits.get(mol)
        if z is None or not len(f["idx"]):
            f["fp"] = np.zeros(len(f["idx"]))
            continue
        Y = np.stack([cache[int(i)] for i in f["idx"]])
        f["fp"] = zscore(log_likelihood(Y, z))
        n += len(f["idx"])
    log(f"[fpnet] scored {n:,} candidates ({len(todo):,} new fingerprints, "
        f"{time.time() - t0:.0f}s)")
