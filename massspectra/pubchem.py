"""PubChem channel: candidates from ~106 million PubChem structures (V1.9).

The public top notebooks search a mass-sorted PubChem "tier" for structures
outside the natural-product pool. This module reads the same arrays, as
published in the Kaggle dataset `dmitriigluzdov/casmi26-pubchem-popularity-prior`
(PubChem data courtesy of the U.S. National Library of Medicine):

  pc_mass.npy     float, monoisotopic neutral mass of each row, ascending
  pc_smiles.npy   uint8 byte buffer of all SMILES
  pc_off.npy      start offset of each row in the buffer (N or N + 1 values)
  pc_lsid.npy     ln(1 + PubChem substance records), the documentation prior
  pc_*.npy        further per-row arrays (PubMed, synonyms, LOTUS references...)

For each query molecule (unless a library spectrum already matches well):

1. every tier row within ppm_tol of the neutral mass (pc_ppm_wide if none) is
   taken, capped at pc_window rows nearest the mass;
2. the rows are pre-scored WITHOUT RDKit InChIKeys: fingerprint Tanimoto to
   the molecule's analog neighbours (weighted like the analog channel),
   z-scored within the window, plus pc_pop_w x popularity (pc_lsid.npy, found
   next to the tier or elsewhere in the same dataset), as the public
   channel's S = z(fingerprint score) + 0.15 x pop. With an FPNet model
   loaded (V2.0) the evidence is the FPNet log-likelihood instead, which does
   not depend on the neighbours (the analog-only version was circular and
   scored 0.175 on Kaggle);
3. the best pc_top rows get an InChIKey14; new structures (not in the library)
   join the candidates without spectra, with features `pc` (1) and
   `pc_prior` (pre-score, scaled to 1 per molecule).

Pre-scoring by analog similarity keeps the thousands of same-mass PubChem
structures from flooding the list: only those resembling the spectral
neighbours get in. The analog channel then scores them like other candidates.
"""

import glob
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import PROJECT_ROOT
from .fingerprints import fingerprints, have_rdkit, tanimoto

PRIOR_FILES = {"lsid": "pc_lsid.npy"}               # popularity arrays read when present


def find_tier(setting="auto", data_dir=None):
    """Folder holding pc_mass.npy, pc_smiles.npy and pc_off.npy, or None."""
    if not setting:
        return None
    if setting != "auto":
        p = Path(setting)
        return p if (p / "pc_mass.npy").exists() else None
    for folder in [data_dir, PROJECT_ROOT / "data" / "pubchem", PROJECT_ROOT / "data"]:
        if folder and (Path(folder) / "pc_mass.npy").exists():
            return Path(folder)
    hits = sorted(glob.glob("/kaggle/input/**/pc_mass.npy", recursive=True))
    return Path(hits[0]).parent if hits else None


class PubChemTier:
    """Memory-mapped tier: mass window lookup and SMILES decoding."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.mass = np.load(self.folder / "pc_mass.npy", mmap_mode="r")
        self.buf = np.load(self.folder / "pc_smiles.npy", mmap_mode="r")
        self.off = np.load(self.folder / "pc_off.npy", mmap_mode="r")
        self.n = len(self.mass)
        if len(self.off) not in (self.n, self.n + 1):
            raise ValueError(f"pc_off.npy has {len(self.off):,} values for {self.n:,} rows")
        self.prior = {}
        for key, name in PRIOR_FILES.items():
            p = self._find(name)
            if p is not None:
                self.prior[key] = np.load(p, mmap_mode="r")
                self.prior_paths = getattr(self, "prior_paths", {}) | {key: p}

    def _find(self, name):
        """A per-row array next to the tier, or elsewhere in the same dataset (same length).

        The public dataset keeps the tier in a subfolder and the popularity
        arrays beside it, so the folder, its parent and the parent's
        subfolders are searched.
        """
        places = [self.folder / name, self.folder.parent / name]
        places += sorted(self.folder.parent.glob(f"*/{name}"))
        places += sorted(self.folder.parent.glob(f"*/*/{name}"))
        for p in places:
            if p.exists():
                try:
                    if len(np.load(p, mmap_mode="r")) == self.n:
                        return p
                except (ValueError, OSError):
                    continue
        return None

    def window(self, mass, ppm, limit=None):
        """Row indices within ±ppm of mass (nearest first when capped)."""
        tol = mass * ppm * 1e-6
        lo = int(np.searchsorted(self.mass, mass - tol, "left"))
        hi = int(np.searchsorted(self.mass, mass + tol, "right"))
        idx = np.arange(lo, hi)
        if limit and len(idx) > limit:
            d = np.abs(np.asarray(self.mass[lo:hi], float) - mass)
            idx = idx[np.argsort(d, kind="mergesort")[:limit]]
        return idx

    def smiles(self, i):
        start = int(self.off[i])
        end = int(self.off[i + 1]) if i + 1 < len(self.off) else len(self.buf)
        return bytes(self.buf[start:end]).decode("ascii", "replace").strip("\x00 \n")

    def popularity(self, idx):
        """Documentation prior per row (0 when the tier has no prior array)."""
        if "lsid" in self.prior:
            return np.asarray(self.prior["lsid"][idx], float)
        return np.zeros(len(idx))


_TIERS = {}


def load_tier(cfg, data_dir=None, log=print):
    folder = find_tier(cfg.pubchem_dir, data_dir)
    if folder is None:
        log("[pubchem] no PubChem tier found (pc_mass.npy) - channel skipped")
        return None
    if folder not in _TIERS:
        t = PubChemTier(folder)
        where = ", ".join(f"{k} from {v}" for k, v in getattr(t, "prior_paths", {}).items())
        log(f"[pubchem] tier {folder}: {t.n:,} structures; priors: {where or 'none'}")
        _TIERS[folder] = t
    return _TIERS[folder]


def _ik14(smiles):
    """(InChIKey14, formula, canonical SMILES) via RDKit, or None."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    ik = Chem.MolToInchiKey(m)
    if not ik:
        return None
    return ik[:14], rdMolDescriptors.CalcMolFormula(m), Chem.MolToSmiles(m)


def add_pubchem(lib, feats, neigh, masses, cfg, tier, log=print, fp_logits=None, fp_model=None):
    """Add PubChem-tier proposals to each molecule's candidates.

    pc_mode 'slots' (V2.1, the public pipelines' gated merge): the best
    len(pc_slots) proposals are placed at fixed ranks (default 4, 8, 12, 16,
    20) whatever their score, so a wrong proposal costs little and a right one
    is worth up to 1/4. pc_mode 'score' (V1.9): they compete in the score.
    """
    return _add_pubchem(lib, feats, neigh, masses, cfg, tier, log, fp_logits, fp_model)


def _add_pubchem(lib, feats, neigh, masses, cfg, tier, log=print, fp_logits=None, fp_model=None):
    """Append the best-matching PubChem structures to each molecule's candidates.

    Returns the extended Library (old positions unchanged). Molecules whose best
    direct score (the entropy / cosine blend used for ranking) is at least
    pc_gate are left alone: a near-exact library match makes outside proposals
    mostly decoys. The log gives the quartiles of the best direct score, to
    calibrate the gate.
    """
    if tier is None:
        return lib
    if not have_rdkit():
        log("[pubchem] no RDKit - channel skipped (InChIKeys needed)")
        return lib
    t0 = time.time()
    from .pipeline import direct_score
    slots = [int(x) for x in str(cfg.pc_slots).split(",") if x.strip()] \
        if cfg.pc_mode == "slots" else []
    new_rows, per_mol = {}, {}
    n_rows = n_gated = 0
    nfp_cache = {}
    best_lib = []
    for mol, f in feats.items():
        m = float(masses.get(mol, np.nan))
        if not np.isfinite(m):
            continue
        # Gate on the direct score the ranking uses (entropy / cosine blend)
        best = float(np.max(direct_score(f, cfg))) if len(f["idx"]) else 0.0
        best_lib.append(best)
        if best >= cfg.pc_gate:
            n_gated += 1
            continue
        idx = tier.window(m, cfg.ppm_tol, cfg.pc_window)
        if not len(idx):
            idx = tier.window(m, cfg.ppm_max, cfg.pc_window)
        if not len(idx):
            continue
        n_rows += len(idx)
        smis = [tier.smiles(int(i)) for i in idx]
        pop = tier.popularity(idx)
        # Evidence: FPNet log-likelihood when a model is loaded (independent of
        # the neighbours, so not circular); else analog Tanimoto to the neighbours
        n_idx, n_sc = neigh.get(mol, (np.zeros(0, int), np.zeros(0)))
        sim = np.zeros(len(idx))
        if fp_logits is not None and mol in fp_logits:
            from .fpnet import log_likelihood, morgan_bits
            sim = log_likelihood(morgan_bits(smis, fp_model.bits, fp_model.radius), fp_logits[mol])
        elif len(n_idx):
            w = np.maximum(n_sc, 0) ** cfg.analog_power
            if w.sum() > 0:
                key = tuple(int(i) for i in n_idx)
                if key not in nfp_cache:
                    nfp_cache[key] = fingerprints(lib.smiles[n_idx], cfg.fp_method, cfg.fp_bits)
                A = fingerprints(smis, cfg.fp_method, cfg.fp_bits)
                sim = (tanimoto(A, nfp_cache[key]) @ w) / w.sum()
        # As the public channel: z-scored evidence within the window + 0.15 x popularity
        z = (sim - sim.mean()) / sim.std() if sim.std() > 0 else np.zeros(len(sim))
        pre = z + cfg.pc_pop_w * pop
        got, seen = [], set()
        limit = len(slots) if slots else cfg.pc_top
        for j in np.argsort(-pre, kind="mergesort"):
            r = _ik14(smis[j])
            if r is None:
                continue
            ik, formula, smi = r
            if ik in seen or ik in lib.key_index:
                continue
            seen.add(ik)
            pm = float(tier.mass[int(idx[j])])
            new_rows.setdefault(ik, {"inchikey14": ik, "normalized_smiles": smi,
                                     "molecular_formula": formula, "mass": pm})
            got.append((ik, float(pre[j]), abs(pm - m) / m * 1e6))
            if len(got) >= limit:
                break
        if got:
            per_mol[mol] = got
    if not new_rows:
        log(f"[pubchem] no new structures ({n_rows:,} rows scanned, {n_gated} molecules gated, "
            f"{time.time() - t0:.0f}s)")
        return lib
    ext = lib.appended(pd.DataFrame(list(new_rows.values())), kind="pubchem")
    for mol, f in feats.items():
        n_old = len(f["idx"])
        got = per_mol.get(mol, [])
        k = len(got)
        pos = ext.key_index.get_indexer([g[0] for g in got]).astype(np.int64)
        pre = np.array([g[1] for g in got], float)
        f["idx"] = np.r_[f["idx"].astype(np.int64), pos]
        f["ppm"] = np.r_[f["ppm"], [g[2] for g in got]]
        for c in ("direct_cos", "direct_ent", "analog"):
            f[c] = np.r_[f[c], np.zeros(k)]
        f["has_spec"] = np.r_[f["has_spec"], np.zeros(k, bool)]
        for c in ("enum", "enum_prior", "mod", "mod_prior"):       # earlier generated arrays
            if c in f:
                f[c] = np.r_[f[c], np.zeros(k)]
        f["pc"] = np.r_[np.zeros(n_old), np.ones(k)]
        if slots:                                  # V2.1: fixed ranks, best proposal first
            slot = list(slots[:k])
            if k and cfg.pc_promote and pre[0] >= cfg.pc_promote:
                slot[0] = 1                        # a very confident proposal leads
            f["pc_slot"] = np.r_[np.zeros(n_old, int), np.asarray(slot, int)]
        span = pre.max() - pre.min() if k else 0.0
        f["pc_prior"] = np.r_[np.zeros(n_old), (pre - pre.min()) / span if span > 0 else np.ones(k)]
    q = np.quantile(best_lib, [0.25, 0.5, 0.75]) if best_lib else np.zeros(3)
    log(f"[pubchem] {len(new_rows):,} new structures for {len(per_mol)}/{len(feats)} molecules "
        f"({n_rows:,} rows scanned, {n_gated} gated by a library match >= {cfg.pc_gate}; "
        f"best library match quartiles {q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f}; "
        f"{time.time() - t0:.0f}s)")
    return ext


def describe(folder, log=print):
    """Print the tier's arrays (name, dtype, length) and a few decoded rows."""
    folder = Path(folder)
    for p in sorted(folder.glob("*.npy")):
        a = np.load(p, mmap_mode="r")
        log(f"  {p.name:<28} {str(a.dtype):<10} {len(a):>14,}")
    t = PubChemTier(folder)
    for i in (0, t.n // 2, t.n - 1):
        log(f"  row {i:,}: mass {float(t.mass[i]):.4f}  {t.smiles(i)[:80]}")
    return t
