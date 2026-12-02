"""Candidate structure pool (one row per InChIKey14) and mass retrieval."""

import numpy as np
import pandas as pd

from .chem import formula_mass
from .data import STRUCTURE_COLUMNS


class Library:
    def __init__(self, structures):
        s = structures.sort_values("mass", kind="mergesort").reset_index(drop=True)
        self.structures = s
        self.masses = s["mass"].to_numpy()
        self.ik14 = s["inchikey14"].to_numpy()
        self.smiles = s["normalized_smiles"].to_numpy()
        self.n_spectra = s["n_spectra"].to_numpy()
        self.key_index = pd.Index(self.ik14)

    @classmethod
    def build(cls, train_source, exclude_spectrum_ids=None, log=print):
        meta = train_source.read(STRUCTURE_COLUMNS)
        log(f"[library] {len(meta):,} training spectra")
        if exclude_spectrum_ids is not None and len(exclude_spectrum_ids):
            excl = meta["spectrum_id"].isin(set(exclude_spectrum_ids))
        else:
            excl = pd.Series(False, index=meta.index)
        meta["_usable"] = ~excl.to_numpy()
        g = meta.groupby("inchikey14", sort=False)
        s = pd.DataFrame({
            "normalized_smiles": g["normalized_smiles"].first(),
            "molecular_formula": g["molecular_formula"].first(),
            "n_spectra": g["_usable"].sum().astype(int),
        }).reset_index()
        uniq = s["molecular_formula"].dropna().unique()
        fm = {f: formula_mass(f) for f in uniq}
        s["mass"] = s["molecular_formula"].map(fm).astype(float)
        bad = s["mass"].isna().sum()
        s = s[s["mass"].notna()]
        log(f"[library] {len(s):,} unique structures (InChIKey14); {bad:,} skipped (formula)")
        return cls(s)

    def candidates(self, mass, cfg):
        """Indices of structures near `mass`, plus their absolute ppm error.

        Everything inside cfg.ppm_max (capped at cfg.max_candidates,
        nearest first, ties broken by library spectrum count). If fewer than
        top_k are found, the nearest structures outside the window fill up.
        """
        if not np.isfinite(mass):
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        tol = mass * cfg.ppm_max * 1e-6
        lo = np.searchsorted(self.masses, mass - tol, "left")
        hi = np.searchsorted(self.masses, mass + tol, "right")
        idx = np.arange(lo, hi)
        if len(idx) < cfg.top_k:
            extra = max(cfg.top_k * 2, 50)
            lo2, hi2 = max(0, lo - extra), min(len(self.masses), hi + extra)
            idx = np.arange(lo2, hi2)
        ppm = np.abs(self.masses[idx] - mass) / mass * 1e6
        order = np.lexsort((-self.n_spectra[idx], np.round(ppm, 2)))
        idx, ppm = idx[order], ppm[order]
        return idx[: cfg.max_candidates], ppm[: cfg.max_candidates]
