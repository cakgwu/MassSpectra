"""Candidate structure pool and precursor-mass retrieval.

The pool has one row per InChIKey14 (2D skeleton; stereochemistry ignored,
as in the competition metric). Rows come from two places:

* training structures - mass from `molecular_formula`; `n_spectra` counts
  their (non-excluded) training spectra;
* an optional external pool (e.g. COCONUT) - structures with no spectra
  (`n_spectra = 0`, `is_external = True`), so class-2 molecules can be named.

Rows are sorted by mass, so a mass window is two binary searches.
"""

import numpy as np
import pandas as pd

from .chem import formula_mass
from .data import PRIOR_COLUMNS, STRUCTURE_COLUMNS


class Library:
    """Mass-sorted structure pool with parallel numpy arrays for fast lookup."""

    def __init__(self, structures):
        # mergesort is stable: equal masses keep their input order (reproducible ranks)
        s = structures.sort_values("mass", kind="mergesort").reset_index(drop=True)
        self.structures = s
        self.masses = s["mass"].to_numpy()                 # sorted neutral masses (Da)
        self.ik14 = s["inchikey14"].to_numpy()             # structure key per position
        self.smiles = s["normalized_smiles"].to_numpy()    # SMILES written to the submission
        self.n_spectra = s["n_spectra"].to_numpy()         # usable library spectra per structure
        self.is_external = (s["is_external"].to_numpy() if "is_external" in s
                            else np.zeros(len(s), bool))
        self.key_index = pd.Index(self.ik14)               # InChIKey14 -> position lookups
        self.is_enum = np.zeros(len(s), bool)              # generated structures (V1.6, V1.8)
        self.is_pc = np.zeros(len(s), bool)                # PubChem-tier structures (V1.9)
        # Notability priors (V1.7): databases holding the structure, literature counts
        for c in PRIOR_COLUMNS:
            setattr(self, c, s[c].to_numpy(float) if c in s else np.zeros(len(s)))
        self.max_db = float(self.n_db.max()) if len(s) else 0.0

    def appended(self, products, kind="enum"):
        """New Library = this one + spectrum-less products appended at the end (V1.6).

        Existing positions are unchanged, so per-molecule candidate indices stay
        valid. The appended rows are not mass-sorted: use the result for scoring
        only, never for candidates().
        """
        p = products.assign(n_spectra=0, is_external=True)
        new = object.__new__(Library)
        new.structures = pd.concat([self.structures, p], ignore_index=True)
        new.masses = np.r_[self.masses, p["mass"].to_numpy(float)]
        new.ik14 = np.r_[self.ik14, p["inchikey14"].to_numpy()]
        new.smiles = np.r_[self.smiles, p["normalized_smiles"].to_numpy()]
        new.n_spectra = np.r_[self.n_spectra, np.zeros(len(p), self.n_spectra.dtype)]
        new.is_external = np.r_[self.is_external, np.ones(len(p), bool)]
        new.is_enum = np.r_[self.is_enum, np.full(len(p), kind == "enum")]
        new.is_pc = np.r_[getattr(self, "is_pc", np.zeros(len(self.ik14), bool)),
                          np.full(len(p), kind == "pubchem")]
        for c in PRIOR_COLUMNS:
            setattr(new, c, np.r_[getattr(self, c), np.zeros(len(p))])
        new.max_db = self.max_db
        new.key_index = pd.Index(new.ik14)
        return new

    @classmethod
    def build(cls, train_source, exclude_spectrum_ids=None, external=None, drop_ik14=None,
              log=print):
        """Build the pool from training structures (+ an optional external pool).

        exclude_spectrum_ids: spectra that must not count towards n_spectra
                              (validation hold-outs).
        external:  DataFrame (inchikey14, normalized_smiles, molecular_formula, mass);
                   structures not already in training join with n_spectra = 0.
        drop_ik14: training structures removed from the pool. They come back only if
                   the external pool also holds them ('novel' validation mode).
        """
        meta = train_source.read(STRUCTURE_COLUMNS + ["spectral_source"])
        if "spectral_source" in meta:                  # V1.5: train + external spectra
            is_ext = (meta["spectral_source"] != "train").to_numpy()
            log(f"[library] {int((~is_ext).sum()):,} training spectra + "
                f"{int(is_ext.sum()):,} external spectra")
        else:
            is_ext = np.zeros(len(meta), bool)
            log(f"[library] {len(meta):,} training spectra")

        # Mark which spectra may count (validation removes held-out spectra).
        if exclude_spectrum_ids is not None and len(exclude_spectrum_ids):
            excl = meta["spectrum_id"].isin(set(exclude_spectrum_ids))
        else:
            excl = pd.Series(False, index=meta.index)
        meta["_usable"] = ~excl.to_numpy()
        meta["_ext_usable"] = meta["_usable"] & is_ext

        # Collapse spectra to one row per structure.
        g = meta.groupby("inchikey14", sort=False)
        s = pd.DataFrame({
            "normalized_smiles": g["normalized_smiles"].first(),
            "molecular_formula": g["molecular_formula"].first(),
            "n_spectra": g["_usable"].sum().astype(int),
            "_n_ext": g["_ext_usable"].sum().astype(int),
        }).reset_index()

        # Monoisotopic mass per unique formula (far fewer formulas than structures).
        uniq = s["molecular_formula"].dropna().unique()
        fm = {f: formula_mass(f) for f in uniq}
        s["mass"] = s["molecular_formula"].map(fm).astype(float)
        bad = s["mass"].isna().sum()
        s = s[s["mass"].notna()]
        s["is_external"] = False
        log(f"[library] {len(s):,} unique structures (InChIKey14); {bad:,} skipped (formula)")

        # 'novel' validation: hide held-out training structures completely.
        # A held-out structure that also has external library spectra stays,
        # counting only those spectra: on Kaggle such a compound would be
        # found through the external library (V1.5).
        if drop_ik14:
            before = len(s)
            dropped = s["inchikey14"].isin(set(drop_ik14))
            back = dropped & (s["_n_ext"] > 0)
            s.loc[back, "n_spectra"] = s.loc[back, "_n_ext"]
            s = s[~dropped | back]
            log(f"[library] dropped {before - len(s):,} held-out training structures"
                + (f"; {int(back.sum()):,} kept through external spectra" if back.any() else ""))
        s = s.drop(columns=["_n_ext"])

        # Append external structures not already present (training rows win).
        if external is not None and len(external):
            ext = external[["inchikey14", "normalized_smiles", "molecular_formula", "mass"]]
            ext = ext[~ext["inchikey14"].isin(set(s["inchikey14"]))].drop_duplicates("inchikey14")
            ext = ext.assign(n_spectra=0, is_external=True)
            s = pd.concat([s, ext], ignore_index=True)
            log(f"[library] + {len(ext):,} external structures -> {len(s):,} candidates")
            # Priors for every row, training structures included (V1.7)
            e = external.drop_duplicates("inchikey14").set_index("inchikey14")
            for c in PRIOR_COLUMNS:
                if c in e:
                    s[c] = s["inchikey14"].map(e[c]).fillna(0).astype(float)
        return cls(s)

    def candidates(self, mass, cfg):
        """Return (positions, abs_ppm_error) of structures near `mass`.

        Everything inside cfg.ppm_max is taken, nearest first; ties (isomers
        share a mass) are broken by library spectrum count. The list is capped
        at cfg.max_candidates. If fewer than top_k fall inside the window, the
        nearest structures outside it fill up so every molecule gets guesses.
        """
        if not np.isfinite(mass):
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        tol = mass * cfg.ppm_max * 1e-6                       # window half-width in Da
        lo = np.searchsorted(self.masses, mass - tol, "left")
        hi = np.searchsorted(self.masses, mass + tol, "right")
        idx = np.arange(lo, hi)
        if len(idx) < cfg.top_k:                              # sparse mass region: widen
            extra = max(cfg.top_k * 2, 50)
            lo2, hi2 = max(0, lo - extra), min(len(self.masses), hi + extra)
            idx = np.arange(lo2, hi2)
        ppm = np.abs(self.masses[idx] - mass) / mass * 1e6
        # primary key: ppm (rounded so isomers tie); secondary: more spectra first
        order = np.lexsort((-self.n_spectra[idx], np.round(ppm, 2)))
        idx, ppm = idx[order], ppm[order]
        return idx[: cfg.max_candidates], ppm[: cfg.max_candidates]
