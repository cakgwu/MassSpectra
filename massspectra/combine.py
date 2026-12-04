"""Building-block recombination candidates (V1.6).

The Kaggle test compounds look like members of the same synthetic library as
`enveda-180` (amides, sulfonamides, ureas; median 330 Da; 36 % halogenated),
held out of training. Such libraries are made by joining building blocks:
an acid (or sulfonyl chloride) with an amine. A held-out compound is then
likely to share one building block with its closest relatives in training.

So, for each query molecule:

1. its analog neighbours (training structures whose spectra match best) are
   split at their amide / sulfonamide bonds into an acyl part and an amine part;
2. each part is kept, and the other part is swapped for any building block
   from the whole library whose mass makes the product hit the query's
   neutral mass within ppm_max;
3. the products become extra candidates (no spectra): the analog channel
   then scores them by Tanimoto similarity to the neighbours, as for any
   spectrum-less candidate.

Fragment table: every training structure of `cfg.enum_libs` cut once per
cuttable bond -> (acyl SMILES, amine SMILES, their masses). Built once with
RDKit (a few minutes, parallel) and cached as data/fragments_<lib>.parquet;
on Kaggle an attached copy is used if present, else it is built in the run.

Only fragments of structures that are in the current library count, so a
held-out benchmark molecule cannot be rebuilt from its own fragments unless
both building blocks also occur in other training compounds - as on Kaggle.

RDKit is needed for the table and for joining products (`_cut`, `_zip`);
without it the channel is skipped with a log line.
"""

import glob
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from .data import PROJECT_ROOT, primary_source

H_MASS = 1.00782503207          # 1H
LABEL = "[1*]"                  # dummy atom marking the cut, in stored SMILES
# Acyclic bonds that a library synthesis typically makes. Atom order in each
# pattern: the acyl-side atom first, the amine nitrogen last.
CUT_SMARTS = {
    "amide": "[CX3;!a](=[OX1])-!@[NX3;!a]",          # also ureas and carbamates
    "sulfonamide": "[SX4](=[OX1])(=[OX1])-!@[NX3;!a]",
}
FRAG_COLUMNS = ["inchikey14", "kind", "acyl", "amine", "m_acyl", "m_amine"]

_PATTERNS = None                # compiled SMARTS, per process
_ZIP_CACHE = {}                 # (acyl, amine) -> (smiles, ik14, formula) or None


def have_rdkit():
    try:
        import rdkit  # noqa: F401
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# RDKit parts (run in worker processes for the table)
# ---------------------------------------------------------------------------

def _patterns():
    global _PATTERNS
    if _PATTERNS is None:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        _PATTERNS = [(k, Chem.MolFromSmarts(v)) for k, v in CUT_SMARTS.items()]
    return _PATTERNS


def _frag_mass(frag):
    """Monoisotopic mass of a fragment, dummy atoms excluded (H counts kept)."""
    from rdkit import Chem
    pt = Chem.GetPeriodicTable()
    m = 0.0
    for a in frag.GetAtoms():
        z = a.GetAtomicNum()
        if z == 0:
            continue
        m += pt.GetMostCommonIsotopeMass(z) + a.GetTotalNumHs() * H_MASS
    return m


def _cut(smiles):
    """All single cuts of one structure: [(kind, acyl, amine, m_acyl, m_amine), ...].

    Cutting a bond and adding a dummy on each side keeps every atom and H, so
    the two fragment masses add up to the molecule's mass exactly.
    """
    from rdkit import Chem
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        return []
    if mol is None:
        return []
    out, seen = [], set()
    for kind, patt in _patterns():
        for match in mol.GetSubstructMatches(patt):
            a, n = match[0], match[-1]
            bond = mol.GetBondBetweenAtoms(a, n)
            if bond is None or bond.GetIdx() in seen:
                continue
            seen.add(bond.GetIdx())
            try:
                fm = Chem.FragmentOnBonds(mol, [bond.GetIdx()], addDummies=True,
                                          dummyLabels=[(1, 1)])
                mapping = []
                frags = Chem.GetMolFrags(fm, asMols=True, fragsMolAtomMapping=mapping)
                if len(frags) != 2:
                    continue
                ia = 0 if a in mapping[0] else 1
                acyl, amine = frags[ia], frags[1 - ia]
                out.append((kind, Chem.MolToSmiles(acyl), Chem.MolToSmiles(amine),
                            _frag_mass(acyl), _frag_mass(amine)))
            except Exception:
                continue
    return out


def _zip(acyl, amine):
    """Join an acyl and an amine fragment -> (SMILES, InChIKey14, formula) or None."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    try:
        a = Chem.MolFromSmiles(acyl.replace(LABEL, "[*:1]"))
        b = Chem.MolFromSmiles(amine.replace(LABEL, "[*:1]"))
        if a is None or b is None:
            return None
        p = Chem.molzip(a, b)
        Chem.SanitizeMol(p)
        ik = Chem.MolToInchiKey(p)
        if not ik:
            return None
        return Chem.MolToSmiles(p), ik[:14], rdMolDescriptors.CalcMolFormula(p)
    except Exception:
        return None


def product(acyl, amine):
    """Cached _zip (the same pair recurs across molecules and validation modes)."""
    key = (acyl, amine)
    if key not in _ZIP_CACHE:
        _ZIP_CACHE[key] = _zip(acyl, amine)
    return _ZIP_CACHE[key]


# ---------------------------------------------------------------------------
# Fragment table
# ---------------------------------------------------------------------------

def build_fragment_table(train_source, libs=("enveda-180",), workers=0, log=print):
    """Cut every structure of the given training libraries (RDKit, parallel)."""
    t0 = time.time()
    meta = primary_source(train_source).read(["inchikey14", "normalized_smiles", "ingest_lib"])
    meta = meta[meta["ingest_lib"].isin(set(libs))].drop_duplicates("inchikey14")
    smi = meta["normalized_smiles"].tolist()
    log(f"[combine] cutting {len(smi):,} structures of {', '.join(libs)} ...")
    workers = workers or max(1, (os.cpu_count() or 2))
    if workers > 1:
        with Pool(workers) as pool:
            cuts = pool.map(_cut, smi, chunksize=500)
    else:
        cuts = [_cut(s) for s in smi]
    rows = [(k,) + c for k, cs in zip(meta["inchikey14"], cuts) for c in cs]
    t = pd.DataFrame(rows, columns=FRAG_COLUMNS)
    n_cut = t["inchikey14"].nunique()
    log(f"[combine] {len(t):,} cuts from {n_cut:,} structures "
        f"({n_cut / max(1, len(smi)):.0%} cuttable); {t['acyl'].nunique():,} acyl and "
        f"{t['amine'].nunique():,} amine building blocks ({time.time() - t0:.0f}s)")
    return t


def find_fragment_table(libs, data_dir=None):
    """Path of a cached table for these libraries, or None."""
    name = f"fragments_{'+'.join(libs)}.parquet"
    for folder in [data_dir, PROJECT_ROOT / "data", PROJECT_ROOT]:
        if folder and (Path(folder) / name).exists():
            return Path(folder) / name
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    return Path(hits[0]) if hits else None


_TABLES = {}


def load_fragment_table(train_source, cfg, data_dir=None, log=print):
    """Cached table for cfg.enum_libs: memory, then disk, else built (and saved)."""
    libs = tuple(x.strip() for x in cfg.enum_libs.split(",") if x.strip())
    if libs in _TABLES:
        return _TABLES[libs]
    path = find_fragment_table(libs, data_dir)
    if path is not None:
        t = pd.read_parquet(path)
        log(f"[combine] fragment table {path} ({len(t):,} cuts)")
    else:
        if not have_rdkit():
            log("[combine] no RDKit and no fragment table - recombination skipped")
            return None
        t = build_fragment_table(train_source, libs, cfg.enum_workers, log=log)
        out = PROJECT_ROOT / "data" / f"fragments_{'+'.join(libs)}.parquet"
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            t.to_parquet(out, index=False)
            log(f"[combine] saved {out}")
        except OSError as e:
            log(f"[combine] could not save the table ({e})")
    _TABLES[libs] = t
    return t


# ---------------------------------------------------------------------------
# Recombination
# ---------------------------------------------------------------------------

class Combiner:
    """Building blocks (mass-sorted) and each structure's cuts, for fast proposals."""

    def __init__(self, table, allowed=None):
        t = table if allowed is None else table[table["inchikey14"].isin(allowed)]
        t = t.reset_index(drop=True)
        # Building blocks: mass and popularity (number of structures using it)
        acyl = t.groupby("acyl").agg(m=("m_acyl", "first"), n=("inchikey14", "nunique"))
        amine = t.groupby("amine").agg(m=("m_amine", "first"), n=("inchikey14", "nunique"))
        acyl = acyl.sort_values("m", kind="mergesort")
        amine = amine.sort_values("m", kind="mergesort")
        self.acyl_smi = acyl.index.to_numpy()
        self.acyl_m = acyl["m"].to_numpy(float)
        self.acyl_n = acyl["n"].to_numpy(float)
        self.amine_smi = amine.index.to_numpy()
        self.amine_m = amine["m"].to_numpy(float)
        self.amine_n = amine["n"].to_numpy(float)
        a = pd.Index(self.acyl_smi).get_indexer(t["acyl"])
        b = pd.Index(self.amine_smi).get_indexer(t["amine"])
        # Each structure's cuts as (acyl id, amine id), grouped by InChIKey14
        order = np.argsort(t["inchikey14"].to_numpy(), kind="mergesort")
        keys = t["inchikey14"].to_numpy()[order]
        self._ab = np.c_[a[order], b[order]]
        if len(keys):
            change = np.flatnonzero(keys[1:] != keys[:-1]) + 1
            starts = np.r_[0, change]
            self._keys = pd.Index(keys[starts])
            self._starts, self._ends = starts, np.r_[change, len(keys)]
        else:
            self._keys = pd.Index([])
            self._starts = self._ends = np.zeros(0, int)

    @property
    def n_blocks(self):
        return len(self.acyl_smi), len(self.amine_smi)

    def cuts_of(self, key):
        j = self._keys.get_indexer([key])[0]
        return self._ab[self._starts[j]:self._ends[j]] if j >= 0 else self._ab[:0]

    def propose(self, neigh_keys, neigh_scores, mass, tol, power=3.0, limit=None):
        """Building-block pairs whose product has `mass` (± tol Da).

        For each cut of each neighbour, keep one side and swap the other for
        every block that fits the mass. Pair weight = sum over the neighbours
        that propose it of (match score ** power) * log(1 + block popularity).
        Returns [(acyl id, amine id, weight)], heaviest first.
        """
        w = {}
        for key, sc in zip(neigh_keys, neigh_scores):
            w0 = max(float(sc), 0.0) ** power
            if w0 <= 0:
                continue
            for a, b in self.cuts_of(key):
                t = mass - self.acyl_m[a]                     # keep acyl, swap amine
                lo = np.searchsorted(self.amine_m, t - tol, "left")
                hi = np.searchsorted(self.amine_m, t + tol, "right")
                for b2 in range(lo, hi):
                    w[(a, b2)] = w.get((a, b2), 0.0) + w0 * np.log1p(self.amine_n[b2])
                t = mass - self.amine_m[b]                    # keep amine, swap acyl
                lo = np.searchsorted(self.acyl_m, t - tol, "left")
                hi = np.searchsorted(self.acyl_m, t + tol, "right")
                for a2 in range(lo, hi):
                    w[(a2, b)] = w.get((a2, b), 0.0) + w0 * np.log1p(self.acyl_n[a2])
        out = sorted(((a, b, v) for (a, b), v in w.items()), key=lambda x: -x[2])
        return out[:limit] if limit else out


def get_combiner(train_source, lib, cfg, data_dir=None, log=print):
    """Combiner over the fragments of structures that are in `lib` (training rows)."""
    table = load_fragment_table(train_source, cfg, data_dir, log=log)
    if table is None or not len(table):
        return None
    allowed = set(lib.ik14[~lib.is_external])
    comb = Combiner(table, allowed)
    na, nb = comb.n_blocks
    log(f"[combine] {na:,} acyl x {nb:,} amine building blocks available")
    return comb


def add_enumerated(lib, feats, neigh, masses, comb, cfg, log=print):
    """Append recombined products to each molecule's candidates.

    Returns the extended Library (old positions unchanged, products appended).
    Products already in the library are skipped (they are candidates anyway).
    Each molecule's features gain `enum` (1 for products) and `enum_prior`
    (pair weight scaled to 1 per molecule) for the w_enum / w_enum_prior terms.
    """
    t0 = time.time()
    new_rows, per_mol = {}, {}
    n_tried = 0
    for mol, f in feats.items():
        m = float(masses.get(mol, np.nan))
        n_idx, n_sc = neigh.get(mol, (np.zeros(0, int), np.zeros(0)))
        if not np.isfinite(m) or not len(n_idx):
            continue
        k = cfg.enum_neighbors
        props = comb.propose(lib.ik14[n_idx[:k]], n_sc[:k], m, m * cfg.ppm_max * 1e-6,
                             cfg.analog_power, limit=cfg.enum_max * 3)
        got, seen = [], set()
        for a, b, w in props:
            n_tried += 1
            r = product(comb.acyl_smi[a], comb.amine_smi[b])
            if r is None:
                continue
            smi, ik, formula = r
            if ik in seen or ik in lib.key_index:
                continue
            seen.add(ik)
            pm = comb.acyl_m[a] + comb.amine_m[b]
            new_rows.setdefault(ik, {"inchikey14": ik, "normalized_smiles": smi,
                                     "molecular_formula": formula, "mass": pm})
            got.append((ik, w, abs(pm - m) / m * 1e6))
            if len(got) >= cfg.enum_max:
                break
        if got:
            per_mol[mol] = got
    if not new_rows:
        log(f"[combine] no new products ({n_tried:,} pairs tried)")
        return lib
    ext = lib.appended(pd.DataFrame(list(new_rows.values())))
    for mol, f in feats.items():
        n_old = len(f["idx"])
        got = per_mol.get(mol, [])
        pos = ext.key_index.get_indexer([g[0] for g in got]).astype(np.int64)
        w = np.array([g[1] for g in got], float)
        f["idx"] = np.r_[f["idx"].astype(np.int64), pos]
        f["ppm"] = np.r_[f["ppm"], [g[2] for g in got]]
        for key in ("direct_cos", "direct_ent", "analog"):
            f[key] = np.r_[f[key], np.zeros(len(got))]
        f["has_spec"] = np.r_[f["has_spec"], np.zeros(len(got), bool)]
        f["enum"] = np.r_[np.zeros(n_old), np.ones(len(got))]
        f["enum_prior"] = np.r_[np.zeros(n_old), w / w.max() if len(w) else w]
    n_mol = len(per_mol)
    log(f"[combine] {len(new_rows):,} new products for {n_mol}/{len(feats)} molecules "
        f"(median {np.median([len(v) for v in per_mol.values()]):.0f} each; "
        f"{n_tried:,} pairs tried, {time.time() - t0:.0f}s)")
    return ext
