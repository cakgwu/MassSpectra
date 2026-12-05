"""CandidateGenerator: new structures from known relatives (V1.8).

About 59 % of the hidden test compounds appear to be in no database. New
natural products are mostly known ones with a small change made by the
plant: a sugar, a methyl, a hydroxyl or an acyl group added, or one of them
missing. This module proposes such structures.

For each query molecule:

1. Relatives: its analog neighbours (training structures whose spectra match
   best), as found by the analog channel.
2. Removals: each relative also gives "parents" with one group taken off
   (a sugar, an ester acyl group, an O-/N-methyl, an aromatic hydroxyl, a
   sulfate), so a relative that carries a group the query lacks still helps.
3. Additions: for each relative and parent, the mass gap to the query's
   neutral mass is matched (± ppm_max) against sums of up to `mod_depth`
   additions from ADDITIONS. Each matching sequence is applied at every
   suitable site, giving positional variants.
4. The products (new InChIKey14s only) join the molecule's candidates without
   spectra, like the V1.6 recombination products, and are scored by the
   analog channel plus w_mod / w_mod_prior.

The score needs the exact connectivity, so positional variants compete with
each other; the true structure lands in the top 25 more often than first.

RDKit is required (product building, InChIKeys); without it the generator
is skipped with a log line.
"""

import itertools
import time

import numpy as np
import pandas as pd

from .chem import formula_mass

# Additions: name -> (delta formula, site SMARTS (site atom first), substituent SMILES).
# The substituent's [*:1] bonds to the site atom, which gives up one H; so the
# mass change is the substituent minus one H, written here as a formula.
OH_SITE = "[OX2H1;!$(O-[#6]=O);!$(O-[S,P])]"          # alcohol or phenol OH, not acid
NH_SITE = "[NX3;H1,H2;!$(N-[#6,#16]=O);!$(N-a)]"       # aliphatic amine NH
CH_SITE = "[cH1]"                                     # aromatic CH
ADDITIONS = {
    "hexose": ("C6H10O5", OH_SITE, "[*:1]C1OC(CO)C(O)C(O)C1O"),
    "C-hexose": ("C6H10O5", CH_SITE, "[*:1]C1OC(CO)C(O)C(O)C1O"),
    "deoxyhexose": ("C6H10O4", OH_SITE, "[*:1]C1OC(C)C(O)C(O)C1O"),
    "pentose": ("C5H8O4", OH_SITE, "[*:1]C1OCC(O)C(O)C1O"),
    "glucuronide": ("C6H8O6", OH_SITE, "[*:1]C1OC(C(=O)O)C(O)C(O)C1O"),
    "O-methyl": ("CH2", OH_SITE, "[*:1]C"),
    "N-methyl": ("CH2", NH_SITE, "[*:1]C"),
    "hydroxyl": ("O", CH_SITE, "[*:1]O"),
    "acetyl": ("C2H2O", OH_SITE, "[*:1]C(C)=O"),
    "malonyl": ("C3H2O3", OH_SITE, "[*:1]C(=O)CC(=O)O"),
    "coumaroyl": ("C9H6O2", OH_SITE, "[*:1]C(=O)C=Cc1ccc(O)cc1"),
    "caffeoyl": ("C9H6O3", OH_SITE, "[*:1]C(=O)C=Cc1ccc(O)c(O)c1"),
    "feruloyl": ("C10H8O3", OH_SITE, "[*:1]C(=O)C=Cc1ccc(O)c(OC)c1"),
    "galloyl": ("C7H4O4", OH_SITE, "[*:1]C(=O)c1cc(O)c(O)c(O)c1"),
    "sulfate": ("SO3", OH_SITE, "[*:1]S(=O)(=O)O"),
    "prenyl": ("C5H8", CH_SITE, "[*:1]CC=C(C)C"),
}
# Removals: name -> bond SMARTS (kept atom first, removed side second). The
# bond is cut and the kept side gets an H; the removed side must pass `check`.
REMOVALS = {
    "glycoside": "[OX2;!R;$(O[#6])]-[CR1;$(C@[OR1])]",          # O-glycosidic bond
    "C-glycoside": "[c]-[CR1;$(C@[OR1])]",
    "ester": "[OX2;!R;$(O[#6])]-[CX3;!R](=[OX1])[#6]",          # acyl ester
    "O-methyl": "[OX2;$(O[#6])]-[CH3]",
    "N-methyl": "[NX3]-[CH3]",
    "hydroxyl": "[c]-[OX2H1]",
    "sulfate": "[OX2]-[SX4](=[OX1])(=[OX1])[OX2H1]",
}
REMOVED_MAX_MASS = {"glycoside": 340.0, "C-glycoside": 340.0, "ester": 250.0}
H_MASS = 1.00782503207

_RD = None                     # compiled patterns and substituent mols (per process)


def have_rdkit():
    try:
        import rdkit  # noqa: F401
        return True
    except ImportError:
        return False


def add_deltas():
    """{addition name: monoisotopic mass change}."""
    return {k: formula_mass(v[0]) for k, v in ADDITIONS.items()}


def sequences(names, depth):
    """Addition sequences of length 1..depth (unordered, repeats allowed) with mass sums."""
    d = add_deltas()
    out = []
    for n in range(1, depth + 1):
        for seq in itertools.combinations_with_replacement(sorted(names), n):
            out.append((seq, sum(d[s] for s in seq)))
    out.sort(key=lambda x: x[1])
    return out


# ---------------------------------------------------------------------------
# RDKit operations
# ---------------------------------------------------------------------------

def _rd():
    global _RD
    if _RD is None:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        _RD = {
            "add": {k: (Chem.MolFromSmarts(v[1]), Chem.MolFromSmiles(v[2]))
                    for k, v in ADDITIONS.items()},
            "remove": {k: Chem.MolFromSmarts(v) for k, v in REMOVALS.items()},
        }
    return _RD


def _attach(mol, i, sub):
    """mol with substituent `sub` ([*:1]...) bonded to atom i (which loses one H)."""
    from rdkit import Chem
    rw = Chem.RWMol(mol)
    a = rw.GetAtomWithIdx(i)
    if a.GetNumExplicitHs() > 0:
        a.SetNumExplicitHs(a.GetNumExplicitHs() - 1)
    d = rw.AddAtom(Chem.Atom(0))
    rw.GetAtomWithIdx(d).SetAtomMapNum(1)
    rw.AddBond(i, d, Chem.BondType.SINGLE)
    p = Chem.molzip(rw.GetMol(), sub)
    Chem.SanitizeMol(p)
    return p


def _cleave(mol, keep, drop, max_removed=None):
    """Cut the keep-drop bond; return the kept side (capped with H) or None."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    b = mol.GetBondBetweenAtoms(keep, drop)
    if b is None or b.IsInRing():
        return None
    fm = Chem.FragmentOnBonds(mol, [b.GetIdx()], addDummies=False)
    mapping = []
    frags = Chem.GetMolFrags(fm, asMols=True, sanitizeFrags=False, fragsMolAtomMapping=mapping)
    kept = removed = None
    for fr, mp in zip(frags, mapping):
        if keep in mp:
            kept = (fr, mp.index(keep))
        elif drop in mp:
            removed = fr
    if kept is None or removed is None:
        return None
    if max_removed is not None:
        Chem.SanitizeMol(removed)
        if rdMolDescriptors.CalcExactMolWt(removed) > max_removed + 2:
            return None
    rw = Chem.RWMol(kept[0])
    a = rw.GetAtomWithIdx(kept[1])
    a.SetNoImplicit(False)                    # take back the H the bond replaced
    a.SetNumRadicalElectrons(0)
    p = rw.GetMol()
    Chem.SanitizeMol(p)
    return p


def removal_products(mol):
    """[(name, product mol)] with one group removed, each distinct site once."""
    out = []
    for name, patt in _rd()["remove"].items():
        seen = set()
        for m in mol.GetSubstructMatches(patt):
            if (m[0], m[1]) in seen:
                continue
            seen.add((m[0], m[1]))
            try:
                p = _cleave(mol, m[0], m[1], REMOVED_MAX_MASS.get(name))
            except Exception:
                p = None
            if p is not None:
                out.append((name, p))
    return out


def apply_sequence(mol, seq, cap=60):
    """All products of adding the groups in `seq` (one after another, every site)."""
    from rdkit import Chem
    rd = _rd()["add"]
    level = [mol]
    for name in seq:
        patt, sub = rd[name]
        nxt, seen = [], set()
        for m0 in level:
            sites = sorted({mt[0] for mt in m0.GetSubstructMatches(patt)})
            for i in sites:
                try:
                    p = _attach(m0, i, sub)
                except Exception:
                    continue
                key = Chem.MolToSmiles(p)
                if key not in seen:
                    seen.add(key)
                    nxt.append(p)
                if len(nxt) >= cap:
                    break
            if len(nxt) >= cap:
                break
        level = nxt
        if not level:
            break
    return level


def _describe(mol):
    """(SMILES, InChIKey14, formula, mass) of a product, or None."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    try:
        ik = Chem.MolToInchiKey(mol)
        if not ik:
            return None
        return (Chem.MolToSmiles(mol), ik[:14], rdMolDescriptors.CalcMolFormula(mol),
                rdMolDescriptors.CalcExactMolWt(mol))
    except Exception:
        return None


def generate(smiles, target_mass, tol, depth=2, names=None, cap=60, seqs=None):
    """Structures at `target_mass` (± tol Da) one modification set away from `smiles`.

    Returns [(SMILES, InChIKey14, formula, mass, steps, route)], route naming
    the removal and additions used.
    """
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    seqs = seqs or sequences(names or list(ADDITIONS), depth)
    masses = np.array([s[1] for s in seqs])
    bases = [("", mol)] + removal_products(mol)
    out, seen = [], set()
    for rname, base in bases:
        d = _describe(base)
        if d is None:
            continue
        gap = target_mass - d[3]
        if rname and abs(gap) <= tol:                           # the removal alone fits
            if d[1] not in seen:
                seen.add(d[1])
                out.append(d + (1, f"-{rname}"))
        lo, hi = np.searchsorted(masses, gap - tol), np.searchsorted(masses, gap + tol, "right")
        for seq, _ in seqs[lo:hi]:
            for p in apply_sequence(base, seq, cap):
                r = _describe(p)
                if r is None or r[1] in seen or abs(r[3] - target_mass) > tol:
                    continue
                seen.add(r[1])
                route = ("-" + rname + " " if rname else "") + " ".join("+" + s for s in seq)
                out.append(r + (len(seq) + (1 if rname else 0), route))
    return out


# ---------------------------------------------------------------------------
# Pipeline step
# ---------------------------------------------------------------------------

def add_modified(lib, feats, neigh, masses, cfg, log=print):
    """Append generated structures to each molecule's candidates.

    Returns the extended Library (old positions unchanged). Each molecule's
    features gain `mod` (1 for generated) and `mod_prior` (neighbour match **
    analog_power x mod_step_decay ** (steps - 1), scaled to 1 per molecule);
    other optional per-candidate arrays are padded with zeros.
    """
    if not have_rdkit():
        log("[generate] no RDKit - candidate generator skipped")
        return lib
    t0 = time.time()
    names = [x.strip() for x in cfg.mod_ops.split(",") if x.strip()] or list(ADDITIONS)
    seqs = sequences(names, cfg.mod_depth)
    new_rows, per_mol, n_rel = {}, {}, 0
    cache = {}
    for mol, f in feats.items():
        m = float(masses.get(mol, np.nan))
        n_idx, n_sc = neigh.get(mol, (np.zeros(0, int), np.zeros(0)))
        if not np.isfinite(m) or not len(n_idx):
            continue
        tol = m * cfg.ppm_max * 1e-6
        best = {}
        for pos, sc in zip(n_idx[:cfg.mod_neighbors], n_sc[:cfg.mod_neighbors]):
            w0 = max(float(sc), 0.0) ** cfg.analog_power
            if w0 <= 0:
                continue
            n_rel += 1
            key = (lib.smiles[pos], round(m, 4))
            if key not in cache:
                cache[key] = generate(lib.smiles[pos], m, tol, cfg.mod_depth, cap=cfg.mod_cap,
                                      seqs=seqs)
            for smi, ik, formula, pm, steps, route in cache[key]:
                if ik in lib.key_index:
                    continue
                w = w0 * cfg.mod_step_decay ** (steps - 1)
                if ik not in best or w > best[ik][1]:
                    best[ik] = ((smi, formula, pm), w)
        if not best:
            continue
        top = sorted(best.items(), key=lambda kv: -kv[1][1])[:cfg.mod_max]
        got = []
        for ik, ((smi, formula, pm), w) in top:
            new_rows.setdefault(ik, {"inchikey14": ik, "normalized_smiles": smi,
                                     "molecular_formula": formula, "mass": pm})
            got.append((ik, w, abs(pm - m) / m * 1e6))
        per_mol[mol] = got
    if not new_rows:
        log(f"[generate] no new structures ({n_rel} relatives, {time.time() - t0:.0f}s)")
        return lib
    ext = lib.appended(pd.DataFrame(list(new_rows.values())))
    for mol, f in feats.items():
        n_old = len(f["idx"])
        got = per_mol.get(mol, [])
        k = len(got)
        pos = ext.key_index.get_indexer([g[0] for g in got]).astype(np.int64)
        w = np.array([g[1] for g in got], float)
        f["idx"] = np.r_[f["idx"].astype(np.int64), pos]
        f["ppm"] = np.r_[f["ppm"], [g[2] for g in got]]
        for c in ("direct_cos", "direct_ent", "analog"):
            f[c] = np.r_[f[c], np.zeros(k)]
        f["has_spec"] = np.r_[f["has_spec"], np.zeros(k, bool)]
        for c in ("enum", "enum_prior"):                      # V1.6 arrays, if present
            if c in f:
                f[c] = np.r_[f[c], np.zeros(k)]
        f["mod"] = np.r_[np.zeros(n_old), np.ones(k)]
        f["mod_prior"] = np.r_[np.zeros(n_old), w / w.max() if k else w]
    log(f"[generate] {len(new_rows):,} new structures for {len(per_mol)}/{len(feats)} molecules "
        f"(median {np.median([len(v) for v in per_mol.values()]):.0f} each; "
        f"{n_rel} relatives, {time.time() - t0:.0f}s)")
    return ext
