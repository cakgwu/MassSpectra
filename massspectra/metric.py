"""MRR@25 as used by the competition.

Correct = same InChIKey14 after RDKit tautomer canonicalisation.
Training structures already carry inchikey14, so local validation
compares those directly. smiles_to_ik14 is provided for RDKit users.
"""

import numpy as np


def mrr_at_k(pred, truth, k=25):
    """pred: {molecule_id: [ik14, ...]}, truth: {molecule_id: ik14}."""
    rr, ranks = [], []
    for mol, true_key in truth.items():
        guesses = pred.get(mol, [])[:k]
        rank = 0
        seen = set()
        pos = 0
        for g in guesses:
            if g in seen:          # duplicate keys do not consume a rank
                continue
            seen.add(g)
            pos += 1
            if g == true_key:
                rank = pos
                break
        ranks.append(rank)
        rr.append(1.0 / rank if rank else 0.0)
    ranks = np.array(ranks)
    return {
        "mrr@25": float(np.mean(rr)) if rr else 0.0,
        "top1": float(np.mean(ranks == 1)) if len(ranks) else 0.0,
        "top5": float(np.mean((ranks >= 1) & (ranks <= 5))) if len(ranks) else 0.0,
        "hit@25": float(np.mean(ranks >= 1)) if len(ranks) else 0.0,
        "n": int(len(ranks)),
    }


def smiles_to_ik14(smiles):
    """Competition key for a SMILES string (needs RDKit; None on failure)."""
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.MolStandardize import rdMolStandardize
    except ImportError as e:
        raise ImportError("RDKit is required for smiles_to_ik14") from e
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
        return Chem.MolToInchiKey(mol)[:14]
    except Exception:
        return None
