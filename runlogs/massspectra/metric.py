"""MRR@25, the competition metric, plus the competition's structure key.

A guess is correct when its InChIKey14 (first block of the InChIKey: 2D
connectivity, stereochemistry ignored) matches the answer's, after RDKit
tautomer canonicalisation. Training structures already carry `inchikey14`,
so local validation compares those keys directly. smiles_to_ik14() is
provided for computing the key from a SMILES string with RDKit.
"""

import numpy as np


def mrr_at_k(pred, truth, k=25):
    """Mean reciprocal rank of the first correct guess within the top k.

    pred:  {molecule_id: [ik14, ...]} ranked guesses, best first.
    truth: {molecule_id: ik14} answers.
    Returns mrr@25 plus top-1 / top-5 / hit@25 rates and the molecule count.
    """
    rr, ranks = [], []
    for mol, true_key in truth.items():
        guesses = pred.get(mol, [])[:k]
        rank = 0                   # 0 = not found in the top k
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
    """Competition key for a SMILES string: tautomer-canonical InChIKey14.

    Needs RDKit (the metric pins 2026.03.3). Returns None if the SMILES cannot
    be parsed or canonicalised.
    """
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
