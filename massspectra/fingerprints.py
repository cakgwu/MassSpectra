"""Structure fingerprints as boolean matrices, and Tanimoto similarity.

method 'rdkit'  : Morgan radius 2 (needs RDKit)
method 'ngram'  : hashed SMILES character n-grams (no dependencies; rougher)
method 'auto'   : rdkit if importable, else ngram
"""

import zlib

import numpy as np

_STRIP = str.maketrans("", "", "@/\\")


def have_rdkit():
    try:
        import rdkit  # noqa: F401
        return True
    except ImportError:
        return False


def resolve_method(method):
    if method == "auto":
        return "rdkit" if have_rdkit() else "ngram"
    return method


def _ngram_fp(smiles, bits, nmin=2, nmax=6):
    v = np.zeros(bits, dtype=bool)
    if not isinstance(smiles, str):
        return v
    s = smiles.translate(_STRIP)
    for n in range(nmin, nmax + 1):
        for i in range(len(s) - n + 1):
            v[zlib.crc32(s[i:i + n].encode()) % bits] = True
    return v


def _rdkit_fps(smiles_list, bits):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=bits)
    out = np.zeros((len(smiles_list), bits), dtype=bool)
    for i, s in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if mol is not None:
            out[i] = gen.GetFingerprintAsNumPy(mol).astype(bool)
    return out


def fingerprints(smiles_list, method="auto", bits=2048):
    method = resolve_method(method)
    smiles_list = list(smiles_list)
    if method == "rdkit":
        return _rdkit_fps(smiles_list, bits)
    out = np.zeros((len(smiles_list), bits), dtype=bool)
    for i, s in enumerate(smiles_list):
        out[i] = _ngram_fp(s, bits)
    return out


def tanimoto(A, B):
    """A (n, bits) bool, B (m, bits) bool -> (n, m) Tanimoto."""
    if len(A) == 0 or len(B) == 0:
        return np.zeros((len(A), len(B)), dtype=np.float32)
    a = A.astype(np.float32)
    b = B.astype(np.float32)
    inter = a @ b.T
    union = a.sum(1)[:, None] + b.sum(1)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)
