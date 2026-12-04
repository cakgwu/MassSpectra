"""Structure fingerprints (boolean matrices) and Tanimoto similarity.

Used by the analog channel to compare candidate structures with the
neighbour structures found by spectral search.

method 'rdkit' : Morgan fingerprint, radius 2 (ECFP4-like; needs RDKit)
method 'ngram' : hashed SMILES character n-grams (no dependencies; rougher,
                 a fallback so the Kaggle notebook still runs without RDKit)
method 'auto'  : 'rdkit' if RDKit imports, else 'ngram'
"""

import zlib

import numpy as np

# Stereo and bond-direction characters removed before n-gramming, so
# stereoisomers (same InChIKey14) get the same n-gram fingerprint.
_STRIP = str.maketrans("", "", "@/\\")


def have_rdkit():
    """True if RDKit can be imported."""
    try:
        import rdkit  # noqa: F401
        return True
    except ImportError:
        return False


def resolve_method(method):
    """Turn 'auto' into the concrete method used in this environment."""
    if method == "auto":
        return "rdkit" if have_rdkit() else "ngram"
    return method


def _ngram_fp(smiles, bits, nmin=2, nmax=6):
    """Set one bit per SMILES substring of length nmin..nmax (CRC32 hash mod bits)."""
    v = np.zeros(bits, dtype=bool)
    if not isinstance(smiles, str):
        return v
    s = smiles.translate(_STRIP)
    for n in range(nmin, nmax + 1):
        for i in range(len(s) - n + 1):
            v[zlib.crc32(s[i:i + n].encode()) % bits] = True
    return v


def _rdkit_fps(smiles_list, bits):
    """Morgan (radius 2) bit vectors; unparseable SMILES give an all-zero row."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")              # silence parse warnings for odd SMILES
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=bits)
    out = np.zeros((len(smiles_list), bits), dtype=bool)
    for i, s in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if mol is not None:
            out[i] = gen.GetFingerprintAsNumPy(mol).astype(bool)
    return out


def fingerprints(smiles_list, method="auto", bits=2048):
    """Return an (n, bits) boolean fingerprint matrix for a list of SMILES."""
    method = resolve_method(method)
    smiles_list = list(smiles_list)
    if method == "rdkit":
        return _rdkit_fps(smiles_list, bits)
    out = np.zeros((len(smiles_list), bits), dtype=bool)
    for i, s in enumerate(smiles_list):
        out[i] = _ngram_fp(s, bits)
    return out


def tanimoto(A, B):
    """Pairwise Tanimoto similarity: A (n, bits), B (m, bits) -> (n, m).

    Tanimoto = |A AND B| / |A OR B|; computed for all pairs with one matrix
    product (intersection counts) and the row bit counts.
    """
    if len(A) == 0 or len(B) == 0:
        return np.zeros((len(A), len(B)), dtype=np.float32)
    a = A.astype(np.float32)
    b = B.astype(np.float32)
    inter = a @ b.T                                          # |A AND B| for every pair
    union = a.sum(1)[:, None] + b.sum(1)[None, :] - inter    # |A| + |B| - |A AND B|
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)
