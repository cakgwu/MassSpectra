"""Exact masses, formula parsing and adduct handling (no RDKit needed).

Used to turn each spectrum's precursor m/z + adduct into the neutral
monoisotopic mass M of the molecule, and each structure's molecular formula
into its mass, so candidates can be retrieved by mass.

Adduct convention: an ion [kM + delta]^z has
    m/z = (k*M + delta - z*m_e) / |z|
where delta is the summed mass of added/removed groups and m_e the electron
mass (a positive ion has lost z electrons).
"""

import re
import math
from functools import lru_cache

ELECTRON = 0.000548579909      # electron mass (Da)
PROTON = 1.007276466812        # proton mass = H atom - electron (Da)

# Monoisotopic masses of the most abundant isotope of each element (Da).

MASSES = {
    "H": 1.00782503207, "D": 2.0141017778, "C": 12.0, "N": 14.0030740048,
    "O": 15.99491461956, "P": 30.97376163, "S": 31.97207100, "F": 18.99840322,
    "Cl": 34.96885268, "Br": 78.9183371, "I": 126.904473, "Na": 22.9897692809,
    "K": 38.96370668, "Li": 7.01600455, "Si": 27.9769265325, "B": 11.0093054,
    "Se": 79.9165213, "As": 74.9215965, "Fe": 55.9349375, "Mg": 23.9850417,
    "Ca": 39.96259098, "Zn": 63.9291422, "Cu": 62.9295975, "Co": 58.933195,
    "Al": 26.98153863, "Sn": 119.9021947, "Hg": 201.970643, "Pt": 194.9647911,
    "Ag": 106.905097, "Au": 196.9665687, "Gd": 157.9241039, "Mn": 54.9380451,
    "Cr": 51.9405075, "Ni": 57.9353429, "Ti": 47.9479463, "Ge": 73.9211778,
    "Sb": 120.9038157, "Te": 129.9062244, "Bi": 208.9803987, "Tl": 204.9744275,
    "Pb": 207.9766521, "Ru": 101.9043493, "Rh": 102.905504, "Pd": 105.903486,
    "W": 183.9509312, "Mo": 97.9054082, "V": 50.9439595, "Ga": 68.9255736,
    "Cd": 113.9033585, "Zr": 89.9047044, "Ba": 137.9052472, "Sr": 87.9056121,
    "Cs": 132.905451933, "Rb": 84.911789738, "Be": 9.0121822, "Ir": 192.9629264,
    "Os": 191.9614807, "Re": 186.9557531, "Ta": 180.9479958, "Hf": 179.94655,
    "U": 238.0507882, "Th": 232.0380553,
}

# Common shorthand used in adduct strings.
ALIASES = {
    "ACN": "C2H3N", "FA": "CH2O2", "HAc": "C2H4O2", "Hac": "C2H4O2",
    "TFA": "C2HF3O2", "MeOH": "CH4O", "DMSO": "C2H6OS", "IsoProp": "C3H8O",
}

# The ten adducts used in the hidden test set.
TEST_ADDUCTS = (
    "[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
    "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-",
)

# Element symbol + optional count, e.g. "Cl2" -> ("Cl", "2").
_ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
# Whole adduct: "[" k "M" body "]" charge, e.g. "[2M+H]+", "[M-H2O+H]+", "[M+2H]2+".
_ADDUCT_RE = re.compile(r"^\[(\d*)M([^\]]*)\](\d*)([+-]+)(\d*)$")
# One body term: sign, optional multiplier, formula/alias, e.g. "-2H2O" or "+CH2O2".
_TERM_RE = re.compile(r"([+-])(\d*)([A-Z][A-Za-z0-9]*)")


@lru_cache(maxsize=None)
def formula_mass(formula):
    """Monoisotopic mass of a neutral formula string (e.g. "C9H8O4"); NaN if unparseable.

    Cached: the training set has far fewer unique formulas than spectra.
    """
    if not isinstance(formula, str) or not formula:
        return math.nan
    f = formula.strip()
    f = ALIASES.get(f, f)
    f = re.sub(r"[+-]\d*$", "", f)          # strip a trailing charge
    total, consumed = 0.0, 0                # consumed = characters matched by the regex
    for elem, n in _ELEM_RE.findall(f):
        if elem not in MASSES:
            return math.nan
        total += MASSES[elem] * (int(n) if n else 1)
        consumed += len(elem) + len(n)
    if consumed != len(f):                  # leftover characters -> not a plain formula
        return math.nan
    return total


@lru_cache(maxsize=None)
def parse_adduct(adduct):
    """Parse an adduct string into (k, delta, z), or None if unparseable.

    k: molecule multiplier (2 for [2M+H]+); delta: summed mass of the added
    and removed groups (Da); z: signed charge.
    Then ion m/z = (k*M + delta - z*ELECTRON) / |z|.
    """
    if not isinstance(adduct, str):
        return None
    m = _ADDUCT_RE.match(adduct.strip().replace(" ", ""))
    if not m:
        return None
    k_s, body, z_pre, signs, z_post = m.groups()
    k = int(k_s) if k_s else 1
    # Charge may be written "2+", "+2" or "++"
    if z_pre or z_post:
        zabs = int(z_pre or z_post)
    else:
        zabs = len(signs)
    z = zabs if signs[0] == "+" else -zabs
    delta = 0.0
    pos = 0                                 # terms must tile the body with no gaps
    for t in _TERM_RE.finditer(body):
        if t.start() != pos:
            return None
        sign, mult, form = t.groups()
        fm = formula_mass(ALIASES.get(form, form))
        if math.isnan(fm):
            return None
        delta += (1 if sign == "+" else -1) * (int(mult) if mult else 1) * fm
        pos = t.end()
    if pos != len(body):
        return None
    return k, delta, z


def neutral_mass(precursor_mz, adduct, ionization_mode=None):
    """Neutral monoisotopic mass M from precursor m/z and adduct.

    Inverts m/z = (k*M + delta - z*m_e)/|z|. If the adduct cannot be parsed,
    falls back to [M+H]+ or [M-H]- according to the ionisation mode.
    """
    p = parse_adduct(adduct)
    if p is None:
        if ionization_mode is None:
            return math.nan
        p = parse_adduct("[M-H]-" if str(ionization_mode).lower().startswith("n") else "[M+H]+")
    k, delta, z = p
    return (precursor_mz * abs(z) - delta + z * ELECTRON) / k


def ppm_error(observed, theoretical):
    """Signed mass error in parts per million."""
    return (observed - theoretical) / theoretical * 1e6
