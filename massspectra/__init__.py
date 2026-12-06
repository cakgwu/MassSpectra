"""MassSpectra - Enveda CASMI 2026 (Kaggle): molecule ID from MS/MS spectra.

Modules
-------
config       run settings (Config dataclass; --set name=value overrides)
chem         exact masses, formula parsing, adduct -> neutral mass
data         locate and stream competition files; external pool loader
spectra      cosine and spectral-entropy vectors and similarity
library      structure pool (training + external) and mass retrieval
analog       global spectral index for the analog channel
fingerprints Morgan / n-gram fingerprints and Tanimoto
pipeline     prepare/rank/predict and validation modes
metric       MRR@25 and the competition's InChIKey14 key
submission   submission.csv writer and rule checker
diagnostics  per-molecule miss analysis, results and predictions tables
benchmark    fixed Kaggle-shaped test sets from known compounds (V1.4)
combine      building-block recombination candidates (V1.6)
modify       CandidateGenerator: plant modifications of known relatives (V1.8)
pubchem      PubChem channel: candidates from the mass-sorted PubChem tier (V1.9)
fpnet        FPNet: spectrum -> fingerprint network and candidate scores (V2.0)
"""

VERSION = "2.0.1"     # also used for the README title and release zip name
PROJECT = "MassSpectra"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
