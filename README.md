# MassSpectra

Molecule-identification toolkit for the Kaggle **Enveda CASMI 2026 – Molecule ID From Mass Spectra** competition: predict the 2D structure (SMILES) of each test molecule from its LC-MS/MS spectra, as up to 25 ranked guesses. Score: MRR@25, the mean over molecules of 1/rank of the first correct guess (higher is better). A guess is correct when its InChIKey14 matches after RDKit tautomer canonicalisation.

🔗 **Repository:** [github.com/cakgwu/MassSpectra](https://github.com/cakgwu/MassSpectra) 🏁 **Competition:** [kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)

## Results

| Version | Change | Score |
|---|---|---|
| V1.0 | Mass match + fragment/neutral-loss cosine library baseline | — |
| V1.1 | Row-number spectrum IDs for train.parquet (fixes validation) | 0.6165 (local, library) |
| V1.1 | First Kaggle submission (hidden test set) | 0.154 Kaggle |
| V1.2 | Analog channel (global spectral index + fingerprint Tanimoto), miss diagnostics, weight sweep | pending |
| V1.2.1 | Notebook installs RDKit offline from an attached wheel dataset | pending |

Local scores come from `python main.py validate --n-mols 100`, in **library** mode: held-out spectra of a structure that still has other spectra in the library (≈ class 1). The same run scores 0.0098 in **unseen** mode (all spectra of the structure removed, structure kept in the pool; ≈ class 2). Kaggle scores are added as submissions complete.

## Approach

1. **Neutral mass.** Each spectrum's neutral mass M comes from `precursor_mz` and the adduct, using exact monoisotopic masses and no RDKit. Each molecule takes the median over its spectra.
2. **Candidates.** One pool entry per training InChIKey14 (275,810 structures), with mass from `molecular_formula`. The pool keeps structures within 30 ppm, at most 300, nearest first. If fewer than 25 are found, the nearest masses outside the window fill the list.
3. **Library.** Only the candidates' spectra are read from `train.parquet`, in batches, with at most 64 per structure.
4. **Similarity.** Binned (0.01 Da), sqrt-weighted, L2-normalised sparse vectors. Fragment cosine plus neutral-loss cosine (precursor − fragment), within the same polarity only. The query side also fills the neighbouring bin, to soften bin-edge splits.
5. **Analog channel.** A global index holds two spectra per structure and polarity, 30 peaks each. Each query finds its 10 best-matching library structures at any mass. Candidates score by Tanimoto similarity to those neighbours, weighted by match³. Fingerprints are RDKit Morgan (radius 2, 2048 bits) when RDKit is present; otherwise hashed SMILES n-grams.
6. **Ranking.** Direct match (0.6 · max + 0.4 · mean of the best match per query spectrum), plus `w_analog` · analog, plus small bonuses for low ppm error and many library spectra, plus `w_nospec` for candidates with no library spectra.
7. **Submit.** The top 25 unique InChIKey14s are written as their training SMILES, joined by `;`. `scripts/build_notebook.py` embeds the package in `kaggle/massspectra.ipynb`. Kaggle reruns it with internet off on the hidden test set (≈400 molecules, ≈1,500 Bruker timsTOF spectra).

## Findings

- Spectral matching works when the structure has library spectra: MRR@25 0.617, top-1 50 %, hit@25 79 % (library mode).
- Mass alone cannot separate isomers. A median of 187 candidates sit within 30 ppm, so unseen mode scores 0.010. Class 2 and class 3 need structural evidence, not mass.
- 21 % of library-mode molecules miss the top 25 despite having library spectra. Suspected causes: remaining spectra in the other polarity, a different instrument, or the 300-candidate cap.
- `train.parquet` has no `spectrum_id` column. The 0-based row number serves as a stable ID.
- The visible `test.parquet` is a dummy copy of training spectra. Local `predict` output checks the format only; its score means nothing.
- Kaggle 0.154 against local library 0.617: the hidden test set is mostly molecules without library spectra (class 2/3). The gap is structural evidence, not spectral matching.
- Validation is cheap: about 10 s per mode for 100 molecules (≈136 k library spectra read in 7 s). Weight sweeps are practical.

## Tooling

| Command | Purpose |
|---|---|
| `inspect` | Schema, row counts, test adducts, spectra per molecule |
| `validate` | Local MRR@25 on held-out training structures (`--mode library`, `unseen`, `both`; `--n-mols`); per-molecule miss diagnostics in `runs/diag_*.csv`; blend score (`--blend`, default 0.25 library) |
| `sweep` | Prepare validation once, then re-rank over weight grids (`--grid w_analog=0,0.5,1`); results in `runs/sweep_*.csv` |
| `predict` | Ranked SMILES for test.parquet → `submission.csv` |
| `check` | Submission rule check (columns, nulls, repeats, ≤ 25 guesses, all IDs present) |
| `--set name=value` | Override any `Config` field (tolerances, bin width, weights) |
| `scripts/build_notebook.py` | Embed the package in `kaggle/massspectra.ipynb` for submission |
| `scripts/package_release.py` | Code-only release zip, `dist/MassSpectra_V<version>.zip` |
| `tests/test_synthetic.py` | Adduct mass checks and a synthetic end-to-end run |

## Environment

- Python 3.10+ (`.venv`), PyCharm 2025.2.6.2, Windows 11
- numpy, pandas, pyarrow, scipy
- Optional: RDKit 2026.03.3 (pinned by the competition), for Morgan fingerprints in the analog channel and for `smiles_to_ik14`. Without it, SMILES n-gram fingerprints are used.
- Kaggle image has no RDKit: attach a private dataset with the Linux `rdkit` wheel; the notebook installs it offline.
- CPU only for now. Kaggle notebook: internet off, GPU T4 accelerator to meet the code requirements.

## Acknowledgements

Data:

- Enveda, CASMI 2026 competition dataset (train/test spectra, including the Enveda-180 library), via Kaggle.
- The public spectral libraries combined into `train.parquet` (credited per spectrum in `ingest_lib`).

Methods and ideas (no code copied):

- Stein & Scott (1994): dot-product (cosine) spectral library search.
- Rogers & Hahn (2010): extended-connectivity (Morgan) fingerprints; Tanimoto similarity for structure comparison.
- CASMI contest series: candidate retrieval by precursor mass and ranking by spectral evidence.

Official metric: the Kaggle competition's Evaluation page (MRR@25; RDKit 2026.03.3 tautomer canonicalisation → InChIKey14).
