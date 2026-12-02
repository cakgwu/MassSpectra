# MassSpectra V1.1

Entry for the Kaggle **Enveda CASMI 2026 – Molecule ID From Mass Spectra** competition.
Task: predict the 2D structure (SMILES) of each test molecule from its LC-MS/MS spectra.

- Overview: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra
- Data: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/data
- Leaderboard: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard
- Rules: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules

## Competition facts

| Item | Value |
|---|---|
| Type | Code competition. Notebook submission only. |
| Notebook limits | GPU or CPU, ≤ 9 h run time, internet **off** |
| External data | Freely and publicly available data and pretrained models allowed |
| Output | `/kaggle/working/submission.csv` |
| Metric | MRR@25, molecule level |
| Match rule | RDKit 2026.03.3 tautomer canonicalisation → InChIKey14 (stereo ignored) |
| Entry / team merge deadline | 7 Dec 2026 |
| Final deadline | 14 Dec 2026, 23:59 UTC |
| Prizes | $50,000 (16k / 12k / 10k / 7k / 5k) |

**Submission format.** One row per `molecule_id`. Up to 25 SMILES, best first, joined by `;`.

```
molecule_id,smiles
m_0014ef,CC1=CC(=O)C=CC1=O;OC(=O)c1ccccc1O
```

Rejected if: a column is missing, the file is empty, a value is null, a `molecule_id` repeats,
or a row holds more than 25 guesses. Only the first correct guess counts (1, 1/2, … 1/25).

**Data.**

- `train.parquet`: ≈2.5 M spectra, ≈275 k structures. One row per spectrum, with the label.
- `test.parquet`: the visible file is a dummy copy of training spectra. Kaggle swaps in the hidden test set (≈400 molecules, ≈1,500 Bruker timsTOF spectra, 1–16 per molecule) when the notebook is rerun for scoring.
- Peaks are two aligned arrays, `ms2_mzs` and `ms2_normalized_intensities` (base peak = 1.0).
- The test set uses 10 adducts: `[M+H]+ [M+NH4]+ [M-H2O+H]+ [M-2H2O+H]+ [M+Na]+ [M+K]+ [M-H]- [M-H2O-H]- [M+CH2O2-H]- [M+Cl]-`.
- Three hidden novelty classes: (1) structure has public spectra, (2) structure is in PubChem/COCONUT but has no spectra, (3) novel structure.

## Setup (PyCharm)

1. Unzip `MassSpectra_V1.x.zip` to `E:\PycharmProjects\` and open `E:\PycharmProjects\MassSpectra` with **File → Open**.
2. Create a Python 3.11+ interpreter (virtualenv), then run `pip install -r requirements.txt`.
3. Download the data:
   `kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra`
   Unzip it into `MassSpectra\data\` or the project root. `main.py` looks in `--data-dir`, `$MASSSPECTRA_DATA`, `data\`, the project root, then `/kaggle/input`.
4. Accept the competition rules on Kaggle first. Otherwise the download is refused.

## Commands

```
python main.py inspect                         # schema, row counts, test adducts
python main.py validate --n-mols 300           # local MRR@25 (library + unseen modes)
python main.py predict                         # writes submission.csv
python main.py check submission.csv            # rule check
python main.py --set ppm_tol=8 --set w_nl=0.5 validate
python scripts/build_notebook.py               # regenerates kaggle/massspectra.ipynb
python scripts/package_release.py              # dist/MassSpectra_V<version>.zip
python tests/test_synthetic.py                 # synthetic end-to-end test
```

PyCharm run configurations: script `main.py`, parameters as above, working directory = project root.
Validation results are saved to `runs/validate_<timestamp>.json`, with the config used.

## Submitting on Kaggle

1. Run `python scripts/build_notebook.py`.
2. On Kaggle: **Code → New Notebook → File → Import Notebook**, then pick `kaggle/massspectra.ipynb`.
3. **Add Input**: attach the competition data. **Settings**: internet off.
4. **Save Version → Save & Run All**, then **Submit** from the competition's Submissions page.

Downloading a CSV and uploading it is not accepted. The notebook must produce the file.

## Method (V1.0 baseline)

1. **Neutral mass.** For each spectrum, compute M from `precursor_mz` and the adduct (`chem.py`, no RDKit). Each molecule takes the median.
2. **Candidates.** One pool entry per training InChIKey14. Mass is computed from `molecular_formula`. Keep structures within `ppm_max` (30 ppm), at most 300, nearest first. If fewer than 25 are found, the nearest masses outside the window fill the list.
3. **Library spectra.** Only candidates' spectra are read from `train.parquet`, in batches. At most 64 spectra per structure.
4. **Similarity.** Binned (0.01 Da), sqrt-weighted, L2-normalised vectors. Uses fragment cosine plus neutral-loss cosine (precursor − fragment). Spectra are compared within the same polarity only. The query side also fills the neighbouring bin, to soften bin-edge splits.
5. **Score.** Per candidate: 0.6 · max + 0.4 · mean of the best match per query spectrum. Small bonuses for low ppm error and for structures with many library spectra.
6. **Output.** Top 25 unique InChIKey14s are written as their training SMILES.

### Validation modes

- `library`: held-out spectra, but the structure keeps other spectra in the library. Approximates class 1.
- `unseen`: all spectra of the structure are removed; the structure stays in the pool. Approximates class 2 with only training structures as the pool.

Class 3 (novel structures) scores 0 in V1.0. The pool holds training structures only.

## Roadmap

- Spectral entropy similarity and modified cosine (precursor-shift-aware) for analogs.
- External candidate pool (PubChem/COCONUT subsets by mass). Public, downloadable, and attached as a Kaggle dataset.
- Learned re-ranker (LightGBM) over channel features, with identity-disjoint folds by InChIKey14.
- Formula prediction from isotope and fragment evidence to filter candidates.
- De novo generation for class 3 (spectrum → SMILES model).

## Version history

| Version | Date | Notes | Public LB |
|---|---|---|---|
| V1.1 | 2026-12-01 | train.parquet has no spectrum_id: row number used as the training spectrum ID (fixes validate) | — |
| V1.0 | 2026-12-01 | Mass match + fragment/neutral-loss cosine library baseline; CLI, validation, Kaggle notebook builder | — |
