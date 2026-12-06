# MassSpectra V2.1.0

Molecule-identification toolkit for the Kaggle **Enveda CASMI 2026 – Molecule ID From Mass Spectra** competition: predict the 2D structure (SMILES) of each test molecule from its LC-MS/MS spectra, as up to 25 ranked guesses. Score: MRR@25, the mean over molecules of 1/rank of the first correct guess (higher is better). A guess is correct when its InChIKey14 matches after RDKit tautomer canonicalisation.

🔗 **Repository:** [github.com/cakgwu/MassSpectra](https://github.com/cakgwu/MassSpectra) 🏁 **Competition:** [kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)

## Results

| Version | Change | Score |
|---|---|---|
| V1.0 | Mass match + fragment/neutral-loss cosine library baseline | — |
| V1.1 | Row-number spectrum IDs for train.parquet (fixes validation) | 0.6165 (local, library) |
| V1.1 | First Kaggle submission (hidden test set) | 0.154 Kaggle |
| V1.2 | Analog channel (global spectral index + fingerprint Tanimoto), miss diagnostics, weight sweep | — |
| V1.2.1 | Notebook installs RDKit offline from an attached wheel dataset; `w_analog=0.5` | 0.151 Kaggle |
| V1.2.1 | Sweep: `w_analog` 0 → 8 on 300 molecules | 0.590 → 0.753 (local, library) |
| V1.3 | External candidate pool (COCONUT, 466,123 structures), spectral entropy similarity, `novel` validation mode, `w_analog=8` | 0.775 (local, library) |
| V1.3 | Sweep: `w_ent` 0 → 1 (`w_nospec=0`) | 0.764 → 0.781 (local, library) |
| V1.3.1 | Full code comments; defaults `w_ent=1`, `w_nospec=0.1`; `--sample-from external` | — |
| V1.3.1 | `validate --sample-from external` (299 natural products held out) | 0.841 (local, library) / 0.387 (local, novel) |
| V1.3.2 | Multi-source external pool (COCONUT + PubChemLite), `external_sources` filter, validation sampling fix | pending |
| V1.3.3 | Per-molecule results tables: validation (guess, correct?, true compound) and predictions (top-5 guesses) | — |
| V1.4 | Fixed local benchmarks: `make-testset`, `evaluate` (per class and per slice), `sweep --testset`; NP Classifier pathway carried into the pool | — |
| V1.4 | `bench400` (400 molecules, classes 25/50/25, seed 42; COCONUT + PubChemLite pool) | 0.366 (local benchmark): class 1 0.870, class 2 0.298, class 3 0 |
| V1.4.1 | `scripts/extract_surechembl.py`: natural-product slice of SureChEMBL (patents by CPC code, mentions in claims, abstract or title) as an optional third pool source | — |
| V1.4.1 | Kaggle submission A: COCONUT + PubChemLite pool, `w_analog=4`, `w_nospec=0.2`, `w_ent=1` (bench400 0.380) | **0.223 Kaggle** |
| V1.4.2 | SureChEMBL extractor fitted to the 2026-11-03 files: `fields.field_name`, list-typed `cpc` matched inside Arrow | — |
| V1.4.3 | One pool file per source (`build_pool.py --split` → `pool_<source>.parquet`), merged at load; each Kaggle dataset keeps its own license | — |
| V1.4.1 | Kaggle submission B: `w_analog=2`, `w_nospec=0.6` (bench400 0.419) | **0.242 Kaggle** |
| V1.4.4 | Defaults = B; Kaggle calibration `kaggle_mix` 0.163 / 0.249 / 0 → `evaluate` and `sweep` print est. Kaggle MRR@25 | — |
| V1.4.5 | SureChEMBL field filter fixed: 2026 files store field codes (`clms`, `abst`, `ttl`); an empty match now stops the run instead of keeping all fields | — |
| V1.4.5 | Filtered SureChEMBL slice (claims, abstract, title) → 26,846 structures (93,361 with all fields) | — |
| V1.4.6 | Mcule Natural Products tested as a fourth pool source (`mcule` tag); `evaluate` notes pool sources that supply no benchmark answer | — |
| V1.4.6 | bench400 with COCONUT + PubChemLite + Mcule (not submitted) | 0.4191 (local): class 1 0.870, class 2 0.4032, est. Kaggle 0.2422 (baseline 0.4034 / 0.2418) |
| V1.4.6 | Kaggle submission with Mcule added to the pool (run under investigation: the drop is larger than Mcule alone can explain) | 0.204 Kaggle |
| V1.4.7 | MSnLib (CC BY 4.0) added to Datasets as the planned first external **spectral** library (NIH natural products + MCE bioactives, MS2 MGF); loader planned for V1.5 | — |
| V1.5.0 | External **spectral** libraries: `scripts/build_spectra.py` (MGF/MSP → `data/spectra_<source>.parquet`), chained after `train.parquet` at load time (`MultiSource`). Their spectra feed direct matching and the analog index; queries and benchmark molecules still come from training only. Synthetic test: held-out structures 0.112 → 0.728 with their library spectra loaded | — |
| V1.4.6 | Kaggle: B weights with every attached pool loaded (V1.4.3+ merges all pool files) | 0.221 Kaggle |
| V1.5.0 | Kaggle: B weights, same inputs | 0.220 Kaggle |
| V1.5.0 | MSnLib built as `spectra_msnlib.parquet` (96,330 spectra, 10,268 structures): only 13 structures lack training spectra, so it is not used | — |
| V1.5.0 | `validate --ingest-lib enveda-np-examples` (100 of Enveda's 250 natural-product examples, all pools) | 0.818 (library) / 0.388 (unseen) |
| V1.6.0 | `make-testset --ingest-lib` (benchmarks from one training library); building-block recombination candidates (`combine.py`, `fragments` command, `use_enum`, **off by default**); `truth_found_as` benchmark slice; README table fix | — |
| V1.6.1 | Tests run on Windows (temporary folder from `tempfile`, not `/tmp`) | — |
| V1.6.2 | `make-testset --ingest-lib`: structures need spectra in that library, not only there (the natural-product examples also have GNPS / MassBank / RIKEN spectra, which are hidden with the rest for class 2) | — |
| V1.6.2 | Kaggle: B weights, pool pinned to COCONUT + PubChemLite (`external_sources`) | 0.221 Kaggle |
| V1.6.2 | `np200`: 200 of Enveda's natural-product examples (50 class 1, 150 class 2), COCONUT + PubChemLite | 0.509 (local): class 1 0.806, class 2 0.411 |
| V1.6.2 | Sweep on np200: `w_analog` 1–4 × `w_nospec` 0.4–1.0 | 0.476 – 0.517 (best `w_analog=1`, `w_nospec=0.6`) |
| V1.7.0 | Notability priors: `n_db` (pool databases holding a candidate, every loaded source counted, also those left out of the candidates), PubMed and patent counts (`scripts/build_priors.py` → `prior_pubchemlite.parquet`); `w_db`, `w_pubmed`, `w_patent` (default 0); `truth_n_db` benchmark slice | — |
| V1.7.0 | np200 sweep: `w_db` 0–0.8 × `w_pubmed` 0–0.8 | 0.866 (local, `w_db=0.8`, `w_pubmed=0.8`) |
| V1.7.0 | Kaggle: priors `w_db=0.4`, `w_pubmed=0.4`, all five pools attached (COCONUT + PubChemLite as candidates) | 0.204 Kaggle |
| V1.7.0 | Kaggle: B again, COCONUT + PubChemLite, priors off, all inputs re-uploaded | 0.242 Kaggle |
| V1.7.0 | Kaggle C: as above, `w_nospec = 0.8` | **0.244 Kaggle (best)** |
| V1.7.0 | Kaggle D: C with COCONUT only | 0.242 Kaggle |
| V1.8.0 | CandidateGenerator (`modify.py`): new structures from the analog neighbours by adding or removing plant modifications (sugars, acyl groups, methyl, hydroxyl, prenyl, sulfate) to hit the query mass; `use_mod`, `w_mod`, `w_mod_prior` (**off by default**) | — |
| V1.7.0 | Kaggle D: COCONUT only, `w_nospec` 0.6 | 0.242 Kaggle |
| V1.7.0 | Kaggle E: C with `w_pubmed = -0.2` | 0.237 Kaggle |
| V1.7.0 | Kaggle C2: `w_nospec = 1.0` | 0.228 Kaggle |
| V1.8.0 | np200g (class 3 hidden from training and pool), generator off → on | 0.174 → 0.280 (local): class 3 0 → 0.154, 38 / 150 rebuilt; class 1 0.696 → 0.657 |
| V1.8.0 | np200 with the generator | 0.509 → 0.473 (local): class 2 0.453 → 0.412 |
| V1.8.0 | Kaggle G: C with `use_mod` | 0.226 Kaggle |
| V1.9.0 | PubChem channel (`pubchem.py`): mass-window structures from the ~106 M PubChem tier, pre-scored by z-scored analog similarity + 0.15 × popularity, gated by library match, top 25 per molecule; `use_pubchem`, `w_pc`, `w_pc_prior` (**off by default**); `pubchem` inspect command | — |
| V1.9.0 | Kaggle commit run: tier read on Kaggle (105,875,489 structures), 9,969 new PubChem candidates for 400 molecules in 514 s; popularity file not found, gate never fired | — |
| V1.9.1 | PubChem channel: popularity array found anywhere in the tier's dataset; gate uses the direct score as ranked (entropy / cosine blend), log shows the quartiles of the best library match | — |
| V1.9.1 | Kaggle: C + PubChem channel (analog-selected, popularity found, gate on the ranked direct score) | 0.175 Kaggle |
| V2.0.0 | FPNet (`fpnet.py`, `scripts/train_fpnet.py`): own spectrum → Morgan fingerprint network (MLP, 15,013 sparse inputs → 4,096 bits), trained on the training spectra with a structure-level split that holds out `enveda-np-examples`; every candidate gets a z-scored Bernoulli log-likelihood `fp` (`w_fp`); the PubChem channel selects by FPNet when it is loaded. `use_fpnet` **off by default** | — |
| V2.0.0 | FPNet training on an RTX 3090: cache 2,539,608 spectra / 275,810 fingerprints in 5 min, 8 epochs in 7 min; validation (natural-product examples) best at epoch 3: 0.0303, epoch 8: 0.0312 (mild overfitting) | — |
| V2.0.1 | `train_fpnet.py` keeps the best validation epoch (early stopping), default 6 epochs | — |
| V2.0.1 | Retrained (best epoch 3, validation 0.0303). np200 sweep `w_fp` × `w_nospec`: at `w_fp` 0.15 class 2 rises by 0.067–0.070 for a class-1 cost of 0.008–0.015 (best: `w_fp` 0.15, `w_nospec` 0.6: 0.791 / 0.478) | 0.556 (local) |
| V2.0.1 | Kaggle F1: C + FPNet in the ranking (`w_fp` 0.15) | 0.226 Kaggle |
| V2.1.0 | Gated PubChem slot merge (`pc_mode = "slots"`, the public pipelines' design): PubChem proposals chosen by z(FPNet) + 0.15 × popularity are kept out of the score and placed at fixed ranks (`pc_slots`, default 4, 8, 12, 16, 20) for molecules without a strong library match; optional promotion to rank 1 (`pc_promote`) | — |

Local scores come from `validate` and `sweep` on held-out training structures (default 300 molecules). Modes are defined under Approach. Kaggle scores are added as submissions complete.

## Approach

1. **Neutral mass.** Each spectrum's neutral mass M comes from `precursor_mz` and the adduct, using exact monoisotopic masses and no RDKit. Each molecule takes the median over its spectra.
2. **Candidates.** One pool entry per training InChIKey14 (275,810 structures), with mass from `molecular_formula`. An optional **external pool** (one file per source, `pool_<source>.parquet`, built by `scripts/build_pool.py --split` and merged at load time) adds structures with no spectra. The pool keeps structures within 30 ppm, at most 500, nearest first. If fewer than 25 are found, the nearest masses outside the window fill the list.
3. **Library.** Only the candidates' spectra are read from `train.parquet`, in batches, with at most 64 per structure. Optional **external spectral libraries** (V1.5; one file per source, `spectra_<source>.parquet`, built by `scripts/build_spectra.py`) are read as if appended to `train.parquet`. A structure with external spectra only becomes a candidate with spectra, so a compound missing from training but measured in, e.g., MSnLib moves from class 2 to class 1. In benchmarks a held-out structure stays matchable through its external spectra, never through its training spectra.
4. **Direct similarity.** (a) Cosine: binned (0.01 Da), sqrt-weighted, L2-normalised; fragment plus neutral-loss (precursor − fragment); the query side also fills the neighbouring bin. (b) Weighted spectral entropy similarity (0.02 Da bins, L1-normalised). Both compare within the same polarity only. Direct = (1 − `w_ent`) · cosine + `w_ent` · entropy (default `w_ent=1`: entropy only), each aggregated as 0.6 · max + 0.4 · mean of the best match per query spectrum.
5. **Analog channel.** A global index holds two spectra per structure and polarity, 30 peaks each (≈718 k spectra, built in about 25 s). Each query finds its 10 best-matching library structures at any mass. Candidates score by Tanimoto similarity to those neighbours, weighted by match³. Fingerprints are RDKit Morgan (radius 2, 2048 bits), or hashed SMILES n-grams without RDKit. Fingerprints are cached by InChIKey14 across validation modes.
6. **Ranking.** Direct + `w_analog` · analog + small bonuses for low ppm error and many library spectra + `w_nospec` for candidates with no library spectra.
6a. **Notability priors (V1.7).** Compounds found in real samples tend to be well known. Each candidate carries `n_db`, the number of pool databases holding it, counted over every loaded pool file, including sources that `external_sources` keeps out of the candidates (so ChEBI, Mcule or SureChEMBL act as evidence without adding decoys), and its PubChemLite PubMed and patent counts. Score += `w_db` · n_db / max + `w_pubmed` · log(1 + PubMed) and `w_patent` · log(1 + patents), each scaled to the molecule's best candidate. All three default to 0.
6f. **PubChem slots (V2.1, `use_pubchem` with `pc_mode = "slots"`, the default).** As in the public pipelines, PubChem proposals no longer compete in the score: for molecules whose best direct score is below `pc_gate`, the best `len(pc_slots)` proposals by S = z(FPNet log-likelihood) + 0.15 × popularity (analog similarity when no FPNet is loaded) are inserted at fixed ranks, by default 4, 8, 12, 16 and 20, shifting the ordinary list down. A wrong proposal costs a fraction of a rank on a few molecules; a right one is worth 1/4 to 1/20. `score()` builds the final order explicitly, so every ranking path (submission, benchmark, sweep, diagnostics) honours the slots.
6e. **FPNet (V2.0, optional, `use_fpnet`).** A multi-label network predicts each Morgan fingerprint bit (radius 2, 4,096 bits) from a spectrum. Input: fragments 0–1,000 m/z and neutral losses 0–500 Da in 0.1 Da bins (square-root intensities, top 100 peaks), precursor m/z, polarity, collision energy and an adduct one-hot. Model: MLP 15,013 → 2,048 → 2,048 → 4,096 with batch norm, ReLU and dropout 0.3, binary cross-entropy per bit. A molecule's logits are the mean over its spectra; each candidate scores the Bernoulli log-likelihood of its own fingerprint, z-scored within the molecule (`fp`, weight `w_fp`). This gives spectrum-less candidates evidence that does not come from the neighbours, and the PubChem channel ranks its window by it instead of by analog similarity. Trained locally (`scripts/train_fpnet.py`, RTX 3090): split by InChIKey14, all `enveda-np-examples` structures held out (so np200 / np200g stay honest), `--final` includes them for the Kaggle model.
6d. **PubChem channel (V1.9, optional, `use_pubchem`).** The public top notebooks search a mass-sorted PubChem tier (about 106 million structures) beyond the natural-product pool. For each molecule whose best library cosine is below `pc_gate` (0.9), the tier rows within 10 ppm (30 ppm if none; at most `pc_window` = 5,000 nearest) are pre-scored as in the public channel, S = z(evidence) + 0.15 × ln(1 + PubChem substance records), where the evidence is for now the analog Tanimoto to the spectral neighbours (an FPNet fingerprint score is meant to replace it). The best 25 new structures join the candidates without spectra, scored by the analog channel plus `w_pc` / `w_pc_prior`. Without a fingerprint model the evidence is weak, so the channel stays off until measured.
6c. **CandidateGenerator (V1.8, optional, `use_mod`).** New natural products are mostly known ones with a small change. For each query, the 10 analog neighbours are taken as relatives; each also gives "parents" with one group removed (O- or C-glycosidic sugar, ester acyl, O-/N-methyl, aromatic OH, sulfate). For each relative and parent, the gap to the query's neutral mass is matched (± 30 ppm) against sums of up to two additions (hexose, C-hexose, deoxyhexose, pentose, glucuronide, O-/N-methyl, aromatic OH, acetyl, malonyl, coumaroyl, caffeoyl, feruloyl, galloyl, sulfate, prenyl), applied at every suitable site with RDKit. Up to 200 new structures per molecule join the candidates without spectra, scored by the analog channel plus `w_mod` and `w_mod_prior` (neighbour match, halved per extra step). Positional variants compete, so the true structure lands in the top 25 more often than first.
6b. **Building-block recombination (V1.6, optional, `use_enum`).** Training structures of `enum_libs` (default `enveda-180`) are cut once at each acyclic amide or sulfonamide bond into an acyl and an amine block (RDKit; cached as `data/fragments_<lib>.parquet`). For each query, the cuts of its 10 analog neighbours are recombined: one block kept, the other swapped for any block whose mass makes the product hit the neutral mass within 30 ppm. Up to 150 new products per molecule join the candidates without spectra, scored by the analog channel plus `w_enum` / `w_enum_prior`. Only blocks of structures present in the library are used, so a held-out benchmark molecule is rebuilt only from blocks that other compounds also contain.
7. **Submit.** The top 25 unique InChIKey14s are written as their SMILES, joined by `;`. `scripts/build_notebook.py` embeds the package in `kaggle/massspectra.ipynb`. Kaggle reruns it with internet off on the hidden test set (≈400 molecules, ≈1,500 Bruker timsTOF spectra).

**Fixed benchmarks (V1.4)**

`make-testset` carves a Kaggle-shaped test set out of the training data and saves it under `testsets/<name>/`: `test.parquet` (Kaggle's columns, answers removed), `answers.csv` (true structure, novelty class, slice tags), `hidden.json` (what to hide from the library) and `meta.json`.

- Molecules come from training structures that are also in the external pool, so they are natural-product-like, as Enveda's test set is.
- Spectra per molecule follow the real test file's distribution, and spectra are drawn so the adduct mix matches it. timsTOF spectra are preferred.
- Each molecule gets a novelty class (default mix 25 / 50 / 25):
  - **1:** only its test spectra are hidden;
  - **2:** all its spectra hidden, and it is findable only through the external pool;
  - **3:** all its spectra hidden and the structure removed from every pool.

`evaluate` scores the set exactly as the Kaggle notebook scores the hidden one. It reports MRR@25 overall (an estimate of the Kaggle score once the class mix is calibrated) and per slice: novelty class, NP pathway, isomer count, polarity, mass, spectra per molecule and truth source. The same molecules are used every run, so versions compare directly.

**Validation modes**

- **library:** held-out spectra only; the structure keeps other spectra in the library (≈ class 1).
- **unseen:** all spectra of the structure removed; the structure stays in the pool. Diagnostic only.
- **novel:** all spectra removed, and the structure dropped from the training-derived pool. It is a candidate only if the external pool holds it (≈ class 2). Runs when an external pool is present. Use `--sample-from external` so the held-out structures are natural products the pool can contain.
- **blend:** 0.25 · library + 0.75 · novel (or unseen without a pool). The 0.25 is the class-1 share implied by the first Kaggle score.

## Findings

- Spectral matching works when the structure has library spectra: MRR@25 0.617, top-1 50 %, hit@25 79 % (library mode, V1.1).
- Mass alone cannot separate isomers. A median of 155–187 candidates sit within 30 ppm.
- 21 % of library-mode molecules missed the top 25 in V1.1 despite having library spectra. Suspected causes: remaining spectra in the other polarity, a different instrument, or the candidate cap.
- The analog channel lifts library mode from 0.590 to 0.753 (`w_analog` 0 → 8). Gains flatten past 5 (0.750) and 12 (0.755).
- `w_nospec` looked strong (unseen 0.31 → 0.65) but leaked the answer. Every training structure has spectra, so with its spectra removed the true structure was almost the only spectrum-less candidate. On Kaggle, class-2 structures are not in a training-only pool at all. The `novel` mode plus an external pool replaces that test.
- Kaggle 0.154 against local library 0.617: the hidden test set is mostly molecules without library spectra (class 2/3). Candidate coverage, not spectral matching, limits the score.
- `train.parquet` has no `spectrum_id` column. The 0-based row number serves as a stable ID.
- The visible `test.parquet` is a dummy copy of training spectra. Local `predict` output checks the format only.
- Entropy similarity beats cosine on library mode: 0.764 (cosine) → 0.775 (50/50) → 0.781 (entropy only).
- COCONUT adds 440,380 structures not in training. None of the 300 default (timsTOF) validation structures are in COCONUT: the timsTOF training spectra are mostly non-natural-product compounds, unlike the hidden test set. `--sample-from external` fixes the validation sample.
- `w_nospec=0.1` costs 0.001 on library mode and adds 0.05 on unseen mode once spectrum-less COCONUT decoys compete with the truth.
- With natural-product hold-outs (`--sample-from external`), a structure with **no** spectra but in COCONUT is ranked top-25 in 82 % and first in 22 % of cases (novel MRR@25 0.387). The truth is retrieved but outranked by same-mass isomers, so ranking is now the limit there, not coverage.
- Combined pool: 840,294 structures (COCONUT 466,123 + PubChemLite 446,244; 72,073 shared).
- `bench400` (V1.4): MRR@25 0.366. Class 1 0.870, class 2 0.298, class 3 0 by design. Weakest slices: 50+ same-formula isomers (0.297) and molecules below 200 Da (0.302). Negative mode scores higher than positive (0.465 vs 0.339). The 0.366 is above every Kaggle score so far (0.154), so the class mix or the class-1 difficulty is optimistic until calibrated against Kaggle. Submission A (bench400 0.380) scored 0.223 on Kaggle: +45 % over V1.1.
- Each external source adds coverage and also dilutes: more same-mass decoys per molecule. Local `novel` mode measures the dilution; only Kaggle measures the coverage gain.
- SureChEMBL (2026-11-03): 248,606 of 47.1 M patents carry CPC A61K 36. The `fields` table uses short codes (`abst`, `clms`, `desc`, `image`, `molattachment`, `ttl`), not the documented names. V1.4.4 therefore fell back to all fields: 153,373 compounds → 93,361 structures, including description and image mentions.
- Calibration from two submissions (A 0.223, B 0.242): Kaggle ≈ 0.163 × class-1 MRR + 0.249 × class-2 MRR on bench400. The rest (~59 %) behaves like class 3: unreachable from the current pools. B's stronger spectrum-less bonus wins on Kaggle because class 2 carries more weight than class 1 there.
- Kaggle datasets attached to a submission notebook must be versioned, or submission is refused.
- Pool sources carry different licenses (CC0, CC BY, CC BY-SA). One combined file would have to carry the strictest terms, so V1.4.3 keeps one file, and one Kaggle dataset, per source.
- Mcule Natural Products (release 260925): 22,628 structures, of which 3,032 (13 %) are not in COCONUT or PubChemLite. bench400 is flat (class 2 0.4032 vs 0.4034; est. Kaggle 0.2422 vs 0.2418). Natural-product, semi-synthetic derivative and natural-like libraries were offered; only the first was used, since the other two would only add decoys.
- Benchmark blind spot: bench400 drew its class-2 answers from COCONUT and PubChemLite (`truth_source`). A source added later can add decoys but never a correct answer there, so local evaluation measures its cost only. Its gain shows only on Kaggle. `evaluate` now prints a note when this applies.
- Three extra structure sources (SureChEMBL, Mcule, PubChemLite over COCONUT) show diminishing new coverage: the open natural-product space seems largely covered. Remaining gains: missing spectral libraries (class 2 → 1) and ranking within class 2.
- Training libraries (`ingest_lib`, spectra): enveda-180 1,153,785; pluskal_ms2 527,581; riken 347,171; gnps 220,849; massbank 101,727; mona 92,416; spectraverse 50,933; msdial 40,765; drug_plus 2,545; enveda-np-examples 1,184; masaryk 652. GNPS, MassBank, MoNA and MSnLib (pluskal_ms2) are already in; no open spectral library is missing.
- `enveda-180`: Enveda's in-house library, 182,941 structures, all timsTOF. Synthetic screening chemistry (amides, sulfonamides, ureas), median 330 Da, 99.4 % within 246–440 Da, 35.5 % halogenated, 0.2 % in COCONUT or PubChemLite.
- `enveda-np-examples`: 250 natural products, 1,184 timsTOF spectra, none in enveda-180. With their spectra held out but the structure kept (library mode) MRR@25 is 0.818; with all spectra removed (unseen) 0.388, truth in the top 25 for 82 %. The model shows no instrument bias against natural products.
- The notebook's own run (Save & Run All) uses the **visible** `test.parquet`, a dummy drawn from enveda-180: all 400 rank-1 guesses there are enveda-180 structures. Its output (`predictions_detail.csv`) says nothing about the hidden test set, which Kaggle scores without showing output. V1.6 recombination was built on a misreading of that output and stays off by default; it can still be measured on an `--ingest-lib enveda-180` benchmark.
- V1.4.1 loaded only the first `external_pool.parquet` under `/kaggle/input`; V1.4.3+ loads and merges every attached pool file. B's weights scored 0.242 (V1.4.1) but 0.221 / 0.220 (V1.4.6 / V1.5.0) and 0.204 with Mcule: the extra attached pools are the likely cause (pinned-source submission pending).
- ChEBI 2.0 (CC BY 4.0): 201,741 SMILES → 119,081 structures (`pool_chebi.parquet`). Built, not used.
- With all inputs re-uploaded, V1.7.0 reproduces B's 0.242 exactly (COCONUT + PubChemLite, priors off): the 0.221 runs had older or incomplete dataset versions attached, not a code problem.
- The notability priors cost 0.038 on Kaggle (0.204 vs 0.242) although they lifted np200 from 0.509 to 0.853: the hidden compounds are not the well-known natural products of Enveda's examples, so np200 checks mechanics but not Kaggle direction.
- `w_nospec` 0.2 → 0.6 → 0.8 scored 0.223 → 0.242 → 0.244: weighting spectrum-less candidates up still helps, with shrinking returns. PubChemLite adds 0.002 over COCONUT alone.
- About 59 % of the hidden compounds are estimated to be in no database. Only generated candidates (V1.8) can reach them.
- The CandidateGenerator rebuilt 25 % of np200g's hidden structures (class 3 0 → 0.154) but cost class 1 and class 2 about 0.04 each. On Kaggle (G) it scored 0.226, exactly C minus that cost: on the hidden set it rebuilds almost nothing. The novel hidden molecules are not simple modifications of training relatives.
- `w_nospec` peaks at 0.8 on Kaggle (0.2 / 0.6 / 0.8 / 1.0 → 0.223 / 0.242 / 0.244 / 0.228). Literature priors hurt in both directions (+0.4: 0.204; −0.2: 0.237). PubChemLite adds nothing over COCONUT at `w_nospec` 0.6 (0.242 both).
- The host's welcome message confirms the hidden set holds "many molecules whose structures have not been previously described".
- Public notebooks reach about 0.47–0.49 (974 public notebooks on 28 Oct 2026; the strongest line reports 0.487). Their pipelines add what MassSpectra lacks: FPNet models that predict a fingerprint from the spectrum (scoring candidates without spectra), a 106 M-structure PubChem tier with a documentation prior (`z(fingerprint) + 0.15 · pop`), LightGBM rankers, ICEBERG / GLACIER forward models that simulate candidate spectra, and MetFrag-lite fragment checks. Popularity helps there because it breaks ties under a strong fingerprint score; on its own (V1.7) it hurt.
- The PubChem channel without a fingerprint model scored 0.175 on Kaggle (C: 0.244). Its candidates were chosen by analog similarity to the neighbours and then scored by the same signal, plus the spectrum-less bonus: up to 25 hand-picked look-alikes per molecule displaced correct answers. Outside candidates need evidence independent of the neighbours, which is FPNet's role (V2.0).
- FPNet in the ranking helped np200 (class 2 +0.07 at `w_fp` 0.15) but scored 0.226 on Kaggle (C 0.244). np200 (Enveda's well-known examples) has misled twice (priors, FPNet). The public Kaggle score covers only part of the hidden set, so single comparisons carry roughly ±0.02 noise; the larger drops (0.175, 0.204) are clearly real. In the public pipelines FPNet's main job is choosing outside (PubChem) candidates, which V2.1 copies with fixed slots.
- Pinned to COCONUT + PubChemLite, B scored 0.221 on Kaggle, so the extra pools did not cause the drop from 0.242. Code and weights are unchanged since V1.4.1; the pool files or other inputs differ, or Kaggle's side changed (resubmitting the V1.4.1 version settles it).
- np200 (Enveda's natural-product examples): every class-2 answer is a candidate (`truth_found_as`), yet only 24 % rank first. Ranking, not coverage, limits it. Weakest: shikimates and phenylpropanoids 0.416 (positional isomers), negative mode 0.398, 50+ same-formula isomers 0.406; alkaloids best (0.638).
- Weights move points between classes: `w_nospec` 0.4 → 1.0 takes class 1 from 0.826 to 0.422 and class 2 from 0.364 to 0.506 (w_analog 2). The best np200 setting (`w_analog=1`, 0.517) beats the defaults (0.509) by under 0.01.
- 116 of np200's 150 class-2 answers are in all five pool databases (COCONUT, PubChemLite, ChEBI, Mcule, SureChEMBL): known natural products are listed widely, most decoys are not. Basis for the V1.7 priors.

## Tooling

| Command | Purpose |
|---|---|
| `inspect` | Schema, row counts, test adducts, spectra per molecule |
| `validate` | Local MRR@25 on held-out training structures (`--mode library`, `unseen`, `novel`, `both`, `all`; `--n-mols`); miss diagnostics in `runs/diag_*.csv`; blend score (`--blend`) |
| `--sample-from external` | `validate` / `sweep` option: hold out only training structures that are also in the external pool |
| `runs/results_<mode>_<time>.csv` | Written by `validate`, one row per held-out molecule: the unknown (spectra count, adducts, precursor m/z, neutral mass, top 8 peaks), the model's top guess (SMILES, InChIKey14, score, training/external), `correct` (rank 1), `true_rank` (0 = outside the top 25), `true_in_candidates`, and the correct compound (SMILES, InChIKey14) |
| `make-testset --name N` | Build `testsets/N/` (`--n-mols 400`, `--mix 0.25,0.5,0.25`, `--seed 42`, `--instrument timsTOF`). `testsets/` is git-ignored: it holds competition-derived data |
| `evaluate --testset N` | Score a saved benchmark; prints per-class and per-slice MRR@25 and the estimated Kaggle score (`kaggle_mix`); writes `runs/eval_N_<time>_results.csv`, `_slices.csv` and `.json` |
| `sweep --testset N` | Weight sweep on a saved benchmark: columns per novelty class, `bench` (benchmark MRR@25), and `blend` = est. Kaggle MRR@25 (sort key) |
| `sweep` | Prepare validation once, then re-rank over weight grids (`--grid w_ent=0,0.5,1`); results in `runs/sweep_*.csv` |
| `predict` | Ranked SMILES for test.parquet → `submission.csv`, plus `runs/predictions_<time>.csv`: each test molecule with its top-5 guesses, scores and source (training / external). The Kaggle notebook writes the same table as `predictions_detail.csv`. |
| `check` | Submission rule check (columns, nulls, repeats, ≤ 25 guesses, all IDs present) |
| `--set name=value` | Override any `Config` field (tolerances, bins, weights, `external_pool`) |
| `scripts/build_pool.py` | One or more structure CSVs (`--input` repeatable: COCONUT, PubChemLite) → `data/pool_<source>.parquet` with `--split` (recommended), else one combined `data/external_pool.parquet` (RDKit; largest fragment, neutralised, 100–1500 Da, deduplicated by InChIKey14; `source` column lists every input holding the structure; `np_pathway` kept when an input has an NP Classifier pathway column, as COCONUT does) |
| `scripts/build_spectra.py` | MGF/MSP spectral libraries (`--input` file or folder, repeatable) → `data/spectra_<source>.parquet` in the training layout. Keeps MS2 spectra with precursor m/z, a parseable adduct, ion mode, ≥ 3 peaks and an RDKit-standardised structure (same rules as `build_pool.py`); intensities rescaled to base peak 1; MSnLib pseudo-MS2 dropped (`--keep-pseudo`). `--data-dir` reports structures without training spectra; `--new-only` keeps just those; `--test-adducts-only` |
| `scripts/build_priors.py` | PubChemLite CSV → `data/prior_pubchemlite.parquet` (InChIKey14 from `FirstBlock`, `pubmed`, `patents`, `annotypes`; largest count per key). No RDKit (V1.7) |
| `scripts/extract_surechembl.py` | SureChEMBL bulk Parquet → `data/surechembl_np.csv`: patents whose CPC codes start with `--cpc` (default A61K36), compounds they mention in `--fields` (default Claims, Abstract, Title), seen in at least `--min-patents`; optional RDKit NP-likeness filter `--np-score-min`. Streams the tables in batches |
| `--set external_pool=PATH` | Pool files to use: `auto` (default: `pool_*.parquet` and/or `external_pool.parquet` in `data/`, or every one under `/kaggle/input`), `''` for none, or a file, folder or comma list |
| `make-testset --ingest-lib enveda-np-examples` | Benchmark molecules and query spectra from one training library (V1.6.2); class 2 hides every spectrum of the structure, from all libraries, so it is findable only through the pool (or recombination) |
| `fragments` | Build or load the building-block table for `enum_libs` and print the most used blocks (V1.6) |
| `--set w_db=0.3` | Notability priors (V1.7): `w_db`, `w_pubmed`, `w_patent`; `priors` = `auto` (`prior_*.parquet` in `data/` or under `/kaggle/input`), `''` or a file / folder |
| `scripts/train_fpnet.py --data-dir D [--smoke] [--final]` | Train FPNet (V2.0): caches sparse spectrum features and packed Morgan fingerprints in `data/fpnet/cache/`, splits by structure (holds out `enveda-np-examples` unless `--final`), trains with AdamW, one-cycle learning rate and bf16 on CUDA, prints train / validation / natural-product-example losses per epoch, saves `data/fpnet/fpnet.pt` + `fpnet_meta.json`. `--smoke`: 50,000 spectra, one epoch, `fpnet_smoke.pt` |
| `--set pc_mode=slots --set pc_slots=4,8,12,16,20` | PubChem merge (V2.1): `slots` puts proposals at fixed ranks (`pc_promote` > 0 lets a confident one lead); `score` lets them compete in the score (V1.9) |
| `--set use_fpnet=true --set w_fp=0.5` | FPNet scores (V2.0): `fpnet_path` (`auto` finds `data/fpnet/fpnet.pt` or `/kaggle/input/**/fpnet.pt`), `w_fp` |
| `pubchem` | Show the PubChem tier's arrays (name, dtype, length) and three decoded rows (V1.9) |
| `--set use_pubchem=true` | PubChem channel (V1.9): `pubchem_dir`, `pc_window`, `pc_top`, `pc_gate`, `pc_pop_w`, `w_pc`, `w_pc_prior` |
| `--set use_mod=true` | CandidateGenerator (V1.8): `mod_neighbors`, `mod_depth`, `mod_cap`, `mod_max`, `mod_step_decay`, `mod_ops`, `w_mod`, `w_mod_prior`; measure on a class-3 benchmark (`make-testset --mix 0.25,0,0.75`) |
| `--set use_enum=true` | Add recombination candidates (`enum_neighbors`, `enum_max`, `w_enum`, `w_enum_prior`, `enum_workers`) |
| `--set external_sources=coconut` | Use only the listed sources from the pool (comma list; empty = all) |
| `--set external_spectra=PATH` | Spectral libraries to chain after training: `auto` (default: `spectra_*.parquet` in `data/`, or every one under `/kaggle/input`), `''` for none, or a file, folder or comma list |
| `--set spectra_sources=msnlib` | Use only the listed spectral libraries (comma list of tags; empty = all) |
| `scripts/build_notebook.py` | Embed the package in `kaggle/massspectra.ipynb` for submission |
| `scripts/package_release.py` | Code-only release zip, `dist/MassSpectra_V<version>.zip` |
| `tests/test_synthetic.py` | Adduct masses, entropy identity, synthetic end-to-end, external pool and `novel` mode, benchmark build and scoring, split pools, blind sources, MultiSource IDs, MGF/MSP parsing, external-spectra gain, building-block proposals and leak control, recombination in `prepare`, RDKit cut/zip round trip (skipped without RDKit), single-library benchmarks, notability priors, CandidateGenerator plumbing and RDKit flavonol round trips (glycosylation, deglycosylation, (de)methylation, hydroxylation), PubChem tier reading (both offset layouts) and channel (top-K, library dedup, gate, popularity beside the tier), FPNet binning, dense batches and log-likelihood, FPNet in `prepare` and in the PubChem channel (stand-in model, no PyTorch needed), slot placement (ties, short lists, rank 1) and PubChem slots end to end |

## Environment

- Python 3.10+ (`.venv`), PyCharm 2025.2.6.2, Windows 11
- numpy, pandas, pyarrow, scipy; RDKit (Morgan fingerprints, `build_pool.py`, `smiles_to_ik14`); PyTorch for FPNet (V2.0)
- Kaggle: Python 3.13, no RDKit in the image. The notebook installs the wheel from the versioned dataset `christianakenyeres/rdkit-2026-9-3-wheel`. Each pool source is its own versioned dataset (`pool_<source>.parquet`), attached as needed; the notebook finds and merges them.
- FPNet (V2.0): PyTorch with CUDA, trained locally on an NVIDIA RTX 3090 (24 GB); inference on Kaggle's GPU (T4) or CPU. The rest of the pipeline runs on the CPU.
- Kaggle notebook: internet off, GPU T4 accelerator to meet the code requirements.

## Compliance

External data must be free, publicly available, equally accessible and open source; non-commercial licences are allowed (host clarification, 17 Oct 2026), proprietary or non-redistributable data is not (NIST is named). Final submissions use only the competition data, COCONUT (CC0), PubChemLite (CC BY 4.0) and the RDKit wheel (BSD). The FPNet weights (V2.0) are trained only on the competition data with this project's code, so they follow the competition data terms. Mcule (proprietary terms) and SureChEMBL (no explicit open licence) were exploratory only and are not attached to final submissions; ChEBI (CC BY 4.0) is allowed but unused. The PubChem tier (V1.9) is PubChem data under the NCBI data-use policy.

## Datasets

Every external dataset used, with version, license and citation. Entries are added as datasets come into use.

| Dataset | Version / file | Used for | License | Kaggle input |
|---|---|---|---|---|
| Enveda CASMI 2026 competition data | `train.parquet`, `test.parquet` | Library spectra, candidate structures, test queries | Competition rules | Competition data |
| COCONUT 2.0 (Collection of Open Natural Products) | CSV Lite, `coconut_csv_lite-12-2026.csv` (738,793 rows → 466,123 structures) | External candidate pool | CC0 1.0 | Own versioned dataset holding `pool_coconut.parquet` (CC0) |
| PubChemLite for Exposomics | v3.3.0, `PubChemLite_exposomics_20260925.csv` (469,602 rows → 446,244 structures; 374,171 not in COCONUT) | External candidate pool (from V1.3.2); PubMed and patent counts as notability priors (V1.7) | CC BY 4.0 | Own versioned dataset holding `pool_pubchemlite.parquet` and `prior_pubchemlite.parquet` (CC BY 4.0) |
| SureChEMBL (patent chemistry, EMBL-EBI) | Bulk data release `2026-11-03` (Parquet); **filtered slice only**: compounds mentioned in A61K 36 patents (claims, abstract, title) → `surechembl_np.csv` | Optional external-pool source (from V1.4.1), tagged `surechembl` | No explicit data licence published for SureChEMBL (checked 2026-12-03): EMBL-EBI Terms of Use apply. Sister resource ChEMBL is CC BY-SA 3.0. Treat as CC BY-SA 3.0 if redistributed; keep the Kaggle dataset private until confirmed | Own versioned dataset holding `pool_surechembl.parquet` (private until the licence is confirmed), only if used |
| ChEBI (EMBL-EBI) | ChEBI 2.0 flat files, `structures.tsv.gz` (downloaded 3 Dec 2026): 201,741 SMILES → 119,081 structures | Built as an optional pool source (`pool_chebi.parquet`, tag `chebi`); **not used**: extra pools lowered Kaggle scores | CC BY 4.0 | Own dataset (public allowed with attribution), only if used |
| PubChem tier (via the Kaggle dataset `dmitriigluzdov/casmi26-pubchem-popularity-prior`, or `ahmedberatozer/casmi26-pubchem-tier`) | About 106 M PubChem structures sorted by neutral mass (`pc_mass.npy`, `pc_smiles.npy`, `pc_off.npy`) with documentation priors (`pc_lsid.npy` …) | Optional candidate channel (V1.9, `use_pubchem`), not yet in a submission | PubChem data under the NCBI data-use policy; dataset licence "Other" | Attach the public dataset |
| Mcule Natural Products Library | Release 260925, `mcule_natural_products_library_260925.csv` (→ 22,628 structures; 3,032 not in COCONUT or PubChemLite). Derivative and natural-like libraries **not** used | Tested as an optional external-pool source (V1.4.6), tagged `mcule`; **not used** in submissions | Mcule Terms of Service (free download; no open data licence stated). Check redistribution terms before publishing | Own versioned dataset holding `pool_mcule.parquet` (private until terms are checked), only if used |
| MSnLib Mass spectral libraries (IOCB Prague) | Zenodo record 13911806 (v5, or newest version); MS2 MGF only: `20241003_nihnp_{pos,neg}_ms2.mgf` (NIH NPAC natural products, 3,988 compounds) and `20241003_mcebio_{pos,neg}_ms2.mgf` (MCE bioactives, 10,315 compounds). Synthetic sets (enamdisc, enammol, otavapep, mcescaf) and `_msn` files not used | External reference spectra (from V1.5), tagged `msnlib`: `build_spectra.py --input data/msnlib --source msnlib`. Class 2 → class 1 for covered compounds, if MSnLib is not already in `train.parquet` (`ingest_lib`) | CC BY 4.0 | Own versioned dataset holding `spectra_msnlib.parquet` (public allowed with attribution) |
| RDKit | 2026.9.3 wheel, `cp313` manylinux x86_64 (Kaggle); 2026.3.3 locally | Fingerprints, pool building | BSD 3-Clause | `christianakenyeres/rdkit-2026-9-3-wheel` |

**References**

- Enveda. *Enveda CASMI 2026 – Molecule ID From Mass Spectra* [Kaggle competition]. https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra
- Chandrasekhar, V., Rajan, K., Kanakam, S. R. S., Sharma, N., Weißenborn, V., Schaub, J., & Steinbeck, C. (2025). COCONUT 2.0: a comprehensive overhaul and curation of the collection of open natural products database. *Nucleic Acids Research, 53*(D1), D634–D643. https://doi.org/10.1093/nar/gkae1063. Data: https://coconut.naturalproducts.net/download
- Schymanski, E. L., Kondić, T., Neumann, S., Thiessen, P. A., Zhang, J., & Bolton, E. E. (2021). Empowering large chemical knowledge bases for exposomics: PubChemLite meets MetFrag. *Journal of Cheminformatics, 13*, 19. https://doi.org/10.1186/s13321-021-00489-0. Data: Schymanski, E., Elapavalore, A., Kondic, T., Thiessen, P., Zhang, J., & Bolton, E. (2026). *PubChemLite for Exposomics* (Version 3.3.0) [dataset]. Zenodo. https://doi.org/10.5281/zenodo.22953038
- Papadatos, G., Davies, M., Dedman, N., Chambers, J., Gaulton, A., Siddle, J., Koks, R., Irvine, S. A., Pettersson, J., Goncharoff, N., Hersey, A., & Overington, J. P. (2016). SureChEMBL: a large-scale, chemically annotated patent document database. *Nucleic Acids Research, 44*(D1), D1220–D1228. https://doi.org/10.1093/nar/gkv1253. Data: https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/bulk_data/
- Hastings, J., Owen, G., Dekker, A., Ennis, M., Kale, N., Muthukrishnan, V., Turner, S., Swainston, N., Mendes, P., & Steinbeck, C. (2016). ChEBI in 2016: Improved services and an expanding collection of metabolites. *Nucleic Acids Research, 44*(D1), D1214–D1219. https://doi.org/10.1093/nar/gkv1031. Data: https://www.ebi.ac.uk/chebi/ (CC BY 4.0)
- Kim, S., Chen, J., Cheng, T., Gindulyte, A., He, J., He, S., … Bolton, E. E. (2023). PubChem 2023 update. *Nucleic Acids Research, 51*(D1), D1373–D1380. https://doi.org/10.1093/nar/gkac956
- Kiss, R., Sándor, M., & Szalai, F. A. (2012). http://Mcule.com: a public web service for drug discovery. *Journal of Cheminformatics, 4*(Suppl 1), P17. https://doi.org/10.1186/1758-2946-4-S1-P17. Data: https://mcule.com/database/
- Ertl, P., Roggo, S., & Schuffenhauer, A. (2008). Natural product-likeness score and its application for prioritization of compound libraries. *Journal of Chemical Information and Modeling, 48*(1), 68–74. https://doi.org/10.1021/ci700286x (optional `--np-score-min` filter)
- Brungs, C., Schmid, R., Heuckeroth, S., et al. (2025). MSnLib: efficient generation of open multi-stage fragmentation mass spectral libraries. *Nature Methods, 22*, 2028–2031. https://doi.org/10.1038/s41592-025-02813-0. Data: Brungs, C., Schmid, R., & Pluskal, T. *MSnLib Mass spectral libraries (.mgf and .json)* [dataset]. Zenodo. https://doi.org/10.5281/zenodo.13911806
- Landrum, G., et al. *RDKit: Open-source cheminformatics*. https://www.rdkit.org (BSD 3-Clause; wheel redistributed unmodified from PyPI).

## Acknowledgements

Data: see **Datasets**. The public spectral libraries combined into `train.parquet` are credited per spectrum in `ingest_lib`.

Methods and ideas (no code copied):

- Stein & Scott (1994): dot-product (cosine) spectral library search.
- Li, Y., Kind, T., Folz, J., Vaniya, A., Mehta, S. S., & Fiehn, O. (2021). Spectral entropy outperforms MS/MS dot product similarity for small-molecule compound identification. *Nature Methods, 18*, 1524–1531.
- Dlugas, H., Zhang, X., Bao, J., Li, J., Kato, I., & Kim, S. (2026). PyCompound: spectral-library matching with entropy-based and composite similarity measures.
- Rogers & Hahn (2010): extended-connectivity (Morgan) fingerprints; Tanimoto similarity for structure comparison.
- CASMI contest series: candidate retrieval by precursor mass and ranking by spectral evidence.

Official metric: the Kaggle competition's Evaluation page (MRR@25; RDKit 2026.03.3 tautomer canonicalisation → InChIKey14).
