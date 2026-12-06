"""Run configuration for MassSpectra.

Every tunable number lives in the `Config` dataclass. Any field can be
overridden from the command line with ``--set name=value`` (repeatable),
e.g. ``python main.py --set w_analog=5 --set w_ent=0.5 validate``.

Fields are grouped by pipeline stage. Defaults marked "(sweep ...)" were
chosen from local `sweep` runs on 300 held-out training structures.
"""

from dataclasses import dataclass, fields, asdict


@dataclass
class Config:
    # ------------------------------------------------------------------
    # Candidate retrieval: precursor-mass match against the structure pool
    # ------------------------------------------------------------------
    ppm_tol: float = 10.0            # ppm scale of the mass-error bonus (exp(-(ppm/ppm_tol)^2))
    ppm_max: float = 30.0            # widest search window around the neutral mass (ppm)
    max_candidates: int = 500        # candidates kept per molecule, nearest in mass first
    top_k: int = 25                  # guesses written per molecule (competition maximum is 25)
    max_lib_spectra: int = 64        # library spectra used per candidate structure

    # ------------------------------------------------------------------
    # Spectrum vectorisation for cosine similarity
    # ------------------------------------------------------------------
    bin_width: float = 0.01          # m/z bin width (Da)
    max_mz: float = 2000.0           # peaks above this m/z are ignored
    min_rel_intensity: float = 0.005 # drop peaks below 0.5 % of the base peak
    max_peaks: int = 150             # keep only the N most intense peaks per spectrum
    intensity_power: float = 0.5     # intensity ** power before normalising (0.5 = sqrt)
    precursor_window: float = 1.5    # drop peaks within this distance below the precursor (Da)
    query_spread: bool = True        # query side also fills the nearer neighbour bin

    # ------------------------------------------------------------------
    # Direct-match scoring
    # ------------------------------------------------------------------
    w_frag: float = 1.0              # weight of fragment-peak cosine
    w_nl: float = 0.35               # weight of neutral-loss cosine (precursor - fragment)
    w_max: float = 0.6               # per candidate: w_max*max + (1-w_max)*mean over query spectra
    w_ppm: float = 0.08              # bonus for a small precursor mass error
    w_prior: float = 0.04            # bonus for structures with many library spectra

    # ------------------------------------------------------------------
    # Analog channel (V1.2): global index + fingerprint similarity
    # ------------------------------------------------------------------
    use_analog: bool = True          # build the global spectral index and score analogs
    index_per_structure: int = 2     # indexed spectra per (structure, polarity)
    index_max_peaks: int = 30        # peaks kept per indexed spectrum (keeps the index small)
    index_top_rows: int = 300        # best-matching index rows kept per query spectrum
    analog_neighbors: int = 10       # neighbour structures used per molecule
    analog_power: float = 3.0        # neighbour weight = match score ** power
    fp_method: str = "auto"          # auto | rdkit (Morgan r=2) | ngram (SMILES n-grams)
    fp_bits: int = 2048              # fingerprint length
    w_analog: float = 2.0            # weight of neighbour-weighted Tanimoto (Kaggle B, V1.4.1)
    w_nospec: float = 0.6            # bonus for candidates with no library spectra (Kaggle B;
                                     # only meaningful with an external pool)

    # ------------------------------------------------------------------
    # Spectral entropy similarity (V1.3)
    # ------------------------------------------------------------------
    w_ent: float = 1.0               # direct = (1-w_ent)*cosine + w_ent*entropy (sweep V1.3)
    ent_bin_width: float = 0.02      # m/z bin width for entropy vectors (Da)

    # ------------------------------------------------------------------
    # External candidate pool (V1.3)
    # ------------------------------------------------------------------
    external_pool: str = "auto"      # auto (finds pool_*.parquet / external_pool.parquet) | '' (off)
                                     # | file, folder or comma list of them
    external_sources: str = ""       # '' = all sources; else comma list, e.g. "coconut"
    # V1.7 notability priors: pool databases holding a candidate (all loaded pool
    # files count, also those left out by external_sources) and PubChemLite
    # literature counts from prior_*.parquet (scripts/build_priors.py)
    priors: str = "auto"             # auto (finds prior_*.parquet) | '' (off) | file/folder list
    w_db: float = 0.0                # bonus x (databases holding it / most databases)
    w_pubmed: float = 0.0            # bonus x log(1 + PubMed count), scaled per molecule
    w_patent: float = 0.0            # bonus x log(1 + patent count), scaled per molecule

    # V2.0 FPNet (fpnet.py): spectrum -> fingerprint network, trained with
    # scripts/train_fpnet.py; scores every candidate by fingerprint fit
    use_fpnet: bool = False          # needs a trained fpnet.pt (+ fpnet_meta.json) and PyTorch
    fpnet_path: str = "auto"         # auto: data/fpnet/fpnet.pt, data/fpnet.pt, /kaggle/input/**/fpnet.pt
    w_fp: float = 0.0                # weight of the z-scored FPNet log-likelihood

    # V1.9 PubChem channel (pubchem.py): structures from the mass-sorted PubChem
    # tier (pc_mass / pc_smiles / pc_off / pc_lsid .npy), pre-scored by analog
    # similarity and popularity
    use_pubchem: bool = False        # off by default until measured
    pubchem_dir: str = "auto"        # auto: data/pubchem, data, or /kaggle/input/**/pc_mass.npy
    pc_window: int = 5000            # tier rows per molecule (nearest mass first)
    pc_top: int = 25                 # new PubChem structures per molecule
    pc_gate: float = 0.9             # skip molecules whose best direct score (as ranked) reaches this
    pc_pop_w: float = 0.15           # popularity weight in the pre-score (public value)
    pc_mode: str = "slots"           # 'slots' (V2.1): fixed ranks; 'score' (V1.9): compete in the score
    pc_slots: str = "4,8,12,16,20"   # ranks for PubChem proposals in slots mode (best first)
    pc_promote: float = 0.0          # > 0: best proposal with pre-score >= this goes to rank 1
    w_pc: float = 0.0                # bonus for every PubChem structure
    w_pc_prior: float = 0.0          # bonus x pre-score (scaled 0-1 per molecule)

    # V1.8 CandidateGenerator (modify.py): analog neighbours with plant
    # modifications added (sugars, acyl, methyl, OH, prenyl, sulfate) or removed
    use_mod: bool = False            # off by default until measured on a class-3 benchmark
    mod_neighbors: int = 10          # relatives per molecule
    mod_depth: int = 2               # additions per product (after at most one removal)
    mod_cap: int = 60                # positional variants per relative and sequence
    mod_max: int = 200               # generated structures per molecule (best first)
    mod_step_decay: float = 0.5      # prior x this per extra step
    mod_ops: str = ""                # '' = all additions; else comma list of names
    w_mod: float = 0.0               # bonus for every generated structure
    w_mod_prior: float = 0.0         # bonus x prior (neighbour match, fewer steps)

    # V1.6 building-block recombination (combine.py): products of the analog
    # neighbours' building blocks become extra spectrum-less candidates
    use_enum: bool = False           # off by default until tuned on an enveda-180 benchmark
    enum_libs: str = "enveda-180"    # training libraries whose structures give building blocks
    enum_neighbors: int = 10         # neighbours per molecule whose cuts are recombined
    enum_max: int = 150              # new products per molecule (heaviest pairs first)
    enum_workers: int = 0            # processes for the fragment table (0 = all cores)
    w_enum: float = 0.0              # bonus for every recombined product
    w_enum_prior: float = 0.0        # bonus x pair weight (neighbour match x block popularity)
    # V1.5 external spectral libraries (spectra_<source>.parquet, scripts/build_spectra.py)
    external_spectra: str = "auto"   # auto (finds spectra_*.parquet) | '' (off) | file/folder list
    spectra_sources: str = ""        # '' = all; else comma list of tags, e.g. "msnlib"

    # ------------------------------------------------------------------
    # Kaggle calibration (V1.4.4)
    # ------------------------------------------------------------------
    # Estimated Kaggle MRR@25 = sum of weight_k x benchmark MRR@25 of class k.
    # Fitted to two submissions: A (bench 0.887 / 0.316 -> Kaggle 0.223) and
    # B (0.870 / 0.403 -> 0.242). Refit as more submissions come in.
    kaggle_mix: str = "0.163,0.249,0"

    # ------------------------------------------------------------------
    # I/O and reproducibility
    # ------------------------------------------------------------------
    batch_size: int = 250_000        # parquet rows per batch for streamed reads
    seed: int = 42                   # validation sampling seed

    def update(self, overrides):
        """Apply ``['name=value', ...]`` overrides in place and return self.

        Values are converted to the type of the field's current value, so
        ``'w_ent=0.5'`` becomes a float and ``'use_analog=false'`` a bool.
        """
        types = {f.name: f.type for f in fields(self)}
        for item in overrides or []:
            key, _, raw = item.partition("=")
            key = key.strip()
            if key not in types:
                raise KeyError(f"unknown config field: {key}")
            cur = getattr(self, key)
            if isinstance(cur, bool):
                # bool("false") would be True, so parse common spellings explicitly
                val = raw.strip().lower() in ("1", "true", "yes", "y")
            else:
                val = type(cur)(raw)
            setattr(self, key, val)
        return self

    def as_dict(self):
        """Plain dict of all fields (saved with every validation run)."""
        return asdict(self)
