"""Run configuration. Override any field from the CLI with --set name=value."""

from dataclasses import dataclass, fields, asdict


@dataclass
class Config:
    # --- candidate retrieval (mass match against training structures) ---
    ppm_tol: float = 10.0            # primary precursor tolerance
    ppm_max: float = 30.0            # widest window searched
    max_candidates: int = 500        # per molecule, nearest in mass first
    top_k: int = 25                  # guesses written per molecule (max 25)
    max_lib_spectra: int = 64        # library spectra kept per candidate structure

    # --- spectrum vectorisation ---
    bin_width: float = 0.01          # Da
    max_mz: float = 2000.0
    min_rel_intensity: float = 0.005 # drop peaks below 0.5 % of base peak
    max_peaks: int = 150             # keep the N most intense peaks
    intensity_power: float = 0.5     # sqrt weighting
    precursor_window: float = 1.5    # drop peaks within this of precursor (Da)
    query_spread: bool = True        # also fill neighbour bin on the query side

    # --- scoring weights ---
    w_frag: float = 1.0              # fragment cosine
    w_nl: float = 0.35               # neutral-loss cosine
    w_max: float = 0.6               # max-over-spectra vs mean-over-spectra blend
    w_ppm: float = 0.08              # bonus for small precursor error
    w_prior: float = 0.04            # bonus for structures with many library spectra

    # --- analog channel (V1.2) ---
    use_analog: bool = True          # build the global index and score analogs
    index_per_structure: int = 2     # spectra kept per (structure, polarity)
    index_max_peaks: int = 30        # peaks per indexed spectrum
    index_top_rows: int = 300        # best index rows kept per query spectrum
    analog_neighbors: int = 10       # neighbour structures per molecule
    analog_power: float = 3.0        # neighbour weight = score ** power
    fp_method: str = "auto"          # auto | rdkit | ngram
    fp_bits: int = 2048
    w_analog: float = 8.0            # weight of neighbour-weighted Tanimoto (sweep V1.2.1)
    w_nospec: float = 0.0            # bonus for candidates with no library spectra
                                     # (tune only with an external pool + 'novel' mode)

    # --- spectral entropy (V1.3) ---
    w_ent: float = 0.5               # direct = (1-w_ent)*cosine + w_ent*entropy
    ent_bin_width: float = 0.02      # Da

    # --- external candidate pool (V1.3) ---
    external_pool: str = "auto"      # auto | '' (off) | path to external_pool.parquet

    # --- I/O ---
    batch_size: int = 250_000        # parquet batch rows for filtered reads
    seed: int = 42

    def update(self, overrides):
        """Apply ['name=value', ...] overrides with type coercion."""
        types = {f.name: f.type for f in fields(self)}
        for item in overrides or []:
            key, _, raw = item.partition("=")
            key = key.strip()
            if key not in types:
                raise KeyError(f"unknown config field: {key}")
            cur = getattr(self, key)
            if isinstance(cur, bool):
                val = raw.strip().lower() in ("1", "true", "yes", "y")
            else:
                val = type(cur)(raw)
            setattr(self, key, val)
        return self

    def as_dict(self):
        return asdict(self)
