"""Build kaggle/massspectra.ipynb, the self-contained submission notebook.

The notebook has no access to this project, so it carries the package with
it. Cells, in order:

1. markdown title;
2. RDKit install: from an attached wheel dataset, offline (Kaggle's image
   has no RDKit; internet is off in code competitions);
3. %%writefile cells that recreate massspectra/*.py in /kaggle/working;
4. run cell: load data + external pool, predict, write and check
   /kaggle/working/submission.csv.

  python scripts/build_notebook.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from massspectra import VERSION  # noqa: E402

# Package modules embedded in the notebook (import order does not matter).
MODULES = ["__init__", "config", "chem", "data", "spectra", "library", "fingerprints",
           "analog", "metric", "submission", "pipeline", "diagnostics", "combine", "modify", "pubchem", "fpnet"]


def code(src):
    """A notebook code cell from source text."""
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": src.splitlines(keepends=True)}


def md(src):
    """A notebook markdown cell from source text."""
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


# Cell 2: install RDKit from any attached wheel matching this Python (cpXY tag).
RDKIT_CELL = (
    "# RDKit is not in the Kaggle image. Attach a dataset holding the Linux wheel\n"
    "# (rdkit-<ver>-cp3XX-...manylinux...x86_64.whl, cp tag = this Python). Internet stays off.\n"
    "import glob, importlib, subprocess, sys\n"
    "print(sys.version)\n"
    "try:\n"
    "    import rdkit\n"
    "    print('rdkit present', rdkit.__version__)\n"
    "except ImportError:\n"
    "    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'\n"
    "    wheels = [w for w in glob.glob('/kaggle/input/**/rdkit*.whl', recursive=True) if tag in w]\n"
    "    if wheels:\n"
    "        # --no-deps: numpy and Pillow are already in the image\n"
    "        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',\n"
    "                        '--quiet', wheels[0]], check=True)\n"
    "        importlib.invalidate_caches()\n"
    "        import rdkit\n"
    "        print('rdkit installed from', wheels[0], rdkit.__version__)\n"
    "    else:\n"
    "        print(f'no {tag} rdkit wheel attached -> n-gram fingerprints will be used')\n")

# Last cell: the actual submission run.
RUN_CELL = (
    "import sys, time\n"
    "sys.path.insert(0, '/kaggle/working')\n"
    "from massspectra.config import Config\n"
    "from massspectra.data import add_external_spectra, load_external_pool, open_sources\n"
    "from massspectra.pipeline import prepare, rank\n"
    "from massspectra.diagnostics import predictions_table\n"
    "from massspectra.submission import write_submission, check_submission\n\n"
    "cfg = Config()          # defaults from local sweeps; override e.g. cfg.w_analog = 5\n"
    "# V1.6: cfg.use_enum = True adds building-block recombination candidates (builds the\n"
    "# fragment table in the run, or uses an attached fragments_enveda-180.parquet)\n"
    "# V1.8: cfg.use_mod = True adds CandidateGenerator structures (needs the RDKit wheel)\n"
    "# V1.9: cfg.use_pubchem = True adds PubChem-tier structures (attach a dataset with pc_mass.npy)\n"
    "# V2.0: cfg.use_fpnet = True; cfg.w_fp = ... scores candidates with your FPNet (attach fpnet.pt + fpnet_meta.json)\n"
    "data_dir, train, test = open_sources()\n"
    "print('data:', data_dir)\n"
    "# attach datasets with spectra_<source>.parquet (e.g. MSnLib); cfg.external_spectra = '' disables\n"
    "train = add_external_spectra(train, cfg.external_spectra, data_dir, cfg.spectra_sources)\n"
    "test_df = test.read(test.columns)\n"
    "# attach a dataset with external_pool.parquet; cfg.external_sources = 'coconut' limits it\n"
    "# every attached pool counts towards n_db (V1.7), even sources left out by external_sources\n"
    "external = load_external_pool(cfg.external_pool, sources=cfg.external_sources, priors=cfg.priors)\n"
    "ctx = prepare(test_df, train, cfg, external=external)\n"
    "sub, _ = rank(ctx, cfg)\n"
    "write_submission(sub, '/kaggle/working/submission.csv')\n"
    "# extra output: top-5 guesses with scores per molecule (not scored by Kaggle)\n"
    "predictions_table(ctx, cfg).to_csv('/kaggle/working/predictions_detail.csv', index=False)\n"
    "print(check_submission('/kaggle/working/submission.csv', test_df['molecule_id'].unique()) or 'submission OK')\n"
    "sub.head()\n")


def build(out=ROOT / "kaggle" / "massspectra.ipynb"):
    """Assemble the cells and write the .ipynb (nbformat 4)."""
    cells = [
        md(f"# MassSpectra V{VERSION}\n"
           "Enveda CASMI 2026 - Molecule ID From Mass Spectra.\n\n"
           "Mass-matched candidates (training structures + optional external pool), ranked by "
           "cosine + entropy similarity to library spectra and by analog fingerprint similarity. "
           "Internet off; writes `/kaggle/working/submission.csv`.\n"),
        code(RDKIT_CELL),
        code("import os\nos.makedirs('massspectra', exist_ok=True)\n"),
    ]
    for m in MODULES:
        body = (ROOT / "massspectra" / f"{m}.py").read_text(encoding="utf-8")
        cells.append(code(f"%%writefile massspectra/{m}.py\n{body}"))
    cells.append(code(RUN_CELL))
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                      "language": "python"},
                       "language_info": {"name": "python"}}}
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    build()
