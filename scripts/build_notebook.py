"""Build kaggle/massspectra.ipynb from the massspectra package.

The notebook writes the package into /kaggle/working with %%writefile cells,
then runs predict and writes /kaggle/working/submission.csv (internet off).

  python scripts/build_notebook.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from massspectra import VERSION  # noqa: E402

MODULES = ["__init__", "config", "chem", "data", "spectra", "library", "fingerprints",
           "analog", "metric", "submission", "pipeline", "diagnostics"]


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def build(out=ROOT / "kaggle" / "massspectra.ipynb"):
    cells = [md(
        f"# MassSpectra V{VERSION}\n"
        "Enveda CASMI 2026 - Molecule ID From Mass Spectra.\n\n"
        "Mass-matched candidates from the training structures, ranked by fragment and "
        "neutral-loss cosine against their library spectra. Internet off; "
        "writes `/kaggle/working/submission.csv`.\n"),
        code("import os\nos.makedirs('massspectra', exist_ok=True)\n")]
    for m in MODULES:
        body = (ROOT / "massspectra" / f"{m}.py").read_text()
        cells.append(code(f"%%writefile massspectra/{m}.py\n{body}"))
    cells.append(code(
        "import sys, time\n"
        "sys.path.insert(0, '/kaggle/working')\n"
        "from massspectra.config import Config\n"
        "from massspectra.data import open_sources\n"
        "from massspectra.pipeline import predict\n"
        "from massspectra.submission import write_submission, check_submission\n\n"
        "cfg = Config()          # edit weights here, e.g. cfg.ppm_tol = 8\n"
        "data_dir, train, test = open_sources()\n"
        "print('data:', data_dir)\n"
        "test_df = test.read(test.columns)\n"
        "sub, _ = predict(test_df, train, cfg)\n"
        "write_submission(sub, '/kaggle/working/submission.csv')\n"
        "print(check_submission('/kaggle/working/submission.csv', test_df['molecule_id'].unique()) or 'submission OK')\n"
        "sub.head()\n"))
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                      "language": "python"},
                       "language_info": {"name": "python"}}}
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, indent=1))
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    build()
