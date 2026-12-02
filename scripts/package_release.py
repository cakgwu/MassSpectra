"""Zip the project as dist/MassSpectra_V<version>.zip (code only, no data).

  python scripts/package_release.py
"""

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from massspectra import VERSION, PROJECT  # noqa: E402

INCLUDE = ["README.md", "requirements.txt", ".gitignore", "main.py",
           "massspectra/*.py", "scripts/*.py", "tests/*.py", "kaggle/*.ipynb"]


def main():
    out = ROOT / "dist" / f"{PROJECT}_V{VERSION}.zip"
    out.parent.mkdir(exist_ok=True)
    files = sorted({p for pat in INCLUDE for p in ROOT.glob(pat) if p.is_file()})
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, Path(PROJECT) / p.relative_to(ROOT))
    print(f"wrote {out.relative_to(ROOT)} ({len(files)} files)")


if __name__ == "__main__":
    main()
