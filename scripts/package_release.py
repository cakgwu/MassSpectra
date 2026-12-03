"""Zip the project as dist/MassSpectra_V<version>.zip (code only, no data).

The version comes from massspectra/__init__.py. Before zipping, the README
title is synced to '# MassSpectra V<version>'. Data, caches, runs/ and the
virtual environment are never included.

  python scripts/package_release.py
"""

import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from massspectra import VERSION, PROJECT  # noqa: E402

# Files shipped in a release (glob patterns relative to the project root).
INCLUDE = ["README.md", "requirements.txt", ".gitignore", "main.py",
           "massspectra/*.py", "scripts/*.py", "tests/*.py", "kaggle/*.ipynb"]


def sync_readme_title():
    """Rewrite the first '# MassSpectra ...' heading to '# MassSpectra V<version>'."""
    p = ROOT / "README.md"
    text = p.read_text(encoding="utf-8")
    new = re.sub(r"^# MassSpectra( V[\d.]+)?[ \t]*$", f"# {PROJECT} V{VERSION}", text,
                 count=1, flags=re.M)
    if new != text:
        p.write_text(new, encoding="utf-8")


def main():
    sync_readme_title()
    out = ROOT / "dist" / f"{PROJECT}_V{VERSION}.zip"
    out.parent.mkdir(exist_ok=True)
    files = sorted({p for pat in INCLUDE for p in ROOT.glob(pat) if p.is_file()})
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            # Paths inside the zip start with MassSpectra/ so it unzips into one folder
            z.write(p, Path(PROJECT) / p.relative_to(ROOT))
    print(f"wrote {out.relative_to(ROOT)} ({len(files)} files)")


if __name__ == "__main__":
    main()
