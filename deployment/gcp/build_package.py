"""Zip the project's ``src/`` package for Dataproc ``--py-files``.

Only Python modules are packed (no notebooks, results or tests). Every package directory gets an
``__init__.py`` inside the zip, because Python's zip importer does not reliably load namespace
packages, and ``src/`` itself has no ``__init__.py`` in the repository.

Usage (from the repository root):  python deployment/gcp/build_package.py [--out dist/gcp/src.zip]
"""
import argparse
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
SKIP_DIRS = {"__pycache__", "notebooks", "results"}


def build(out_zip=ROOT / "dist" / "gcp" / "src.zip"):
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    modules = sorted(
        p for p in (ROOT / "src").rglob("*.py")
        if not SKIP_DIRS.intersection(p.relative_to(ROOT).parts) and not p.name.startswith("test_")
    )
    names = {PurePosixPath(p.relative_to(ROOT).as_posix()) for p in modules}
    packages = {parent for name in names for parent in name.parents if parent.parts}
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as archive:
        for module in modules:
            archive.write(module, module.relative_to(ROOT).as_posix())
        for package in sorted(packages):
            init = package / "__init__.py"
            if init not in names:
                archive.writestr(str(init), "")
    return out_zip


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "dist" / "gcp" / "src.zip")
    out = build(parser.parse_args().out)
    with zipfile.ZipFile(out) as archive:
        print(f"Wrote {out} ({len(archive.namelist())} files)")


if __name__ == "__main__":
    main()
