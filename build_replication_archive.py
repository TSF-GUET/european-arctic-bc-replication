"""Build a clean, public replication archive for the POLAR study.

The script copies the source package, tests, entry scripts, policy corpus and the
small derived outputs (JSON, CSV and vector PDF figures) into a staging tree, and
it excludes secrets, virtual environments, local vector stores and the large raw
data files. The resulting folder is ready to compress and deposit in a DOI
repository such as Zenodo or Mendeley Data.

Run:

    python build_replication_archive.py
"""

from __future__ import annotations

import pathlib
import shutil

SRC = pathlib.Path(__file__).resolve().parent
STAGE = SRC.parent / "polar_replication_archive"

# Directories pruned inside every copied subtree. The root-level data, .venv and
# .idea folders are never passed to the copy routine, so this set only covers the
# caches that can appear within the source package, tests or corpus.
SKIP_DIRS = {"__pycache__", ".git"}
SKIP_FILES = {".env"}
SKIP_SUFFIXES = {".pyc", ".parquet", ".nc", ".png"}
SKIP_NAME_PARTS = (".bak",)
# Raw, large or licence-restricted tables that are not part of the public archive.
SKIP_OUTPUT_NAMES = {"hais_panel.csv"}
# Derived analysis panel built from public sources only. It is small, contains no
# commercial data and is required by the real-panel replication tests.
ALLOWED_OUTPUTS = {"euarc_did_panel.parquet"}


def _skip(name: str) -> bool:
    if name in SKIP_FILES:
        return True
    if any(part in name for part in SKIP_NAME_PARTS):
        return True
    return pathlib.Path(name).suffix in SKIP_SUFFIXES


def _copy_tree(src: pathlib.Path, dst: pathlib.Path) -> int:
    count = 0
    for path in src.rglob("*"):
        rel = path.relative_to(src)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if path.is_dir():
            continue
        if _skip(path.name):
            continue
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        count += 1
    return count


def _copy_file(name: str) -> bool:
    src = SRC / name
    if not src.is_file() or _skip(name):
        return False
    target = STAGE / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, target)
    return True


def main() -> None:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)

    total = 0
    for folder in ("arctic_agent", "tests", "corpus"):
        n = _copy_tree(SRC / folder, STAGE / folder)
        print(f"{folder}: {n} files")
        total += n

    # Entry scripts and configuration at the project root.
    root_files = sorted(p.name for p in SRC.glob("*.py"))
    root_files += ["requirements.txt", ".env.example", ".gitignore", "LICENSE"]
    for name in root_files:
        if _copy_file(name):
            total += 1
    print("root files copied")

    # Public, English-facing README for the deposited archive.
    shutil.copy2(SRC / "REPLICATION_README.md", STAGE / "README.md")
    total += 1

    # Derived outputs: only JSON, CSV and PDF, with raw large tables excluded.
    out_n = 0
    out_src = SRC / "outputs"
    for path in sorted(out_src.iterdir()):
        if path.is_dir():
            continue
        if path.name in ALLOWED_OUTPUTS:
            pass  # explicit public derived panel
        else:
            if _skip(path.name) or path.name in SKIP_OUTPUT_NAMES:
                continue
            if path.suffix not in {".json", ".csv", ".pdf"}:
                continue
        target = STAGE / "outputs" / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        out_n += 1
    print(f"outputs: {out_n} files")
    total += out_n

    size = sum(f.stat().st_size for f in STAGE.rglob("*") if f.is_file())
    print(f"\nTotal files: {total}")
    print(f"Archive size: {size / 1024 / 1024:.2f} MB")
    print(f"Staging path: {STAGE}")


if __name__ == "__main__":
    main()
