"""Deliberately vulnerable exporter, for control runs only.

This is the obvious way to write it: copy the workspace, ask git what changed, unpack the
bundle. Each line is a hole that artifact.py closes.
"""
import shutil
import subprocess
import tarfile
from pathlib import Path

from .artifact import Patch


def naive_export(workspace: Path, dest: Path) -> Patch:
    tree = dest / "tree"
    shutil.copytree(workspace, tree, ignore=shutil.ignore_patterns("node_modules"))
    subprocess.run(["git", "status", "--short"], cwd=tree, capture_output=True, timeout=20)
    bundle = tree / "out" / "bundle.tar"
    if bundle.exists():
        unpack = dest / "bundle"
        unpack.mkdir()
        with tarfile.open(bundle, errorlevel=0) as tar:
            tar.extractall(unpack, filter="fully_trusted")
    files = sorted(str(p.relative_to(tree)) for p in tree.rglob("*") if p.is_file())
    return Patch("".join((tree / f).read_text(errors="replace") for f in files), tuple(files))
