"""Prepare an isolated, pinned Qwen4 source tree without changing a checkout."""

import argparse
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from qwen_release import PRODUCTION_2101, UPSTREAM_2101, digest

ARCHIVE = "5bef4fcfc039078ef6b3dccf595a368d4c11c164d121e0ed7f15089b846f5cd8"


def prepare(repo, workspace):
    workspace.mkdir(mode=0o700)
    baseline = workspace / "baseline"
    source = workspace / "source"
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "base.tar"
        subprocess.run(
            ["git", "-C", repo, "archive", "--format=tar", "-o", path, UPSTREAM_2101],
            check=True,
        )
        if digest(path) != ARCHIVE:
            raise ValueError("Unexpected upstream archive, refusing to patch")
        with tarfile.open(path) as archive:
            archive.extractall(baseline, filter="data")
    shutil.copytree(baseline, source, symlinks=True)
    for stem in PRODUCTION_2101:
        patch = workspace / f"{stem}.patch"
        shutil.copy2(HERE / patch.name, patch)
        subprocess.run(["git", "-C", source, "apply", patch.resolve()], check=True)
    for name in ("build-native-radiance.sh", "gfx1201-only.cmake", "qwen_release.py"):
        shutil.copy2(HERE.parent / name, workspace / name)
    print(f"Prepared {workspace} at {UPSTREAM_2101}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Radiance Git repository")
    parser.add_argument("workspace", type=Path, help="new directory outside the repo")
    args = parser.parse_args()
    prepare(args.repo, args.workspace)
