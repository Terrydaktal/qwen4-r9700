"""Freeze one verified, self-contained ABI 51 payload for a private worker."""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from qwen_release import MANIFEST, PRODUCTION_2101, UPSTREAM_2101, digest

FILES = {
    "radiance": "bin/radiance",
    "libsqlite3.so.0": "libsqlite3.so.0",
    "qwen4exp_fp8.so": "radiance_home/architectures/qwen4exp_fp8.so",
    **{
        f"{lib}.so": f"radiance_home/kernels/{lib}.so"
        for lib in ("libr4d", "libref", "libgeneric")
    },
}


def bundle(build, target):
    receipt = (build / MANIFEST).read_bytes()
    record = json.loads(receipt)
    expected = {
        f"{name}.patch": digest(HERE / f"{name}.patch") for name in PRODUCTION_2101
    }
    if (
        record["source_revision"] != UPSTREAM_2101
        or record["profile"] != "production"
        or record["gpu_arch"] != "gfx1201"
        or record["patches"] != expected
    ):
        raise ValueError("Build receipt does not match the pinned candidate")
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "bundle"
        for name, relative in FILES.items():
            dest = stage / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(build / name, dest)
            if digest(dest) != record["binaries"][name]:
                raise ValueError(f"Binary digest mismatch for {name}")
            dest.chmod(0o500 if name == "radiance" else 0o400)
        (stage / MANIFEST).write_bytes(receipt)
        stage.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    bundle(args.build, args.target)
