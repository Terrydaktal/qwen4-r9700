"""Validate a native Qwen4 build and record the compiler, patches and artifact hashes."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

MANIFEST = "build-manifest.json"
NATIVE = ("radiance", "libr4d.so", "qwen4exp_fp8.so")
UPSTREAM_2101 = "fb0b4a3cfdf4f810592f1bdb3d02dd1f10fa8949"
PLUGINS_2101 = ("libref.so", "libgeneric.so")
PRODUCTION_2101 = [
    "native",
    "response-end-kernels",
    "chat-snapshots",
    "pi-protocol",
    "qualification",
]
PRODUCTION = [
    "native",
    "response-end-host",
    "response-end-kernels",
    "response-end-segmented-prefill",
    "response-end-long-prefill",
    "foreground-cache-writeback",
    "image-cache-preview",
    "generated-token-continuation",
    "request-ownership-and-admission",
    "media-text-prefix-cache",
    "tool-image-prefill",
    "edit-argument-previews",
    "chat-snapshots",
]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, record):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    os.replace(stream.name, path)


def native_build(workspace, image, targets):
    build = workspace / "build-gfx1201"
    profile = os.environ.get("RAD_BUILD_PROFILE", "diagnostic")
    if profile not in ("production", "diagnostic"):
        raise ValueError("Unknown build profile")
    source = workspace / "source"
    revision = os.environ.get("RAD_SOURCE_REVISION")
    if (source / ".git").exists():
        revision = subprocess.check_output(
            ["git", "-C", source, "rev-parse", "HEAD"], text=True
        ).strip()
    if revision and not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Expected a full upstream revision")
    stack = PRODUCTION_2101 if revision == UPSTREAM_2101 else PRODUCTION
    applied = [workspace / (name + ".patch") for name in stack]
    if profile == "production":
        if not revision:
            raise ValueError(
                "Set RAD_SOURCE_REVISION when building from a source archive"
            )
        # Compare the complete patched tree. An experimental patch invalidates this profile.
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "source"
            shutil.copytree(
                workspace / "baseline",
                ref,
                symlinks=True,
                ignore=shutil.ignore_patterns(".git"),
            )
            for patch in applied:
                subprocess.run(["git", "-C", ref, "apply", patch.resolve()], check=True)
            subprocess.run(
                ["diff", "-qr", "--exclude=.git", "--no-dereference", ref, source],
                check=True,
            )
    else:
        applied = sorted(workspace.glob("*.patch"))
    # CMake puts the host executable and modules in different directories.
    # Retain the exact qualified GPU code (including mtimes) on storage-only builds.
    binaries = {
        "radiance": "bin/radiance",
        "libr4d.so": "radiance_home/kernels/libr4d.so",
        "qwen4exp_fp8.so": "radiance_home/architectures/qwen4exp_fp8.so",
    }
    if revision == UPSTREAM_2101:
        for plugin in PLUGINS_2101:
            binaries[plugin] = f"radiance_home/kernels/{plugin}"
    reuse = os.environ.get("RAD_PLUGIN_RUNTIME")
    if reuse and revision == UPSTREAM_2101:
        raise ValueError("Rebuild the matched ABI 51 plugins with the candidate engine")
    if reuse:
        old = Path(reuse).resolve(strict=True)
        receipt = json.loads((old / MANIFEST).read_text())
        prior = receipt["build"]
        if (
            profile != "production"
            or prior["profile"] != "production"
            or prior["gpu_arch"] != "gfx1201"
            or prior["source_revision"] != revision
            or prior["patches"]
            != {p.name: digest(p) for p in applied if p.name != "chat-snapshots.patch"}
        ):
            raise ValueError("Plugin source differs from qualified base")
        for name in NATIVE[1:]:
            if digest(old / name) != prior["binaries"][name]:
                raise ValueError("Plugin bytes differ from the original release")
            shutil.copy2(old / name, build / name)
    for name, relative in binaries.items():
        if reuse and name in NATIVE[1:]:
            continue
        if (
            revision == UPSTREAM_2101
            and profile == "production"
            and not (build / relative).is_file()
        ):
            raise ValueError(f"Missing ABI 51 build output {relative}")
        if (build / relative).is_file():
            shutil.copy2(build / relative, build / name)
    artifacts = {
        name: digest(build / name)
        for name in sorted(set(binaries).union(targets, {"libsqlite3.so.0"}))
        if Path(name).name == name and (build / name).is_file()
    }
    if (
        profile == "production"
        and "chat-snapshots" in stack
        and "libsqlite3.so.0" not in artifacts
    ):
        raise ValueError("Missing SQLite runtime for the native chat store")
    if profile == "production" and not set(binaries).issubset(artifacts):
        raise ValueError("Production builds need all matching native artifacts")
    if not artifacts:
        raise ValueError("No compiled artifact found")
    write_json(
        build / MANIFEST,
        {
            "profile": profile,
            "source_revision": revision,
            "image": image,
            "gpu_arch": "gfx1201",
            "compiler": (build / "hip-compiler.txt").read_text().strip(),
            "targets": targets,
            "plugin_runtime": str(old) if reuse else None,
            "binaries": artifacts,
            "patches": {p.name: digest(p) for p in applied},
            "patch_evidence": "verified against baseline"
            if profile == "production"
            else "workspace inventory only",
            "cmake_cache": digest(build / "CMakeCache.txt"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build"])
    parser.add_argument("workspace", type=Path)
    parser.add_argument("image")
    parser.add_argument("targets", nargs="+")
    args = parser.parse_args()
    native_build(args.workspace, args.image, args.targets)
