#!/usr/bin/env bash
set -euo pipefail

script_dir=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
workspace=$(realpath -- "${RAD_BUILD_WORKSPACE:-$script_dir}")
[[ -f $script_dir/qwen_release.py ]] || {
    echo "Missing qwen_release.py" >&2
    exit 1
}
jobs=${RAD_BUILD_JOBS:-8}
image=localhost/radiance-dev:2.5.0-rocm-10.1

if (($# == 0)); then
    set -- radiance
fi

mkdir -p "$workspace/ccache"
receipt="$workspace/build-gfx1201/build-manifest.json"
if [[ -f $receipt ]]; then
    mv -- "$receipt" "$receipt.previous"
fi
podman run --rm --network=none --userns=keep-id \
    --entrypoint=/bin/bash \
    --volume "$workspace:/workspace" \
    --volume /usr/include/sqlite3.h:/usr/local/include/sqlite3.h:ro \
    --volume /usr/include/zstd.h:/usr/local/include/zstd.h:ro \
    --volume /usr/include/zstd_errors.h:/usr/local/include/zstd_errors.h:ro \
    --env CCACHE_DIR=/workspace/ccache --env CCACHE_MAXSIZE=16G \
    "$image" -c '
    set -euo pipefail
    cmake -S /workspace/source -B /workspace/build-gfx1201 -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/radiance \
      -DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=/workspace/gfx1201-only.cmake \
      -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
      -DCMAKE_HIP_COMPILER_LAUNCHER=ccache \
      -DRAD_WITH_HIP=ON -DRAD_WITH_FFMPEG=ON -DRAD_BUILD_TESTS=ON \
      -DRAD_GPU_TARGETS=gfx1201 -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
      -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
      -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm -DCMAKE_HIP_FLAGS=--rocm-path=/opt/rocm
    /opt/rocm/lib/llvm/bin/clang++ --version > /workspace/build-gfx1201/hip-compiler.txt
    if [[ -f /workspace/source/core/mem/chat_store.cpp ]]; then
        cp -L /lib/x86_64-linux-gnu/libsqlite3.so.0 /workspace/build-gfx1201/libsqlite3.so.0
    fi
    jobs=$1
    shift
    nice -n 10 cmake --build /workspace/build-gfx1201 --parallel "$jobs" --target "$@"
  ' bash "$jobs" "$@"
python3 "$script_dir/qwen_release.py" build "$workspace" "$(podman image inspect --format '{{.Id}}' "$image")" "$@"
