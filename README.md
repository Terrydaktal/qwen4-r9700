# Qwen4

This repository owns the native Radiance patches, experiments and qualification records for Qwen4 on the R9700. The [engine guide](llm/qwen4/README.md) covers inference, scheduling, chat snapshots and the Pi protocol.

```text
llm/qwen4/upstream-2.10.1/  Current patch series, upstream pin and build procedure
llm/qwen4/                  Model configuration, service unit and rollback patches
experiments/radiance-public/  Cache, draft and long-context probes
llm/qwen4/qwen_release.py    Validate native builds and write build receipts
tools/                      Capture and compare native decoding rounds
benchmarks/results/         Qualification receipts
tests/                      Native engine regressions
```

Follow the [2.10.1 build instructions](llm/qwen4/upstream-2.10.1/README.md) to turn the pinned source and matching patches into a qualified runtime. Keep the older 2.6 patch stack separate.

For the integrated CPU checks, place both Qwen checkouts alongside `aimgr`, `pi-client`, `image-inference` and `text-inference`. Run from the parent directory. The generated `inference/` directory is a compatibility view for testing.

```sh
python3 aimgr/tools/link_workspace.py --legacy
cd inference
uv run --frozen python -m pytest -q tests/test_qwen4_residency.py tests/test_native_round_capture.py tests/test_compare_native_round_captures.py tests/test_inference_layout.py
```

The layout tests compare the binary manifest, service unit and model configuration with the recorded release. Deployment and GPU scheduling belong to aimgr.
