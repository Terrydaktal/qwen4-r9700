# Qwen4 on gfx1201 with Radiance 2.10.1

The live build uses [upstream fb0b4a3c](https://codeberg.org/StillDeadcode/radiance/commit/fb0b4a3cfdf4f810592f1bdb3d02dd1f10fa8949) with the IQ4R v4 DFlash2 model. The five patches replace the 2.6.0 series for this revision. Applying both series mixes plugin ABIs.

| Patch in application order | Responsibility |
|---|---|
| native | Engine, admission, scheduling, prefix accounting, response boundaries and cache identity |
| response-end-kernels | Model graph, GDN and attention integration, fixed reduction rules, IQ4R dispatch and experimental switches |
| chat-snapshots | Per-chat storage, reference counting, restore, pressure handling and transfer lifetime |
| pi-protocol | Request ownership, telemetry, previews, multimodal input and streamed tool parsing |
| qualification | Runtime and protocol regression tests |

## Build from a clean archive

Run from this directory with a local Radiance clone containing the pinned commit. The second path must be new. The preparation script checks the archive digest before it extracts any source. It leaves the checkout alone.

```sh
python3 prepare.py /path/to/radiance /path/to/new-workspace
cd /path/to/new-workspace
RAD_BUILD_PROFILE=production RAD_SOURCE_REVISION=fb0b4a3cfdf4f810592f1bdb3d02dd1f10fa8949 \
    ./build-native-radiance.sh libr4d qwen4exp_fp8 radiance libref libgeneric r4d_selftest
```

The build uses the same ROCm development image, SQLite and zstd headers as the existing native build. The production profile replays the patch series and compares the complete source tree. Its manifest records the server, model plugin, RDNA4, generic and reference kernels, and SQLite. The generic kernel supplies operations such as pooling. IQ4R cannot use the fused dense int8 routed gate. The graph keeps the compatible trellis path for these weights.

For an isolated test, mount the new `bin/radiance` at `/opt/radiance/bin/radiance`, the entire `radiance_home` at `/opt/radiance/share/radiance` and the built SQLite library at the same location used in the deployed unit. Use a private snapshot directory and loopback port. Keep the old snapshot reference unset. The new cache fingerprint separates the arithmetic modes and the old release. Never point this test at a live store.

## Live release and rollback

The active release is `radiance-2.10.1-dc90f920297f4ff1`. For a separate worker, run `python3 bundle.py /path/to/new-workspace/build-gfx1201 /path/to/new-bundle` from this directory. Mount the files from this frozen payload. The script checks each copy against the manifest and refuses an existing target. Rebuilding in a directory that a worker has mounted can invalidate its open libraries. A qualification worker crashed during startup when a rebuild overlapped one trial. The isolated rerun succeeded.

The deployed unit masks the base image’s plugin directory and mounts the four pinned plugins individually. It also checks the executable, SQLite and the YAML profile. Keep the existing model, fixed greedy verification, DFlash2 adaptive window, sealed input, split8 reduction and per-chat SQLite store. Retain the previous unit with its own runtime and snapshot directory for rollback. The current/previous links are inventory pointers. Changing them alone leaves the pinned systemd unit unchanged. [Live receipt](../../../../benchmarks/results/qwen4-2101-live-20261217.json)

## R9700 results, 17 December 2026

The release passed 28 selected CPU suites, 212 checks in ten GPU self-test cases, and the text and tool continuation fixtures. Both continuations matched the initial RAM reply on repeat, on disk after process restart and with no cached tokens. Each disk read recovered 2,048 tokens. RAM supplied 4,647 of 4,666 text tokens and 4,473 of 4,488 tool tokens. The streamed cancellation probe disconnected at first generated IDs, retried with a 32-token limit and reproduced the retry at that limit.

| Cold input | Prefill tok/s, 2.6 → 2.10.1 | First token, seconds | First 128 tok/s | Remaining 256 tok/s |
|---|---:|---:|---:|---:|
| 60,000 | 9,506 → 9,589 | 6.32 → 6.27 | 539 → 555 | 606 → 604 |
| 260,096 | 8,967 → 9,404 | 29.03 → 27.69 | 476 → 502 | 560 → 550 |
| 264,192 | 8,759 → 9,327 | 30.22 → 28.36 | 415 → 431 | 548 → 546 |

These are single observations on synthetic copy prompts with 384 generated tokens. Both builds produced the same IDs on those three prompts. The 260,096-token run followed three short requests from other sessions. Sampled device memory peaked at 25.23 GiB for that run, about 42 MiB above the control. Reported KV miss bytes fell from 79,232,832 to 3,962,880. Mover H2D excludes bulk mirror transfers, so these counters cannot establish total PCIe traffic.

The writing probe used 4,127, 4,128 and 8,192 input tokens, including tails of 31 and 32 rows. Whole-response decode averaged 166.1 → 178.8 tok/s. Text differed across builds. Draft acceptance changed as well. This comparison includes both effects and does not predict the speed of an individual Pi chat.

Run `experiments/radiance-public/qualify_qwen4_residency.py --port PORT 60000 264192` from the inference root on a fresh private worker. Use `--prose 4127 4128 8192` with the port for the writing probe. To reproduce the basic cache checks, use the capture, restore and control modes of `qualify_qwen4_response_end.py`. Never share tiers between different arithmetic configurations.

## Qualification switches

Leave all of the following variables unset in production. Each participates in the snapshot identity.

| Environment flag set to 1 | Effect |
|---|---|
| RAD_Q4_NO_RESIDENT | Disable the post-stage bulk refill as well as direct ring prefill |
| RAD_Q4_NO_DFLASH_FUSION | Disable the optional drafter fusions |
| RAD_Q4_NO_QSA_FUSION | Disable the fused key work list and tail update |
| RAD_Q4_NO_MIXER_SHORTCUT | Disable the final sparse mixer shortcut |
| RAD_Q4_TRIAL_DIRECT_RING | Allow covered prefill to use the ring directly with split8 |
| RAD_Q4_TRIAL_PAIRED | Allow paired int8 QSA to bypass the fixed split rule |

Direct ring prefill changed the text continuation. Paired attention changed both continuations on repeat. Neither passes the cache gate. The shipping combination stages prefill and enables bulk refill, DFlash2, fused QSA key preparation and the output mixer shortcut. It keeps the fixed 2,048-wide mixer reduction and IQ4R constraints.

[Measurements](../../../../benchmarks/results/qwen4-upstream-20261217.json) include observed kernel bands, draft counts, timings, fingerprints and token digests. Trial 3 used the initial candidate. Trial 4 compared the control, conservative mode, direct residency, drafter and QSA changes in sequence. Trial 6 used the guarded build, then disabled refill, then tested paired attention. Trials 8 and 9 compare the shipping configuration with the 2.6 control. Ring prefill confounded the initial drafter and QSA trials. The measurements support an end-to-end comparison, with no separate speed claim for individual fusions or expert kernels.
