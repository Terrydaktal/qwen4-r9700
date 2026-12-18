# Qwen4 native Radiance on the R9700

The live build uses [Radiance 2.10.1 with ABI 51](upstream-2.10.1/README.md). Its versioned patch series, build instructions and measurements are in that directory. The adjacent 2.6 patches remain available for rollback.

The Pi launcher exposes the local telemetry extension and gives each saved chat a stable ID. The native worker reports prefill progress, the most recent completed decode round and speculative counters for that ID. The footer shows the saved disk coverage reported by the worker. A new request still matches the actual token prefix and verifies its saved data before reuse.

The 1,048,576-token profile uses a 262,144-token attention ring and a host mirror. Per-chat disk snapshots store the attention pages, QSA keys and recurrent state needed to resume. The active SQLite store has no configured size cap. It preserves a 24 GiB free-space floor. The older fixed-pool settings in the profile apply to the legacy journal. Snapshot contents are unencrypted and the store is private to the user.

The cache preview submits a projected next turn to the native chat parser and checks its token prefix against the current index. It reports reusable VRAM, RAM and disk tokens plus the cold remainder. For retained images, the CPU media processor supplies the same positioned content keys used by generation. The preview reads the prefix index without running the vision encoder or loading disk pages. When the backend cannot prepare an image, Pi identifies the missing image preview in the footer. When the model unloads, its preview becomes unavailable until the model loads again. [Image cache preview](image-cache-preview.patch)

The native Pi fleet policy supplies one generation slot and enables answer scheduling. Qwen4's `model-settings.json` supplies the weights path, context and cache settings used to render `radiance.yaml`. See the [profile generation and verification commands](../../docs/DEVELOPMENT.md#add-a-model-served-by-native-radiance).

Pi can give a chat priority 1 at the next response boundary and retain that priority through tools. A confirmed tool call gives the same chat up to two seconds to submit its continuation at normal priority. The fleet exposes discovery and lease updates through `GET` and `POST /v1/chat/scheduling?model=qwen4-35b-a3b-uncensored`. Both require the fleet's operator access. Leases can be created and released while the model is unloaded. The `/stats` rows for blocked requests report the scheduling phase and the chat holding admission.

The priority-preemption candidate supports level 2 on the single-rank Qwen4 DFlash2 profile. At a safe step boundary it parks the lower-priority request's recurrent state, replay factors, convolution state and draft window in host RAM. The same request retains its completed attention pages and output stream, then continues from its committed position after the higher-priority answer releases its reservation. If the two contexts cannot fit in the shared page pools, the scheduler uses the response boundary. A larger tool continuation can similarly let a parked response resume and release its pages. Workers that advertise a maximum of 1 use response-boundary priority. [Candidate patch](priority-preemption.patch)

The service uses the [uncensored IQ4R-V4 DFlash2 bundle](https://huggingface.co/davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ4R-V4-DFlash2/tree/ff20563d96af7769ee51483c950d046cd7de5401) with `draft-window: adaptive`. Place its `.rad` in the model directory mounted by the unit and verify SHA-256 `7f14daffec93b70b87ea8799400ec92ddfc0253b06837bd73f38fc2d439ead04`. Create the separate DFlash2 snapshot directory with mode `0700` before starting the service. Keep the MTP model and its snapshot directory together for rollback.

`checkpoint-draft-window-ram` saves the DFlash2 context window alongside each eligible resident checkpoint. A warm chat can reuse one more 2,048-token prefill chunk when that window is available. After a restart, a greedy disk restore selects a checkpoint far enough back to rebuild the full draft window. A later RAM hit can then use the deeper checkpoint. The disk checkpoint payload and tier fingerprint stay compatible. `draft-fixed-greedy` keeps the verification width stable during greedy decoding. Sampled requests still use the adaptive width.

With `draft-window-disk.patch`, the single-rank disk tier can store up to eight recent DFlash2 windows in a private companion directory, about 41 MiB on this model. Each window is verified against the exact checkpoint identity and its own checksum before it can enable drafting on restore. An older or damaged companion leaves the ordinary checkpoint usable. Sampled admission checks independent matching checkpoints in both cache scopes for one that can rebuild the window within the existing bounded replay budget. The patch supports the edit-preview executable as a verified snapshot reference when the kernels, model and snapshot format match. [Restart qualification](../../benchmarks/results/qwen4-draft-window-disk-20261210.json) · [Qualification script](../../experiments/radiance-public/qualify_qwen4_draft_sidecars.py)

The production unit runs Radiance 2.10.1 with response-end checkpointing, paced cache writeback, and reuse of compatible text checkpoints when a screenshot is appended. It reports separate prefill token counts for a tool batch and any queued messages sent with it. It streams previews of array and object arguments for all tools as Qwen generates them. The API server runs inside Radiance. The systemd user unit and fleet policy stay on the system drive. The service uses the following release directories under `/mnt/ai-nvme/llm/qwen/`.

- `services/qwen4/releases/radiance-2.10.1-f6ff5241ecff35e5/` holds the generated profile, GPU preflight script and deployed checksum manifest.
- `runtime/qwen4/releases/radiance-2.10.1-f6ff5241ecff35e5/` holds the executable, four plugins, SQLite and the verified predecessor executable used for snapshot identity.
- `snapshots/qwen4/radiance-2.10.1-dc90f920297f4ff1/` continues to hold the compatible per-chat store after the [parking update](upstream-2.10.1/README.md).

The unit verifies the seven mounted release files and checks GPU availability before startup. The plugin root masks the older libraries supplied by the container. [Release manifest](native.sha256) · [Production verification](qualification.json) · [Previous release](../../benchmarks/results/qwen4-2101-live-20261217.json)

Both backends read weights from `/mnt/ai-nvme/llm/qwen/models`. Qwen3.8 mounts `/mnt/ai-nvme/llm/qwen/snapshots/qwen3.8` directly at `/cache/snapshots` because Podman can omit nested host mounts. [Storage layout verification](../../benchmarks/results/radiance-llm-layout-20261214.json)

Rollback requires the previous service, native binaries and their own tier together. The previous release is `chat-traffic-52138b656ef4620a` and its store is `snapshots/qwen4/chat-snapshots-c802a6df3f681fc1/`. The 2.10.1 service does not inherit the 2.6 snapshot reference. [Previous release verification](../../benchmarks/results/qwen4-chat-traffic-20261217.json)

In exact prefix-resume mode, a new checkpoint records which attention and QSA pages belong to its recurrent state. This matters when two chats share opening tokens but process them in different prefill batches. The reader follows those saved page identities. For older checkpoints it can resume a complete, unbranched chain. If the older index shows competing branches, the worker logs the ambiguity and recomputes from a safe boundary.

On downgrade, the earlier worker can reopen canonical chains. A branch saved with private page identities needs the newer reader for a cache hit. The [GPU qualification probe](../../experiments/radiance-public/qualify_qwen4_greedy_cache.py) records a cold reply and checks its token IDs after a worker restart, with separate evidence for disk and RAM reuse.

## Historical Radiance 2.6 build and qualification

Use the archive for upstream commit `9daa52a91e309dd98982d2e9cb3209eae2bbc734`, with SHA-256 `0b74d45c1a69ef420a25e65b86837a3d4001b2f25811decfd65dbcdcdff4cf58`. Extract pristine copies into `baseline/` and `source/` within the build directory. This commit updates documentation on top of the 2.6.0 release. The local patch includes the disk journal work by johnmosesventura from Radiance PR 727 at `179b8cd0c58f1e510138e46132647b42460309cd`, extended for streamed KV and Pi. The upstream source carries its license and notices. [Pinned upstream archive](https://codeberg.org/StillDeadcode/radiance/archive/9daa52a91e309dd98982d2e9cb3209eae2bbc734.tar.gz) · [Disk tier PR](https://codeberg.org/StillDeadcode/radiance/pulls/727)

Place `Containerfile.dev`, `gfx1201-only.cmake`, `build-native-radiance.sh`, `qwen_release.py` and `native.patch` in the build directory.

```sh
git -C source apply --check ../native.patch
git -C source apply ../native.patch
podman build --target ffmpeg --build-arg JOBS=8 --tag localhost/radiance-ffmpeg:8.1.3 -f baseline/Dockerfile baseline
podman build --tag localhost/radiance-dev:2.5.0-rocm-10.1 -f Containerfile.dev .
./build-native-radiance.sh
```

The development image tag names the existing ROCm toolchain. The source tree determines the server version. Run the 2.6 executable with plugin ABI 48, supplied by the Linux AMD64 Radiance 2.6 runtime image `docker.io/stilldeadcode/radiance@sha256:faa9d6fdc7cccf7dd180270893461c48e81061db1df3e2df60a49045daaf8f6a`. Build the promotion candidate from the full patch stack below.

Give the candidate a fresh private snapshot directory and let it derive its fingerprint from its executable and runtime. The Coherence journal owns checkpoint storage when enabled. Upstream `prefix-cache-save` and `checkpoint-dir` are available independently of the journal. The graceful-save format uses upstream prefix keys, with exact scheduling governed by the upstream prefill grid.

## Roll back to Radiance 2.5

Restore the saved 2.5 unit and profile together. The unit uses image digest `sha256:8d34f9aeff9848da8b3bb7a0f5bccc69293bb238c43f9aca82286343834ce30d`, the image’s architecture and kernels, and the private tier `/mnt/ai-nvme/llm/qwen/snapshots/qwen4/dflash2-fixed.u3p75uhu`. Restore the Qwen4 Pi lifecycle entry for image ID `a523e1b97667482c5f5d848b457ffd715106284b8ae17bcb58431dee3de5e0de`. The original patch stack and build instructions are archived at `~/.local/state/qwen-r9700/diagnostics/20261206-qwen4-radiance-2.5.0-source/`. Its native patch SHA-256 is `58d4d00e3108c17652083e0ab0f6f8ed7060ec79c27c3482c22221b4d9b858be`. Use the archived executable with SHA-256 `0c814ac9f488c70c84ba9a222f80dc03db8ead5c5fda63ed90dcadbc0a1db945`. [2.5 restoration receipt](../../benchmarks/results/qwen4-response-end-20261206.json)

The 2.5 disk tier uses the predecessor executable with SHA-256 `95fd320f341a3484feb1238aefea7d38a44c589438e8bb9c22e52b343db78a68` as its snapshot reference. Preserve its original modification time along with the tier, and verify the tier fingerprint `b293f68356d63c35b3b5b27b496ab1e970d276244656d15a5de43773d0790533` when restoring it. Record the absolute installed paths and hashes of the executable and reference in the service’s `native.sha256` manifest. The unit checks the manifest and uses `check-card.sh` to coordinate access to the R9700. [Disk and RAM qualification](../../benchmarks/results/qwen4-draft-window-resolution-20261206.json)

The port adds `streamed_disk_tier_test` alongside `config_test`, `kvjournal_test`, `kvdisk_test` and `mem_test`. The host-side `front_test` and `sched_test` cover lease access while cold, tool grace and completed-response handover. Pi integration coverage runs with `node --test tests/test_qwen4_telemetry.mjs` from the Coherence root.

## Response-end checkpointing

The `checkpoint-response-end` setting retains the last processed position of a completed response in RAM, including responses that call a tool. Direct capture uses RAM-backed FP32 checkpoint slots. It stores the partial attention page, recurrent and convolution state, and DFlash2 window. The next turn can reuse that state when its rendered tokens and media match. The last sampled token can still require a forward pass alongside the new message and template tokens. A token budget can cut a speculative batch short, so the ordinary prefix cache publishes only complete pages up to the visible processed position. Edits or removed thinking can shorten the shared prefix. After restart or eviction, reuse falls back to disk checkpoints.

Use a separate build directory with the same build files, the patches listed below and a fresh copy of the upstream archive extracted to `source/`. Run the following commands there using the development image.

```sh
git -C source apply ../native.patch
git -C source apply ../response-end-host.patch
git -C source apply ../response-end-kernels.patch
git -C source apply ../response-end-segmented-prefill.patch
git -C source apply ../response-end-long-prefill.patch
git -C source apply ../foreground-cache-writeback.patch
git -C source apply ../image-cache-preview.patch
git -C source apply ../generated-token-continuation.patch
git -C source apply ../request-ownership-and-admission.patch
git -C source apply ../media-text-prefix-cache.patch
git -C source apply ../tool-image-prefill.patch
git -C source apply ../edit-argument-previews.patch
git -C source apply ../chat-snapshots.patch
git -C source apply ../draft-window-disk.patch
git -C source apply ../priority-preemption.patch
./build-native-radiance.sh radiance libr4d qwen4exp_fp8
```

The [argument preview patch](edit-argument-previews.patch) sends provisional array and object fragments in `usage.qwen_tool_argument_previews` for single-choice Qwen Chat Completions streams with `include_usage` enabled. Pi matches each update to the response, call index, tool name and field. The first fragment resets the display parser. A clear event discards the preview at the parameter boundary or on parse fallback. Only the normal argument stream supplies values for tool execution and history.

For the deployed release, follow the [production build and manifest procedure](../../docs/RELEASE_LAYOUT.md). Stop after applying the chat snapshots patch and build the `radiance` and `kvdisk_test` targets with `RAD_PLUGIN_RUNTIME` pointing to the previous qualified structured-previews runtime. For a full rebuild include `libr4d` and `qwen4exp_fp8` and omit that variable. The remaining draft-window and priority patches in the sequence above are for experimental builds.

Install the three matching artifacts from `build-gfx1201/` in the runtime release directory. Install `radiance.yaml` and `check-card.sh` in the matching service release directory. To create the deployed `native.sha256`, keep the digests and order in the source manifest. Resolve the profile against the service directory and the other four entries against the runtime release directory. Write those absolute paths and check the manifest with `sha256sum --strict -c native.sha256` from the service directory. The service mounts each runtime file read-only. [Qualified build and performance measurements](../../benchmarks/results/qwen4-assistant-prefill-20261207.json)

| Build artifact | Path in the service container |
| --- | --- |
| `bin/radiance` | `/opt/radiance/bin/radiance` |
| `radiance_home/architectures/qwen4exp_fp8.so` | `/opt/radiance/share/radiance/architectures/qwen4exp_fp8.so` |
| `radiance_home/kernels/libr4d.so` | `/opt/radiance/share/radiance/kernels/libr4d.so` |

The production unit sets `RADIANCE_QWEN4_CACHE_MATH=split8`, `RADIANCE_QWEN4_SEALED_INPUT=1` and `RADIANCE_QWEN4_PACE_DECODE_WRITEBACK=1`. Its generated profile enables `checkpoint-response-end`. The split count contributes to the disk fingerprint. Start each arithmetic configuration on its own empty snapshot directory and allow the experimental worker to fingerprint its own executable and libraries. Record the artifact hashes, profile and disk fingerprint. For lower-level comparisons of short and long batches, the diagnostic kernel patch applies after `native.patch` and `response-end-host.patch` in a separate source tree. [Diagnostic patch](../../experiments/radiance-public/patches/qwen4-response-parity.patch)

Qualify resumed replies against independent cold runs of the candidate using its actual generated chat history. Compare greedy token IDs and finish reasons for ordinary replies, tool continuations, retained thinking, successive long answers and a token budget ending inside a speculative batch. Include a wholly prefilled branch and a worker restart with verified disk reuse. [Response-end qualification probe](../../experiments/radiance-public/qualify_qwen4_response_end.py)

The media prefix patch keeps segmented prefill for closed text frames before the first media item. Admission, disk lookup and cache previews use the same arithmetic keys for those frames. Qualify the first screenshot after a warm text prefix on an isolated worker and save the synthetic request with `qualify_qwen4_generated_history.py --base WARM_URL --tool-image-warm screenshot.json`. Start the same candidate with an empty cache and use `--base COLD_URL --tool-image-cold screenshot.json` to compare the greedy replies.

Before promoting any custom kernels, measure cold prefill tokens per second and decode tokens per second separately against the shipping kernels. Use the same GPU, model, settings and representative inputs. Confirm zero cached tokens for cold prefill and record the actual prefill duration. Repeat both configurations to establish run-to-run variation. Keep the shipping kernels if either rate regresses beyond that variation. Report continuation time to first token and reused-token counts separately.

### Candidate promotion evidence

Run the promotion verifier from the Coherence root after collecting evidence in an isolated candidate environment. The default command returns success when both receipts qualify. Use `--require cpu` for the CPU checkpoint. The verifier reads local files and reports a result for each stage. Installed profiles continue to use their existing launch verification. [Promotion verifier](../../tools/check_pi_model_promotion.py)

```sh
uv run python tools/check_pi_model_promotion.py --candidate candidate.json --cpu cpu.json --hardware hardware.json
```

Record a candidate JSON document with schema `urn:coherence:native-promotion-candidate:v1` and a UTC `recorded_at` before measuring. Its `pair` identifies the exact model, release, profile and worker.

| Candidate field | Contents |
| --- | --- |
| `pair` | `model`, `release`, `profile` (desktop or opsec), `provider`, `device`, `driver`, `context_window`, `max_output_tokens`, and `input`. Use `["text"]` or `["text", "image"]` for input. |
| `pair` hashes | `profile_sha256`, `sdk_sha256`, `dependency_manifest_sha256`, `image` (OCI image ID), `service_unit_sha256`, `patch_stack_sha256`, `weights_sha256`, `tokenizer_sha256`, `chat_template_sha256`, and `snapshot_abi_sha256`. Record lowercase SHA-256 values without a prefix. The dependency manifest binds the effective external tools, wrappers and Node runtime. |
| `pair.hashes` | Native artifact digests under `radiance`, `libr4d.so`, `qwen4exp_fp8.so`, and `radiance.yaml`, as in the production receipt. |
| `performance_budgets` | Upper bounds for `first_output_ms`, `tool_return_ms`, `handoff_ms`, and `peak_vram_bytes`. Lower bounds for `cold_prefill_tps` and `decode_tps`. |
| Stock comparison | `stock_reference_sha256` identifies the reference build. `arithmetic_max_abs_error` and `max_rate_regression` set the agreed numerical tolerance and fractional median throughput regression limit. |

Both receipts use schema `urn:coherence:native-promotion-evidence:v1`, `kind` equal to `cpu` or `hardware`, the SHA-256 of the candidate JSON bytes as `candidate_sha256`, the observed `pair`, a 32-hex `run_id`, a UTC `observed_at`, and `assertions`. For each named assertion, record `status: "pass"` after it succeeds and attach `evidence: { "path": "relative/path/to/collector.json", "sha256": "…" }`. An unavailable, skipped or failed mandatory assertion prevents that stage from qualifying.

Collector documents use schema `urn:coherence:native-promotion-assertions:v1` and the same `candidate_sha256`, `pair`, `kind`, and `run_id` as the stage receipt. Each entry in the collector's `assertions` records `status` and a list of `raw_evidence` path and SHA-256 pairs. Put all evidence files within the stage receipt directory. Preserve the measured fields in the named collector assertion's `observations` object. The verifier compares these observations with the corresponding values in the stage receipt. Evidence hashes are unsigned. Collectors and their reported observations are trusted operator inputs.

The CPU receipt requires `install-and-model-contract`, `durability-and-compaction`, `tools-and-transports`, `streaming-and-cancellation`, `scheduler-and-admission`, `preview-and-recovery`, `physical-pty`, `physical-vte`, and `coordinated-rollback`. Opsec also requires `opsec-provisioning`. The CPU receipt uses the candidate's intended device and driver fields and identifies the host test build separately with `native_test_mode: "cpu"` and `cpu_native_build_sha256`. The `pty` object records `columns: 106`, `rows: 24`, and `128_kib` and `256_kib` groups with repeated `typing_ms` and `escape_ms` samples. The warmed p95 limits are 25 ms and 50 ms respectively.

Save `pty` and `cpu_native_build_sha256` in the `physical-pty` collector observations.

The hardware receipt requires `native-serving-path`, `priority-and-cancellation`, `compaction-continuity`, `cold-and-warm-continuation`, `disk-restore`, `near-limit-termination`, `disk-namespace-compatibility`, `stock-arithmetic`, `paired-performance`, and `long-tool-residency`. Image-capable profiles also need `vision-and-retained-media`. Record the following measured fields.

- For `disk-restore`, `native_qualification` contains the existing qualification summary for the candidate, including `native_artifacts_sha256`, `passed`, `total`, `cases`, `failed_checks`, and `disk_and_response_end`. The gate requires the existing minimum coverage of 11 text, 11 tool, 18 thinking, 16 budget and 31 long cases. See `qualification.optimized-qualification` in the earlier qualification record for the structure. [Existing qualification record](../../benchmarks/results/qwen4-assistant-prefill-20261207.json)
- Also for `disk-restore`, `disk_restore_control` contains separate invocation IDs in `before_restart`, `after_restart`, and `cold_control_invocation`, prompt hashes in `restored_prompt_sha256` and `cold_prompt_sha256`, full reply token ID hashes in `restored_reply_ids_sha256` and `cold_reply_ids_sha256`, and the `restored_finish` and `cold_finish` reasons. Its `observed_serving` maps every invocation ID to its `serving_config_sha256`, `weights_sha256`, `tokenizer_sha256`, `chat_template_sha256`, and `snapshot_abi_sha256`. Save actual disk reads and cache reuse in the native qualification summary.
- For `long-tool-residency`, `resident_tool_seconds` measures a tool run exceeding 300 seconds with continuous model residency.
- For `paired-performance`, `workloads` maps `ordinary`, `assistant-heavy`, `tool-heavy`, and, for vision models, `media-bearing` to distinct input SHA-256 digests. Key `measurements` by workload, then by performance budget, with at least three observations per metric. The verifier computes nearest-rank p95 ceilings and p05 throughput floors.
- Also for `paired-performance`, `stock_control` identifies the same workloads and weights using `workloads` and `weights_sha256` plus the reference artifact digest in `reference_sha256`. Include at least three `cold_prefill_tps` and `decode_tps` samples per workload under `measurements` and measured `comparisons` and `max_abs_error` under `arithmetic`. The comparison uses the median rates.

Collect the hardware evidence on the intended R9700 and driver using the ordinary serving path. Keep the candidate state directory isolated and rehearse rollback to the previously verified profile and worker before selection.

The earlier 2.5 split8 experiment passed 87 correctness checks on the R9700. One two-turn run reused 4,647 of 4,666 input tokens after a 600-token answer. A long-chat follow-up prefilled 18 tokens and returned its first token in 27 ms. On the 60,000-token synthetic coding workload, pooled decode fell from 403 to 366 tokens/s and cold time to first token rose from 6.49 to 8.44 s. [2.5 qualification and measurements](../../benchmarks/results/qwen4-response-end-20261206.json)

The optimized 2.6 kernel overlaps preparation of the next 16-token GDN tile with the current tile's recurrent update. Short inputs use one group of waves. The hyperconnection kernels and quantized projections specialize the model's tensor shapes and preserve the floating-point operation order. The MoE gather assigns all eight waves in a workgroup to one token's 2,048 output channels when a batch contains at least 1,024 tokens. Smaller batches use the existing gather. All 87 response-end checks passed on the R9700. A long follow-up reused 14,879 of 14,897 tokens and returned its first token in 26 ms. A fresh worker restored 12,288 tokens from disk and reproduced the cold reply.

On the 60,000-token synthetic coding workload, the original 2.6 checkpoint build took 8.42 s to prefill. The optimized build averaged 7.18 s over two fresh workers and the shipping 2.6 kernels took 6.23 s. Pooled decode was 389.8 tokens/s for the optimized build and 389.9 tokens/s for the shipping kernels in the same test window. Both checkpoint builds generated the same 3,491 token IDs and accepted the same 2,830 draft tokens. The shipping kernels generated 4,051 tokens. A separate fixed-output control compares throughput on 513 identical token IDs. Cold prefill still exceeds the shipping time, so this configuration remains opt-in. [R9700 measurements and artifact hashes](../../benchmarks/results/qwen4-speed-recovery-20261206.json)

### Segmented prefill for long user and tool inputs

Segmented prefill requires the matching Qwen4 vocabulary, one generation slot and the segmented architecture module. The response-end build commands above apply the patches in order. [Segmented prefill source and regression tests](response-end-segmented-prefill.patch)

For a completed user message or tool result, the worker selects 1,024-token-aligned spans of its payload. Within each prefill batch, the GDN layers use the shipping scan for those spans and the checkpoint-compatible recurrence for assistant tokens and boundary rows. The other layers keep the ordinary prefill batch size. A raw-token request containing the same input IDs selects the same spans. Cache keys include transitions between the two arithmetic paths.

The 60,000-token coding fixture contained 55,296 rows eligible for the shipping scan. Two fresh candidate workers averaged 6.27 s for cold prefill and 398.0 tokens/s for decode. The shipping 2.6 workers averaged 6.23 s and 389.9 tokens/s. Both builds passed the coding task and produced different answers. On the separate 513-token control, both generated the same IDs and their median decode rates were 669.6 and 660.5 tokens/s respectively. The candidate passed all 87 response-end checks. Its third turn restored 16,005 of 16,023 tokens and produced its first token in 26 ms. A restarted worker recovered 12,288 tokens from disk and matched its independent cold reply. The scan changes the rounding of eligible inputs, so a cold reply can differ from the shipping build. The qualification compares each resumed reply with a full prefill of the candidate's own generated history.

Prompt composition affected cold performance. One 60,000-token user message took 6.15 s on the segmented build and 6.19 s on stock. With four fifths of the same records in previous assistant answers and an empty cache, cold prefill took 6.99 s on the segmented build and 6.16 s on stock. Those assistant rows use the recurrence required to match the state captured during generation. [Per-workload results](../../benchmarks/results/qwen4-speed-recovery-20261206.json)

Run the benchmark from the Coherence root against each isolated worker with a fresh private cache. The receipt includes the input and output token hashes, cache counts, cold prefill time, time to first token, decode throughput and DFlash2 acceptance. [Benchmark source](../../experiments/radiance-public/benchmark_qwen4_response_end.py)

```sh
uv run python experiments/radiance-public/benchmark_qwen4_response_end.py --port 48346 --user-only-control --assistant-history-control --output coding-speed.json
```

### Prefill of previous assistant answers

Apply `response-end-long-prefill.patch` after `response-end-segmented-prefill.patch` in a separate build tree and rebuild the `libr4d` target. The kernel overlaps preparation of 12-token tiles with recurrent-state updates. Its packed expert kernel processes adjacent output columns of the same expert together. These changes retain the checkpoint interval, response-end capture and speculative verification settings. [Kernel patch](response-end-long-prefill.patch)

For an end-to-end comparison, run each command on both builds using the same model and a fresh worker with an empty private tier for every invocation. Each fixture starts with a 60,000-token prefill. The longer prompts have frozen input hashes and a known 580-token answer. The assistant-history fixture also measures free generation and the next turn after a completed answer.

```sh
uv run python experiments/radiance-public/benchmark_qwen4_long_history.py --port 48346 --history tool --output tool-history.json
uv run python experiments/radiance-public/benchmark_qwen4_long_history.py --port 48346 --history assistant --output assistant-history.json
```

### Cache writes during generation

Publishing a long prefix can make tens of thousands of KV pages eligible for disk at once. The GPU gathers those pages into host slots before the disk writer can persist them. The foreground writeback patch lets the engine issue one native batch at a time during decode, with a 32 MiB/s budget for those background copies. Idle intervals and demand copies can use the full transfer size. Periodic state checkpoints continue through their existing writer. [Writeback scheduling patch](foreground-cache-writeback.patch)

Production enables this scheduler behavior with `RADIANCE_QWEN4_PACE_DECODE_WRITEBACK=1`. In qualification, pacing raised immediate tool-continuation decode from 422 to 488 tokens/s and reduced greedy prose generation from 172 to 169 tokens/s. The restarted worker restored 161,792 tokens and reproduced the fixed 580-token answer. [R9700 measurements and replay checks](../../benchmarks/results/qwen4-assistant-prefill-20261207.json)

## Generated-token continuation

The serving adapter retains the exact admitted prompt and sampled output IDs for
completed, single-choice Pi streams on the base model. On the next request it
checks the rendered prefix through the previous end-of-turn marker. Equivalent
ordinary BPE pieces may differ in how they divide those bytes. Control token
IDs, image identity, placement, and rotary geometry must match. If verified,
the adapter appends the new token suffix to the original IDs. Cache admission
still validates the real processed endpoint. The last emitted token can still
need a forward pass.

The retained history is bounded in RAM to eight chats and at most 1,048,576 IDs
per chat. Edited or unsupported history, overlapping streams, and interrupted or
undelivered replies cannot seed an unsafe continuation. The adapter still renders
and tokenizes the full request before reconciling the prefix. Timing receipts
report a fixed decision label and retained token count without text or token IDs.
`server_test` exercises actual streaming admission and usage, including two
inherited images and a new image after the splice. `prefill_test` checks exact
byte matching, control boundaries, and media validation. [Continuation patch](generated-token-continuation.patch)

The isolated R9700 test reproduced different token sequences for the same text.
The follow-up reused 201 tokens and prefilled 20. Its greedy reply matched a
cold request with the same admitted IDs and zero cache hits. The separate
two-image follow-up reused 338 tokens. Repeat the probe on a private worker and
an empty tier. [Candidate identity and results](../../benchmarks/results/qwen4-generated-history-20261207.json)

```sh
uv run python experiments/radiance-public/qualify_qwen4_generated_history.py \
  --url http://127.0.0.1:48346 --images
```

### Qwen3.8 follow-through

- Qwen3.8 has a durable generated-ID journal and a suffix-only encode path. Native
  Qwen4 currently retains sampled history in process and retains exact response-end
  state in RAM. Qwen4 falls back if the template changes the bytes of a tool call.
  Qwen3.8 verifies tool arguments separately and can preserve their serialization
  across that case. After a worker restart Qwen4's existing disk path restores a
  grid checkpoint. Qualify a durable token journal and exact disk endpoints
  separately with interrupted publication, eviction, and restart replay.
  [Qwen3.8 continuation contract](../../docs/CACHE_ROUND_DIAGNOSTICS.md#generated-token-continuation)
- Carry over same-seed sampled replay checks for cancellation during prefill, decode,
  and queueing with a waiting chat. Include varied prefill partitions and draft
  widths. Record cache rejection and termination causes before cleanup so a
  missed capture can be distinguished from a rejected restore. [Qwen3.8 response-end checks](../../docs/RESPONSE_END_CACHE.md)
- Qwen4 has response-boundary handover and stock Pi compaction. Qualify
  prefix-preserving compaction and mid-response handover as independent features.
  Both need ownership and cancellation checks for the model state they transfer.
  [Current backend boundaries](../../docs/DEVELOPMENT.md#model-and-backend-boundaries)


## Persistent chat snapshots

The [chat storage patch](chat-snapshots.patch) adds an opt-in SQLite store.
Set `RAD_CHAT_STORE=1` on the worker and mount a **separate** snapshot
directory. The binary also needs the pinned `libsqlite3.so.0` from the build
image and the standard Zstandard runtime. The build host supplies the SQLite
and Zstandard development headers. The old fixed-pool implementation remains
available for rollback with its own mount and environment.

The engine seals each block and checkpoint with its normal Radiance header.
The writer stores new objects in batches with Zstandard level 1, keeping
incompressible data raw. Each tier has its own fingerprint. Object identity
is the store kind and the engine's 128-bit chain key within that tier.
The manifest records the tip, token count, publication time and ordered slot
IDs in little-endian int32 format. The writer waits for a complete root chain
and matching checkpoint, then atomically replaces that label's manifest.
A shorter compaction can replace a longer snapshot. Reads decompress and
verify the original slot before offering it to the model.

The SQLite `traffic` table records cumulative payload bytes by chat label.
Each new object charges its first writer in the same transaction as the
object. Shared objects incur no extra write charge on reuse. The writer
batches successful reads by requesting chat, including prefetches. An abrupt
exit can lose pending read counts. The totals survive manifest replacement,
collection and cache clears. Unattributed transfers count toward the model
total. Opening an existing store adds the table without changing the snapshot
format. Transfers before tracking began cannot be reconstructed.

The database grows on demand with no application quota. The worker checks
available space before writing blocks and publishing manifests, allowing for
the WAL and the configured 24 GiB free-space reserve. On opening a previously
capped store, it clears the quota without rewriting the snapshots. Insufficient
space leaves prior manifests intact. Memory
eviction, TTL and prefix changes do not delete another chat's objects.
Run [explicit maintenance](../../docs/radiance-cache-cli.md) to recover
unowned space. A disk snapshot contains unencrypted model state.

For the first migration, use `qwen_r9700_lab.kv_snapshot.migrate(source,
destination, expected_fingerprint)` on the AI machine. Source and destination
are model directories. Pass the verified old ABI, use a fresh destination
and preserve the original pool. The importer verifies journal records,
headers, payload checksums and source stability, then publishes only
complete chains. Confirm the source stayed unchanged up to the switch.
After switching, verify the service pins, fingerprint and a live prefetch
before qualifying the new deployment in the dashboard.
