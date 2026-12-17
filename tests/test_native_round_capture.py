import hashlib
import json
import os
import queue
import threading
import time
from types import SimpleNamespace

import pytest

from qwen_r9700_lab.radiance_cache_telemetry import NativeRoundCapture


def arm(capture, **overrides):
    capture.directory.mkdir(mode=0o700, exist_ok=True)
    target = capture.directory / "arm.json"
    with target.open("x") as output:
        os.fchmod(output.fileno(), 0o600)
        json.dump(
            {
                "action": "capture_native_gpu_once",
                "worker_trace_id": capture.trace_id,
                "expires_at": time.time() + 60,
                **overrides,
            },
            output,
        )
    return target


def signal(capture, number, *, start_ns=None, end_ns=None, **overrides):
    capture.observe(
        {
            "round": number,
            "request_id": "request",
            "scheduled_tokens": 8,
            "gpu_elapsed_ms": 58,
            "computed_tokens": 45000,
            "success": True,
            "stream_match": True,
            **overrides,
        },
        start_ns,
        end_ns,
    )


def test_one_shot_uses_same_request_and_consecutive_eligible_rounds(
    tmp_path, monkeypatch
):
    capture = NativeRoundCapture(tmp_path / "status", "worker")
    reached = threading.Event()
    received = []

    def hit(directory, trigger, phase, config):
        os.close(directory)
        received.append(
            (
                trigger["computed_tokens"],
                trigger["gpu_elapsed_ms"],
                phase,
                config["paired"],
            )
        )
        reached.set()

    monkeypatch.setattr(capture, "_capture", hit)
    marker = arm(capture)
    for n in range(1, 12):
        signal(capture, n)
    signal(capture, 12, gpu_elapsed_ms=40)
    for n in range(13, 24):
        signal(capture, n)
    signal(capture, 24, request_id="other")
    assert not reached.is_set()
    for n in range(25, 36):
        signal(capture, n, request_id="other")
    assert reached.wait(1) and not marker.exists()
    for n in range(36, 80):
        signal(capture, n)
    assert received == [(45000, 58, "slow", False)]


@pytest.mark.parametrize(
    "wrong",
    [
        "wrong_worker",
        "expired",
        "too_far",
        "symlink",
        "public",
        "fifo",
        "long",
        "prefill",
        "invalid_chat",
        "overlap_thresholds",
    ],
)
def test_refuses_unapproved_capture(tmp_path, wrong):
    capture = NativeRoundCapture(tmp_path / "status", "worker")
    args = {
        "wrong_worker": {"worker_trace_id": "old"},
        "expired": {"expires_at": time.time() - 1},
        "too_far": {"expires_at": time.time() + 10000},
        "invalid_chat": {"paired": True, "chat_id": "private/chat/path"},
        "overlap_thresholds": {"paired": True, "recovery_round_ms": 52},
    }.get(wrong, {})
    marker = arm(capture, **args)
    if wrong == "symlink":
        original = marker.rename(marker.with_suffix(".backup"))
        marker.symlink_to(original)
    if wrong == "public":
        marker.chmod(0o644)
    if wrong == "fifo":
        marker.unlink()
        os.mkfifo(marker, 0o600)
    for n in range(1, 25):
        changes = {
            "long": {"computed_tokens": 229572},
            "prefill": {"job_kind": "prefill"},
        }.get(wrong, {})
        signal(capture, n, **changes)
    assert marker.exists() and not capture.active


CHAT_A, CHAT_B = "a" * 64, "b" * 64
REQUEST_A, REQUEST_B = "c" * 64, "d" * 64
NS_PER_MS = 1_000_000


def measured_round(capture, number, start, end, *, request_id=REQUEST_A, **overrides):
    capture.record_completed_rounds(
        [
            {
                "stage": "main_thread_round",
                "request_id": request_id,
                "round": number,
                "start_ns": start,
                "end_ns": end,
                "duration_ms": (end - start) / NS_PER_MS,
            }
        ]
    )
    signal(
        capture, number, request_id=request_id, start_ns=start, end_ns=end, **overrides
    )


@pytest.mark.parametrize(
    ("filter_chat", "slow_chat", "recovery_request"),
    [(CHAT_A, CHAT_A, REQUEST_A), (None, CHAT_A, REQUEST_B), (None, None, REQUEST_A)],
)
def test_pair_waits_for_recovery_of_the_original_chat(
    tmp_path, monkeypatch, filter_chat, slow_chat, recovery_request
):
    capture = NativeRoundCapture(tmp_path / "worker", "worker")
    launches = queue.Queue()
    monkeypatch.setattr(capture, "_capture", lambda *args: launches.put(args))
    marker = arm(capture, paired=True, chat_id=filter_chat)
    first_window = time.monotonic_ns()

    def rounds(start, count, chat, request, ms):
        for n in range(start, start + count):
            signal(capture, n, chat_id=chat, request_id=request, gpu_elapsed_ms=ms)

    def complete_capture(phase, chat, expected_request, ms):
        fd, trigger, actual_phase, config = launches.get(timeout=2)
        assert actual_phase == phase and trigger["request_id"] == expected_request
        start = first_window + (1000 * NS_PER_MS if phase == "recovery" else 0)
        for i in range(3):
            measured_round(
                capture,
                trigger["round"] + i + 1,
                start + i * 60 * NS_PER_MS,
                start + (i * 60 + ms) * NS_PER_MS,
                request_id=expected_request,
                chat_id=chat,
                gpu_elapsed_ms=ms,
            )
        report = {
            "status": "complete",
            "capture_phase": phase,
            "pair_id": config["pair_id"],
            "profile_window": {
                "start_monotonic_ns": start,
                "stop_monotonic_ns": start + 180 * NS_PER_MS,
            },
        }
        capture.finish(report, fd, config, trigger)
        assert report["round_validation"]["status"] == "matched"
        return report["pair_id"]

    if filter_chat:
        rounds(1, 12, CHAT_B, REQUEST_B, 58)
        assert launches.empty()
    rounds(1, 12, slow_chat, REQUEST_A, 52)
    pair_id = complete_capture("slow", slow_chat, REQUEST_A, 58)
    assert marker.exists() and capture.health()["next_phase"] == "recovery"

    rounds(100, 12, CHAT_B, REQUEST_B, 40)
    rounds(120, 11, slow_chat, recovery_request, 40)
    rounds(131, 1, slow_chat, recovery_request, 47)
    rounds(132, 11, slow_chat, recovery_request, 46)
    assert launches.empty()
    rounds(143, 1, slow_chat, recovery_request, 46)
    assert complete_capture("recovery", slow_chat, recovery_request, 40) == pair_id
    assert not marker.exists()
    assert len(list(capture.directory.glob("capture-*.json"))) == 2


@pytest.mark.parametrize(
    ("problem", "expected_status"),
    [
        ("none", "matched"),
        ("different_speed", "state_changed"),
        ("another_request", "mixed_requests"),
        ("missing_marker", "insufficient"),
        ("missing_round", "insufficient"),
        ("wrong_stream", "insufficient"),
    ],
)
def test_validation_checks_fully_enclosed_rounds_and_retains_controls(
    tmp_path, problem, expected_status
):
    capture = NativeRoundCapture(tmp_path, "worker")
    capture.active = True
    config = {
        "min_context": 35000,
        "max_context": 65000,
        "min_round_ms": 52,
        "recovery_round_ms": 46,
    }
    # Two partial boundary rounds and three complete rounds in the profile window.
    for n in range(1, 6):
        actual = n + 1 if problem == "missing_round" and n >= 3 else n
        measured_round(
            capture,
            actual,
            (n - 1) * 60 * NS_PER_MS,
            n * 60 * NS_PER_MS,
            request_id=REQUEST_B
            if problem == "another_request" and n == 1
            else REQUEST_A,
            gpu_elapsed_ms=40 if problem == "different_speed" and n == 3 else 58,
            stream_match=not (problem == "wrong_stream" and n == 3),
        )
    if problem == "missing_marker":
        del capture.gpu_times[2]
    report = {
        "capture_phase": "slow",
        "profile_window": {
            "start_monotonic_ns": 30 * NS_PER_MS,
            "stop_monotonic_ns": 270 * NS_PER_MS,
        },
    }
    result = capture.validate_rounds(report, config, {"request_id": REQUEST_A})
    assert result["status"] == expected_status
    if problem == "none":
        assert result["matched_rounds"] == [2, 3, 4]
        assert [row["inside_profile"] for row in result["rounds"]] == [
            False,
            True,
            True,
            True,
            False,
        ]


def test_native_rows_scrub_symbols_and_allowlist_hip_calls_and_gpu_copies():
    secret = "SENSITIVE_DUMMY_CHAT_MARKER"

    def event(kind, device, start, name=secret):
        return SimpleNamespace(
            activity_type=lambda: kind,
            device_type=lambda: device,
            name=lambda: name,
            start_ns=lambda: start,
            end_ns=lambda: start + 15,
            device_resource_id=lambda: 9823,
            linked_correlation_id=lambda: 71,
            correlation_id=lambda: 0,
        )

    result = SimpleNamespace(
        trace_start_ns=lambda: 900,
        events=lambda: [
            event("CONCURRENT_KERNEL", "DeviceType.CUDA", 1000),
            event("USER_ANNOTATION", "DeviceType.CPU", 1),
            event("GPU_MEMCPY", "DeviceType.CUDA", 1020),
            event("kernel", "DeviceType.CUDA", 1030),
            event("HIP_RUNTIME", "DeviceType.CPU", 1040, "hipGraphLaunch"),
            event("HIP_RUNTIME", "DeviceType.CPU", 1050, secret),
            event("USER_ANNOTATION", "DeviceType.CPU", 1060, "hipGraphLaunch"),
            event("HIP_RUNTIME", "DeviceType.CPU", 1070, "hipStreamWaitEvent"),
            event("HIP_RUNTIME", "DeviceType.CPU", 1080, "hipStreamSynchronize"),
        ],
    )
    report = NativeRoundCapture.kernel_times(result)
    assert report["symbol_sha256"] == [hashlib.sha256(secret.encode()).hexdigest()]
    assert report["intervals"] == [[100, 15, 0, 0, 0], [130, 15, 0, 0, 0]]
    assert report["activity_intervals"] == [
        [120, 15, "copy", 0, 0],
        [140, 15, "host_graph_launch", 0, 0],
        [170, 15, "host_dependency", 0, 0],
        [180, 15, "host_wait", 0, 0],
    ]
    assert secret not in json.dumps(report)


def test_graph_replay_hook_preserves_execution_and_worker_local_identity(monkeypatch):
    from qwen_r9700_lab import radiance_cache_telemetry as telemetry

    class GraphManager:
        def __init__(self):
            self.graphs = {"descriptor": object()}

        def run_fullgraph(self, desc):
            return self.graphs[desc]

    rows = []
    capture = SimpleNamespace(arm=None, active=False)
    recorder = SimpleNamespace(
        trace_id="worker",
        native_capture=capture,
        emit=lambda *args: rows.append(args),
        round_sample_errors=0,
    )
    monkeypatch.setattr(telemetry, "_recorder", recorder)
    monkeypatch.setattr(telemetry, "_round", {"request_id": REQUEST_A, "round": 4})
    telemetry.install_graph_capture_hook(GraphManager)
    telemetry.install_graph_capture_hook(GraphManager)
    manager = GraphManager()
    graph = manager.graphs["descriptor"]
    assert manager.run_fullgraph("descriptor") is graph and rows == []
    capture.active = True
    for _ in range(2):
        assert manager.run_fullgraph("descriptor") is graph
    assert len(rows) == 2
    stage, start, end, context = rows[0]
    assert stage == "full_graph_replay" and start <= end
    assert context["round"] == 4 and context["request_id"] == REQUEST_A
    graph_id = context["graph_id"]
    assert len(graph_id) == 64 and graph_id == rows[1][3]["graph_id"]
    manager.graphs["descriptor"] = object()
    manager.run_fullgraph("descriptor")
    assert rows[2][3]["graph_id"] != graph_id
    with pytest.raises(KeyError):
        manager.run_fullgraph("absent")
    assert len(rows) == 3 and recorder.round_sample_errors == 0


def test_clock_calibration_rejects_offset_steps_and_unknown_trace_clock():
    before = {
        "monotonic_ns": 9_000_000,
        "realtime_ns": 109_000_000,
        "uncertainty_ns": 1,
    }
    start = {
        "monotonic_ns": 10_000_000,
        "realtime_ns": 110_000_000,
        "uncertainty_ns": 6,
    }
    stop = {"monotonic_ns": 50_000_000, "realtime_ns": 150_000_010, "uncertainty_ns": 5}
    result = NativeRoundCapture.trace_clock(109_500_000, before, start, stop)
    assert result["status"] == "realtime_aligned"
    assert result["origin_monotonic_ns"] == 9_500_000 and result["uncertainty_ns"] >= 10
    for origin, real_stop in [(12_345, 150_000_010), (109_500_000, 148_000_000)]:
        result = NativeRoundCapture.trace_clock(
            origin, before, start, {**stop, "realtime_ns": real_stop}
        )
        assert result["status"] == "unverified" and "origin_monotonic_ns" not in result


def test_operator_cli_binds_to_current_worker_and_publishes_atomically(tmp_path):
    import importlib.util
    from pathlib import Path

    tool = Path(__file__).resolve().parents[1] / "tools/arm_native_round_capture.py"
    spec = importlib.util.spec_from_file_location("arm_native_capture_tool", tool)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    prefix = tmp_path / "worker"
    trace_id = "b" * 32
    health_file = tmp_path / "worker-cache-jobs-health.json"
    health = {
        "trace_id": trace_id,
        "gpu_rounds": {"completed": 9},
        "native_gpu_capture": {"supported": True},
    }
    health_file.write_text(json.dumps(health))
    with pytest.raises(ValueError):
        module.arm(prefix, paired=True, chat_id=CHAT_A)
    directory = module.arm(prefix)
    assert not (directory / "arm.json").stat().st_mode & 0o077
    with pytest.raises(FileExistsError):
        module.arm(prefix)
    capture = NativeRoundCapture(prefix, trace_id)
    fd = capture._directory_fd()
    try:
        markers = capture.read_arm(fd)
        assert (
            markers["min_context"],
            markers["max_context"],
            markers["min_round_ms"],
        ) == (35000, 65000, 52)
        assert markers["paired"] is False
    finally:
        os.close(fd)

    # A stale private marker can survive a worker restart or expire when idle.
    # Renewing it must preserve an unexpired arm on every subsequent attempt.
    marker = directory / "arm.json"
    existing = json.loads(marker.read_text())
    existing["expires_at"] = time.time() - 1
    marker.write_text(json.dumps(existing))
    health["native_gpu_capture"]["paired_supported"] = True
    health_file.write_text(json.dumps(health))
    module.arm(prefix, paired=True, chat_id=CHAT_A, recovery=42, seconds=1800)
    updated = json.loads(marker.read_text())
    assert updated["paired"] and updated["chat_id"] == CHAT_A
    assert (
        updated["recovery_round_ms"] == 42 and updated["expires_at"] > time.time() + 600
    )
    with pytest.raises(FileExistsError):
        module.arm(prefix)
    assert json.loads(marker.read_text()) == updated


def test_health_reports_which_half_expired_without_a_new_decode_round(
    tmp_path, monkeypatch
):
    capture = NativeRoundCapture(tmp_path / "worker", "worker")
    now = time.time()
    arm(capture, paired=True, expires_at=now + 2)
    capture.poll()
    assert capture.health()["armed"]
    capture.phase = "recovery"
    monkeypatch.setattr(time, "time", lambda: now + 3)
    for _ in range(2):
        capture.checked_at = 0
        capture.poll()
        assert not capture.health()["armed"]
        assert capture.health()["last_result"] == "expired_waiting_for_recovery"


def test_compare_native_with_synthetic_trace_with_overlap_and_missing_tail(tmp_path):
    import importlib.util
    from pathlib import Path

    tool = (
        Path(__file__).resolve().parents[1] / "tools/compare_native_round_captures.py"
    )
    spec = importlib.util.spec_from_file_location("compare_native_capture_tool", tool)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sym = hashlib.sha256(b"gemm").hexdigest()
    rows = []
    events = []
    for i in range(4):
        t = i * 2000
        events.append(
            {
                "ph": "X",
                "name": "hipGraphLaunch",
                "cat": "hip_runtime",
                "args": {"correlation": i},
            }
        )
        for j in range(3 if i < 3 else 1):
            events.append(
                {
                    "ph": "X",
                    "name": "gemm",
                    "cat": "kernel",
                    "ts": (t + 100 * j) / 1000,
                    "dur": 0.125,
                    "args": {"correlation": i},
                }
            )
            rows.append([t + 100 * j, 125, 0, 0, i])
    native = {
        "schema": "urn:coherence:native-gpu-round-capture:v1",
        "status": "complete",
        "symbol_sha256": [sym],
        "intervals": rows,
        "interval_fields": [
            "relative_start_ns",
            "duration_ns",
            "symbol",
            "lane",
            "launch",
        ],
    }
    src, ref = tmp_path / "native.json", tmp_path / "ref.json"
    src.write_text(json.dumps(native))
    ref.write_text(json.dumps({"traceEvents": events}))
    a, b = module.load(src), module.load(ref)
    report = module.compare(a, b, minimum_graph_kernels=3)
    assert report["matched_inventory"] and report["sample"]["bounded_cycles"] == 2
    assert report["sample"]["median_ms"]["target_busy"] == 0.000325
    assert report["per_kernel_ms_per_graph"] == [
        {
            "symbol_sha256": sym,
            "reference_symbol": "gemm",
            "sample_ms": 0.000375,
            "reference_ms": 0.000375,
            "delta_ms": 0,
        }
    ]
    mismatched = [(t, d, "other", g) for t, d, _, g in a[0]]
    assert not module.compare((mismatched, {}), b, minimum_graph_kernels=3)[
        "matched_inventory"
    ]
