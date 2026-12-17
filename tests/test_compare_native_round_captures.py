import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "compare_native_round_captures",
    Path(__file__).resolve().parents[1] / "tools" / "compare_native_round_captures.py",
)
compare_native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare_native)
MS = 1_000_000


def capture(tmp_path, name, *, auxiliary=True, reverse=False, lane=10, **values):
    intervals = []
    activities = []
    for group in range(3):
        t = (3 + group * 20) * MS
        for delay, duration, symbol, stream in (
            (0, 4, int(reverse), lane),
            (1, 2, int(not reverse), lane + 1),
            (2, 3, 2, lane + 2),
            (10, 2, 2, lane + 2),
        ):
            intervals.append(
                [
                    t + delay * MS,
                    duration * MS,
                    symbol,
                    stream,
                    group if symbol < 2 else None,
                ]
            )
        activities.extend(
            [
                [t - 2 * MS, 5 * MS // 2, "host_graph_launch", 0, group],
                [t + 4 * MS, 3 * MS, "copy", 9, None],
                [t + 11 * MS, 3 * MS, "copy", 9, None],
                [t + 3 * MS, 6 * MS, "host_wait", 8, None],
                [t + 8 * MS, MS, "host_dependency", 8, None],
            ]
        )
    doc = {
        "schema": "urn:coherence:native-gpu-round-capture:v1",
        "status": "complete",
        "symbol_sha256": ["a", "b", "c"],
        "intervals": intervals,
        "interval_fields": [
            "relative_start_ns",
            "duration_ns",
            "symbol",
            "lane",
            "launch",
        ],
    }
    if auxiliary:
        doc.update(
            activity_fields=compare_native.ACTIVITY_FIELDS,
            activity_intervals=activities,
            activity_coverage=[
                "copy",
                "memset",
                "host_wait",
                "host_dependency",
                "host_graph_launch",
            ],
        )
    doc.update(values)
    path = tmp_path / (name + ".json")
    path.write_text(json.dumps(doc))
    return compare_native.load(path)


def test_whole_round_includes_other_lanes_and_clips_overlapping_gpu_and_host_activity(
    tmp_path,
):
    result = compare_native.measure(
        capture(tmp_path, "all")[0], minimum_graph_kernels=2
    )
    assert result["median_ms"]["target_busy"] == 4
    whole = result["whole_round"]
    assert whole["cycles"] == whole["cycles_with_correlated_graph_api"] == 2
    assert whole["median_other_kernel_events"] == 2
    assert whole["mean_other_kernel_ms"] == {"c": 5}
    ms = whole["median_ms"]
    assert ms["all_kernel_union"] == 7
    assert ms["other_kernel_union"] == 5
    assert ms["copy_union"] == 6
    assert ms["memset_union"] == 0
    assert ms["host_kernel_launch_union"] is None
    assert ms["host_wait_union"] == 6
    assert ms["host_dependency_union"] == 1
    assert ms["recorded_device_union"] == 11
    assert ms["uncovered_by_device_records"] == 9
    assert ms["post_target_uncovered_by_device_records"] == 9
    assert ms["host_activity_outside_recorded_device"] == 4
    assert ms["uncovered_by_all_records"] == 5
    assert ms["graph_api_entry_to_first_kernel_signed"] == 2
    assert ms["graph_api_return_to_first_kernel_signed"] == -0.5


def test_intervals_straddling_excluded_cycles_are_clipped_to_each_window():
    f = compare_native.clip_cycles
    assert f([(1, 20, "copy"), (8, 2, "wait"), (14, 2, "copy")], [2, 10], [8, 14]) == [
        [(2, 6, "copy")],
        [(10, 4, "copy")],
    ]
    with pytest.raises(ValueError, match="negative"):
        f([(4, -2)], [2], [8])


def test_unknown_coverage_does_not_become_zero_in_delta(tmp_path):
    new = capture(tmp_path, "new", lane=84)
    legacy = capture(tmp_path, "legacy", auxiliary=False)
    report = compare_native.compare(new, legacy, 2)
    assert report["timing_comparison_available"]
    assert report["matched_observed_lane_order"]
    assert report["matched_observed_start_order"]
    assert report["reference"]["round_validation_status"] == "legacy_unverified"
    delta = report["whole_round_sample_minus_reference_ms"]
    assert delta["cycle"] == delta["all_kernel_union"] == 0
    for unavailable in (
        "uncovered_by_device_records",
        "uncovered_by_all_records",
        "copy_union",
    ):
        assert unavailable not in delta
    assert report["reference"]["whole_round"]["median_ms"]["copy_union"] is None
    assert report["other_kernel_ms_per_cycle"][0]["symbol_sha256"] == "c"


def test_same_inventory_does_not_prove_same_execution_order(tmp_path):
    a = capture(tmp_path, "first")
    b = capture(tmp_path, "second", reverse=True)
    report = compare_native.compare(a, b, 2)
    assert report["matched_inventory"]
    assert report["matched_observed_start_order"] is False
    # One symbol on each of two independent streams, with opaque stream IDs.
    assert report["matched_observed_lane_order"]


@pytest.mark.parametrize("status", ["insufficient", "mixed_requests", "state_changed"])
def test_invalid_profile_window_suppresses_regression_attribution(tmp_path, status):
    a = capture(tmp_path, "a", round_validation={"status": status})
    b = capture(tmp_path, "b")
    report = compare_native.compare(a, b, 2)
    assert not report["timing_comparison_available"]
    assert report["matched_inventory"]
    assert report["other_kernel_ms_per_cycle"] == []
    assert not report["sample_minus_reference_ms"]
    assert not report["whole_round_sample_minus_reference_ms"]


def paired_capture(
    tmp_path,
    name,
    phase,
    origin,
    *,
    trace_clock="realtime_aligned",
    graph_id="graph",
    **changes,
):
    rounds = []
    replays = []
    for number in range(3):
        start = origin + (1 + 20 * number) * MS
        rounds.append(
            {
                "round": number,
                "request_id": "request",
                "start_ns": start - MS // 2,
                "end_ns": start + 5 * MS,
                "inside_profile": True,
                "verified_gpu_timing": True,
            }
        )
        replays.append(
            {
                "round": number,
                "request_id": "request",
                "graph_id": graph_id,
                "start_ns": start - 1000,
                "end_ns": start + 5 * MS // 2 + 1000,
            }
        )
    params = {
        "paired": True,
        "pair_id": "pair",
        "worker_trace_id": "worker",
        "clock_id": "boot",
        "capture_phase": phase,
        "trigger": {"request_id": "request", "chat_id": "chat"},
        "profile_window": {
            "start_monotonic_ns": origin,
            "stop_monotonic_ns": origin + 50 * MS,
            "trace_clock": {
                "status": trace_clock,
                "origin_monotonic_ns": origin,
                "uncertainty_ns": 500,
            },
        },
        "round_validation": {
            "status": "matched",
            "rounds": rounds,
            "matched_rounds": [0, 1, 2],
            "full_graph_replays": replays,
        },
    }
    params.update(changes)
    return capture(tmp_path, name, **params)


@pytest.mark.parametrize(
    ("changes", "failure"),
    [
        ({}, None),
        ({"worker_trace_id": "other"}, "different_or_missing_worker_trace_id"),
        ({"pair_id": "other"}, "different_or_missing_pair_id"),
        ({"clock_id": "other"}, "different_or_missing_clock_id"),
        ({"trace_clock": "unverified"}, "insufficient_joined_cycles"),
        ({"graph_id": "wrong"}, "different_graph_instances"),
        (
            {"trigger": {"request_id": "other", "chat_id": "other"}},
            "different_or_missing_owner",
        ),
        (
            {"round_validation": {"status": "matched", "matched_rounds": []}},
            "insufficient_joined_cycles",
        ),
    ],
)
def test_native_pair_checks_same_subject_graph_and_validated_clock(
    tmp_path, changes, failure
):
    first = paired_capture(tmp_path, "first", "slow", 50 * MS)
    second = paired_capture(tmp_path, "second", "recovery", 120 * MS, **changes)
    result = compare_native.compare(first, second, 2)
    assert result["paired_evidence_status"] == (failure or "matched_pair")
    assert result["timing_comparison_available"] == (failure is None)
    if failure is None:
        join = result["sample"]["verified_round_join"]
        assert join == {
            "graphs": 3,
            "bounded_cycles": 2,
            "graph_ids": ["graph"],
            "timings_restricted_to_joined_cycles": True,
        }


def test_phase_bearing_capture_requires_validation_even_with_legacy_schema(tmp_path):
    modern = capture(tmp_path, "modern", capture_phase="slow")
    old = capture(tmp_path, "old")
    report = compare_native.compare(modern, old, 2)
    assert report["sample"]["round_validation_status"] == "insufficient"
    assert not report["timing_comparison_available"]


def test_scheduler_controls_exclude_profiler_entry_exit_and_other_requests(tmp_path):
    events, _ = paired_capture(tmp_path, "controls", "slow", 50 * MS)
    window = events.profile["profile_window"]
    window.update(
        start_call={"monotonic_ns": 45 * MS}, end_call={"monotonic_ns": 105 * MS}
    )
    validation = events.profile["round_validation"]
    for row in validation["rounds"]:
        row.update(scheduled_tokens=8, gpu_elapsed_ms=58.0, computed_tokens=47000)
    for a, b, elapsed, request in (
        (10, 40, 57, "request"),
        (44, 46, 99, "request"),
        (106, 109, 57, "request"),
        (106, 109, 99, "other"),
    ):
        validation["rounds"].append(
            {
                "start_ns": a * MS,
                "end_ns": b * MS,
                "scheduled_tokens": 8,
                "request_id": request,
                "verified_gpu_timing": True,
                "gpu_elapsed_ms": elapsed,
                "computed_tokens": 47000,
            }
        )
    groups = compare_native.scheduler_controls(events)
    assert [row["rounds"] for row in groups.values()] == [1, 3, 1]
    assert [row["median_gpu_ms"] for row in groups.values()] == [57, 58, 57]


def test_graph_join_rejects_uncertain_duplicate_or_unobserved_rounds(tmp_path):
    first = paired_capture(tmp_path, "first", "slow", 50 * MS)
    second = paired_capture(tmp_path, "second", "recovery", 120 * MS)
    profile = second[0].profile
    replays = profile["round_validation"]["full_graph_replays"]
    replays.append(replays[1].copy())
    assert (
        compare_native.compare(first, second, 2)["paired_evidence_status"]
        == "insufficient_joined_cycles"
    )
    replays.pop()
    profile["profile_window"]["trace_clock"]["uncertainty_ns"] = 2 * MS
    assert (
        compare_native.compare(first, second, 2)["paired_evidence_status"]
        == "insufficient_joined_cycles"
    )
