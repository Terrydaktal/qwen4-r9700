#!/usr/bin/env python3
"""Compare FULL decode cycles between native captures or a Kineto Chrome trace.

For a paired worker run, pass the slow capture first and its recovery second.
Paired timing attribution requires a validated same-worker pair, verified clock
alignment, and consecutive scheduler rounds joined through correlated graph
launches. Earlier native and raw traces can still be compared by inventory.
"""

import argparse
import gzip
import hashlib
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import groupby, pairwise
from pathlib import Path
from statistics import median

GPU_KINDS = ("copy", "memset")
HOST_KINDS = (
    "host_graph_launch",
    "host_kernel_launch",
    "host_wait",
    "host_dependency",
    "dispatch_enqueue",
)
AUX_KINDS = (*GPU_KINDS, *HOST_KINDS)
ACTIVITY_FIELDS = ["relative_start_ns", "duration_ns", "kind", "lane", "launch"]


class KernelEvents(list):
    """Keep the original (time, duration, symbol, launch) API for offline callers."""

    def __init__(self):
        super().__init__()
        self.lanes = []
        self.activities = []
        self.activity_coverage = set()
        self.validation = "legacy_unverified"
        self.profile = {}

    def kernel(self, start, duration, symbol, launch, lane):
        self.append((start, duration, symbol, launch))
        self.lanes.append(lane)


def chrome_activity(category, name):
    if category in ("gpu_memcpy", "gpu_memset"):
        return "copy" if category == "gpu_memcpy" else "memset"
    if category not in ("cuda_runtime", "hip_runtime", "cuda_driver", "hip_driver"):
        return None
    for prefix in ("hip", "cuda", "cu"):
        if name.startswith(prefix):
            return {
                "GraphLaunch": "host_graph_launch",
                "LaunchKernel": "host_kernel_launch",
                "ModuleLaunchKernel": "host_kernel_launch",
                "ExtModuleLaunchKernel": "host_kernel_launch",
                "StreamWaitEvent": "host_dependency",
                "DeviceSynchronize": "host_wait",
                "StreamSynchronize": "host_wait",
                "EventSynchronize": "host_wait",
            }.get(name[len(prefix) :].split("_", 1)[0])
    return None


def load(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as source:
        data = json.load(source)
    events = KernelEvents()
    if data.get("schema") in (
        "urn:coherence:native-gpu-round-capture:v1",
        "urn:coherence:native-gpu-round-capture:v2",
    ):
        if data.get("status") != "complete":
            raise ValueError(f"capture status {data.get('status')!r}")
        symbols = data["symbol_sha256"]
        if data["interval_fields"] != [
            "relative_start_ns",
            "duration_ns",
            "symbol",
            "lane",
            "launch",
        ]:
            raise ValueError("unexpected native interval format")
        names = dict(zip(symbols, data.get("symbol_family", [])))
        for t, d, i, lane, group in data["intervals"]:
            if type(i) is not int or not 0 <= i < len(symbols):
                raise ValueError("invalid native symbol index")
            events.kernel(t, d, symbols[i], group, lane)
        if "activity_intervals" in data:
            if data.get("activity_fields") != ACTIVITY_FIELDS:
                raise ValueError("unexpected auxiliary activity format")
            for t, d, kind, lane, group in data["activity_intervals"]:
                if kind in AUX_KINDS:
                    events.activities.append((t, d, kind, lane, group))
            events.activity_coverage.update(
                k for k in data.get("activity_coverage", []) if k in AUX_KINDS
            )
        if (
            "round_validation" in data
            or "capture_phase" in data
            or data["schema"].endswith(":v2")
        ):
            events.validation = data.get("round_validation", {}).get(
                "status", "insufficient"
            )
        events.profile = {
            key: data[key]
            for key in (
                "worker_trace_id",
                "clock_id",
                "pair_id",
                "capture_phase",
                "paired",
                "trigger",
                "profile_window",
                "round_validation",
            )
            if key in data
        }
    else:
        trace = data["traceEvents"]
        launches = {
            e.get("args", {}).get("correlation")
            for e in trace
            if e.get("ph") == "X"
            and chrome_activity(e.get("cat"), e.get("name", "")) == "host_graph_launch"
        }
        launches.discard(None)
        names, hashes = {}, {}
        for e in trace:
            if e.get("ph") != "X" or "ts" not in e or "dur" not in e:
                continue
            category, name = e.get("cat"), e.get("name", "")
            kind = chrome_activity(category, name)
            if category != "kernel" and not kind:
                continue
            start, duration = round(e["ts"] * 1000), round(e["dur"] * 1000)
            args = e.get("args", {})
            correlation = args.get("correlation")
            if kind:
                events.activities.append(
                    (start, duration, kind, e.get("tid"), correlation)
                )
                continue
            if name not in hashes:
                identifier = hashlib.sha256(name.encode()).hexdigest()
                names[identifier] = name
                hashes[name] = identifier
            events.kernel(
                start,
                duration,
                hashes[name],
                correlation if correlation in launches else None,
                args.get("stream", e.get("tid")),
            )
    events.activity_coverage.update(kind for _, _, kind, _, _ in events.activities)
    return events, names


def busy_ns(intervals):
    end = None
    busy = 0
    for t, d, *_ in sorted(intervals):
        busy += d if end is None else max(0, t + d - max(t, end))
        end = t + d if end is None else max(end, t + d)
    return busy


def digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def clip_cycles(intervals, starts, ends):
    """Clip every observed interval to the complete graph-to-graph cycles it touches."""
    result = [[] for _ in starts]
    for t, d, *detail in intervals:
        if d < 0:
            raise ValueError("negative activity duration")
        i = bisect_right(ends, t)
        while i < len(starts) and starts[i] < t + d:
            start, end = max(starts[i], t), min(ends[i], t + d)
            if end > start:
                result[i].append((start, end - start, *detail))
            i += 1
    return result


def whole_round(events, cycles):
    coverage = getattr(events, "activity_coverage", set())
    activities = getattr(events, "activities", [])
    starts, ends = [c[0] for c in cycles], [c[1] for c in cycles]
    kernel_windows = clip_cycles(events, starts, ends)
    activity_windows = clip_cycles(activities, starts, ends)
    launches = defaultdict(list)
    for t, d, kind, _, group in activities:
        if kind == "host_graph_launch" and group is not None:
            launches[group].append((t, t + d))

    measurements = defaultdict(list)
    non_target_durations = Counter()
    kernel_counts, other_counts = [], []
    launch_lead, launch_return_lead = [], []
    for (start, end, target_group, target_end), kernels, activity in zip(
        cycles, kernel_windows, activity_windows
    ):
        by_kind = defaultdict(list)
        for t, d, kind, _, _ in activity:
            by_kind[kind].append((t, d))
        all_kernels = [(t, d) for t, d, _, _ in kernels]
        other_kernels = [(t, d) for t, d, _, group in kernels if group != target_group]
        for _, d, symbol, group in kernels:
            if group != target_group:
                non_target_durations[symbol] += d
        kernel_counts.append(len(kernels))
        other_counts.append(len(other_kernels))
        device = all_kernels + by_kind["copy"] + by_kind["memset"]
        host = [interval for kind in HOST_KINDS for interval in by_kind[kind]]
        gpu_time = busy_ns(device)
        period = end - start
        measurements["cycle"].append(period)
        measurements["all_kernel_union"].append(busy_ns(all_kernels))
        measurements["other_kernel_union"].append(busy_ns(other_kernels))
        measurements["recorded_device_union"].append(gpu_time)
        measurements["uncovered_by_device_records"].append(period - gpu_time)
        measurements["post_target_span"].append(end - target_end)
        post_device = [
            (max(t, target_end), t + d - max(t, target_end))
            for t, d in device
            if t + d > target_end
        ]
        measurements["post_target_uncovered_by_device_records"].append(
            end - target_end - busy_ns(post_device)
        )
        for kind in coverage:
            measurements[kind + "_union"].append(busy_ns(by_kind[kind]))
        if coverage.intersection(HOST_KINDS):
            observed = busy_ns(device + host)
            measurements["host_activity_outside_recorded_device"].append(
                observed - gpu_time
            )
            measurements["uncovered_by_all_records"].append(period - observed)
        # An API is allowed to return after the actual first device kernel began.
        # These are signed, correlated boundary timings, not per-node queue delays.
        if len(launches[target_group]) == 1:
            entry, leave = launches[target_group][0]
            launch_lead.append(start - entry)
            launch_return_lead.append(start - leave)
    metrics = {key: median(v) / 1e6 for key, v in measurements.items()}
    for kind in AUX_KINDS:
        metrics.setdefault(kind + "_union", None)
    for k in ("host_activity_outside_recorded_device", "uncovered_by_all_records"):
        metrics.setdefault(k, None)
    metrics["graph_api_entry_to_first_kernel_signed"] = (
        median(launch_lead) / 1e6 if launch_lead else None
    )
    metrics["graph_api_return_to_first_kernel_signed"] = (
        median(launch_return_lead) / 1e6 if launch_return_lead else None
    )
    return {
        "cycles": len(cycles),
        "activity_kinds_available": sorted(coverage),
        "cycles_with_correlated_graph_api": len(launch_lead),
        "median_kernel_events": median(kernel_counts),
        "median_other_kernel_events": median(other_counts),
        "median_ms": metrics,
        "mean_other_kernel_ms": {
            symbol: d / (len(cycles) * 1e6)
            for symbol, d in non_target_durations.items()
        },
    }


def observed_order(events):
    # Equal device timestamps cannot establish relative launch order.
    return [
        sorted(row[2] for row in simultaneous)
        for _, simultaneous in groupby(events, key=lambda row: row[0])
    ]


def scheduler_controls(events):
    profile = getattr(events, "profile", {})
    window = profile.get("profile_window", {})
    validation = profile.get("round_validation", {})
    result = {}
    if not window:
        return result
    starts = window.get("start_call", {}).get("monotonic_ns")
    ends = window.get("end_call", {}).get("monotonic_ns")
    groups = defaultdict(list)
    request = profile.get("trigger", {}).get("request_id")
    for row in validation.get("rounds", ()):
        if (
            not request
            or row.get("request_id") != request
            or row.get("scheduled_tokens") != 8
            or not row.get("verified_gpu_timing")
        ):
            continue
        if row.get("inside_profile"):
            groups["during"].append(row)
        elif type(starts) is int and row["end_ns"] <= starts:
            groups["before_profiler_start_call"].append(row)
        elif type(ends) is int and row["start_ns"] >= ends:
            groups["after_profiler_stop_return"].append(row)
    for label in ("before_profiler_start_call", "during", "after_profiler_stop_return"):
        rows = groups[label]
        gpu = [r["gpu_elapsed_ms"] for r in rows if r.get("gpu_elapsed_ms") is not None]
        contexts = [
            r["computed_tokens"] for r in rows if type(r.get("computed_tokens")) is int
        ]
        result[label] = {
            "rounds": len(rows),
            "context_tokens_range": [min(contexts), max(contexts)]
            if contexts
            else None,
            "median_gpu_ms": median(gpu) if gpu else None,
            "median_main_thread_ms": median(
                (r["end_ns"] - r["start_ns"]) / 1e6 for r in rows
            )
            if rows
            else None,
        }
    return result


def joined_graphs(events, candidates, signature):
    """Join a GPU launch group through its host GraphLaunch to one validated round."""
    profile = getattr(events, "profile", {})
    window = profile.get("profile_window", {})
    clock = window.get("trace_clock", {})
    origin = clock.get("origin_monotonic_ns")
    error = clock.get("uncertainty_ns")
    if (
        clock.get("status") != "realtime_aligned"
        or type(origin) is not int
        or type(error) is not int
        or error < 0
    ):
        return {}
    start, stop = window.get("start_monotonic_ns"), window.get("stop_monotonic_ns")
    if type(start) is not int or type(stop) is not int or stop <= start:
        return {}
    val = profile.get("round_validation", {})
    if val.get("status") != "matched" or val.get("dropped_records", 0):
        return {}
    request = profile.get("trigger", {}).get("request_id")
    if not request:
        return {}
    numbers = set(val.get("matched_rounds", ()))
    rounds = {
        r["round"]
        for r in val.get("rounds", ())
        if r.get("round") in numbers
        and r.get("request_id") == request
        and r.get("inside_profile")
        and r.get("verified_gpu_timing")
        and start <= r["start_ns"] <= r["end_ns"] <= stop
    }
    replays = [
        r
        for r in val.get("full_graph_replays", ())
        if r.get("round") in rounds
        and r.get("request_id") == request
        and r.get("graph_id")
        and start <= r["start_ns"] <= r["end_ns"] <= stop
    ]
    launches = defaultdict(list)
    for t, d, kind, _, group in events.activities:
        if kind == "host_graph_launch" and group is not None:
            launches[group].append((origin + t, origin + t + d))
    joined = {}
    for _, inventory, graph in candidates:
        launch = graph[0][3]
        if inventory != signature or len(launches[launch]) != 1:
            continue
        entry, leave = launches[launch][0]
        first_kernel = origin + graph[0][0]
        last_kernel = origin + max(t + duration for t, duration, *_ in graph)
        if first_kernel - error < start or last_kernel + error > stop:
            continue
        # Host clocks must cover the entire API call, including conversion error.
        bracket = [
            r
            for r in replays
            if r["start_ns"] <= entry - error and leave + error <= r["end_ns"]
        ]
        if len(bracket) == 1:
            r = bracket[0]
            joined[launch] = (r["round"], r["graph_id"])
    used = Counter(r for r, _ in joined.values())
    return {g: value for g, value in joined.items() if used[value[0]] == 1}


def paired_evidence(sample, reference):
    a, b = (getattr(e, "profile", {}) for e in (sample, reference))
    if not (a.get("paired") and b.get("paired")):
        return "external_reference"
    if a.get("capture_phase") != "slow" or b.get("capture_phase") != "recovery":
        return "wrong_capture_phases"
    for key in ("pair_id", "worker_trace_id", "clock_id"):
        if not a.get(key) or a[key] != b.get(key):
            return "different_or_missing_" + key
    slow, recovery = a.get("trigger", {}), b.get("trigger", {})
    owner = "chat_id" if slow.get("chat_id") else "request_id"
    if not slow.get(owner) or slow[owner] != recovery.get(owner):
        return "different_or_missing_owner"
    first, second = (p.get("profile_window", {}) for p in (a, b))
    timestamps = [
        w.get(k)
        for w in (first, second)
        for k in ("start_monotonic_ns", "stop_monotonic_ns")
    ]
    if (
        not all(type(t) is int for t in timestamps)
        or not timestamps[0] < timestamps[1] <= timestamps[2] < timestamps[3]
    ):
        return "invalid_profile_windows"
    return "matched_pair"


def measure(events, minimum_graph_kernels=500, require_round_join=False):
    groups = defaultdict(list)
    lanes = getattr(events, "lanes", None)
    for index, event in enumerate(events):
        if event[1] < 0:
            raise ValueError("negative kernel duration")
        if event[3] is not None:
            groups[event[3]].append(
                (*event, lanes[index] if lanes is not None else None)
            )
    candidates = []
    for g in groups.values():
        if len(g) >= minimum_graph_kernels:
            g.sort(key=lambda event: event[0])
            signature = tuple(sorted(Counter(e[2] for e in g).items()))
            candidates.append((g[0][0], signature, g))
    if not candidates:
        raise ValueError("missing correlated FULL target graphs")
    inventories = Counter(s for _, s, _ in candidates).most_common()
    signature, count = inventories[0]
    if count < 3 or (len(inventories) > 1 and inventories[1][1] == count):
        raise ValueError(
            "need at least three target graphs with an unambiguous inventory"
        )
    candidates.sort(key=lambda row: row[0])
    joined = joined_graphs(events, candidates, signature)
    joined_cycles = []
    for (t, s, g), (u, v, h) in pairwise(candidates):
        current, following = joined.get(g[0][3]), joined.get(h[0][3])
        if (
            s == v == signature
            and current
            and following
            and following[0] == current[0] + 1
            and current[1] == following[1]
        ) and max(start + duration for start, duration, *_ in g) <= u:
            joined_cycles.append((g[0][3], h[0][3]))
    joined_groups = {group for pair in joined_cycles for group in pair}
    use_join = require_round_join and bool(joined_cycles)
    totals = Counter()
    busy, gaps, span, round_elapsed = [], [], [], []
    start_orders, lane_orders = Counter(), Counter()
    for _, inventory, g in candidates:
        if inventory != signature or (use_join and g[0][3] not in joined_groups):
            continue
        start_orders[digest(observed_order(g))] += 1
        if all(e[4] is not None for e in g):
            lane_symbols = defaultdict(list)
            for event in g:
                lane_symbols[event[4]].append(event)
            # Stream IDs are local to each capture, so compare lanes by the
            # observed sequence on each lane rather than by their numeric IDs.
            lane_orders[
                digest(sorted(observed_order(lane) for lane in lane_symbols.values()))
            ] += 1
        for _, d, symbol, _, _ in g:
            totals[symbol] += d
        duration = max(t + d for t, d, *_ in g) - g[0][0]
        occupied = busy_ns([(t, d) for t, d, *_ in g])
        span.append(duration)
        busy.append(occupied)
        gaps.append(duration - occupied)
    cycles = []
    for (t, s, group), (u, v, following) in pairwise(candidates):
        if use_join and (group[0][3], following[0][3]) not in joined_cycles:
            continue
        if s == v == signature:
            round_elapsed.append(u - t)
            target_end = max(start + duration for start, duration, *_ in group)
            if target_end <= u:
                cycles.append((t, u, group[0][3], target_end))
    if not round_elapsed:
        raise ValueError("no consecutive complete target graphs")
    return {
        "graphs": len(span),
        "matched_inventory_graphs": count,
        "verified_round_join": {
            "graphs": len(joined),
            "bounded_cycles": len(joined_cycles),
            "timings_restricted_to_joined_cycles": use_join,
            "graph_ids": sorted({joined[group][1] for group in joined_groups}),
        },
        "round_validation_status": getattr(events, "validation", "legacy_unverified"),
        "scheduler_controls": scheduler_controls(events),
        "observed_start_order_sha256_counts": dict(start_orders),
        "observed_lane_order_sha256_counts": dict(lane_orders),
        "whole_round": whole_round(events, cycles) if cycles else None,
        "observed_large_graphs": len(candidates),
        "bounded_cycles": len(round_elapsed),
        "kernels_per_graph": sum(n for _, n in signature),
        "inventory_sha256": hashlib.sha256(json.dumps(signature).encode()).hexdigest(),
        "median_ms": {
            k: median(v) / 1e6
            for k, v in (
                ("target_span", span),
                ("target_busy", busy),
                ("target_gaps", gaps),
                ("target_start_to_next_target_start", round_elapsed),
            )
        },
        "mean_kernel_ms": {k: total / (1e6 * len(span)) for k, total in totals.items()},
    }


def compare(sample, reference, minimum_graph_kernels=500):
    pair_status = paired_evidence(sample[0], reference[0])
    native_pair = pair_status == "matched_pair"
    a = measure(sample[0], minimum_graph_kernels, native_pair)
    b = measure(reference[0], minimum_graph_kernels, native_pair)
    if native_pair:
        joins = [part["verified_round_join"] for part in (a, b)]
        if not all(j["bounded_cycles"] for j in joins):
            pair_status = "insufficient_joined_cycles"
        elif (
            len(joins[0]["graph_ids"]) != 1
            or joins[0]["graph_ids"] != joins[1]["graph_ids"]
        ):
            pair_status = "different_graph_instances"
    ak = a.pop("mean_kernel_ms")
    bk = b.pop("mean_kernel_ms")
    matched = a["inventory_sha256"] == b["inventory_sha256"]
    validated = all(
        part["round_validation_status"] in ("legacy_unverified", "matched")
        for part in (a, b)
    )
    comparable = (
        matched and validated and pair_status in ("matched_pair", "external_reference")
    )
    aw, bw = a["whole_round"], b["whole_round"]
    ao = aw.pop("mean_other_kernel_ms") if aw else {}
    bo = bw.pop("mean_other_kernel_ms") if bw else {}

    def kernel_deltas(left, right):
        result = []
        for symbol in left.keys() | right.keys():
            first, second = left.get(symbol, 0.0), right.get(symbol, 0.0)
            result.append(
                {
                    "symbol_sha256": symbol,
                    "reference_symbol": reference[1].get(symbol),
                    "sample_ms": first,
                    "reference_ms": second,
                    "delta_ms": first - second,
                }
            )
        return sorted(
            result, key=lambda row: (-abs(row["delta_ms"]), row["symbol_sha256"])
        )

    def only_order(key):
        left, right = a[key], b[key]
        if len(left) == len(right) == 1:
            return left.keys() == right.keys()
        return None

    whole_deltas = {}
    if comparable and aw and bw:
        for key, left in aw["median_ms"].items():
            right = bw["median_ms"].get(key)
            if left is None or right is None:
                continue
            # Missing copy or host event coverage can change the observed union
            # without a change on the device. Keep the per-capture evidence.
            if key in (
                "recorded_device_union",
                "uncovered_by_device_records",
                "post_target_uncovered_by_device_records",
            ) and set(aw["activity_kinds_available"]).intersection(GPU_KINDS) != set(
                bw["activity_kinds_available"]
            ).intersection(GPU_KINDS):
                continue
            if (
                key
                in (
                    "uncovered_by_all_records",
                    "host_activity_outside_recorded_device",
                )
                and aw["activity_kinds_available"] != bw["activity_kinds_available"]
            ):
                continue
            whole_deltas[key] = left - right
    return {
        "sample": a,
        "reference": b,
        "paired_evidence_status": pair_status,
        "matched_inventory": matched,
        "matched_observed_start_order": only_order(
            "observed_start_order_sha256_counts"
        ),
        "matched_observed_lane_order": only_order("observed_lane_order_sha256_counts"),
        "timing_comparison_available": comparable,
        "sample_minus_reference_ms": {
            k: a["median_ms"][k] - b["median_ms"][k] for k in a["median_ms"]
        }
        if comparable
        else {},
        "per_kernel_ms_per_graph": kernel_deltas(ak, bk) if comparable else [],
        "whole_round_sample_minus_reference_ms": whole_deltas,
        "other_kernel_ms_per_cycle": kernel_deltas(ao, bo)
        if comparable and aw and bw
        else [],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    try:
        report = compare(load(args.sample), load(args.reference))
    except (OSError, ValueError, KeyError, IndexError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, indent=2))
    return 0 if report["timing_comparison_available"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
