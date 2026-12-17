"""Compare greedy output on cold and repeated RAM-prefill paths for native Qwen4.

Run against a freshly started single-model worker with an empty disposable tier.
The probe does not reset caches. A populated, stale or disk-served oracle fails
the gate. Image runs prime the worker with the 30-token seasons prompt and the
14,832-token ledger before sending and reopening the 167,529-token two-image
prompt. JSON lines on stdout retain every synthetic token, including failures.

From the Coherence checkout, set probe=experiments/radiance-public/qualify_qwen4_greedy_cache.py.

    uv run "$probe" --port 48084
    uv run "$probe" --port 48084 --fixture images --record-cold cold.json

For the two-phase test, start the writer with an empty tier before --record-cold.
Stop it cleanly after recording, then restart the reader on the same tier with
the same greedy verification width. The first scored request must use verified
disk data. Subsequent requests must regain the deep RAM checkpoint and match the
original IDs. Reused candidate replies of eight or more tokens must produce drafts.
Use --incumbent to characterize the original worker's speculation and RAM depth.

    uv run "$probe" --port 48084 --compare-disk cold.json
"""

import argparse
import base64
import hashlib
import json
import re
import time
import urllib.request
import zlib
from itertools import zip_longest
from pathlib import Path

MODEL = "qwen4-35b-a3b-uncensored"
HITS = "vllm:prefix_cache_hits_total"
QUERIES = "vllm:prefix_cache_queries_total"
DISK = "radiance:prefix_disk_reads_total"
SIZES = {"startup": 30, "short": 14832, "images": 167529}
COUNTERS = {
    HITS,
    QUERIES,
    DISK,
    "radiance:draft_refill_tokens_total",
    "radiance:draft_verify_depth_total",
    "radiance:draft_reach_declined_steps_total",
}


# Exact 400x400 PNGs from the R9700 run. Different zlib builds encode the same
# pixels differently, which would change the input hashes and image-cache keys.
SWATCHES = {
    (175, 20, 35): (
        "eJzrDPBz5+WS4mJgYOD19HAJYmBgnADCHExAEf67C2czMLCaero4hlTMeXvFkZNBQYDhIHci"
        "8+9kV+0fk1sbOTesn7vZzOFQjT5DRUqEQ1sio2Qba4qE2ITEUc4oZ5QzyhmpHHHB38sezGj7"
        "MgVYjjJ4uvq5rHNKaAIAhpSJYQ=="
    ),
    (20, 180, 40): (
        "eJzrDPBz5+WS4mJgYOD19HAJYmBgnADCHExAEf67C2czMLCaero4hlTMeXvFkZNBQYDhIHci"
        "x+9kB+0fk1sbOTesn1tq5nCoRp+hIiXCoS2RUbKNNUVCbELiKGeUM8oZ5YxUjvimSULhepO/"
        "2APLUQZPVz+XdU4JTQAtRIeM"
    ),
}


def swatch(rgb):
    png = zlib.decompress(base64.b64decode(SWATCHES[rgb]))
    url = "data:image/png;base64," + base64.b64encode(png).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def fixture(name):
    if name == "startup":
        content = "Write one sentence about the seasons."
    elif name == "short":
        ledger = "".join(
            f"Fictional ledger card {i:04d} records a green triangle and a blue circle.\n"
            for i in range(740)
        )
        content = ledger + "Report the two colors in two short sentences."
    else:
        ledger = "".join(
            f"Archive fixture {i:05d} lists a blue square beside a red triangle and a green circle.\n"
            for i in range(7600)
        )
        content = [
            {"type": "text", "text": ledger},
            swatch((175, 20, 35)),
            swatch((20, 180, 40)),
            {
                "type": "text",
                "text": "Describe the two swatches and add a short observation about the shapes.",
            },
        ]
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "seed": 42,
        "max_tokens": 1 if name == "startup" else 48,
        "return_token_ids": True,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if name == "short":
        payload["session_id"] = (
            "coherence-"
            + hashlib.sha256(b"matched-draft-restore-retest-v2").hexdigest()
        )
    return json.dumps(payload, sort_keys=True).encode()


def counters(opener, base):
    with opener.open(base + "/metrics", timeout=10) as response:
        result = {}
        for line in response:
            match = re.fullmatch(
                r"([\w:]+)(?:\{([^}]*)\})? ([\d.eE+-]+)", line.decode().strip()
            )
            if not match or match[1] not in COUNTERS:
                continue
            depth = re.search(r'\bdepth="(\d+)"', match[2] or "")
            key = f"{match[1]}.{depth[1]}" if depth else match[1]
            result[key] = result.get(key, 0) + int(float(match[3]))
        return result


def measure(opener, base, body):
    from benchmark_pi_task_workloads import _read_sse

    before = counters(opener, base)
    started = time.monotonic()
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with opener.open(req, timeout=240) as response:
        stream = _read_sse(response, [], started=started)
    usage = stream["usage"]
    # The worker publishes scheduler counters periodically. Wait until this request is counted.
    deadline = time.monotonic() + 3
    while True:
        after = counters(opener, base)
        if (
            after.get(QUERIES, 0) > before.get(QUERIES, 0)
            or time.monotonic() >= deadline
        ):
            break
        time.sleep(0.05)
    return {
        "ids": stream["token_ids"],
        "finish": stream["finish_reason"],
        "text": stream["content"],
        "prompt_tokens": usage["prompt_tokens"],
        "cached_tokens": usage["prompt_tokens_details"]["cached_tokens"],
        "ttft_ms": 1000 * stream["first_token_seconds"],
        "draft_tokens": stream["timings"].get("draft_n"),
        "native": usage["qwen_request_timing"],
        "counter_delta": {k: v - before.get(k, 0) for k, v in after.items()},
    }


def assess(row, cold, expected_tokens):
    warm = cold is not None
    timing, delta = row["native"], row["counter_delta"]
    gates = {
        "fixture_size": row["prompt_tokens"] == expected_tokens,
        "usage_cache_path": 0 < row["cached_tokens"] < expected_tokens
        if warm
        else row["cached_tokens"] == 0,
        "scheduler_cache_path": delta.get(HITS) == row["cached_tokens"]
        and delta.get(QUERIES) == expected_tokens,
        "no_disk_read": timing.get("disk_wait_ms") == 0
        and timing.get("disk_fetch_ms", 0) == 0
        and delta.get(DISK, 0) == 0,
        "first_token_timing": timing.get("version") == 1
        and timing.get("sink_to_first_token_ms", 0) > 0
        and row["ttft_ms"] > 0,
    }
    if warm:
        mismatch = next(
            (
                (n, a, b)
                for n, (a, b) in enumerate(zip_longest(cold["ids"], row["ids"]), 1)
                if a != b
            ),
            None,
        )
        row["matched_decode_prefix_tokens"] = (
            len(row["ids"]) if mismatch is None else mismatch[0] - 1
        )
        row["first_difference"] = (
            None
            if mismatch is None
            else dict(zip(("position_1_based", "cold_id", "warm_id"), mismatch))
        )
        gates.update(
            same_ids=mismatch is None, same_finish=row["finish"] == cold["finish"]
        )
    return gates


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--port",
        type=int,
        required=True,
        help="loopback port of the isolated native worker",
    )
    parser.add_argument("--fixture", choices=("short", "images", "both"))
    parser.add_argument(
        "--repeats", type=int, default=5, help="warm requests per fixture (minimum 2)"
    )
    parser.add_argument(
        "--incumbent",
        action="store_true",
        help="measure the original worker without enforcing candidate DFlash and deep RAM thresholds",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--record-cold",
        type=Path,
        metavar="FILE",
        help="record an oracle from an empty isolated tier for --fixture short or images",
    )
    modes.add_argument(
        "--compare-disk",
        type=Path,
        metavar="FILE",
        help="after worker restart, verify the oracle over disk and repeated RAM hits",
    )
    args = parser.parse_args()
    if args.repeats < 2 or not 1 <= args.port <= 65535:
        parser.error("use at least two warm requests and a valid loopback port")
    base = f"http://127.0.0.1:{args.port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    # Keep the first three admissions contiguous. The short request after the
    # image campaign brings its pages back before the short RAM repetitions.
    references = {}
    if args.compare_disk:
        try:
            receipt = json.loads(args.compare_disk.read_text())
            name = receipt["fixture"]
            if name not in ("short", "images") or args.fixture not in (None, name):
                raise ValueError("fixture differs from the saved oracle")
            if receipt["schema"] != "qwen4-greedy-cold-v1":
                raise ValueError("unsupported oracle schema")
            history = receipt["history"]
            expected_history = (
                ["short"] if name == "short" else ["startup", "short", "images"]
            )
            if [r["fixture"] for r in history] != expected_history:
                raise ValueError("recorded conditioning requests differ")
            for row in history:
                f = row["fixture"]
                if (
                    row["request_sha256"] != hashlib.sha256(fixture(f)).hexdigest()
                    or row["phase"] != "cold"
                    or not row["ids"]
                    or not row["finish"]
                    or not all(assess(row, None, SIZES[f]).values())
                ):
                    raise ValueError(f"invalid cold receipt for {f}")
            references[name] = history[-1]
        except (IndexError, KeyError, OSError, TypeError, ValueError) as exc:
            parser.error(f"could not use cold oracle: {exc}")
        steps = [(name, "disk", 0)] + [
            (name, "warm", i) for i in range(1, args.repeats + 1)
        ]
    else:
        name = args.fixture or "both"
        if args.record_cold and (name == "both" or args.record_cold.exists()):
            parser.error("record one fixture at a time to a new oracle file")
        steps = (
            [("short", "cold", 0)]
            if name == "short"
            else [("startup", "cold", 0), ("short", "cold", 0), ("images", "cold", 0)]
        )
        if not args.record_cold:
            if name != "short":
                steps.extend(("images", "warm", i) for i in range(1, args.repeats + 1))
            if name == "both":
                steps.append(("short", "reacquire", 0))
            if name != "images":
                steps.extend(("short", "warm", i) for i in range(1, args.repeats + 1))
    bodies = {key: fixture(key) for key in {key for key, _, _ in steps}}
    success = True
    for name, phase, repeat in steps:
        body = bodies[name]
        row = measure(opener, base, body)
        row.update(
            fixture=name,
            phase=phase,
            repeat=repeat,
            request_sha256=hashlib.sha256(body).hexdigest(),
        )
        expected = SIZES[name]
        checks = assess(row, references.get(name), expected)
        if phase in ("reacquire", "disk"):
            # Long prompts may evict the short fixture. Accept a real cold, RAM
            # or verified disk read on this request only.
            cached = row["cached_tokens"]
            no_disk = checks.pop("no_disk_read")
            verified_disk = (
                cached > 0
                and row["native"].get("disk_wait_ms", 0) > 0
                and row["native"].get("disk_fetch_ms", 0) > 0
                and row["native"].get("disk_verify_ms", 0) > 0
                and row["counter_delta"].get(DISK, 0) > 0
            )
            if phase == "disk":
                checks["verified_disk_read"] = verified_disk
            else:
                checks["usage_cache_path"] = 0 <= cached < expected
                checks["verified_reacquisition"] = no_disk or verified_disk
        if not args.incumbent and row["cached_tokens"] > 0 and len(row["ids"]) >= 8:
            declined = row["counter_delta"].get(
                "radiance:draft_reach_declined_steps_total", 0
            )
            checks["effective_dflash"] = (
                row["draft_tokens"] or 0
            ) > 0 and declined < len(row["ids"])
        if not args.incumbent and args.compare_disk and phase == "warm":
            checks["deep_post_disk_ram"] = (
                row["cached_tokens"] == {"short": 14336, "images": 165888}[name]
            )
        if name == "startup":
            checks["one_token_warmup"] = len(row["ids"]) == 1
        row["checks"] = checks
        success = all(checks.values()) and success
        print(json.dumps(row), flush=True)
        if phase == "cold":
            references[name] = row
    if args.record_cold and success:
        with args.record_cold.open("x") as destination:
            json.dump(
                {
                    "schema": "qwen4-greedy-cold-v1",
                    "fixture": args.fixture,
                    "history": list(references.values()),
                },
                destination,
            )
            destination.write("\n")
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
