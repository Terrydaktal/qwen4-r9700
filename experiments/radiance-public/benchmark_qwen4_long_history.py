"""Reproduce the Qwen4 long-context throughput and continuation controls.

Run each history on an isolated, otherwise idle worker with its own empty cache.
Both runs begin with the archived 60k assistant prefill control. Tool history then
measures a 163,840-token agent prompt with a known 580-token reply. Assistant
history moves four fifths of the records to prior answers and measures fixed,
free and continued replies.
"""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from benchmark_qwen4_response_end import (
    coding_prompt,
    digest,
    measure_assistant_history_prefill,
)
from qualify_qwen4_response_end import complete, followup, generate

TOOL_PROMPT = (
    163840,
    "3c2f53d2c0ced9b5db2392cb750afa3e40ce72ac3bd41d30e740a2a1cdf3665c",
)
ASSISTANT_PROMPT = (
    163584,
    "e5dbf27989295f90937a2aa4ccd6c3b90faac0c6cc7325e988266097a3afce01",
)
PROSE_PROMPT = (
    163045,
    "a5b5d546eab3fd53a0c0dd89892ae2f44fbd7e2e24f40074b9604acdac6844df",
)
MODULE_OUTPUT = (
    580,
    "cdbf1469fbe3fc3dbaa93a0b4b1df79c8550259efa88a364bc30e2963bb74013",
)

MODULE = """from collections import defaultdict
from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True)
class Record:
    sequence: int
    stream: str
    status: str
    size: int
    attempt: int


def parse_record(row):
    sequence = int(row["sequence"])
    size = int(row["bytes"])
    attempt = int(row.get("attempt", 1))
    if sequence < 0 or size < 0 or attempt < 1:
        raise ValueError("invalid validation record")
    return Record(sequence, row["stream"], row["status"], size, attempt)


def group_records(rows):
    grouped = defaultdict(list)
    for row in rows:
        record = parse_record(row)
        grouped[record.stream].append(record)
    for records in grouped.values():
        records.sort(key=lambda record: (record.sequence, record.attempt))
    return dict(grouped)


def latest_attempts(records):
    retained = {}
    for record in records:
        prior = retained.get(record.sequence)
        if prior is None or prior.attempt < record.attempt:
            retained[record.sequence] = record
    return [retained[sequence] for sequence in sorted(retained)]


def summarize_stream(records):
    latest = latest_attempts(records)
    if not latest:
        return {"count": 0, "errors": 0, "total_bytes": 0, "median_bytes": None}
    sizes = [record.size for record in latest]
    return {
        "count": len(latest),
        "errors": sum(record.status == "error" for record in latest),
        "total_bytes": sum(sizes),
        "median_bytes": median(sizes),
    }


def sequence_gaps(records):
    sequences = sorted({record.sequence for record in records})
    for left, right in zip(sequences, sequences[1:]):
        if right > left + 1:
            yield left + 1, right - 1


def build_report(rows):
    grouped = group_records(rows)
    report = {}
    for stream, records in sorted(grouped.items()):
        summary = summarize_stream(records)
        summary["missing_intervals"] = list(sequence_gaps(records))
        report[stream] = summary
    return report


def successful_sequences(records):
    return {
        record.sequence
        for record in latest_attempts(records)
        if record.status == "ok"
    }


def retry_sizes(records):
    return [
        (record.sequence, record.size)
        for record in records
        if record.attempt > 1
    ]
"""

PROSE = (
    "I maintain a service that ingests the timestamped event records from these fixtures. "
    "Explain to the on-call engineer how to investigate a latency spike after retries surge. "
    "Discuss out-of-order timestamps, tail percentiles, duplicate records, and how to compare "
    "two releases fairly. Give one worked example. Write in natural explanatory paragraphs "
    "with practical detail, about 500 words. Start directly with the explanation."
)


def module_request(opener, base, history):
    _, body, _, _ = coding_prompt(opener, base)
    tool_messages = [m for m in body["messages"] if m["role"] == "tool"]
    original_lines = [line for m in tool_messages for line in m["content"].splitlines()]
    # The native tokenizer calibrated 4,622 records and 12 padding tokens. Keep
    # the original lines (including the 60k fixture's suffix) byte-for-byte.
    records = [
        line.replace('"sequence":', f'"shard":{shard},"sequence":', 1)
        for shard in range(3)
        for line in original_lines
    ][:4622]
    for i, message in enumerate(tool_messages):
        group = records[len(records) * i // 4 : len(records) * (i + 1) // 4]
        message["content"] = "\n".join(group)
    tool_messages[-1]["content"] += " item" * 12
    final = body["messages"][-1]
    final["content"] = (
        "Return the following complete Python source verbatim, starting with `from collections` and ending "
        "with the last closing bracket. Return only source, with the original indentation, without Markdown fences or commentary.\n\n"
        + MODULE
    )
    body.update(session_id="coherence-diagnosis-dec7-module-v1", max_tokens=1000)
    if history == "assistant":
        messages = [
            {
                "role": "system",
                "content": "Synthetic public assistant-history throughput control. Retain the event records in the conversation.",
            }
        ]
        for i, message in enumerate(tool_messages):
            lines = message["content"].splitlines()
            cut = len(lines) // 5
            messages.extend(
                [
                    {
                        "role": "user",
                        "content": f"Give further sample records for group {i}.\n"
                        + "\n".join(lines[:cut]),
                    },
                    {
                        "role": "assistant",
                        "content": "Here are additional records.\n"
                        + "\n".join(lines[cut:]),
                    },
                ]
            )
        body["messages"] = [*messages, final]
        body["session_id"] = (
            "coherence-" + hashlib.sha256(b"hunt-dec7-long-history").hexdigest()
        )
    return body


def run(opener, base, history, output):
    report = {"history": history, "rows": []}
    control = measure_assistant_history_prefill(opener, base)
    if (
        control["input_ids_sha256"]
        != "17614f680deb49d2685cbd6134cc69be39ca63ad0244da8a8603581a7a856690"
        or control["output_ids_sha256"]
        != "78d4df947598845e97bb299b0b73fab6ab9f2b788138f2d0b2ab8192167702ea"
    ):
        raise ValueError("60k control changed from the calibrated fixture")
    report["assistant_history_60000"] = control

    def measure(
        label, request, *, expected_input=None, minimum_cache=150000, parent=None
    ):
        turn = generate(opener, base, request)
        if not complete(turn):
            raise ValueError(
                f"{label}: incomplete stream, token counts or cache counters"
            )
        prompt = (turn["input"], digest(turn["prompt_ids"]))
        answer = (turn["output"], digest(turn["ids"]))
        t = turn["timings"]
        depths = {
            key.rsplit(".", 1)[1]: value
            for key, value in turn["counters"].items()
            if key.startswith("radiance:draft_verify_depth_total.")
        }
        rounds = sum(depths.values())
        row = {
            "label": label,
            "input": prompt[0],
            "input_hash": prompt[1],
            "output": answer[0],
            "output_hash": answer[1],
            "finish": turn["finish"],
            "cached": turn["cached"],
            "prefill_ms": t["prompt_ms"],
            "ttft_ms": t["ttft_ms"],
            "decode_ms": t["predicted_ms"],
            "decode_tps": t["predicted_per_second"],
            "drafted": t["draft_n"],
            "accepted": t["draft_n_accepted"],
            "verify_depth_counts": depths,
            "verify_rounds": rounds,
            "ms_per_verify": t["predicted_ms"] / rounds if rounds else None,
            "sampling": {
                key: request[key]
                for key in ("temperature", "top_p", "top_k", "seed")
                if key in request
            },
        }
        if parent:
            shared = parent["prompt_ids"] + parent["ids"][:-1]
            row["parent_response_end"] = len(shared)
            row["parent_prefix_matches"] = turn["prompt_ids"][: len(shared)] == shared
        report["rows"].append(row)
        output.write_text(json.dumps(report, indent=2) + "\n")
        if expected_input and prompt != expected_input:
            raise ValueError(f"{label}: prompt changed from the calibrated fixture")
        cached = turn["cached"]
        if (minimum_cache == 0 and cached != 0) or cached < minimum_cache:
            raise ValueError(f"{label}: unexpected cache coverage {cached}")
        if expected_input in (TOOL_PROMPT, ASSISTANT_PROMPT) and (
            answer != MODULE_OUTPUT
            or turn["finish"] != "stop"
            or turn["message"]["content"].strip() != MODULE.strip()
        ):
            raise ValueError(f"{label}: the generated Python module changed")
        if expected_input == PROSE_PROMPT and (
            turn["output"] != 384 or turn["finish"] != "length"
        ):
            raise ValueError(f"{label}: expected the complete 384-token prose sample")
        if not rounds:
            raise ValueError(f"{label}: missing verification counters")
        return turn

    body = module_request(opener, base, history)
    prompt = TOOL_PROMPT if history == "tool" else ASSISTANT_PROMPT
    measure("cold-fixed", body, expected_input=prompt, minimum_cache=0)
    for i in range(2):
        measure(f"warm-fixed-{i}", body, expected_input=prompt)
    if history == "assistant":
        messages = [*body["messages"][:-1], {"role": "user", "content": PROSE}]
        for label, sampling in (
            ("greedy-prose", {}),
            (
                "sampled-prose",
                {"temperature": 0.7, "top_p": 0.95, "top_k": 20, "seed": 42},
            ),
        ):
            question = dict(body, messages=messages, max_tokens=384, **sampling)
            turn = measure(label, question, expected_input=PROSE_PROMPT)
            measure(label + "-append", followup(question, turn, "text"), parent=turn)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--port", type=int, required=True, help="isolated worker port on localhost"
    )
    parser.add_argument("--history", choices=("tool", "assistant"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    run(client, f"http://127.0.0.1:{args.port}", args.history, args.output)


if __name__ == "__main__":
    main()
