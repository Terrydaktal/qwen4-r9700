"""Time the public Code workload with an exactly 60,000-token synthetic Pi-shaped history."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from benchmark_pi_task_workloads import TASKS, _validate_task_output
from qualify_qwen4_response_end import MODEL, complete, generate, rendered

PROMPT_TOKENS = 60_000


def digest(values):
    return hashlib.sha256(
        json.dumps(values, separators=(",", ":")).encode()
    ).hexdigest()


def coding_prompt(opener, base):
    task = next(task for task in TASKS if task.name == "Code")
    tool = {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a repository text file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
    messages = [
        {
            "role": "system",
            "content": "You are a coding agent. Use the repository information when replying to the user.",
        }
    ]
    for i in range(4):
        name = f"records-{i}.jsonl"
        messages.extend(
            [
                {"role": "user", "content": f"Inspect the validation fixture {name}."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"call{i}",
                            "type": "function",
                            "function": {
                                "name": "read",
                                "arguments": json.dumps({"path": f"tests/data/{name}"}),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": f"call{i}",
                    "name": "read",
                    "content": "",
                },
                {
                    "role": "assistant",
                    "content": f"The fixture {name} contains timestamped validation records. The stable sort uses the record sequence as its final tie breaker.",
                },
            ]
        )
    messages.append({"role": "user", "content": task.prompt})
    body = {
        "model": MODEL,
        "messages": messages,
        "tools": [tool],
        "session_id": "coherence-"
        + hashlib.sha256(b"pi-synthetic-code-v1").hexdigest(),
        "max_tokens": 4096,
        "temperature": 0,
        "seed": 0,
        "chat_template_kwargs": {"enable_thinking": False, "preserve_thinking": False},
        "stream": True,
        "return_token_ids": True,
        "stream_options": {"include_usage": True},
    }
    records = [
        json.dumps(
            {
                "sequence": i,
                "stream": f"group-{i % 37:02}",
                "status": ["ok", "retry", "late", "error"][i % 4],
                "bytes": (i * 17) % 8159,
                "attempt": 1 + i % 3,
            },
            separators=(",", ":"),
        )
        for i in range(2400)
    ]

    tool_results = [message for message in messages if message["role"] == "tool"]

    def set_records(n):
        for index, result in enumerate(tool_results):
            start = index * n // len(tool_results)
            end = (index + 1) * n // len(tool_results)
            result["content"] = "\n".join(records[start:end])

    lo, hi = 0, len(records)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        set_records(mid)
        if len(rendered(opener, base, body)) <= PROMPT_TOKENS:
            lo = mid
        else:
            hi = mid
    set_records(lo)
    ids = rendered(opener, base, body)
    tool_results[-1]["content"] += " item" * (PROMPT_TOKENS - len(ids))
    ids = rendered(opener, base, body)
    if len(ids) != PROMPT_TOKENS:
        raise RuntimeError(
            f"fixture calibrated at {len(ids):,} instead of {PROMPT_TOKENS:,}"
        )
    return task, body, ids, lo


def measure_code(opener, base):
    task, body, ids, records = coding_prompt(opener, base)
    receipt = {
        "synthetic": True,
        "task": task.name,
        "records": records,
        "prompt_sha256": digest(ids),
        "body_sha256": digest(body),
        "arms": [],
    }
    for i in range(2):
        r = generate(opener, base, body)
        if (
            not complete(r)
            or r["prompt_ids"] != ids
            or (i == 0 and r["cached"] != 0)
            or (i and r["cached"] <= 0)
        ):
            raise ValueError("incomplete response or failed cache/fixture control")
        m = r["message"]
        v = _validate_task_output(
            task,
            content=m.get("content", ""),
            reasoning=m.get("reasoning_content", ""),
            unclassified="",
        )
        timing = r["timings"]
        result = {
            "input": r["input"],
            "cached": r["cached"],
            "output": r["output"],
            "finish": r["finish"],
            "output_sha256": digest(r["ids"]),
            "content_validation": v["passed"],
            "failure": v.get("failure"),
            "minimum_natural_output": r["finish"] == "stop" and r["output"] >= 1000,
            "draft": timing.get("draft_n"),
            "accepted": timing.get("draft_n_accepted"),
            "ttft_ms": timing["ttft_ms"],
            "decode_ms": timing["predicted_ms"],
            "prefill_ms": timing["prompt_ms"],
            "prefill_tps": timing["prompt_per_second"],
            "decode_tokens_s": timing["predicted_per_second"],
            "native": r["native"],
        }
        receipt["arms"].append(result)
    cold, warm = receipt["arms"]
    receipt["repeat_greedy_match"] = (cold["output_sha256"], cold["finish"]) == (
        warm["output_sha256"],
        warm["finish"],
    )
    return receipt


def measure_fixed(opener, base):
    body = {
        "model": MODEL,
        "session_id": "coherence-fixed-ab-repeat-v1",
        "messages": [
            {
                "role": "system",
                "content": "Follow the output format exactly. Do not explain.",
            },
            {
                "role": "user",
                "content": (
                    "Continue the repeating sequence for at least 1,000 repetitions. Only output the "
                    "sequence, with a single space between words: red green blue red green blue red green blue"
                ),
            },
        ],
        "temperature": 0,
        "seed": 0,
        "return_token_ids": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": 513,
    }
    rows = []
    for _ in range(3):
        response = generate(opener, base, body)
        if len(response["ids"]) != 513 or response["output"] != 513:
            raise ValueError("fixed control did not return all 513 generated IDs")
        timing = response["timings"]
        rows.append(
            {
                "generated_ids_sha256": digest(response["ids"]),
                "drafted": timing["draft_n"],
                "accepted": timing["draft_n_accepted"],
                "decode_tokens_s": timing["predicted_per_second"],
            }
        )
    if len({row["generated_ids_sha256"] for row in rows}) != 1:
        raise ValueError(
            "fixed control returned different greedy token streams across repeats"
        )
    return rows


def measure_cold_input(opener, base, source, messages, padding_message, session_id):
    body = {
        key: value for key, value in source.items() if key not in ("tools", "messages")
    }
    body.update(messages=messages, session_id=session_id, max_tokens=1)
    remaining = PROMPT_TOKENS - len(rendered(opener, base, body))
    if remaining < 0:
        raise ValueError("input records exceed the fixture's token budget")
    padding_message["content"] += " item" * remaining
    ids = rendered(opener, base, body)
    response = generate(opener, base, body)
    if (
        len(ids) != PROMPT_TOKENS
        or response["prompt_ids"] != ids
        or response["cached"] != 0
        or response["output"] != 1
    ):
        raise ValueError(
            "cold input control needs a fresh cache and the complete prompt"
        )
    return {
        "input": len(ids),
        "input_ids_sha256": digest(ids),
        "output_ids_sha256": digest(response["ids"]),
        "cached": response["cached"],
        "native_prefill_ms": response["timings"]["prompt_ms"],
        "ttft_ms": response["timings"]["ttft_ms"],
    }


def measure_user_prefill(opener, base):
    """Measure the same records in one cold user message, without tool history."""
    _, source, _, _ = coding_prompt(opener, base)
    payload = "\n".join(m["content"] for m in source["messages"] if m["role"] == "tool")
    message = {
        "role": "user",
        "content": "Here are the synthetic input records.\n"
        + payload
        + "\n\nReply with OK.",
    }
    return measure_cold_input(
        opener, base, source, [message], message, "coherence-user-only-prefill-control"
    )


def measure_assistant_history_prefill(opener, base):
    """Place four fifths of the public records in four previous assistant answers."""
    _, source, _, _ = coding_prompt(opener, base)
    records = [
        line
        for m in source["messages"]
        if m["role"] == "tool"
        for line in m["content"].splitlines()
    ]
    messages = [{"role": "system", "content": "Discuss the synthetic input records."}]
    for i in range(4):
        group = records[len(records) * i // 4 : len(records) * (i + 1) // 4]
        split = len(group) // 5
        messages.extend(
            [
                {
                    "role": "user",
                    "content": "Here are some public sample records.\n"
                    + "\n".join(group[:split]),
                },
                {
                    "role": "assistant",
                    "content": "Here are the supplemental records.\n"
                    + "\n".join(group[split:]),
                },
            ]
        )
    last_answer = messages[-1]
    messages.append({"role": "user", "content": "Reply with OK."})
    return measure_cold_input(
        opener,
        base,
        source,
        messages,
        last_answer,
        "coherence-assistant-history-control",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--port",
        type=int,
        required=True,
        help="port of an isolated worker with an empty cache",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--user-only-control",
        action="store_true",
        help="also measure a cold 60,000-token input containing the same records in a single user message",
    )
    parser.add_argument(
        "--assistant-history-control",
        action="store_true",
        help="also measure cold prefill with four fifths of the records in prior assistant answers",
    )
    args = parser.parse_args()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{args.port}"
    receipt = measure_code(opener, base)
    receipt["fixed_output_control"] = measure_fixed(opener, base)
    if args.user_only_control:
        receipt["user_only_prefill"] = measure_user_prefill(opener, base)
    if args.assistant_history_control:
        receipt["assistant_history_prefill"] = measure_assistant_history_prefill(
            opener, base
        )
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    if not receipt["repeat_greedy_match"]:
        raise SystemExit("cold and repeated replies differ; see the saved receipt")
    if not all(
        row["content_validation"] and row["minimum_natural_output"]
        for row in receipt["arms"]
    ):
        raise SystemExit("coding reply failed validation; see the saved receipt")


if __name__ == "__main__":
    main()
