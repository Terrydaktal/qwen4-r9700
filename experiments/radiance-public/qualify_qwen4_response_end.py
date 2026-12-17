"""Measure the Qwen4 response-end checkpoint on genuine two-turn text and tool chats.

On an isolated worker with an empty tier, run --capture DIR. On a fresh worker
with a separate empty tier, run --control DIR with the same binary/config. The
capture keeps JSON request bodies, rendered and generated IDs and cache counters.
With --extended, also capture a budget-limited reply and a three-turn, multi-grid chat. Restart on the capture
tier and run --restore DIR. On three independent empty tiers run --cold-first DIR,
--cold-second DIR and finally --extended --control DIR. The control exits 1 on a
failed gate. Extended controls also compare a wholly prefilled response endpoint
with a full prefill of the identical token IDs. The probe never resets the worker or deletes its cache.
"""

import argparse
import hashlib
import json
import time
import urllib.request
from itertools import zip_longest
from pathlib import Path

from qualify_qwen4_greedy_cache import DISK, HITS, MODEL, QUERIES, counters

GRID = 2048
EXPECTED_APPEND = 64
# This cutoff left the verified cache on a later page than the visible reply.
BUDGET_TOKENS = 596
CASES = ("text", "tool")
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "store_record",
            "description": "Store the supplied record.",
            "parameters": {
                "type": "object",
                "properties": {"record": {"type": "string"}},
                "required": ["record"],
                "additionalProperties": False,
            },
        },
    }
]


def post(opener, url, body):
    req = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with opener.open(req, timeout=240) as response:
        return json.load(response)


def rendered(opener, base, body):
    if body.get("continue_final_message"):
        # The messages form of /tokenize omits assistant-continuation trimming.
        prompt = post(opener, base + "/apply-template", body)["prompt"]
        return post(
            opener,
            base + "/tokenize",
            {
                "model": MODEL,
                "content": prompt,
                "add_special": False,
                "parse_special": True,
            },
        )["tokens"]
    return post(
        opener,
        base + "/tokenize",
        {
            k: body[k]
            for k in (
                "model",
                "messages",
                "tools",
                "chat_template_kwargs",
                "continue_final_message",
                "add_generation_prompt",
            )
            if k in body
        },
    )["tokens"]


def first_body(opener, base, case):
    cards = {"long": 1150, "budget": 400}.get(case, 100)
    record = " ".join(f"card{i:03d}" for i in range(cards))
    if case == "tool":
        instruction = (
            "Call store_record once with this exact record, preserving spaces. "
            "After it returns, count from one to twelve. Record: " + record
        )
    else:
        instruction = (
            "Copy this sequence exactly once, including every space, and finish: "
            + record
        )
    body = {
        "model": MODEL,
        "session_id": "coherence-"
        + hashlib.sha256(f"response-end-{case}-v1".encode()).hexdigest(),
        "messages": [
            {"role": "system", "content": f"Synthetic {case} checkpoint test."},
            {"role": "user", "content": instruction},
        ],
        "temperature": 0,
        "seed": 42,
        "return_token_ids": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": 5600 if case == "long" else 600,
    }
    if case == "tool":
        body["tools"] = TOOLS
    if case == "budget":
        body["max_tokens"] = BUDGET_TOKENS
    if case == "thinking":
        body["chat_template_kwargs"] = {
            "enable_thinking": True,
            "preserve_thinking": True,
            "reasoning_effort": "low",
        }
        body["max_tokens"] = 1200
    count = len(rendered(opener, base, body))
    # Place the rendered input shortly before the next 2048-token prefill boundary.
    body["messages"][0]["content"] += " ember" * (2 * GRID - 48 - count)
    return body


def generate(opener, base, body):
    prompt = rendered(opener, base, body)
    before = counters(opener, base)
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    ids, tools, timing, usage = [], {}, {}, {}
    message = {"role": "assistant", "content": ""}
    finish, done, first_logprobs = None, False, None
    with opener.open(req, timeout=240) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            event = line[5:].strip()
            if event == b"[DONE]":
                done = True
                break
            chunk = json.loads(event)
            if chunk.get("error"):
                raise RuntimeError(chunk["error"])
            usage = chunk.get("usage") or usage
            timing.update(chunk.get("timings") or {})
            for choice in chunk.get("choices", []):
                delta = choice.get("delta") or {}
                rows = (choice.get("logprobs") or {}).get("content") or []
                if first_logprobs is None and rows:
                    first_logprobs = rows[0]
                ids.extend(choice.get("token_ids") or [])
                finish = choice.get("finish_reason") or finish
                for key in ("content", "reasoning_content"):
                    if delta.get(key):
                        message[key] = message.get(key, "") + delta[key]
                for part in delta.get("tool_calls") or []:
                    idx = part["index"]
                    call = tools.setdefault(
                        idx,
                        {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if part.get("id"):
                        call["id"] = part["id"]
                    for key in ("name", "arguments"):
                        call["function"][key] += (part.get("function") or {}).get(
                            key, ""
                        )
    if tools:
        message["tool_calls"] = [tools[i] for i in sorted(tools)]
    if not done or not finish or not ids or not usage:
        raise RuntimeError("incomplete chat completion stream")
    deadline = time.monotonic() + 3
    while True:
        after = counters(opener, base)
        if (
            after.get(QUERIES, 0) > before.get(QUERIES, 0)
            or time.monotonic() >= deadline
        ):
            break
        time.sleep(0.05)
    stats = {key: value - before.get(key, 0) for key, value in after.items()}
    return {
        **({"first_logprobs": first_logprobs} if body.get("logprobs") else {}),
        "prompt_ids": prompt,
        "ids": ids,
        "finish": finish,
        "message": message,
        "input": usage["prompt_tokens"],
        "output": usage["completion_tokens"],
        "cached": usage["prompt_tokens_details"]["cached_tokens"],
        "timings": timing,
        "native": usage["qwen_request_timing"],
        "counters": stats,
    }


def followup(first, turn, case):
    message = turn["message"]
    if case == "tool":
        calls = message.get("tool_calls") or []
        if (
            turn["finish"] != "tool_calls"
            or len(calls) != 1
            or calls[0]["function"]["name"] != "store_record"
        ):
            raise RuntimeError(
                "fixture did not generate the requested store_record call"
            )
        reply = {"role": "tool", "tool_call_id": calls[0]["id"], "content": "Stored."}
    else:
        reply = {"role": "user", "content": "Count from one to twelve."}
    return dict(first, messages=[*first["messages"], message, reply], max_tokens=48)


def difference(left, right):
    return next(
        (
            {"position": i, "expected": a, "actual": b}
            for i, (a, b) in enumerate(zip_longest(left, right), 1)
            if a != b
        ),
        None,
    )


def prefilled_endpoint_control(opener, base, case, target, cold, parent, directory):
    # Preserve the full assistant text, including retained reasoning, up to the exact
    # cacheable boundary. The last sampled token has not been forwarded yet.
    shared = parent["input"] + parent["output"] - 1
    label = (
        "coherence-" + hashlib.sha256(f"prefilled-endpoint-{case}".encode()).hexdigest()
    )
    branch = dict(target, session_id=label)
    seed = dict(
        branch,
        messages=branch["messages"][:-1],
        continue_final_message="content",
        max_tokens=1,
    )
    prefix = rendered(opener, base, seed)
    if len(prefix) != shared or prefix != cold["prompt_ids"][:shared]:
        raise ValueError(
            f"{case}: assistant continuation did not render the cacheable prefix"
        )
    source = generate(opener, base, seed)
    warm = generate(opener, base, branch)
    (directory / f"{case}-prefilled-endpoint.json").write_text(
        json.dumps({"source": source, "append": warm})
    )
    return {
        "checks": {
            "prefilled_branch_receipts": complete(source) and complete(warm),
            "prefilled_branch_seed": source["prompt_ids"] == prefix
            and source["output"] == 1
            and source["cached"] == shared // GRID * GRID
            and source["cached"] < shared,
            "prefilled_branch_depth": warm["cached"] == shared and cold["cached"] == 0,
            "prefilled_branch_ram": warm["native"].get("disk_wait_ms") == 0
            and warm["native"].get("disk_fetch_ms", 0) == 0
            and warm["counters"].get(DISK) == 0,
            "prefilled_branch_drafting": warm["timings"].get("draft_n", 0) > 0,
            "prefilled_branch_cold_parity": warm["prompt_ids"] == cold["prompt_ids"]
            and (warm["ids"], warm["finish"]) == (cold["ids"], cold["finish"]),
        },
        "cold_difference": difference(cold["ids"], warm["ids"]),
        "shared": shared,
        "source": summary(source),
        "append": summary(warm),
    }


def analyze(data):
    turn, warm, repeat, cold = [
        data[key] for key in ("turn", "append", "repeat", "cold")
    ]
    chain = turn["prompt_ids"] + turn["ids"]
    boundary = difference(chain, warm["prompt_ids"])
    shared = boundary["position"] - 1 if boundary else len(chain)
    grid = turn["input"] // GRID * GRID
    return {
        "shared_tokens": shared,
        "last_prompt_grid": grid,
        "append_tokens": warm["input"] - shared,
        "missed_shared_tokens": shared - warm["cached"],
        "generated_prefix_difference": boundary,
        "repeat_difference": difference(warm["ids"], repeat["ids"]),
        "cold_difference": difference(cold["ids"], warm["ids"]),
        "checks": {
            "complete_receipts": all(complete(r) for r in (turn, warm, repeat, cold)),
            "turn_started_cold": turn["cached"] == 0,
            "drafting_on_followup": warm["timings"].get("draft_n", 0) > 0
            and warm["counters"].get("radiance:draft_reach_declined_steps_total", 0)
            < warm["output"],
            "generation_crosses_prefill_grid": shared >= grid + GRID
            and shared > turn["input"],
            "tiny_append": 0 < warm["input"] - shared <= EXPECTED_APPEND,
            "followup_render_identical": warm["prompt_ids"]
            == repeat["prompt_ids"]
            == cold["prompt_ids"],
            "response_end_reuse": turn["input"] < warm["cached"] <= shared
            and shared - warm["cached"] < EXPECTED_APPEND,
            "ram_followup": warm["cached"] > 0
            and warm["native"].get("disk_wait_ms") == 0
            and warm["native"].get("disk_fetch_ms", 0) == 0
            and warm["counters"].get(DISK) == 0,
            "cold_control": cold["cached"] == 0
            and cold["native"].get("disk_wait_ms") == 0,
            "repeat_parity": (warm["ids"], warm["finish"])
            == (repeat["ids"], repeat["finish"]),
            "cold_parity": (warm["ids"], warm["finish"])
            == (cold["ids"], cold["finish"]),
        },
    }


def analyze_budget(data, parent_cold):
    turn, warm = data["turn"], data["append"]
    # The last sampled ID is emitted to the client but has not gone through the model.
    prefix = turn["prompt_ids"] + turn["ids"][:-1]
    return {
        "budget_exhausted": turn["finish"] == "length"
        and turn["output"] == data["initial_request"]["max_tokens"] == BUDGET_TOKENS,
        "budget_parent_drafting": turn["timings"].get("draft_n", 0) > 0,
        "budget_parent_cold_parity": complete(parent_cold)
        and parent_cold["cached"] == 0
        and parent_cold["finish"] == turn["finish"]
        and parent_cold["prompt_ids"] == turn["prompt_ids"]
        and parent_cold["ids"] == turn["ids"],
        "budget_processed_ids": warm["prompt_ids"][: len(prefix)] == prefix,
        "budget_exact_endpoint": warm["cached"] == len(prefix),
    }


def read_session(opener, base, label, turn):
    # Fleet can cache /sessions for five seconds; disk writes complete asynchronously.
    deadline = time.monotonic() + 12
    while True:
        with opener.open(base + "/sessions?model=" + MODEL, timeout=10) as response:
            matches = [
                s for s in json.load(response)["sessions"] if s.get("label") == label
            ]
        row = max(matches, key=lambda s: (s["tokens"], s["disk_tokens"]), default={})
        current = row.get("tokens", 0) >= turn["input"] + turn["output"] - 1
        if (
            current and row.get("disk_tokens", 0) >= completed_grid(turn)
        ) or time.monotonic() >= deadline:
            return row
        time.sleep(0.75)


def completed_grid(turn):
    return (turn["input"] + turn["output"] - 1) // GRID * GRID


def capture_long(opener, base):
    first = first_body(opener, base, "long")
    data = {"sessions": {}}
    body = first
    for name in ("first", "second", "third"):
        turn = generate(opener, base, body)
        data[name + "_request"] = body
        data[name] = turn
        data["sessions"][name] = read_session(opener, base, first["session_id"], turn)
        if name == "third":
            break
        body = followup(body, turn, "text")
        if name == "first":
            body["messages"][-1]["content"] = (
                "Repeat your entire preceding sequence verbatim, once."
            )
            body["max_tokens"] = first["max_tokens"]
    return data


def summary(turn):
    return {k: v for k, v in turn.items() if k not in ("prompt_ids", "ids", "message")}


def complete(turn):
    return (
        turn["output"] == len(turn["ids"]) > 0
        and turn["input"] == len(turn["prompt_ids"])
        and turn["counters"].get(QUERIES) == turn["input"]
        and turn["counters"].get(HITS) == turn["cached"]
        and turn["native"].get("version") == 1
    )


def analyze_long(data):
    first, second, third, disk, ram = [
        data[k] for k in ("first", "second", "third", "disk", "ram")
    ]
    positions = {
        name: row.get("disk_tokens", 0) for name, row in data["sessions"].items()
    }
    checks = {
        "turn_started_cold": first["cached"] == 0,
        "current_session_samples": all(
            row.get("tokens", 0) >= data[name]["input"] + data[name]["output"] - 1
            for name, row in data["sessions"].items()
        ),
        "long_generation_crosses_multiple_grids": first["output"] > 2 * GRID
        and second["output"] > 2 * GRID,
        "first_decoded_grid_is_durable": positions["first"] >= completed_grid(first),
        "second_decoded_grid_advances_durability": positions["second"]
        >= completed_grid(second)
        > positions["first"],
        "third_preserves_durable_progress": positions["third"]
        >= completed_grid(second),
        "verified_restart_at_advanced_grid": disk["cached"]
        >= completed_grid(second) - GRID
        and disk["cached"] > completed_grid(first)
        and disk["counters"].get(DISK, 0) > 0
        and all(
            disk["native"].get(k, 0) > 0
            for k in ("disk_wait_ms", "disk_fetch_ms", "disk_verify_ms")
        ),
        "restart_repeat_uses_ram": ram["cached"] >= disk["cached"]
        and ram["native"].get("disk_wait_ms") == 0
        and ram["counters"].get(DISK) == 0,
    }
    boundaries = {}
    for name, previous, turn in (("second", first, second), ("third", second, third)):
        chain = previous["prompt_ids"] + previous["ids"]
        mismatch = difference(chain, turn["prompt_ids"])
        shared = mismatch["position"] - 1 if mismatch else len(chain)
        boundaries[name] = {
            "shared": shared,
            "added": turn["input"] - shared,
            "missed": shared - turn["cached"],
        }
        checks[name + "_reuses_response_end"] = (
            0 < turn["input"] - shared <= EXPECTED_APPEND
            and 0 <= shared - turn["cached"] < EXPECTED_APPEND
            and turn["native"].get("disk_wait_ms") == 0
        )
    differences = {}
    for name, control in (
        ("first", "cold_first"),
        ("second", "cold_second"),
        ("third", "cold_third"),
        ("disk", "cold_third"),
        ("ram", "cold_third"),
    ):
        turn, cold = data[name], data[control]
        differences[name] = difference(cold["ids"], turn["ids"])
        checks[name + "_cold_control"] = (
            complete(turn)
            and complete(cold)
            and cold["cached"] == 0
            and cold["native"].get("disk_wait_ms") == 0
            and cold["prompt_ids"] == turn["prompt_ids"]
        )
        checks[name + "_cold_parity"] = (
            differences[name] is None and turn["finish"] == cold["finish"]
        )
        checks[name + "_drafting"] = (
            turn["timings"].get("draft_n", 0) > 0
            and turn["counters"].get("radiance:draft_reach_declined_steps_total", 0)
            < turn["output"]
        )
    return {
        "checks": checks,
        "boundaries": boundaries,
        "cold_differences": differences,
        "sessions": data["sessions"],
        "completed_grid": {
            name: completed_grid(data[name]) for name in ("first", "second", "third")
        },
        "measurements": {
            k: summary(data[k])
            for k in (
                "first",
                "second",
                "third",
                "disk",
                "ram",
                "cold_first",
                "cold_second",
                "cold_third",
            )
        },
        "request_sha256": {
            k: hashlib.sha256(
                json.dumps(data[k + "_request"], sort_keys=True).encode()
            ).hexdigest()
            for k in ("first", "second", "third")
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--port", type=int, required=True)
    phases = parser.add_mutually_exclusive_group(required=True)
    phases.add_argument("--capture", type=Path)
    phases.add_argument("--control", type=Path)
    phases.add_argument("--restore", type=Path)
    phases.add_argument("--cold-first", type=Path)
    phases.add_argument("--cold-second", type=Path)
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    directory = (
        args.capture
        or args.control
        or args.restore
        or args.cold_first
        or args.cold_second
    )
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    results = {}
    long_path = directory / "long.json"
    if args.restore or args.cold_first or args.cold_second:
        data = json.loads(long_path.read_text())
        if args.restore:
            for name in ("disk", "ram"):
                row = generate(opener, base, data["third_request"])
                (directory / ("long-" + name + ".json")).write_text(json.dumps(row))
        else:
            name = "first" if args.cold_first else "second"
            row = generate(opener, base, data[name + "_request"])
            (directory / ("long-cold-" + name + ".json")).write_text(json.dumps(row))
            if args.cold_first and (directory / "budget.json").exists():
                budget = json.loads((directory / "budget.json").read_text())
                parent = generate(opener, base, budget["initial_request"])
                (directory / "budget-cold-parent.json").write_text(json.dumps(parent))
        return 0
    for case in (*CASES, "thinking", "budget") if args.extended else CASES:
        path = directory / (case + ".json")
        if args.capture:
            if path.exists():
                parser.error(f"capture already exists: {path}")
            first = first_body(opener, base, case)
            turn = generate(opener, base, first)
            body = followup(first, turn, case)
            data = {
                "initial_request": first,
                "turn": turn,
                "request": body,
                "append": generate(opener, base, body),
                "repeat": generate(opener, base, body),
            }
            path.write_text(json.dumps(data))
        else:
            data = json.loads(path.read_text())
            data["cold"] = generate(opener, base, data["request"])
            (directory / (case + "-cold.json")).write_text(json.dumps(data["cold"]))
            report = analyze(data)
            if case == "thinking":
                report["checks"]["retained_reasoning"] = (
                    bool(data["turn"]["message"].get("reasoning_content"))
                    and data["request"]["messages"][-2] == data["turn"]["message"]
                )
            report["request_sha256"] = hashlib.sha256(
                json.dumps(data["request"], sort_keys=True).encode()
            ).hexdigest()
            report["measurements"] = {
                name: summary(data[name])
                for name in ("turn", "append", "repeat", "cold")
            }
            if case == "budget":
                parent = json.loads((directory / "budget-cold-parent.json").read_text())
                report["checks"].update(analyze_budget(data, parent))
                report["processed_endpoint"] = (
                    data["turn"]["input"] + data["turn"]["output"] - 1
                )
                report["parent_cold_difference"] = difference(
                    parent["ids"], data["turn"]["ids"]
                )
                report["measurements"]["cold_parent"] = summary(parent)
            if case == "thinking":
                branch = prefilled_endpoint_control(
                    opener,
                    base,
                    case,
                    data["request"],
                    data["cold"],
                    data["turn"],
                    directory,
                )
                report["checks"].update(branch.pop("checks"))
                report["prefilled_branch"] = branch
            results[case] = report
    if args.extended:
        if args.capture:
            if long_path.exists():
                parser.error(f"capture already exists: {long_path}")
            long_path.write_text(json.dumps(capture_long(opener, base)))
        else:
            data = json.loads(long_path.read_text())
            for name in ("disk", "ram", "cold_first", "cold_second"):
                data[name] = json.loads(
                    (
                        directory / ("long-" + name.replace("_", "-") + ".json")
                    ).read_text()
                )
            data["cold_third"] = generate(opener, base, data["third_request"])
            (directory / "long-cold-third.json").write_text(
                json.dumps(data["cold_third"])
            )
            report = analyze_long(data)
            branch = prefilled_endpoint_control(
                opener,
                base,
                "long",
                data["third_request"],
                data["cold_third"],
                data["second"],
                directory,
            )
            report["checks"].update(branch.pop("checks"))
            report["prefilled_branch"] = branch
            results["long"] = report
    if args.control:
        print(json.dumps(results, indent=2))
        return int(not all(all(r["checks"].values()) for r in results.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
