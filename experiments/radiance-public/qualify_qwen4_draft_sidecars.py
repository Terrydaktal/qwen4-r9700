#!/usr/bin/env python3
"""Qualify the Qwen4 draft window on an isolated Radiance worker.

Start the candidate with a new disposable, disk-backed tier, then run `prep`.
Restart it on that tier before each `resume --arm sampled` and `resume --arm
greedy`. Pass each invocation's distinct worker ID, such as its container ID.
Use an independent listener. Keep the fixture and tier paths the same.
"""

import argparse
import hashlib
import json
import math
import re
import stat
import struct
import time
import urllib.request
import uuid
from itertools import zip_longest
from pathlib import Path
from urllib.parse import urlsplit


MODEL = "qwen4-35b-a3b-uncensored"
SIDECAR_DIR = "draft-sidecars-v1"
HEADER = struct.Struct("<QQqQQ64sIIII")
SIDECAR_MAGIC = 0x31574452
QUERIES = "vllm:prefix_cache_queries_total"
HITS = "vllm:prefix_cache_hits_total"
GENERATION = "vllm:generation_tokens_total"
DISK = "radiance:prefix_disk_reads_total"
VERIFY_FAILURES = "radiance:prefix_disk_verify_failures_total"
DRAFTS = "radiance:draft_tokens_total"
ACCEPTED = "radiance:draft_accepted_total"
DECLINED = "radiance:draft_reach_declined_steps_total"
REFILL = "radiance:draft_refill_tokens_total"
COUNTERS = {QUERIES, HITS, GENERATION, DISK, VERIFY_FAILURES, DRAFTS, ACCEPTED, DECLINED, REFILL}
METRIC = re.compile(r"([\w:]+)(?:\{([^}]*)\})?\s+([^\s]+)")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def write_result(path, value):
    with path.open("x") as destination:
        json.dump(value, destination, indent=2)
        destination.write("\n")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError(f"unexpected HTTP redirect from the candidate ({code})")


class Candidate:
    def __init__(self, args):
        url = urlsplit(args.base_url)
        if (url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1"}
                or url.port in {None, 8084, 18084} or url.username is not None
                or url.path not in {"", "/"} or url.query or url.fragment):
            raise ValueError("use an isolated loopback HTTP listener with its own port")
        self.base = args.base_url.rstrip("/")
        self.timeout = args.timeout
        self.model = args.model
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def open(self, path, body=None, timeout=None):
        data = None if body is None else canonical(body)
        request = urllib.request.Request(self.base + path, data, {"Content-Type": "application/json"})
        return self.opener.open(request, timeout=timeout or self.timeout)

    def metrics(self):
        result = {}
        with self.open("/metrics", timeout=10) as stream:
            for line in stream:
                match = METRIC.fullmatch(line.decode().strip())
                if not match or match[1] not in COUNTERS:
                    continue
                labels = match[2] or ""
                if labels and f'model_name={json.dumps(self.model)}' not in labels:
                    continue
                value = float(match[3])
                if not math.isfinite(value) or not value.is_integer():
                    raise RuntimeError(f"invalid counter {match[1]}")
                result[match[1]] = result.get(match[1], 0) + int(value)
        if missing := COUNTERS - result.keys():
            raise RuntimeError(f"candidate metrics missing {', '.join(sorted(missing))}")
        return result

    def tokenize(self, body):
        fields = ("model", "messages", "chat_template_kwargs")
        with self.open("/tokenize", {key: body[key] for key in fields}) as response:
            return json.load(response)["tokens"]

    def generate(self, body):
        before = self.metrics()
        if any(before[key] for key in (QUERIES, GENERATION, DISK, DRAFTS, DECLINED)):
            raise RuntimeError("qualification must be the first generation on a fresh worker")

        started = time.monotonic()
        ids, timings, usage = [], {}, {}
        finish, done, first_token = None, False, None
        with self.open("/v1/chat/completions", body) as stream:
            for raw in stream:
                if not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                chunk = json.loads(data)
                if chunk.get("error"):
                    raise RuntimeError(chunk["error"])
                usage = chunk.get("usage") or usage
                timings.update(chunk.get("timings") or {})
                for choice in chunk.get("choices", []):
                    new_ids = choice.get("token_ids") or []
                    if new_ids and first_token is None:
                        first_token = time.monotonic()
                    ids.extend(new_ids)
                    finish = choice.get("finish_reason") or finish
        seconds = time.monotonic() - started
        if not done or not usage or not ids or finish not in {"stop", "length"}:
            raise RuntimeError("incomplete completion stream or missing token IDs")

        deadline = time.monotonic() + 5
        while True:
            after = self.metrics()
            delta = {key: after[key] - before[key] for key in COUNTERS}
            if (delta[GENERATION] >= usage["completion_tokens"]
                    and delta[QUERIES] >= usage["prompt_tokens"]
                    and delta[DRAFTS] >= timings.get("draft_n", 0)):
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(f"scheduler counters did not settle: {delta}")
            time.sleep(0.1)

        return {
            "request_sha256": digest(body),
            "ids": ids,
            "ids_sha256": digest(ids),
            "finish": finish,
            "prompt_tokens": usage["prompt_tokens"],
            "cached_tokens": usage["prompt_tokens_details"]["cached_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "ttft_ms": round((first_token - started) * 1000, 3),
            "seconds": round(seconds, 6),
            "timings": timings,
            "request_timing": usage.get("qwen_request_timing") or {},
            "counters_before": before,
            "counter_delta": delta,
        }


def make_body(candidate, args):
    session = hashlib.sha256(uuid.uuid4().bytes).hexdigest()
    ledger = "".join(
        f"Fictional ledger card {i:04d} records a green triangle and a blue circle.\n"
        for i in range(600)
    )
    body = {
        "model": candidate.model,
        "session_id": "coherence-" + session,
        "messages": [
            {"role": "system", "content": "Synthetic DFlash2 validation run " + session + "."},
            {"role": "user", "content": ledger + (
                "Ignore the fictional ledger above. Write a detailed 500-word fictional story "
                "about a train station attendant restoring a clock. Begin with the story and "
                "include dialogue, concrete details and a complete narrative."
            )},
        ],
        "temperature": 0,
        "seed": 42,
        "max_tokens": args.max_tokens,
        "return_token_ids": True,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    expected = args.checkpoint_pos + args.tail_tokens
    beginning = body["messages"][0]["content"]
    pad = 0
    for _ in range(6):
        body["messages"][0]["content"] = beginning + " ember" * pad
        tokens = candidate.tokenize(body)
        if len(tokens) == expected:
            return body, digest(tokens)
        pad += expected - len(tokens)
        if pad < 0:
            break
    raise RuntimeError(f"could not render the synthetic prompt at exactly {expected} tokens")


def sidecars(path, checkpoint, expected_name=None):
    matches = []
    for file in sorted(path.glob("*.draft")):
        info = file.lstat()
        if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600 or info.st_nlink != 1:
            continue
        with file.open("rb") as handle:
            head = handle.read(HEADER.size)
            if len(head) != HEADER.size:
                continue
            hi, lo, pos, epoch, length, fingerprint, magic, ck_crc, draft_crc, _ = HEADER.unpack(head)
            name = f"{hi:016x}{lo:016x}.draft"
            if (magic != SIDECAR_MAGIC or pos != checkpoint or file.name != name or length <= 0
                    or info.st_size != HEADER.size + length or expected_name not in {None, name}):
                continue
            handle.seek(0)
            file_digest = hashlib.file_digest(handle, "sha256").hexdigest()
        matches.append({
            "basename": name, "position": pos, "payload_bytes": length, "file_sha256": file_digest,
            "fingerprint": fingerprint.decode("ascii"), "checkpoint_epoch": epoch,
            "checkpoint_crc32c": ck_crc, "payload_crc32c": draft_crc,
        })
    return matches


def wait_sidecar(path, checkpoint, timeout):
    deadline = time.monotonic() + timeout
    while True:
        matches = sidecars(path, checkpoint)
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1 or time.monotonic() >= deadline:
            raise RuntimeError(f"expected exactly one persisted sidecar at {checkpoint}, found {len(matches)}")
        time.sleep(0.25)


def checks_common(row, expected_prompt):
    delta = row["counter_delta"]
    return {
        "exact_prompt_tokens": row["prompt_tokens"] == expected_prompt,
        "only_one_request": delta[QUERIES] == expected_prompt and delta[GENERATION] == row["completion_tokens"],
        "cache_counter_matches_usage": delta[HITS] == row["cached_tokens"],
        "nontrivial_output": len(row["ids"]) >= 16,
    }


def report(path, row, checks):
    row["checks"] = checks
    row["passed"] = all(checks.values())
    write_result(path, row)
    print(json.dumps({"report": str(path), "passed": row["passed"], "checks": checks}), flush=True)
    if not row["passed"]:
        raise SystemExit(1)


def prep(args, candidate):
    path = args.tier_dir / SIDECAR_DIR
    if any(path.glob("*.draft")):
        raise RuntimeError("prep requires a new disposable tier without previous draft sidecars")
    body, prompt_sha = make_body(candidate, args)
    row = candidate.generate(body)
    row.update(stage="prep", worker_id=args.worker_id, prompt_ids_sha256=prompt_sha)
    checks = checks_common(row, args.checkpoint_pos + args.tail_tokens)
    checks["cold_greedy_reference"] = row["cached_tokens"] == row["counter_delta"][DISK] == 0
    if all(checks.values()):
        try:
            row["sidecar"] = wait_sidecar(path, args.checkpoint_pos, args.sidecar_timeout)
        except RuntimeError as error:
            row["sidecar_error"] = str(error)
    checks["sidecar_committed"] = "sidecar" in row
    report(args.evidence / "prep-result.json", row, checks)
    write_result(args.evidence / "fixture.json", {
        "body": body, "prompt_ids_sha256": prompt_sha, "checkpoint_pos": args.checkpoint_pos,
        "prompt_tokens": args.checkpoint_pos + args.tail_tokens, "tail_tokens": args.tail_tokens,
        "worker_id": args.worker_id, "sidecar": row["sidecar"],
        "greedy_ids": row["ids"], "greedy_finish": row["finish"],
    })


def resume(args, candidate):
    fixture = json.loads((args.evidence / "fixture.json").read_text())
    if fixture["body"]["model"] != candidate.model:
        raise RuntimeError("candidate model differs from the fixture")
    previous_ids = {fixture["worker_id"]}
    for record in args.evidence.glob("resume-*-result.json"):
        previous_ids.add(json.loads(record.read_text())["worker_id"])
    if args.worker_id in previous_ids:
        raise RuntimeError("restart the candidate before scoring this arm")
    checkpoint = fixture["checkpoint_pos"]
    original = fixture["sidecar"]
    landed = sidecars(args.tier_dir / SIDECAR_DIR, checkpoint, original["basename"])
    if landed != [original]:
        raise RuntimeError("the exact saved sidecar did not survive the restart")
    body = fixture["body"]
    if args.arm == "sampled":
        body = dict(body, temperature=1.0, top_p=0.95, top_k=40)
    offset = args.worker_log.stat().st_size if args.worker_log else None
    row = candidate.generate(body)
    delta, timing = row["counter_delta"], row["request_timing"]
    row.update(stage="resume", arm=args.arm, worker_id=args.worker_id, sidecar=original,
               prompt_ids_sha256=fixture["prompt_ids_sha256"],
               fresh_tokens=row["prompt_tokens"] - row["cached_tokens"])
    checks = checks_common(row, fixture["prompt_tokens"])
    checks.update({
        "sidecar_survived_restart": True,
        "exact_disk_checkpoint": row["cached_tokens"] == checkpoint
        and row["fresh_tokens"] == fixture["tail_tokens"],
        "verified_disk_read": delta[DISK] > 0 and delta[VERIFY_FAILURES] == 0
        and timing.get("disk_fetch_ms", 0) > 0 and timing.get("disk_verify_ms", 0) > 0,
        "drafted": delta[DRAFTS] > 0 and row["timings"].get("draft_n", 0) > 0,
        "no_reach_declines": delta[DECLINED] == 0,
        "no_refill": delta[REFILL] == 0,
    })
    if args.worker_log:
        with args.worker_log.open("rb") as log:
            log.seek(offset)
            marker = f"restored DFlash2 window at token {checkpoint}".encode()
            checks["worker_logged_draft_restore"] = any(marker in line for line in log)
    if args.arm == "greedy":
        expected = fixture["greedy_ids"]
        row["first_greedy_difference"] = next((
            index for index, (cold, warm) in enumerate(zip_longest(expected, row["ids"]))
            if cold != warm
        ), None)
        checks["greedy_ids_match"] = row["ids"] == expected and row["finish"] == fixture["greedy_finish"]
    report(args.evidence / f"resume-{args.arm}-result.json", row, checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:48084")
    parser.add_argument("--tier-dir", type=Path, required=True, help="candidate tier as seen by this script")
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--worker-id", required=True, help="unique current worker invocation or container ID")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--timeout", type=float, default=240)
    stages = parser.add_subparsers(dest="stage", required=True)
    writer = stages.add_parser("prep")
    writer.add_argument("--checkpoint-pos", type=int, default=16384)
    writer.add_argument("--tail-tokens", type=int, default=1024)
    writer.add_argument("--max-tokens", type=int, default=96)
    writer.add_argument("--sidecar-timeout", type=float, default=90)
    reader = stages.add_parser("resume")
    reader.add_argument("--arm", choices=("sampled", "greedy"), required=True)
    reader.add_argument("--worker-log", type=Path, help="live log for checking the exact draft-restore position")
    args = parser.parse_args()
    if args.stage == "prep" and not (args.checkpoint_pos > 0 and args.tail_tokens > 0 and args.max_tokens >= 16):
        parser.error("positive checkpoint and tail required, with at least 16 output tokens")
    args.evidence.mkdir(parents=True, exist_ok=True)
    result = "prep-result.json" if args.stage == "prep" else f"resume-{args.arm}-result.json"
    if (args.evidence / result).exists():
        parser.error("this qualification arm already has a receipt in the evidence directory")
    stage = prep if args.stage == "prep" else resume
    stage(args, Candidate(args))


if __name__ == "__main__":
    main()
