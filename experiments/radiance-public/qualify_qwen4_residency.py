"""Measure cold prefill and early decode on a private Qwen4 worker."""

import argparse
import hashlib
import json
import time
import urllib.request

from qualify_qwen4_response_end import first_body, rendered


def measure(opener, base, size, prose=False):
    body = first_body(opener, base, "long")
    body["messages"][0]["content"] = f"Cold residency trial {size}."
    body["session_id"] = (
        "coherence-" + hashlib.sha256(f"residency-v1-{size}".encode()).hexdigest()
    )
    if prose:
        body["messages"][1]["content"] = (
            "Write a 700-word technical guide to designing a reliable local backup system. "
            "Include a concrete recovery procedure, failure modes and tradeoffs."
        )
        body["session_id"] = (
            "coherence-" + hashlib.sha256(f"prose-{size}".encode()).hexdigest()
        )
    body["max_tokens"] = 384
    pad = size - len(rendered(opener, base, body))
    if pad < 0:
        raise ValueError("Requested prompt shorter than fixture")
    body["messages"][0]["content"] += " ember" * pad
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    usage, tokens, stamps, timings = {}, [], [], {}
    started = time.perf_counter()
    with opener.open(req, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            chunk = json.loads(line[5:])
            if chunk.get("error"):
                raise RuntimeError(chunk["error"])
            usage = chunk.get("usage") or usage
            timings.update(chunk.get("timings") or {})
            for choice in chunk.get("choices", []):
                ids = choice.get("token_ids") or []
                tokens.extend(ids)
                stamps.extend([time.perf_counter() - started] * len(ids))
        else:
            raise RuntimeError("Stream did not finish")
    if len(tokens) < 256 or usage["prompt_tokens"] != size:
        raise RuntimeError(
            f"Unexpected prompt or completion length {size=} {len(tokens)=}"
        )
    if usage["prompt_tokens_details"]["cached_tokens"]:
        raise RuntimeError("Warm prompt, rerun on a fresh store")
    return {
        "input": size,
        "workload": "prose" if prose else "copy",
        "output": len(tokens),
        "ttft_s": stamps[0],
        "early_tps": 127 / (stamps[127] - stamps[0]),
        "later_tps": (len(tokens) - 128) / (stamps[-1] - stamps[127]),
        "digest": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        "timings": timings,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("sizes", type=int, nargs="+")
    parser.add_argument("--prose", action="store_true")
    args = parser.parse_args()
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for size in args.sizes:
        print(
            json.dumps(
                measure(client, f"http://127.0.0.1:{args.port}", size, args.prose)
            ),
            flush=True,
        )
