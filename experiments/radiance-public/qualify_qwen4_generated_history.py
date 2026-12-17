#!/usr/bin/env python3
"""Qualify generated-history continuation on an isolated Qwen4 worker."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import secrets
import struct
import sys
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
import zlib

MODEL = "qwen4-35b-a3b-uncensored"
START, END, NEWLINE, USER = 248045, 248046, 198, 846
CHAT = "/v1/chat/completions"
RAW = "/v1/completions"
SAMPLING = {"temperature": 0, "seed": 42, "max_tokens": 24}
TEMPLATE = {"enable_thinking": False, "preserve_thinking": False}
PROMPTS = (
    "Invent eight unusual filenames for synthetic ink samples. Mix letter case, uncommon compounds, numbers and punctuation. Return one per line and stop.",
    "Make six invented, pronounceable words with surprising internal hyphens or apostrophes. Add a one-sentence definition to each, then stop.",
    "Invent eight more varied labels for a fictional stationery collection. Use short lines, Unicode punctuation, and occasional small numbers. End after the eighth line.",
    "List eight fictional science exhibits. Give each a made-up one-word title and a whimsical phrase. Stop after eight entries.",
    "Write a short pseudo-transcript of a friendly robot testing odd punctuation and numeric suffixes in product names. Keep it under 100 words and end naturally.",
    "Name ten fictional pigments using unexpected combinations of syllables, and put a hex color after each. No introduction or conclusion.",
)


def require(condition, description):
    if not condition:
        raise RuntimeError(description)


def sha_ids(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def new_session():
    return "coherence-" + secrets.token_hex(32)


def swatch(rgb):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    size = 400
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress((b"\0" + bytes(rgb) * size) * size)) + chunk(b"IEND", b""))
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}


class Client:
    def __init__(self, base, model, bearer):
        self.base = base.rstrip("/")
        self.model = model
        self.headers = {"Content-Type": "application/json"}
        if bearer:
            self.headers["Authorization"] = "Bearer " + bearer
        self.opener = build_opener(ProxyHandler({}))

    def open(self, path, body):
        request = Request(self.base + path, json.dumps({"model": self.model, **body}).encode(), self.headers)
        try:
            return self.opener.open(request, timeout=90)
        except HTTPError as exc:
            raise RuntimeError(f"{path} HTTP {exc.code}: {exc.read(500).decode(errors='replace')}") from exc

    def post(self, path, body):
        with self.open(path, body) as response:
            return json.load(response)

    def render(self, messages):
        return self.post("/tokenize", {"messages": messages, "chat_template_kwargs": TEMPLATE})["tokens"]

    def render_bytes(self, tokens):
        pieces = self.post("/tokenize", {"content": tokens, "with_pieces": True})["tokens"]
        require([piece["id"] for piece in pieces] == tokens, "token-piece endpoint did not preserve token IDs")
        return b"".join(piece["piece"].encode() if isinstance(piece["piece"], str) else bytes(piece["piece"])
                        for piece in pieces)

    def generate(self, path, body):
        request = {**body, "stream": True, "return_token_ids": True, "stream_options": {"include_usage": True}}
        ids, content, reasoning = [], [], []
        usage, finish, done = {}, None, False
        with self.open(path, request) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                event = line[5:].strip()
                if event == b"[DONE]":
                    done = True
                    continue
                frame = json.loads(event)
                if "error" in frame:
                    raise RuntimeError(f"{path} inference error: {frame['error']}")
                if frame.get("usage"):
                    usage = frame["usage"]
                for choice in frame.get("choices", []):
                    require(choice["index"] == 0, "expected one response choice")
                    ids.extend(choice.get("token_ids") or [])
                    finish = choice.get("finish_reason") or finish
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        content.append(delta["content"])
                    if delta.get("reasoning_content"):
                        reasoning.append(delta["reasoning_content"])
        require(done and finish and ids and usage, f"{path} produced an incomplete stream")
        require(usage["completion_tokens"] == len(ids), "streamed IDs and usage disagree")
        message = {"role": "assistant", "content": "".join(content)}
        if reasoning:
            message["reasoning_content"] = "".join(reasoning)
        return {"message": message, "ids": ids, "finish": finish, "input": usage["prompt_tokens"],
                "cached": usage["prompt_tokens_details"]["cached_tokens"],
                "timing": usage.get("qwen_request_timing", {}), "tool_prefill": usage.get("qwen_tool_prefill")}


def text_cut(client, prefix, canonical):
    # Match the entire preceding turn as token bytes, through its EOS. The new
    # user-frame markers must begin immediately after the end of this prefix.
    old = client.render_bytes(prefix)
    for i, token in enumerate(canonical):
        if token == END and canonical[i + 1:i + 4] == [NEWLINE, START, USER]:
            if client.render_bytes(canonical[:i + 1]) == old:
                return i + 1
    return None


def summary(response):
    return {"input": response["input"], "output": len(response["ids"]), "cached": response["cached"],
            "finish": response["finish"], "output_ids_sha256": sha_ids(response["ids"]),
            "generated_history": response["timing"].get("generated_history"),
            "generated_history_tokens": response["timing"].get("generated_history_tokens"),
            "disk_wait_ms": response["timing"].get("disk_wait_ms")}


def qualify_text(client, cold_client, attempts):
    reports = []
    exact = None
    for attempt in range(attempts + 1):
        constrained = attempt == attempts
        text = PROMPTS[attempt % len(PROMPTS)]
        options = {"temperature": 1.2, "top_p": 0.99, "top_k": 80, "seed": 211 + attempt, "max_tokens": 280}
        if constrained:
            word = "stationery"
            text = f'Return only this object with the supplied value, "sample": "{word}".\n' + (f'"{word}"\n' * 42)
            options.update(max_tokens=100, frequency_penalty=2, repeat_last_n=512,
                           response_format={"type": "json_schema", "json_schema": {"name": "sample", "strict": True,
                               "schema": {"type": "object", "properties": {"sample": {"type": "string", "enum": [word]}},
                                          "required": ["sample"], "additionalProperties": False}}})
        session = new_session()
        messages = [{"role": "user", "content": text}]
        prompt_ids = client.render(messages)
        try:
            parent = client.generate(CHAT, {"messages": messages, "session_id": session,
                                             "chat_template_kwargs": TEMPLATE, **options})
        except RuntimeError as exc:
            if not constrained or exact is None:
                raise
            reports.append({"attempt": attempt + 1, "kind": "schema", "error": str(exc)})
            break
        report = {"attempt": attempt + 1, "kind": "schema" if constrained else "natural", "parent": summary(parent)}
        reports.append(report)
        require(parent["timing"].get("generated_history") == "no_completed_history",
                "parent missing generated-history receipt; confirm the candidate flag and operator access")
        require(parent["input"] == len(prompt_ids), "canonical parent IDs cannot account for the admitted prompt")
        if parent["finish"] != "stop" or parent["ids"][-1] != END:
            report["result"] = "no_completed_eos"
            continue
        saved = prompt_ids + parent["ids"]
        messages += [parent["message"], {"role": "user", "content": "Name one ordinary color in one word."}]
        canonical = client.render(messages)
        cut = text_cut(client, saved, canonical)
        if cut is None:
            report["result"] = "canonical_render_bytes_changed"
            continue
        actual = saved + canonical[cut:]
        same_ids = canonical == actual
        report["result"] = "canonical_already_exact" if same_ids else "same_bytes_different_ids"
        witness = session, messages, actual, saved, canonical, report
        if same_ids:
            exact = exact or witness
            continue
        break
    else:
        witness = None
    if not reports or reports[-1].get("result") != "same_bytes_different_ids":
        witness = exact
    require(witness is not None, "no complete, byte-identical parent/follow-up pair found")
    session, messages, actual, saved, canonical, selected = witness
    same_ids = canonical == actual
    follow_body = {"messages": messages, "session_id": session, "chat_template_kwargs": TEMPLATE, **SAMPLING}
    preview = client.post(CHAT + "/cache-preview", follow_body)
    warm = client.generate(CHAT, follow_body)
    decision = "already_exact" if same_ids else "sampled_prefix_preserved"
    cached = len(saved) - 1
    require(warm["timing"].get("generated_history") == decision, f"expected {decision}, got {summary(warm)}")
    require(warm["timing"].get("generated_history_tokens") == len(saved), "history token count differs from the sampled prefix")
    require(warm["input"] == len(actual), "follow-up prompt count disagrees with reconstructed admitted IDs")
    require(warm["cached"] == cached, f"expected exact response-end reuse of {cached} tokens, got {summary(warm)}")
    require(warm["timing"].get("disk_wait_ms") == 0, "warm follow-up waited for disk")
    require(preview["input_tokens"] == len(actual) and preview["memory_matched_tokens"] == cached,
            f"cache preview disagrees with warm generation: {preview}")
    cold = cold_client.generate(RAW, {"prompt": actual, **SAMPLING})
    require(cold["input"] == len(actual) and cold["cached"] == 0,
            f"raw oracle must admit exactly the reconstructed IDs with zero reused tokens: {summary(cold)}")
    require((warm["ids"], warm["finish"]) == (cold["ids"], cold["finish"]),
            f"warm/output divergence using the same input IDs: warm={summary(warm)} cold={summary(cold)}")
    return {"result": decision, "qualified_resegmentation": not same_ids, "attempts": reports,
            "selected_attempt": selected["attempt"], "canonical_prompt_tokens": len(canonical),
            "canonical_prompt_ids_sha256": sha_ids(canonical), "admitted_prompt_ids_sha256": sha_ids(actual),
            "preview_memory_matched_tokens": preview["memory_matched_tokens"],
            "warm": summary(warm), "cold_raw": summary(cold)}


def qualify_images(client):
    session = new_session()
    messages = [{"role": "user", "content": [swatch((175, 20, 35)), swatch((20, 180, 40)),
        {"type": "text", "text": "Describe the two colored squares in order in one short sentence."}]}]
    parent = client.generate(CHAT, {"messages": messages, "session_id": session,
                                   "chat_template_kwargs": TEMPLATE, "temperature": 0, "seed": 42, "max_tokens": 96})
    require(parent["timing"].get("generated_history") == "no_completed_history", "image parent receipt missing")
    require(parent["finish"] == "stop" and parent["ids"][-1] == END, "image parent did not finish with the model EOS")
    messages += [parent["message"], {"role": "user", "content": "Which square was darker?"}]
    warm = client.generate(CHAT, {"messages": messages, "session_id": session, "chat_template_kwargs": TEMPLATE, **SAMPLING})
    shared = parent["input"] + len(parent["ids"])
    require(warm["timing"].get("generated_history") in {"already_exact", "sampled_prefix_preserved"},
            f"image history did not qualify for generated continuation: {summary(warm)}")
    require(warm["timing"].get("generated_history_tokens") == shared and warm["cached"] == shared - 1,
            f"image follow-up did not restore the exact endpoint: {summary(warm)}")
    require(warm["timing"].get("disk_wait_ms") == 0, "image follow-up waited for disk")
    return {"parent": summary(parent), "warm": summary(warm), "raw_cold_parity": "raw endpoint has no image embeddings"}


def warm_first_tool_image(client):
    session = new_session()
    tools = [
        {"type": "function", "function": {
            "name": name, "description": description,
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        }}
        for name, description in [
            ("read_fixture_label", "Return the label on the synthetic swatch."),
            ("capture_fixture", "Return a screenshot of the synthetic swatch."),
        ]
    ]
    text = "Sample 2B is a synthetic color swatch on a table.\n" * 1600
    messages = [{"role": "user", "content": text + "Acknowledge the record with the single word Ready."}]
    options = {"tools": tools, "chat_template_kwargs": TEMPLATE, **SAMPLING}
    parent = client.generate(CHAT, {**options, "messages": messages, "session_id": session})
    require(parent["input"] > 8192 and parent["finish"] in {"stop", "length"},
            f"the first text frame did not establish a long reusable prefix: {summary(parent)}")
    label_id, image_id = "call_fixture_label", "call_fixture_image"
    messages += [
        parent["message"],
        {"role": "user", "content": "Report the swatch label and its color from the two results. Do not call another tool."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": "{}"}}
            for call_id, name in [(label_id, "read_fixture_label"), (image_id, "capture_fixture")]
        ]},
        {"role": "tool", "tool_call_id": label_id, "content": "The label is Sample 2B."},
        {"role": "tool", "tool_call_id": image_id, "content": "Captured the synthetic swatch."},
        {"role": "user", "content": [
            {"type": "text", "text": "Attached image(s) from tool result:"},
            swatch((185, 20, 35)),
        ]},
    ]
    request = {**options, "messages": messages}
    warm = client.generate(CHAT, {**request, "session_id": session})
    require(warm["cached"] >= parent["input"] - 2048,
            f"the first screenshot did not reuse the closed text frame: {summary(warm)}")
    receipt = warm["tool_prefill"]
    require(receipt is not None, "the mixed tool batch has no prefill receipt")
    require([tool["tool_call_id"] for tool in receipt["tools"]] == [label_id, image_id],
            "the mixed receipt does not belong to the two submitted tool calls")
    require(receipt["total_tokens"] == warm["input"] - warm["cached"],
            "the mixed receipt does not reconcile with prompt usage")
    require(receipt["shared_tokens"] + sum(tool["tokens"] for tool in receipt["tools"]) ==
            receipt["total_tokens"] - receipt.get("prefix_tokens", 0),
            "the mixed receipt includes work outside the tool batch")
    return {"schema": "qwen4-first-tool-image-v1", "request": request, "parent": summary(parent), "warm": summary(warm),
            "mixed_tool_prefill": receipt}


def compare_cold_tool_image(client, measured):
    require(measured.get("schema") == "qwen4-first-tool-image-v1", "incompatible warm screenshot receipt")
    cold = client.generate(CHAT, {**measured["request"], "session_id": new_session()})
    cold_summary = summary(cold)
    warm = measured["warm"]
    require(cold["cached"] == 0 and cold["input"] == warm["input"],
            f"the independent worker did not prefill the same prompt from cold: {cold_summary}")
    require((warm["output_ids_sha256"], warm["finish"]) == (cold_summary["output_ids_sha256"], cold["finish"]),
            f"warm and cold greedy results differ: warm={warm} cold={cold_summary}")
    return {"parent": measured["parent"], "warm": warm, "cold": cold_summary,
            "mixed_tool_prefill": measured["mixed_tool_prefill"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", "--url", required=True, help="isolated candidate base URL, without /v1")
    parser.add_argument("--cold-base", help="independent identical worker with an empty cache for the cold control")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--attempts", type=int, default=4, choices=range(1, 9), metavar="1-8")
    parser.add_argument("--images", action="store_true", help="also verify a follow-up with two inherited inline PNGs")
    tool_image = parser.add_mutually_exclusive_group()
    tool_image.add_argument("--tool-image-warm", type=Path, help="test warm screenshot reuse and save the synthetic request")
    tool_image.add_argument("--tool-image-cold", type=Path, help="verify a saved warm screenshot request on an empty worker")
    parser.add_argument("--accept-already-exact", action="store_true", help="return success for the exact-ID control alone")
    parser.add_argument("--output", type=Path, help="new path for the synthetic numeric/hash receipt")
    args = parser.parse_args()
    bearer = os.environ.get("QWEN4_QUAL_BEARER")
    client = Client(args.base, args.model, bearer)
    cold = Client(args.cold_base, args.model, bearer) if args.cold_base else client
    if args.tool_image_warm:
        measured = warm_first_tool_image(client)
        with args.tool_image_warm.open("x") as file:
            json.dump(measured, file, indent=2)
        report = {key: measured[key] for key in ("parent", "warm", "mixed_tool_prefill")}
    elif args.tool_image_cold:
        report = compare_cold_tool_image(client, json.loads(args.tool_image_cold.read_text()))
    else:
        report = {"text": qualify_text(client, cold, args.attempts)}
        if args.images:
            report["images"] = qualify_images(client)
    encoded = json.dumps(report, indent=2) + "\n"
    if args.output:
        with args.output.open("x") as file:
            file.write(encoded)
    print(encoded, end="")
    if "text" in report and not report["text"]["qualified_resegmentation"] and not args.accept_already_exact:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
