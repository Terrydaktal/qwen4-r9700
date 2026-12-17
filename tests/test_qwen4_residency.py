"""Offline SSE fixtures for the cold-prompt benchmark."""

import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/radiance-public")
)
import qualify_qwen4_residency as probe

sys.path.pop(0)


def simulate(monkeypatch, cached=0, done=True):
    monkeypatch.setattr(probe, "first_body", lambda *_: {"messages": [{}]})
    monkeypatch.setattr(probe, "rendered", lambda *_: [0])
    monkeypatch.setattr(probe.time, "perf_counter", iter([0, 1, 2, 4]).__next__)

    class Client:
        def open(self, request, timeout):
            events = [{"choices": [{"token_ids": [1] * n}]} for n in (1, 127, 256)]
            events.append(
                {
                    "usage": {
                        "prompt_tokens": 8192,
                        "prompt_tokens_details": {"cached_tokens": cached},
                    }
                }
            )
            lines = "".join("data: " + json.dumps(event) + "\n" for event in events)
            return io.BytesIO((lines + ("data: [DONE]\n" if done else "")).encode())

    return probe.measure(Client(), "http://127.0.0.1", 8192)


def test_chunk_boundaries(monkeypatch):
    row = simulate(monkeypatch)
    assert row["ttft_s"] == 1
    assert row["early_tps"] == 127
    assert row["later_tps"] == 128


def test_invalid_samples(monkeypatch):
    with pytest.raises(RuntimeError, match="Warm prompt"):
        simulate(monkeypatch, cached=2048)
    with pytest.raises(RuntimeError, match="did not finish"):
        simulate(monkeypatch, done=False)
