#!/usr/bin/env python3
"""Arm a slow sample or a slow/recovery pair on the current decode worker."""

import argparse
import fcntl
import json
import os
import re
import stat
import time
import uuid
from pathlib import Path


def arm(
    prefix,
    *,
    minimum=35000,
    maximum=65000,
    threshold=52,
    seconds=300,
    paired=False,
    chat_id=None,
    recovery=46,
):
    if not (
        0 <= minimum <= maximum <= 2_000_000
        and 1 <= threshold <= 500
        and 2 <= seconds <= 3600
        and (not paired or 1 <= recovery < threshold)
        and (chat_id is None or re.fullmatch(r"[0-9a-f]{64}", chat_id))
    ):
        raise ValueError("invalid context, minimum GPU round time or arm lifetime")
    health = json.loads(Path(str(prefix) + "-cache-jobs-health.json").read_bytes())
    trace = health.get("trace_id")
    if not re.fullmatch("[0-9a-f]{32}", str(trace)) or not health.get("gpu_rounds"):
        raise ValueError("no current worker with GPU round timing")
    capture = health.get("native_gpu_capture") or {}
    if not capture.get("supported"):
        raise ValueError("running worker does not support bounded native capture")
    if (paired or chat_id is not None or seconds > 600) and not capture.get(
        "paired_supported"
    ):
        raise ValueError(
            "running worker only supports a one-shot capture of up to 600 seconds"
        )
    if capture.get("active"):
        raise ValueError("running worker already has an active capture")
    directory = Path(str(prefix) + "-native-capture")
    directory.mkdir(mode=0o700, exist_ok=True)
    dfd = os.open(directory, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        info = os.fstat(dfd)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077:
            raise ValueError("capture directory must be owner-private")
        fcntl.flock(dfd, fcntl.LOCK_EX)
        payload = {
            "action": "capture_native_gpu_once",
            "worker_trace_id": trace,
            "expires_at": time.time() + seconds,
            "min_context": minimum,
            "max_context": maximum,
            "min_round_ms": threshold,
            "recovery_round_ms": recovery,
            "paired": paired,
            "chat_id": chat_id,
        }
        _remove_stale_arm(dfd, trace)
        temporary = f".new-arm-{uuid.uuid4().hex}"
        fd = os.open(
            temporary,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
            0o600,
            dir_fd=dfd,
        )
        try:
            with os.fdopen(fd, "w") as output:
                json.dump(payload, output)
            os.link(temporary, "arm.json", src_dir_fd=dfd, dst_dir_fd=dfd)
        finally:
            os.unlink(temporary, dir_fd=dfd)
    finally:
        os.close(dfd)
    return directory


def _remove_stale_arm(directory, trace):
    try:
        fd = os.open(
            "arm.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
        )
    except FileNotFoundError:
        return
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o077
            or info.st_size > 1024
        ):
            raise ValueError("existing capture arm is unsafe")
        value = json.loads(stream.read(1025))
    if isinstance(value, dict) and (
        value.get("worker_trace_id") != trace
        or (
            type(value.get("expires_at")) in (int, float)
            and value["expires_at"] <= time.time()
        )
    ):
        os.unlink("arm.json", dir_fd=directory)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--status-prefix", type=Path, default=Path("/dev/shm/qwen-radiance-fair-public")
    )
    p.add_argument("--min-context", type=int, default=35000)
    p.add_argument("--max-context", type=int, default=65000)
    p.add_argument("--min-round-ms", type=float, default=52)
    p.add_argument("--recovery-round-ms", type=float, default=46)
    p.add_argument("--paired", action="store_true")
    p.add_argument("--chat-id")
    p.add_argument("--expires-in", type=int, default=300)
    args = p.parse_args()
    try:
        print(
            arm(
                args.status_prefix,
                minimum=args.min_context,
                maximum=args.max_context,
                threshold=args.min_round_ms,
                seconds=args.expires_in,
                paired=args.paired,
                chat_id=args.chat_id,
                recovery=args.recovery_round_ms,
            )
        )
    except (OSError, ValueError) as error:
        p.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
