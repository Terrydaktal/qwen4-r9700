"""AI host only. Exercise native parking and elastic KV with a disposable snapshot directory.
Uses the currently qualified runtime under the same GPU handover lock. Never
mounts the production snapshot store. An explicit run drops warm chat state.
"""

import argparse
import http.client
import json
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import tempfile
import time
import uuid

ROOT = Path.home() / ".local/share/aimgr/current"
CTL = ROOT / "control.py"


def call(port, path, payload=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=125)
    try:
        c.request(
            "GET" if payload is None else "POST",
            path,
            None if payload is None else json.dumps(payload),
            {"Content-Type": "application/json"},
        )
        r = c.getresponse()
        data = r.read()
        if r.status != 200:
            raise RuntimeError((path, r.status, data[:300]))
        return json.loads(data)
    finally:
        c.close()


def variant(config):
    if config.count("park: unload") != 1 or config.count("port: 8084") != 1:
        raise ValueError("Unexpected deployment")
    return (
        config.replace("port: 8084", "port: 18084")
        .replace("park: unload", "park: ram")
        .replace(
            "gpu-headroom-mib: 768",
            "gpu-headroom-mib: 768\n  host-mib: 53248\n  host-floor-mib: 8192",
        )
        .replace(
            "    kv-resident: 262144",
            "    kv-resident: 262144\n    flex:\n      kv:\n        min-tokens: 65536\n        max-tokens: 262144",
        )
    )


def command(root, stage, name):
    text = (ROOT / "qualified/qwen4-radiance.service").read_text()
    line = (
        text.split("ExecStart=", 1)[1]
        .split("ExecStop=", 1)[0]
        .replace(chr(92) + "\n", " ")
    )
    cmd = shlex.split(line)
    cmd[cmd.index("--name") + 1] = name
    for i, item in enumerate(cmd):
        if item.endswith(":/etc/radiance.yaml:ro"):
            cmd[i] = str(stage / "radiance.yaml") + ":/etc/radiance.yaml:ro"
        if item.endswith(":/snapshots"):
            cmd[i] = str(stage / "snapshots") + ":/snapshots"
    if (
        cmd[:3] != ["/usr/bin/podman", "run", "--rm"]
        or str(stage / "snapshots") + ":/snapshots" not in cmd
        or str(stage / "radiance.yaml") + ":/etc/radiance.yaml:ro" not in cmd
    ):
        raise ValueError("Bad qualification command")
    return cmd


def exercise(cmd, name, stage, model):
    def show():
        data = call(18084, "/admin/fleet")
        row = data["models"][0]
        print(
            {
                key: row.get(key)
                for key in (
                    "state",
                    "loads",
                    "parks",
                    "restores",
                    "load_seconds",
                    "flex_bytes_per_card",
                    "vram_bytes_per_card",
                    "host_bytes",
                )
            },
            data["host"],
            "free",
            data["cards"][0]["free_bytes"],
            flush=True,
        )
        return row

    def run(action):
        start = time.monotonic()
        call(18084, f"/admin/models/{model}/{action}", {})
        print(action, round(time.monotonic() - start, 3), flush=True)
        return show()

    def prompt():
        response = call(
            18084,
            "/v1/chat/completions",
            dict(
                model=model,
                messages=[dict(role="user", content="Return the number 27.")],
                temperature=0,
                max_tokens=32,
            ),
        )
        return response["choices"][0]["message"]

    with open(stage / "out", "wb") as out:
        proc = subprocess.Popen(cmd, stdout=out, stderr=out)
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError("worker exited")
                try:
                    call(18084, "/admin/fleet")
                    break
                except OSError:
                    time.sleep(0.5)
            run("load")
            before = prompt()
            time.sleep(1)
            if run("park")["state"] != "parked":
                raise RuntimeError("No park")
            # The fleet counts process-private spare pages as free.
            # A different worker needs those pages back in the driver.
            used = Path("/sys/bus/pci/devices/0000:0d:00.0/mem_info_vram_used")
            for _ in range(20):
                if int(used.read_text()) < 2 * 1024**3:
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError("Park left VRAM reserved by the process")
            print("Driver VRAM after park", int(used.read_text()))
            if run("load")["restores"] < 1:
                raise RuntimeError("No native restore")
            if before != prompt():
                raise RuntimeError("Greedy response changed")
            print("Synthetic replay matched")
        finally:
            if proc.poll() is None:
                subprocess.run(
                    ["podman", "stop", "--ignore", "--time", "60", name],
                    timeout=75,
                    check=True,
                )
            proc.wait(timeout=10)
            for line in (stage / "out").read_text(errors="replace").splitlines():
                if any(
                    word in line.lower()
                    for word in (
                        "error",
                        "fail",
                        "park",
                        "elastic",
                        "flex ",
                        "vmm",
                        "host room",
                    )
                ):
                    print(line[:180])


def test():
    sys.path.insert(0, str(ROOT))
    import host_control

    cfg = json.loads((ROOT / "registry.json").read_text())
    root = Path(cfg["drive"]) / "llm/qwen"
    service = root / "services/qwen4/releases" / cfg["profiles"]["qwen4"]["release"]
    with tempfile.TemporaryDirectory(
        prefix=".parking-", dir=root / "benchmarks"
    ) as folder:
        stage = Path(folder)
        (stage / "snapshots").mkdir()
        (stage / "radiance.yaml").write_text(
            variant((service / "radiance.yaml").read_text())
        )
        name = "aimgr-test-" + uuid.uuid4().hex[:12]
        cmd = command(root, stage, name)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 18084))
        for i in range(3):
            metrics = json.loads(subprocess.check_output([CTL, "metrics"]))
            q = call(18000, "/v1/chat/stats")
            if (
                metrics["jobs"]
                or metrics["transition"]
                or metrics["draining"]
                or metrics["frame_cache"]["leases"]
                or any(q[k] for k in ("requests", "in_flight", "running", "waiting"))
                or call(18000, "/v1/manager/workers/qwen4")["state"] != "ready"
                or call(18000, "/v1/manager/scheduling/reservations")["reservations"]
            ):
                raise RuntimeError("Not idle")
            if i < 2:
                time.sleep(3)
        subprocess.run([CTL, "stop", "qwen4"], check=True)
        try:
            with host_control.gpu_model_lock():
                subprocess.run([service / "check-card.sh"], check=True)
                exercise(cmd, name, stage, cfg["workers"]["qwen4"]["model"])
        finally:
            subprocess.run([CTL, "start", "qwen4", "--if-free"], check=True)
            for _ in range(120):
                if call(18000, "/v1/manager/workers/qwen4")["state"] == "ready":
                    break
                time.sleep(1)
            else:
                raise RuntimeError("Restore not confirmed")
            print("Qwen4 ready")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--switch-and-restore", action="store_true", required=True)
    parser.parse_args()
    test()
