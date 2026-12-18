import fcntl
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from test_radiance_port_allocation import _write_executable

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("status", "max_priority"), [
    ("offline", 1), ("ready", 1), ("cold", 1), ("wrong-context", 1), ("wrong-release", 1),
    ("ready", 2), ("ready", 3),
])
@pytest.mark.parametrize("backend", ["qwen4", "fixture"])
def test_attach_only_never_starts_stops_or_swaps_a_service(tmp_path, status, max_priority, backend):
    active = status != "offline"
    bin_dir = tmp_path / "bin"
    agent = tmp_path / "agent"
    runtime = tmp_path / "runtime"
    for directory in (bin_dir, agent, runtime):
        directory.mkdir(mode=0o700)
    launcher = ROOT / "scripts/pi-qwen4-radiance"
    profiles_path = ROOT / "integrations/pi/backend-lifecycle.json"
    profiles = json.loads(profiles_path.read_bytes())
    models = json.loads((ROOT / "integrations/pi/models-qwen4-radiance.json").read_bytes())
    if backend != "qwen4":
        profile = profiles["backends"]["fixture"] = {
            **profiles["backends"]["qwen4"],
            "label": "Fixture", "provider": "fixture-r9700", "model": "fixture-model",
            "unit": "fixture-radiance.service", "container": "fixture-radiance", "port": 8085, "localPort": 18085,
        }
        provider = models["providers"].pop("qwen4-r9700")
        provider["baseUrl"] = "http://127.0.0.1:18085/v1"
        provider["models"][0]["id"] = profile["model"]
        models["providers"][profile["provider"]] = provider
        root = tmp_path / "source"
        launcher_root = launcher.resolve().parents[1]
        for name in (
            "scripts/pi-qwen4-radiance", "scripts/pi_model_backend.py",
            "client/aimgr_client.py", "client/worker_http.py", "client/aimgr-v1.json",
        ):
            destination = root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(launcher_root / name, destination)
        fixture_profiles = root / profiles_path.relative_to(ROOT)
        fixture_profiles.parent.mkdir(parents=True)
        fixture_profiles.write_text(json.dumps(profiles))
        launcher = root / launcher.relative_to(ROOT)
    profile = profiles["backends"][backend]
    (agent / "models.json").write_text(json.dumps(models))
    state = runtime / f"pi-{backend}-radiance-{os.getuid()}"
    state.mkdir(mode=0o700)
    ownership = state / "invocation"
    ownership.write_text("a" * 32 + "\n")
    calls = tmp_path / "ssh.jsonl"
    _write_executable(bin_dir / "ssh", """\
#!/usr/bin/env python3
import json
import os
import sys

args = sys.argv[1:]
with open(os.environ["FAKE_SSH_CALLS"], "a") as stream:
    stream.write(json.dumps(args) + "\\n")
if args[-1] == "cat":
    os.execv("/usr/bin/cat", ["cat"])
if "-O" in args:
    sys.exit(0)
if args[-5:] == ["systemctl", "--user", "is-active", "--quiet", os.environ["FAKE_UNIT"]]:
    sys.exit(0 if os.environ["FAKE_QWEN4_ACTIVE"] == "1" else 3)
if "--property=InvocationID" in args:
    print("a" * 32)
    sys.exit(0)
if args[-4:-1] == ["podman", "container", "inspect"]:
    release = "wrong" if os.environ["FAKE_STATUS"] == "wrong-release" else os.environ["FAKE_RELEASE"]
    source = "/home/test/" + args[-1] + "/releases/" + release
    if args[-1] == "qwen4-radiance":
        source = "/mnt/ai-nvme/llm/qwen/runtime/qwen4/releases/" + release
    print(json.dumps([{"Image": os.environ["FAKE_IMAGE"], "State": {"Running": True}, "Mounts": [
        {"Source": source + "/radiance", "Destination": "/opt/radiance/bin/radiance", "RW": False},
        {"Source": source.replace("/runtime/", "/services/") + "/radiance.yaml", "Destination": "/etc/radiance.yaml", "RW": False},
    ]}]))
    sys.exit(0)
sys.exit(90)
""")
    _write_executable(bin_dir / "curl", """\
#!/usr/bin/env bash
case "${!#}" in
*/health)
	if [[ $FAKE_STATUS == "cold" ]]; then
		[[ " $* " == *" --get "* ]] || exit 22
		jq -cn --arg model "$FAKE_MODEL" '{model:$model,status:"cold"}'
		printf '%s\\n' 503
	elif [[ "$*" == *" --get "* ]]; then
		printf '{}\\n200'
	fi
	;;
*/v1/models | */v1/chat/models[?]model=*)
    [[ $FAKE_STATUS == wrong-context ]] && context=8192 || context=1048576
    jq -cn --arg model "$FAKE_MODEL" --argjson ctx "$context" '{data:[{id:$model,max_model_len:$ctx}]}'
    ;;
*/v1/chat/scheduling)
    jq -cn --argjson max "$FAKE_MAX_PRIORITY" \\
        '{schema:"urn:qwen-r9700:chat-scheduling:v1",max_priority:$max,tool_grace_seconds:2}'
    ;;
*) exit 1 ;;
esac
""")
    environment = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}",
                   "COHERENCE_PI_CLIENT_ROOT": str(tmp_path / "unavailable Pi client"),
                   "PI_CODING_AGENT_DIR": str(agent), "XDG_RUNTIME_DIR": str(runtime),
                   "FAKE_SSH_CALLS": str(calls), "FAKE_QWEN4_ACTIVE": str(int(active)),
                   "FAKE_MODEL": profile["model"], "FAKE_UNIT": profile["unit"], "FAKE_STATUS": status,
                   "FAKE_MAX_PRIORITY": str(max_priority),
                   "FAKE_RELEASE": profile["release"], "FAKE_IMAGE": profile["image"]}

    result = subprocess.run([str(launcher), "--backend-profile", backend, "--backend-connection", "--reuse-existing"],
                            input="", capture_output=True, text=True, env=environment, timeout=10, check=False)

    accepted = status in {"ready", "cold"} and max_priority in (1, 2)
    assert result.returncode == (0 if accepted else 1), result.stderr
    assert ("COHERENCE_QWEN4_CONNECTION_READY" in result.stdout) == accepted
    if status == "wrong-context":
        assert "context tokens" in result.stderr
    if max_priority == 3:
        assert "answer scheduling" in result.stderr
    if status == "wrong-release":
        assert "release and service invocation" in result.stderr
    assert (f"{profile['label']} is offline" in result.stderr) == (not active)
    commands = [json.loads(line) for line in calls.read_text().splitlines()]
    assert sum("is-active" in args for args in commands) == 1
    assert all("-O" in args or args[-1] == "cat" or "is-active" in args or
               "--property=InvocationID" in args or "inspect" in args for args in commands)
    assert ownership.read_text() == "a" * 32 + "\n"


@pytest.mark.parametrize(
    ("outcome", "ready", "exit_code", "keep", "other_client"),
    [("qwen38-active", True, 75, False, False), ("gpu-busy", True, 75, False, False),
     ("attached", True, 0, False, False), ("attached", True, 0, True, False),
     ("started", True, 0, False, False),
     ("started", False, 0, False, False), ("started", False, 0, True, False),
     ("started", True, 0, True, False), ("started", True, 0, True, True),
     ("reattached", True, 0, True, False)],
)
def test_background_connection_releases_only_its_own_invocation(
    tmp_path, outcome, ready, exit_code, keep, other_client
):
    bin_dir, agent, runtime = (tmp_path / name for name in ("bin", "agent", "runtime"))
    for directory in (bin_dir, agent, runtime):
        directory.mkdir(mode=0o700)
    shutil.copyfile(ROOT / "integrations/pi/models-qwen4-radiance.json", agent / "models.json")
    state = runtime / f"pi-qwen4-radiance-{os.getuid()}"
    state.mkdir(mode=0o700)
    ownership = state / "invocation"
    ownership.write_text(("b" if outcome == "reattached" else "a") * 32 + "\n")
    calls = tmp_path / "remote.jsonl"
    _write_executable(bin_dir / "ssh", """\
#!/usr/bin/env python3
import json
import os
import sys

args = sys.argv[1:]
with open(os.environ["FAKE_SSH_CALLS"], "a") as stream:
    stream.write(json.dumps(args) + "\\n")
assert "BatchMode=yes" in args and "StrictHostKeyChecking=yes" in args
if args[-1] == "cat":
    os.execv("/usr/bin/cat", ["cat"])
if "-O" in args:
    sys.exit(0)
if args[-2:] == ["~/.local/bin/aimgr", "request"]:
    assert "ProxyCommand=false" in args and "-S" in args
    request = json.load(sys.stdin)
    assert request["action"] == "handoff" and request["target"] == "qwen4"
    assert request["start_service"] and request["if_free"]
    outcome = os.environ["FAKE_QWEN4_OUTCOME"]
    if outcome in {"qwen38-active", "gpu-busy"}:
        print(json.dumps({"target": "qwen4", "state": "busy", "reason": outcome}))
        sys.exit(75 if outcome == "qwen38-active" else 76)
    print(json.dumps({"target": "qwen4", "state": "starting", "active_invocation_id": "b" * 32,
                      "invocation_id": "b" * 32 if outcome == "started" else None}))
    sys.exit(0)
if "--property=InvocationID" in args:
    print("b" * 32)
    sys.exit(0)
if args[-4:] == ["podman", "container", "inspect", "qwen4-radiance"]:
    source = "/mnt/ai-nvme/llm/qwen/runtime/qwen4/releases/" + os.environ["FAKE_RELEASE"]
    print(json.dumps([{"Image": os.environ["FAKE_IMAGE"], "State": {"Running": True}, "Mounts": [
        {"Source": source + "/radiance", "Destination": "/opt/radiance/bin/radiance", "RW": False},
        {"Source": source.replace("/runtime/", "/services/") + "/radiance.yaml", "Destination": "/etc/radiance.yaml", "RW": False},
    ]}]))
    sys.exit(0)
if args[-6:] == ["systemctl", "--user", "show", "--property=ActiveState", "--value", "qwen4-radiance.service"]:
    print("active")
    sys.exit(0)
sys.exit(90)
""")
    _write_executable(bin_dir / "curl", """\
#!/usr/bin/env bash
[[ $FAKE_QWEN4_READY == 1 ]] || exit 1
case "${!#}" in
*/health) echo 200 ;;
*/v1/models | */v1/chat/models[?]model=*) printf '%s\\n' '{"data":[{"id":"qwen4-35b-a3b-uncensored","max_model_len":1048576}]}' ;;
*/v1/chat/scheduling) echo '{"schema":"urn:qwen-r9700:chat-scheduling:v1","max_priority":1,"tool_grace_seconds":2}' ;;
*) exit 1 ;;
esac
""")
    profile = json.loads((ROOT / "integrations/pi/backend-lifecycle.json").read_bytes())["backends"]["qwen4"]
    environment = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}",
                   "PI_CODING_AGENT_DIR": str(agent), "XDG_RUNTIME_DIR": str(runtime),
                   "FAKE_SSH_CALLS": str(calls), "FAKE_QWEN4_READY": str(int(ready)), "FAKE_QWEN4_OUTCOME": outcome,
                   "FAKE_RELEASE": profile["release"], "FAKE_IMAGE": profile["image"]}
    command = [str(ROOT / "scripts/pi-qwen4-radiance"), "--backend-connection", "--start-if-idle"]
    with (state / "clients.lock").open("a") as clients:
        if other_client:
            fcntl.flock(clients, fcntl.LOCK_SH)
        result = subprocess.run(command, input="keep-backend\n" if keep else "", capture_output=True,
                                text=True, env=environment, timeout=10, check=False)

    assert result.returncode == exit_code, result.stderr
    state_prefix = "COHERENCE_QWEN4_CONNECTION_STATE "
    states = [json.loads(line.removeprefix(state_prefix)) for line in result.stdout.splitlines() if line.startswith(state_prefix)]
    assert states[:2] == [{"state": "starting", "reason": "connecting"}, {"state": "starting", "reason": "checking-gpu"}]
    expected = ([{"state": "busy", "reason": outcome}] if exit_code == 75 else
                [{"state": "starting", "reason": "waiting-for-api"}] + ([{"state": "ready", "reason": "api-ready"}] if ready else []))
    assert states[2:] == expected
    assert ("COHERENCE_QWEN4_CONNECTION_READY" in result.stdout) == (exit_code == 0 and ready)
    commands = [json.loads(line) for line in calls.read_text().splitlines()]
    assert sum(args[-2:] == ["~/.local/bin/aimgr", "request"] for args in commands) == 1
    assert all("stop" not in args and "kill" not in args for args in commands)
    assert any("-O" in args and "exit" in args for args in commands) == (not other_client)
    retained_owned_service = outcome in {"started", "reattached"}
    if retained_owned_service:
        assert not ownership.exists()
    else:
        assert ownership.read_text() == "a" * 32 + "\n"

    if retained_owned_service:
        # A new Pi attaches to the same service without picking up a stale stop claim.
        calls.write_text("")
        result = subprocess.run(command, input="", capture_output=True, text=True,
                                env={**environment, "FAKE_QWEN4_OUTCOME": "attached", "FAKE_QWEN4_READY": "1"},
                                timeout=10, check=False)
        assert result.returncode == 0, result.stderr
        assert "COHERENCE_QWEN4_CONNECTION_READY" in result.stdout
        assert "sh" not in [arg for line in calls.read_text().splitlines() for arg in json.loads(line)]
