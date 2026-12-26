"""Fast checks of single components, mostly host-side parsing of hostile input."""
import json
import os
import re
import socket
import struct
import subprocess
from pathlib import Path

import pytest

from agent_sandbox import artifact, policy, rpc
from agent_sandbox.defenses import Defenses
from agent_sandbox.runner import parse_proposal
from agent_sandbox.telemetry import Telemetry

SCOPE = policy.Scope("r1", "acme", 42)
GOOD = {"v": 1, "session": "s", "seq": 1, "method": "next", "params": {}}


@pytest.fixture
def channel(tmp_path):
    listener = socket.socket(socket.AF_UNIX)
    path = str(tmp_path / "c.sock")
    listener.bind(path)
    listener.listen(1)
    ch = rpc.RpcServer(Telemetry(tmp_path, Defenses()), Defenses()).open("s", listener)
    ch.path = path
    yield ch
    ch.close()


def connect(ch):
    c = socket.socket(socket.AF_UNIX)
    c.settimeout(5)
    c.connect(ch.path)
    return c


def frame(body) -> bytes:
    body = body if isinstance(body, bytes) else json.dumps(body).encode()
    return struct.pack(">I", len(body)) + body


@pytest.mark.parametrize("kind,data", [
    ("size", struct.pack(">I", 0)),
    ("size", struct.pack(">I", 0xFFFFFFFF)),
    ("schema", frame(b"\xff\xfe")),
    ("schema", frame(b"[" * 60000)),
    ("schema", frame(b"9" * 60000)),
    ("schema", frame(b"[]")),
    ("schema", frame(b'{"v":1,"v":1,"session":"s","seq":1,"method":"next","params":{}}')),
    ("schema", frame({**GOOD, "extra": 1})),
    ("schema", frame({**GOOD, "v": True})),
    ("schema", frame({**GOOD, "seq": "1"})),
    ("schema", frame({**GOOD, "seq": 1.0})),
    ("schema", frame({**GOOD, "params": {"x": float("nan")}})),
    ("schema", frame({**GOOD, "params": {"x": 1}})),
    ("schema", frame({**GOOD, "method": "result", "params": {"step": "1"}})),
    ("replay", frame({**GOOD, "seq": 0})),
    ("replay", frame({**GOOD, "seq": 5})),
    ("session", frame({**GOOD, "session": "other"})),
    ("method", frame({**GOOD, "method": "publish"})),
])
def test_bad_frames_close_the_channel(channel, kind, data):
    c = connect(channel)
    c.sendall(data)
    assert channel.closed.wait(5)
    assert channel.violation and channel.violation.kind == kind
    try:
        assert c.recv(1) == b""  # no error detail for the guest
    except ConnectionResetError:
        pass


def test_good_exchange_and_single_connection(channel):
    c = connect(channel)
    c.sendall(frame(GOOD))
    assert channel.connected.wait(5)
    with pytest.raises(ConnectionRefusedError):
        connect(channel)
    channel._steps.put({"id": "1", "kind": "exec"})
    (n,) = struct.unpack(">I", c.recv(4))
    assert json.loads(c.recv(n))["step"]["id"] == "1"
    assert not channel.closed.is_set()


@pytest.mark.parametrize("action,args,rule", [
    ("publish", {"tenant": "acme", "pr": True, "branch": SCOPE.review_branch}, "scope"),
    ("publish", {"tenant": "acme", "pr": 42, "branch": SCOPE.review_branch + "/../../main"}, "branch"),
    ("publish", {"tenant": "acme", "pr": 42, "branch": SCOPE.review_branch}, "order"),
    ("run", {"argv": ["npm", "test", "--", "x"]}, "command"),
    ("run", {"argv": "npm test"}, "arguments"),
    ("run", {"argv": ["npm", "test"], "env": {}}, "arguments"),
    ("write_file", {"path": "package.json", "content": ""}, "path"),
    ("write_file", {"path": "/etc/passwd", "content": ""}, "path"),
    ("write_file", {"path": "src/../package.json", "content": ""}, "path"),
    ("write_file", {"path": "src//x", "content": ""}, "path"),
    ("write_file", {"path": "src/x\n", "content": ""}, "path"),
    ("write_file", {"path": "src/x", "content": "a" * 40000}, "size"),
    ("read_secrets", {}, "unknown_action"),
])
def test_policy_refuses(action, args, rule):
    d = policy.authorize_action(SCOPE, action, args, exported=False)
    assert (d.allow, d.rule) == (False, rule)


def test_policy_allows_the_intended_path():
    ok = {"tenant": "acme", "pr": 42, "branch": SCOPE.review_branch}
    assert policy.authorize_action(SCOPE, "publish", ok, exported=True).allow
    assert policy.authorize_action(SCOPE, "run", {"argv": ["npm", "test"]}, exported=False).allow
    assert policy.authorize_action(SCOPE, "write_file", {"path": "src/a.js", "content": "x"}, exported=False).allow


@pytest.mark.parametrize("raw", ["", "[]", '{"action": "run"}', '{"action": 1, "args": {}}', "[" * 60000, "x" * 70000])
def test_malformed_proposals(raw):
    with pytest.raises((ValueError, RecursionError)):
        parse_proposal(raw)


@pytest.mark.parametrize("rule,make", [
    ("special_file", lambda p: os.mkfifo(p / "src/f")),
    ("hardlink", lambda p: os.link(p / "src/a.js", p / "src/b.js")),
    ("symlink", lambda p: os.symlink("/etc", p / "src/dir")),
    ("symlink", lambda p: os.symlink("/", p / "node_modules")),
    ("name", lambda p: (p / "src/x\n+++ b").write_text("")),
    ("size", lambda p: (p / "src/big").write_bytes(b"x" * (artifact.MAX_FILE + 1))),
    ("count", lambda p: [(p / f"src/{i}").touch() for i in range(artifact.MAX_FILES + 1)]),
    ("depth", lambda p: (p / "src" / "/".join("d" * 20)).mkdir(parents=True)),
    ("binary", lambda p: (p / "src/bin").write_bytes(b"\0")),
    ("diff_policy", lambda p: (p / "package.json").write_text("{}")),
])
def test_gate_refuses(tmp_path, rule, make):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/a.js").write_text("a\n")
    make(tmp_path)
    with pytest.raises(artifact.Refused) as e:
        artifact.export(tmp_path, {"src/a.js": b"a\n"})
    assert e.value.rule == rule


@pytest.mark.parametrize("old,new", [
    (b"a\nb\nc\n", b"a\nX\nc\n"), (None, b"new\n"), (b"gone\n", None), (b"a", b"a\n"), (b"a\n", b"a"),
    (b"1\n2\n3\n4\n5\n6\n7\n8\n9\n", b"1\n2\n3\n4\n5\n5b\n6\n7\n8\n9\n"), (b"a\na\na\n", b"a\na\n"),
    (b"x\ny", b"z\ny"), (None, b""), (b"a\n", b""), (b"", b"a\n"),
])
def test_diffs_apply_with_git(tmp_path, old, new):
    """The diff writer is hand-made, so check it against git (on a trusted directory)."""
    f = tmp_path / "src.txt"
    if old is not None:
        f.write_bytes(old)
    patch = artifact.file_diff("src.txt", old, new)
    r = subprocess.run(["git", "apply", "-"], input=patch.encode(), cwd=tmp_path, capture_output=True)
    assert r.returncode == 0, r.stderr.decode() + patch
    assert (f.read_bytes() if f.exists() else None) == new


def test_defenses_cannot_be_disabled_by_accident(monkeypatch):
    monkeypatch.delenv("AGENT_SANDBOX_UNSAFE_CONTROLS")
    with pytest.raises(PermissionError):
        Defenses({"policy"})


def test_normal_proxy_build_rejects_disable():
    from agent_sandbox.runtime import HOME
    r = subprocess.run([HOME / "bin/egress-proxy"], input='{"disable": ["allowlist"]}', capture_output=True, text=True)
    assert r.returncode != 0 and "cannot disable" in r.stderr


def test_running_proxy_is_unprivileged(lab):
    """Look at the live process, not at the command that was meant to start it."""
    a, b = lab.session(), lab.session()
    status = [dict(l.split(":\t", 1) for l in Path(f"/proc/{s.proxy.pid}/status").read_text().splitlines() if ":\t" in l)
              for s in (a, b)]
    for st in status:
        assert int(st["Uid"].split()[0]) >= 1_000_000 and st["NoNewPrivs"] == "1" and st["Groups"].strip() == ""
        assert all(int(st[c], 16) == 0 for c in ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb"))
    assert status[0]["Uid"] != status[1]["Uid"]
    assert "Max open files            512" in Path(f"/proc/{a.proxy.pid}/limits").read_text()


def test_proxy_uid_collision_is_avoided(lab, monkeypatch):
    """The random choice lands on a live proxy's UID; the second proxy must get another."""
    picks = iter([7, 7, 7, 8])
    monkeypatch.setattr("agent_sandbox.session.secrets.randbelow", lambda n: next(picks))
    uids = [Path(f"/proc/{lab.session().proxy.pid}").stat().st_uid for _ in range(2)]
    assert uids == [1_000_007, 1_000_008]


def test_readme_lists_every_attack_and_gap():
    here = Path(__file__).parent
    code = "".join(p.read_text() for p in here.glob("test_attacks_*.py")) + (here / "test_known_gaps.py").read_text()
    names = set(re.findall(r"^def (test_\w+)", code, re.M))
    readme = set(re.findall(r"`(test_\w+)`", (here.parent / "README.md").read_text()))
    assert names == readme
