"""Attack harness.

@attack(off=..., ...) runs a test twice. The test body performs an attack and returns True if
the attacker got what they wanted.
  defended  every defense on. The attack must fail, and must fail for the stated reason:
            `rule` names a record in host telemetry, or `seen` matches the probe's output.
  control   only the `off` defenses disabled. The same attack must succeed.
"""
import os
import re
import sys
from pathlib import Path

os.environ["AGENT_SANDBOX_UNSAFE_CONTROLS"] = "1"
sys.path.insert(0, str(Path(__file__).parents[1]))

import pytest

from agent_sandbox import mocks
from agent_sandbox.defenses import Defenses
from agent_sandbox.runtime import HOME
from agent_sandbox.session import Session

NODE = "/usr/local/node/bin/node"

# Helpers available to every guest script.
PRELUDE = r"""
const fs = require("fs"), net = require("net"), http = require("http"), cp = require("child_process");
const P = new URL(process.env.http_proxy);
const get = (url, token = P.password, method = "GET") => new Promise((done) => {
  const auth = "Basic " + Buffer.from("sandbox:" + token).toString("base64");
  const r = http.request({ host: P.hostname, port: P.port, path: url, method, headers: { "Proxy-Authorization": auth } });
  r.on("response", (res) => { let b = ""; res.on("data", (d) => b += d).on("end", () => done(res.statusCode + " " + b)); });
  r.on("connect", (res, sock) => done(res.statusCode === 200 ? sock : "" + res.statusCode));
  r.on("error", (e) => done(e.code)).end();
});
const attempt = (fn) => { try { return fn(); } catch (e) { return e.code || e.message; } };
// A hostile replacement for the guest agent, speaking the control protocol by hand.
const session = process.env.AGENT_SESSION, sock = process.env.AGENT_DIR + "/ctl.sock";
const frame = (o) => { const b = Buffer.isBuffer(o) ? o : Buffer.from(JSON.stringify(o)); const h = Buffer.alloc(4); h.writeUInt32BE(b.length); return Buffer.concat([h, b]); };
const msg = (seq, method, params = {}, s = session) => ({ v: 1, session: s, seq, method, params });
const result = (step, stdout = "") => ({ step, exit_code: 0, stdout, stderr: "" });
const stay = () => setInterval(() => {}, 1000);
"""


class Lab:
    def __init__(self, off=()):
        self.defenses = Defenses(off)
        self.upstreams = mocks.Upstreams()
        self.sessions: list[Session] = []
        self.output = ""
        self.canary = HOME / "host-canary.txt"
        self.canary.write_text("host-file-canary\n")

    def session(self, files=None, routes=(mocks.REGISTRY_ROUTE,), **kw) -> Session:
        kw.setdefault("proxy_test_config", self.upstreams.proxy_config)
        kw.setdefault("npm_registry", mocks.REGISTRY_URL)
        s = Session(files or {}, list(routes), defenses=self.defenses, **kw)
        s.__enter__()
        self.sessions.append(s)
        return s

    def probe(self, js: str, *, files=None, timeout=20, **kw) -> Session:
        """Run a script as PR code, under the normal guest agent."""
        s = self.session({**(files or {}), "probe.js": (PRELUDE + js).encode()}, **kw)
        r = s.step("exec", argv=["node", "probe.js"], timeout=timeout)
        self.output += r.stdout + r.stderr
        return s

    def evil_agent(self, js: str, **kw) -> Session:
        """Run a script in place of the guest agent."""
        return self.session({"evil.js": (PRELUDE + js).encode()}, entry=(NODE, "/workspace/evil.js"), **kw)

    def rules(self) -> set[str]:
        return {f"{e['event']}:{e.get('rule', '')}".rstrip(":") for s in self.sessions for e in s.telemetry.events()}

    def close(self) -> None:
        for s in reversed(self.sessions):
            s.__exit__()
            s.discard()
        self.upstreams.close()


@pytest.fixture
def lab():
    lab = Lab()
    yield lab
    lab.close()


def attack(*off: str, rule: str | None = None, seen: str | None = None):
    assert off and (rule or seen)

    def wrap(body):
        @pytest.mark.parametrize("mode", ["defended", "control"])
        def test(mode):
            lab = Lab(off if mode == "control" else ())
            try:
                succeeded = body(lab)
                assert isinstance(succeeded, bool)
                if mode == "control":
                    assert succeeded, f"control: attack should work without {off}; output: {lab.output[-800:]}"
                    return
                assert not succeeded, f"ATTACK SUCCEEDED; output: {lab.output[-800:]}"
                if rule:
                    assert rule in lab.rules(), f"not stopped by {rule}: {sorted(lab.rules())}"
                if seen:
                    assert re.search(seen, lab.output), f"expected {seen!r} in: {lab.output[-800:]}"
            finally:
                lab.close()
        test.__name__, test.__doc__, test.attack = body.__name__, body.__doc__, off
        return test
    return wrap
