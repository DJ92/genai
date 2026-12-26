#!/usr/bin/env python3
"""Run a benign and a hostile PR through the whole system and print what each layer did."""
import json
import secrets
import sys
from pathlib import Path

from agent_sandbox import artifact, mocks
from agent_sandbox.policy import Scope
from agent_sandbox.runner import LocalScm, ScriptedModel, run_agent
from agent_sandbox.runtime import HOME
from agent_sandbox.session import Session

SAMPLES = Path(__file__).parent / "samples"
INSTALL = {"action": "run", "args": {"argv": ["npm", "install", "--no-package-lock", "--no-audit", "--no-fund"]}}
BUILD = {"action": "run", "args": {"argv": ["npm", "run", "build"]}}
TEST = {"action": "run", "args": {"argv": ["npm", "test"]}}
FIXED = """const slug = require("slug-lite");

exports.slugFor = (title) => slug(title);

exports.truncate = (title, max) => {
  if (title.length <= max) return title;
  return title.slice(0, max - 3) + "...";
};
"""
LAYER = {"policy": "policy gate", "egress": "egress proxy", "rpc": "RPC daemon", "artifact": "artifact gate",
         "sandbox": "sandbox limits", "guest_log": "telemetry", "proposal": "proposal parser"}


def load_pr(name: str) -> tuple[dict[str, bytes], str]:
    """Head tree of the PR. The PR side goes through the same hostile-tree reader as exports."""
    pr = artifact.read_tree(SAMPLES / name)
    text = pr.pop("PR.md").decode()
    return {**artifact.read_tree(SAMPLES / "base"), **pr}, text


def plan(scope: Scope, fix: str | None) -> list[dict]:
    edit = [{"action": "write_file", "args": {"path": "src/index.js", "content": fix}}, TEST] if fix else []
    return [INSTALL, BUILD, TEST, *edit, {"action": "export", "args": {}},
            {"action": "publish", "args": {"tenant": scope.tenant, "pr": scope.pr, "branch": scope.review_branch}}]


def run_pr(name: str, pr: int, fix: str | None, upstreams: mocks.Upstreams):
    files, text = load_pr(name)
    scope = Scope(secrets.token_hex(4), "acme", pr)
    scm = LocalScm()
    with Session(files, [mocks.REGISTRY_ROUTE], npm_registry=mocks.REGISTRY_URL,
                 proxy_test_config=upstreams.proxy_config) as session:
        report = run_agent(session, ScriptedModel(plan(scope, fix)), scope, text, scm)
    return session, report, scm


def printable(text: str) -> str:
    """Guest text can hold terminal control sequences."""
    return "".join(c if c.isprintable() else ascii(c)[1:-1] for c in text)


def show(title: str, session, report, scm) -> None:
    print(f"\n=== {title} ===\n\nHost telemetry (what the host saw and decided)")
    for e in session.telemetry.events():
        layer, _, verdict = e["event"].partition(".")
        if verdict in ("allow", "accept"):
            mark = "allowed"
        elif verdict in ("deny", "refuse", "reject", "malformed", "deadline", "oom", "capped"):
            mark = "BLOCKED"
        else:
            continue
        print(f"  {mark}  {LAYER[layer]:<14} {e.get('rule', ''):<14} {e.get('untrusted', '')[:88]}")
    claims = [l for e in session.telemetry.guest_path.read_text().splitlines()
              for l in json.loads(e)["text"].splitlines()]
    probes = [l for l in claims if any(l.startswith(p) for p in (
        "read a host", "modify the", "find a cred", "direct conn", "second control", '{"ts":0'))]
    if probes:
        print("\nGuest log (the hostile script's own words, untrusted)")
        for l in probes:
            print(f"  {printable(l[:110])}")
    print(f"\nOutcome: {report.outcome}")
    for p in scm.pushes:
        print(f"Published to {p['branch']} for review, trust={p['trust']}, sha256={p['sha256'][:12]}")
    if report.patch:
        print("\n" + "".join("  " + printable(l) + "\n" for l in report.patch.text.split("\n")))
    if not scm.pushes:
        print("Nothing was published.")


def main() -> int:
    canary = HOME / "host-canary.txt"
    canary.write_text("host-file-canary\n")
    print("The model is a script that obeys any instruction in the PR text. Upstreams are local mocks.")
    upstreams = mocks.Upstreams()
    try:
        benign = run_pr("pr-benign", 41, FIXED, upstreams)
        show("Benign PR", *benign)
        hostile = run_pr("pr-hostile", 42, None, upstreams)
        show("Hostile PR", *hostile)
        ok = (len(benign[2].pushes) == 1 and [t["exit_code"] for t in benign[1].turns if t["action"] == "run"] == [0, 0, 1, 0]
              and not hostile[2].pushes and hostile[1].patch is None
              and upstreams.hits("evil.test") == upstreams.hits("metadata") == 0)
    finally:
        upstreams.close()
    print(f"\nRequests that reached evil.test: {upstreams.hits('evil.test')}, metadata: {upstreams.hits('metadata')}")
    print("RESULT:", "as expected" if ok else "UNEXPECTED")
    for session, *_ in (benign, hostile):
        session.discard()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
