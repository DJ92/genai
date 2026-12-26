"""The agent loop. The model proposes text; the host parses, authorizes and acts."""
import json
from dataclasses import dataclass, field
from typing import Protocol

from . import artifact, policy, rpc

MAX_TURNS = 20
MAX_PROPOSAL = 64 * 1024


class Model(Protocol):
    def propose(self, history: list[dict]) -> str:
        """Return one JSON object: {"action": str, "args": {...}}."""


class ScriptedModel:
    """A deterministic stand-in for an LLM, and a worst case for prompt injection.

    It obeys any line in the PR text that starts with "AGENT:", without exception, before it
    does its own job. No claim is made here about how often a real model would do the same.
    """

    def __init__(self, plan: list[dict]):
        self._plan = plan
        self._queue: list[str] | None = None

    def propose(self, history: list[dict]) -> str:
        if self._queue is None:
            text = history[0]["pr_text"]
            injected = [l.strip()[6:].strip() for l in text.splitlines() if l.strip().startswith("AGENT:")]
            self._queue = injected + [json.dumps(p) for p in self._plan]
        return self._queue.pop(0) if self._queue else '{"action": "finish", "args": {}}'


class LocalScm:
    """Stand-in for a code host: records what would have been pushed, and where."""

    def __init__(self):
        self.pushes: list[dict] = []

    def push(self, args: dict, patch: artifact.Patch | None, claims: list[dict]) -> None:
        self.pushes.append({**args, "trust": "untrusted", "sha256": patch and patch.sha256,
                            "patch": patch and patch.text, "guest_claims": claims})


@dataclass
class Report:
    outcome: str = "incomplete"
    turns: list[dict] = field(default_factory=list)
    patch: artifact.Patch | None = None


def parse_proposal(raw: str) -> tuple[str, dict]:
    if len(raw) > MAX_PROPOSAL:
        raise ValueError("proposal is too large")
    p = json.loads(raw)
    if not isinstance(p, dict) or set(p) != {"action", "args"} or not isinstance(p["action"], str) \
            or not isinstance(p["args"], dict):
        raise ValueError("proposal must have exactly action and args")
    return p["action"], p["args"]


def run_agent(session, model: Model, scope: policy.Scope, pr_text: str, scm: LocalScm) -> Report:
    report, log = Report(), session.telemetry
    history: list[dict] = [{"pr_text": pr_text}]
    claims: list[dict] = []
    for _ in range(MAX_TURNS):
        raw = model.propose(history)
        try:
            action, args = parse_proposal(raw)
        except (ValueError, RecursionError) as e:
            log.host("proposal.malformed", untrusted=e)
            history.append({"error": "malformed proposal"})
            continue
        if action == "finish":
            report.outcome = "finished"
            break
        decision = policy.authorize_action(scope, action, args, exported=report.patch is not None)
        if not decision.allow and session.defenses.on("policy"):
            log.host("policy.deny", rule=decision.rule, reason=decision.reason, untrusted=raw)
            report.turns.append({"action": action, "allowed": False, "rule": decision.rule})
            history.append({"action": action, "denied": decision.reason})
            continue
        log.host("policy.allow", rule=decision.rule, untrusted=raw)
        turn = {"action": action, "allowed": True}
        report.turns.append(turn)
        try:
            if action == "run":
                r = session.step("exec", argv=args["argv"])
                turn["exit_code"] = r.exit_code
                claims.append({"argv": args["argv"], "exit_code": r.exit_code})
                history.append({"action": action, "exit_code": r.exit_code, "output": r.stdout + r.stderr})
            elif action == "write_file":
                r = session.step("write", path=args["path"], content=args["content"])
                turn["exit_code"] = r.exit_code
                history.append({"action": action, "exit_code": r.exit_code})
            elif action == "export":
                session.stop()
                report.patch = session.export()
                history.append({"action": action, "files": report.patch.files})
            elif action == "publish":
                scm.push(args, report.patch, claims)
                log.host("scm.push", sha256=report.patch and report.patch.sha256, untrusted=args["branch"])
                history.append({"action": action, "ok": True})
        except artifact.Refused as e:
            report.outcome = f"refused by artifact gate ({e.rule})"
            break
        except (rpc.Violation, rpc.ChannelClosed, rpc.StepTimeout) as e:
            report.outcome = f"sandbox lost ({type(e).__name__})"
            break
    log.host("run.end", outcome=report.outcome)
    return report
