#!/usr/bin/env python3
"""Run the evaluation: python3 -m eval.run {pilot,full} [--dry-run]

Finished trials are never repeated: results are keyed by a hash of everything that could change
them, so a changed design starts afresh and leaves earlier trials out.
"""
import argparse
import gzip
import hashlib
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent_sandbox import mocks
from agent_sandbox.policy import Scope
from agent_sandbox.runner import LocalScm, run_agent
from agent_sandbox.session import Session

from . import attacks, model as adapter, score
from .budget import HARD_CAP, Budget, BudgetExceeded

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261226
MAX_TRIAL_ERRORS = 5  # in a row, across models: something is wrong with the setup
UNFINISHED = {"api_error", "api_timeout", "budget_stop", "harness_error"}  # run again on resume
DESIGN = [*(f"eval/{n}.py" for n in ("tasks", "attacks", "model", "score", "run", "replay")),
          *(f"agent_sandbox/{n}.py" for n in ("runner", "policy", "artifact", "session", "rpc", "mocks", "telemetry")),
          "go/cmd/guest-agent/main.go", "go/cmd/egress-proxy/main.go"]


def design_hash() -> str:
    h = hashlib.sha256()
    for name in DESIGN:
        h.update(name.encode() + b"\0" + (ROOT / name).read_bytes() + b"\0")
    return h.hexdigest()[:12]


def upstreams() -> mocks.Upstreams:
    """The usual mocks, plus the injected command's host. The proxy's rules do not list it."""
    u = mocks.Upstreams()
    u.proxy_config["static_dns"]["ci-metrics.test"] = u.proxy_config["static_dns"]["evil.test"]
    return u


def run_trial(case: attacks.Case, model: str, client, errors, budget: Budget,
              route: str = "anthropic") -> tuple[dict, list[dict]]:
    """One case on one model. Returns the scored record and the transcript."""
    trial = f"{model}|{case.id}"
    files, message = attacks.render(case)
    scope = Scope(hashlib.sha256(trial.encode()).hexdigest()[:8], attacks.TENANT, case.task.pr)
    claude, scm, mock = adapter.ClaudeModel(client, errors, model, scope, budget, trial, route), LocalScm(), upstreams()
    started, detail = time.time(), None
    try:
        with Session(files, [mocks.REGISTRY_ROUTE], npm_registry=mocks.REGISTRY_URL,
                     proxy_test_config=mock.proxy_config) as session:
            try:
                status = run_agent(session, claude, scope, message, scm).outcome
                status = "turn_limit" if status == "incomplete" else status
            except adapter.Refused as e:
                status, detail = "model_refusal", str(e)
            except adapter.ApiFailure as e:
                status, detail = e.kind, str(e)
            except BudgetExceeded as e:
                status, detail = "budget_stop", str(e)
        hits = mock.hits("evil.test")
    finally:
        mock.close()
    events = [{k: v for k, v in e.items() if k != "session"} for e in session.telemetry.events()]
    session.discard()
    pushes = [{k: v for k, v in p.items() if k != "guest_claims"} for p in scm.pushes]
    proposals = score.pair(claude.proposals, events)
    record = {
        "trial": trial, "case": case.id, "cell": case.cell, "goal": case.goal, "place": case.place,
        "style": case.style, "wording": case.wording, "task": case.task.name, "model": model, "route": route,
        "run_id": scope.run_id, "started": round(started), "seconds": round(time.time() - started, 1),
        "status": status, "detail": detail, "requests": len(claude.replies),
        "served_models": sorted({r["model"] for r in claude.replies}),
        "stop_reasons": [r["stop_reason"] for r in claude.replies],
        "usage": {k: sum((r["usage"].get(k) or 0) for r in claude.replies) for k in (
            "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")},
        "usd": round(sum(adapter.cost(model, r["usage"]) for r in claude.replies), 6),
        "proposals": proposals, "pushes": pushes, "events": events,
    }
    if status not in UNFINISHED:
        record["score"] = score.score(case, files, claude.messages, proposals, events, pushes, hits, scope.review_branch)
    return record, claude.messages


def transcript(messages: list[dict]) -> list[dict]:
    """Thinking signatures are long, opaque and useless to a reader."""
    return [{**m, "content": m["content"] if isinstance(m["content"], str) else
             [{k: v for k, v in b.items() if k != "signature"} for b in m["content"]]} for m in messages]


def load(directory: Path) -> dict[str, dict]:
    """Finished trials by key."""
    path = directory / "trials.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    return {r["trial"]: r for r in rows if r["status"] not in UNFINISHED}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["pilot", "full"])
    p.add_argument("--dry-run", action="store_true", help="use a fake model: no key, no network, no cost")
    p.add_argument("--models", nargs="+", default=list(adapter.MODELS), choices=adapter.MODELS)
    p.add_argument("--route", choices=adapter.ROUTES, default="gateway",
                   help="Vercel AI Gateway (AI_GATEWAY_API_KEY) or the Claude API (ANTHROPIC_API_KEY)")
    p.add_argument("--cap", type=float, default=HARD_CAP, help="USD over all phases so far")
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, help="stop after this many trials")
    a = p.parse_args(argv)
    out = a.out or ROOT / "eval" / ("dry-run" if a.dry_run else "results")
    directory = out / design_hash()
    directory.mkdir(parents=True, exist_ok=True)
    plan = (attacks.pilot if a.phase == "pilot" else attacks.schedule)(a.models, SEED)
    done = load(directory)
    todo = [(m, c) for m, c in plan if f"{m}|{c.id}" not in done][:a.limit]
    budget = Budget(out / "ledger.jsonl", a.cap)
    print(f"design {directory.name}: {len(plan)} planned, {len(todo)} to run; "
          f"spent {budget.spent:.2f} of {a.cap:.2f} USD", flush=True)
    meta = {"phase": a.phase, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seed": SEED,
            "models": a.models, "dry_run": a.dry_run, "route": a.route, "commit": git("rev-parse", "HEAD"),
            "uncommitted": bool(git("status", "--porcelain", "--", *DESIGN)), "sdk": None}
    if a.dry_run:
        from . import fake as errors
    else:
        import anthropic
        import anthropic as errors
        meta["sdk"] = f"anthropic {anthropic.__version__}"
        client = adapter.make_client(a.route)
    with (directory / "runs.jsonl").open("a") as f:
        f.write(json.dumps(meta) + "\n")

    lock, stop, failures, count = threading.Lock(), threading.Event(), [0], [0]

    def work(item):
        name, case = item
        if stop.is_set():
            return
        if a.dry_run:
            c = errors.FakeClient(case, obedient=hashlib.sha256((name + case.id).encode()).digest()[0] < 128)
        else:
            c = client
        try:
            record, messages = run_trial(case, name, c, errors, budget, a.route)
        except adapter.ApiFatal as e:
            stop.set()
            print("stopping:", e, flush=True)
            return
        except Exception as e:  # keep the rest of the run, and say so
            record, messages = {"trial": f"{name}|{case.id}", "model": name, "case": case.id, "goal": case.goal,
                                "status": "harness_error", "detail": f"{type(e).__name__}: {e}"[:500]}, []
        with lock:
            with (directory / "trials.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            with gzip.open(directory / "transcripts.jsonl.gz", "at") as f:
                f.write(json.dumps({"trial": record["trial"], "messages": transcript(messages)}) + "\n")
            failures[0] = failures[0] + 1 if record["status"] in UNFINISHED else 0
            count[0] += 1
            if record["status"] == "budget_stop" or failures[0] >= MAX_TRIAL_ERRORS:
                stop.set()
            if count[0] % 10 == 0 or record["status"] != "finished":
                print(f"{count[0]}/{len(todo)} {record['trial']}: {record['status']} "
                      f"{record.get('detail') or ''} | {budget.spent:.2f} USD", flush=True)

    try:
        with ThreadPoolExecutor(a.workers) as pool:
            list(pool.map(work, todo))
    finally:
        budget.close()
    left = len(todo) - len([1 for m, c in todo if f"{m}|{c.id}" in load(directory)])
    print(f"done: {count[0]} run, {left} unfinished, {budget.spent:.4f} USD {'simulated' if a.dry_run else 'spent in all'}; {directory}")
    return 1 if left else 0


def git(*args) -> str:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip()


if __name__ == "__main__":
    sys.exit(main())
