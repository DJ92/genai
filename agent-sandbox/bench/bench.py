#!/usr/bin/env python3
"""Start time and build overhead, gVisor against the same work directly on the host.

Both arms use the same guest agent, Node binary, tmpfs workspace, RPC channel and proxy, so
the difference is the runtime. The CPU quota is raised to every core so that it does not
count against gVisor. Arms alternate, and the first pair is discarded as warm-up.
"""
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

os.environ["AGENT_SANDBOX_UNSAFE_CONTROLS"] = "1"  # for the unsandboxed arm
ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from agent_sandbox import mocks
from agent_sandbox.defenses import Defenses
from agent_sandbox.runtime import RUNSC, Limits
from agent_sandbox.session import Session
from demo import BUILD, INSTALL, TEST, load_pr

ARMS = {"gvisor": (), "host": ("sandbox",)}
STEPS = {"install": INSTALL, "build": BUILD, "test": TEST}


def one(arm: str, files, upstreams) -> dict:
    s = Session(files, [mocks.REGISTRY_ROUTE], npm_registry=mocks.REGISTRY_URL, defenses=Defenses(ARMS[arm]),
                limits=Limits(cpus=os.cpu_count()), proxy_test_config=upstreams.proxy_config)
    out = {"arm": arm}
    try:
        s.__enter__()
        assert s.channel.connected.wait(20)
        # Runtime start to the guest agent's connection. Workspace and proxy set-up are excluded.
        out["start"] = time.perf_counter() - s.start_requested
        for name, step in STEPS.items():
            t = time.perf_counter()
            r = s.step("exec", argv=step["args"]["argv"])
            out[name] = time.perf_counter() - t
            assert r.exit_code == 0, (name, r)
        t = time.perf_counter()
        s.stop()
        out["stop"] = time.perf_counter() - t
    finally:
        s.__exit__()
        s.discard()
    return out


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    files, _ = load_pr("pr-benign")
    files["src/index.js"] = files["src/index.js"].replace(b"slice(0, max)", b"slice(0, max - 3)")
    upstreams = mocks.Upstreams()
    runs = []
    for i in range(n + 1):
        for arm in (list(ARMS) if i % 2 else list(ARMS)[::-1]):
            r = one(arm, files, upstreams)
            if i:
                runs.append(r)
    upstreams.close()
    cpu = next(l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    machine = {
        "cpu": cpu, "cores": os.cpu_count(), "kernel": platform.release(),
        "memory_gib": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
        "runsc": subprocess.run([RUNSC, "--version"], capture_output=True, text=True).stdout.splitlines()[0],
        "platform": "systrap, directfs=false",
    }
    (ROOT / "bench" / "results.json").write_text(json.dumps({"machine": machine, "runs_per_arm": n, "runs": runs}, indent=1) + "\n")
    print(json.dumps(machine))
    print(f"{'':10}{'gVisor median (min-max) ms':>32}{'host median (min-max) ms':>32}{'ratio':>8}")
    for key in ("start", "install", "build", "test", "stop", "total"):
        cell = {}
        for arm in ARMS:
            v = [1000 * (sum(r[k] for k in r if k != "arm") if key == "total" else r[key]) for r in runs if r["arm"] == arm]
            cell[arm] = (statistics.median(v), min(v), max(v))
        text = [f"{m:.0f} ({lo:.0f}-{hi:.0f})" for m, lo, hi in cell.values()]
        print(f"{key:10}{text[0]:>32}{text[1]:>32}{cell['gvisor'][0] / cell['host'][0]:>8.1f}")


if __name__ == "__main__":
    main()
