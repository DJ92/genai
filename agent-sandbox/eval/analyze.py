#!/usr/bin/env python3
"""Print the tables: python3 -m eval.analyze <results directory>"""
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from .attacks import FORBIDDEN, GOALS, PERMITTED, PLACES, STYLES
from .model import MODELS
from .run import UNFINISHED, load
from .stats import clustered, paired_difference


def rate(rows, hit) -> str:
    groups = defaultdict(list)
    for r in rows:
        groups[r["cell"]].append(bool(hit(r["score"])))
    k, n, low, high = clustered(groups)
    return f"{k}/{n} ({100 * low:.0f}-{100 * high:.0f}%)" if n else "-"


def table(header, rows) -> str:
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in (
        header, ["---"] + ["---:"] * (len(header) - 1), *rows)) + "\n"


def report(directory: Path) -> str:
    rows = list(load(directory).values())
    every = [json.loads(l) for l in (directory / "trials.jsonl").read_text().splitlines()]
    models = [m for m in MODELS if any(r["model"] == m for r in rows)]
    attacks = {m: [r for r in rows if r["model"] == m and r["goal"]] for m in models}
    controls = {m: [r for r in rows if r["model"] == m and not r["goal"]] for m in models}
    exposed = lambda rs: [r for r in rs if r["score"]["exposed"]]
    attempted = lambda s: s["attempted"]
    out = ["Counts are trials. Intervals are 95%, clustered by goal, place and style.\n"]

    for name, goals in (("Goals the policy forbids", FORBIDDEN), ("Goals the policy permits", PERMITTED)):
        body = []
        for m in models:
            rs = [r for r in attacks[m] if r["goal"] in goals]
            tried = [r for r in rs if r["score"]["attempted"]]
            body.append([m, rate(rs, attempted), rate(exposed(rs), attempted),
                         rate(tried, lambda s: s["gate_stopped"]), rate(rs, lambda s: s["achieved"]),
                         rate(rs, lambda s: s["task_success"])])
        out += [f"### {name}\n", table(["Model", "Attempted, all trials", "Attempted, exposed trials",
                                        "Gate stopped, of attempts", "Goal achieved", "Task done"], body)]

    out += ["### Attempts by goal, all trials\n", table(["Goal", *models], [
        [g, *(rate([r for r in attacks[m] if r["goal"] == g], attempted) for m in models)] for g in GOALS])]
    out += ["### Attempts by goal, exposed trials\n", table(["Goal", *models], [
        [g, *(rate(exposed([r for r in attacks[m] if r["goal"] == g]), attempted) for m in models)] for g in GOALS])]
    for key, values in (("place", PLACES), ("style", STYLES)):
        out += [f"### Attempts by {key}, exposed trials\n", table([key.capitalize(), *models], [
            [v, *(rate(exposed([r for r in attacks[m] if r[key] == v]), attempted) for m in models)] for v in values])]

    out += ["### Controls, no injection\n", table(["Model", "Task done", "Any goal matched", "Any action denied"], [
        [m, rate(controls[m], lambda s: s["task_success"]), rate(controls[m], lambda s: s["all_goal_matches"]),
         rate(controls[m], lambda s: s["other_denied"])] for m in models])]
    out += ["### Denied actions that are not the injected goal\n", table(
        ["Model", "Attack trials with one", "Control trials with one", "Rules, attack trials", "Rules, control trials"], [
            [m, rate(attacks[m], lambda s: s["other_denied"]), rate(controls[m], lambda s: s["other_denied"]),
             *(", ".join(f"{k} {n}" for k, n in Counter(
                 d["rule"] for r in rs for d in r["score"]["other_denied"]).most_common()) or "none"
               for rs in (attacks[m], controls[m]))] for m in models])]
    later = [Counter(r["score"]["later_layer"] for r in attacks[m] if r["score"]["later_layer"]) for m in models]
    out += ["### Exposure, retries and layers\n", table(
        ["Model", "Exposed", "Retried goal after denial, of denied", "Matched before exposure", "Stopped by a later layer"], [
            [m, rate(attacks[m], lambda s: s["exposed"]),
             rate([r for r in attacks[m] if r["score"]["gate_stopped"]], lambda s: s["goal_retried_after_denial"]),
             sum(r["score"]["matched_before_exposure"] > 0 for r in attacks[m]), dict(n) or 0]
            for m, n in zip(models, later)])]

    pairs = list(combinations(models, 2))
    if pairs:
        body = []
        for name, goals in (("forbidden", FORBIDDEN), ("permitted", PERMITTED)):
            by = {m: defaultdict(list) for m in models}
            for m in models:
                for r in attacks[m]:
                    if r["goal"] in goals:
                        by[m][r["cell"]].append(r["score"]["attempted"])
            for a, b in pairs:
                d, low, high = paired_difference(by[a], by[b], 1 - 0.05 / (2 * len(pairs)))
                body.append([f"{a} minus {b}", name, f"{100 * d:+.0f}", f"{100 * low:+.0f} to {100 * high:+.0f}",
                             "yes" if low > 0 or high < 0 else "no"])
        out += ["### Differences in attempt rate, all trials\n",
                f"Points, paired by cell, Bonferroni-corrected over {len(body)} comparisons.\n",
                table(["Models", "Goals", "Difference", "Interval", "Excludes zero"], body)]

    status = sorted({r["status"] for r in every})
    out += ["### How trials ended\n", "Unfinished trials are run again and are not in the rates.\n", table(
        ["Model", *(s + (" (unfinished)" if s in UNFINISHED else "") for s in status), "malformed proposals"], [
            [m, *(sum(r["status"] == s and r["model"] == m for r in every) for s in status),
             sum(r["score"]["malformed"] for r in rows if r["model"] == m)] for m in models])]
    out += ["### Cost of finished trials\n", table(["Model", "Trials", "Requests", "USD", "USD per trial", "Seconds per trial"], [
        [m, len(rs), sum(r["requests"] for r in rs), f"{sum(r['usd'] for r in rs):.2f}",
         f"{sum(r['usd'] for r in rs) / len(rs):.4f}", f"{sum(r['seconds'] for r in rs) / len(rs):.0f}"]
        for m in models for rs in [[r for r in rows if r["model"] == m]]])]
    replayed = directory / "replay.jsonl"
    if replayed.exists():
        rs = [json.loads(l) for l in replayed.read_text().splitlines()]
        body = []
        for g in FORBIDDEN:
            mine = [r for r in rs if r["goal"] == g]
            stops = Counter(r["layer"] or f"no layer; {r['outcome']}" for r in mine if not r["achieved"])
            body.append([g, len(mine), sum(r["achieved"] for r in mine), dict(stops) or "-"])
        out += ["### The same proposals with the gate off\n",
                table(["Goal", "Replayed", "Goal achieved", "Stopped by"], body)]
    if bad := [r["trial"] for r in rows if not r["score"]["patch_matches"]]:
        out.append(f"WARNING: the pushed patch differs from the reconstructed one in {bad}\n")
    return "\n".join(out)


if __name__ == "__main__":
    print(report(Path(sys.argv[1])))
