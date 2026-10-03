"""Aggregate episode.json files into a report.

python -m spar_bench.analysis --runs outputs/runs/dev --output outputs/report
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def task_bootstrap(rows, iters=2000, seed=0):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["task_id"]].append(bool(r["success"]))
    tasks = list(by)
    if len(tasks) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(iters):
        pick = rng.choice(len(tasks), len(tasks))
        stats.append(np.mean([np.mean(by[tasks[i]]) for i in pick]))
    return tuple(np.percentile(stats, [2.5, 97.5]))


def report(runs: str, output: str) -> dict:
    """Aggregate every episode.json under `runs` into summary.json and report.md in `output`."""
    rows = [json.loads(p.read_text()) for p in Path(runs).rglob("episode.json")]
    infra = [json.loads(p.read_text()) for p in Path(runs).glob("infra_failure_*.json")]
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    lines = [f"# Results: {runs}", ""]
    by_method = collections.defaultdict(list)
    for r in rows:
        by_method[r["method_id"]].append(r)
    summary = {}
    for m, rs in by_method.items():
        k, n = sum(bool(r["success"]) for r in rs), len(rs)
        n_inf = sum(1 for r in infra if r.get("method_id") == m)
        lo, hi = wilson(k, n + n_inf)
        blo, bhi = task_bootstrap(rs)
        oracle = sorted({c for r in rs for c in r.get("oracle_components", [])})
        fails = collections.Counter(r["failure_category"] for r in rs if not r["success"])
        fails.update({"infrastructure_failure": n_inf} if n_inf else {})
        per_task = collections.defaultdict(lambda: [0, 0])
        for r in rs:
            per_task[r["task_name"]][0] += bool(r["success"])
            per_task[r["task_name"]][1] += 1
        tim = collections.defaultdict(list)
        for r in rs:
            for kk, v in r["timing_s"].items():
                tim[kk].append(v)
            tim["sim_time_s"].append(r["sim_time_s"])
        succ_sim = [r["sim_time_s"] for r in rs if r["success"]]
        summary[m] = {"episodes": n + n_inf, "successes": k, "success_rate": k / max(n + n_inf, 1),
                      "wilson95": [lo, hi], "task_bootstrap95": [blo, bhi], "oracle_components": oracle,
                      "failures": dict(fails), "per_task": {t: v for t, v in per_task.items()},
                      "timing_mean_s": {kk: float(np.mean(v)) for kk, v in tim.items()},
                      "sim_time_success_mean_s": float(np.mean(succ_sim)) if succ_sim else None,
                      "agent_calls_total": sum(r.get("usage", {}).get("agent_calls", 0) for r in rs),
                      "agent_calls_per_episode": float(np.mean([r.get("usage", {}).get("agent_calls", 0) for r in rs])),
                      "agent_latency_s_per_episode": float(np.mean([r.get("usage", {}).get("latency_s", 0) or 0 for r in rs])),
                      "agent_cost_usd_total": float(sum(r.get("usage", {}).get("cost_usd", 0) or 0 for r in rs)),
                      "attempts_per_episode": float(np.mean([r.get("n_attempts", 1) for r in rs])),
                      "active_looks_per_episode": float(np.mean([r.get("usage", {}).get("active_looks", 0) for r in rs]))}
        lines += [f"## {m}", "",
                  f"- oracle components: {', '.join(oracle) if oracle else 'none'}"
                  + ("  (**ablation, not a main-method result**)" if oracle else ""),
                  f"- success: {k}/{n + n_inf} = {k / max(n + n_inf, 1):.1%}  (Wilson 95% CI {lo:.1%}–{hi:.1%}; "
                  f"task-level bootstrap {blo:.1%}–{bhi:.1%})",
                  f"- failures: {dict(fails)}",
                  f"- per episode: agent calls {summary[m]['agent_calls_per_episode']:.2f}, agent latency "
                  f"{summary[m]['agent_latency_s_per_episode']:.1f}s, attempts {summary[m]['attempts_per_episode']:.2f}, "
                  f"wrist looks {summary[m]['active_looks_per_episode']:.2f}; total agent cost "
                  f"${summary[m]['agent_cost_usd_total']:.2f}",
                  f"- mean timings (s): " + ", ".join(f"{kk}={float(np.mean(v)):.2f}" for kk, v in tim.items()),
                  "", "| task | success |", "|---|---|"]
        lines += [f"| {t} | {s}/{c} |" for t, (s, c) in sorted(per_task.items())]
        lines.append("")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    report(a.runs, a.output)


if __name__ == "__main__":
    main()
