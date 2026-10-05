"""Full analysis of a `spar eval` output directory: `spar eval-report --runs <dir> --output <dir>`.

Writes report.md, summary.json, episodes.csv, failures.md (one digest per failed episode, for reading) and, when
matplotlib is available, success_by_suite.png. Two readings of success are reported side by side:
`success` (standard LIBERO protocol: the goal held at some control step) and `success_final_state` (it still holds
after the agent finished). Infrastructure failures are never counted: they are redone, not scored.
"""
from __future__ import annotations

import collections
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from spar_bench.analysis import wilson

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
# Published, fine-tuned on 50 demos per task; see docs/results.md for sources and caveats (not re-run by us).
BASELINES = {"OpenVLA-OFT": [97.6, 98.4, 97.9, 94.5], "pi0.5 (30k)": [98.8, 98.2, 98.0, 92.4],
             "pi0": [96.8, 98.8, 95.8, 85.2], "OpenVLA": [84.7, 88.4, 79.2, 53.7]}


def load_rows(runs: str) -> List[Dict[str, Any]]:
    rows = []
    for p in sorted(Path(runs).rglob("episode.json")):
        if "_infra" in p.parts:
            continue
        r = json.loads(p.read_text())
        if r.get("failure_category") == "infrastructure_failure":
            continue
        ev = r.get("evaluation", {})
        r["_suite"] = ev.get("suite", "?")
        r["_task"] = int(ev.get("task_id", str(r.get("task_id", "0")).split(":")[-1]))
        r["_final"] = bool(ev.get("success_final_state", r["success"]))
        r["_first"] = ev.get("first_success_step")
        r["_difficulty"] = (r.get("triage") or {}).get("difficulty", "n/a")
        r["_calls"] = r.get("usage", {}).get("agent_calls", 0) or 0
        r["_rounds"] = r.get("n_attempts", 0)
        r["_log_added"] = any(rd.get("knowledge_added_by_log") for rd in r.get("rounds", []))
        rows.append(r)
    return rows


def _rate(rs, key="success"):
    k = sum(bool(r[key]) for r in rs)
    lo, hi = wilson(k, len(rs))
    return k, len(rs), lo, hi


def _fmt(rs, key="success"):
    k, n, lo, hi = _rate(rs, key)
    return f"{k}/{n} = {100 * k / max(n, 1):.1f}% [{100 * lo:.0f}-{100 * hi:.0f}]"


def _task_bootstrap(rs, key="success", iters=2000, seed=0):
    by = collections.defaultdict(list)
    for r in rs:
        by[r["_task"]].append(bool(r[key]))
    tasks = list(by)
    if len(tasks) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    stats = [np.mean([np.mean(by[tasks[i]]) for i in rng.choice(len(tasks), len(tasks))]) for _ in range(iters)]
    return tuple(np.percentile(stats, [2.5, 97.5]))


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


def verdict_table(rs):
    c = collections.Counter()
    for r in rs:
        cl = r.get("claimed_success")
        c["no claim" if cl is None else ("claimed success, judged success" if cl and r["success"] else
                                         "claimed success, judged failure (false positive)" if cl else
                                         "claimed failure, judged success (false negative)" if r["success"] else
                                         "claimed failure, judged failure")] += 1
    return dict(c)


def failure_digest(rows: List[Dict[str, Any]]) -> str:
    out = ["# Failed episodes (standard reading)", ""]
    for r in sorted((r for r in rows if not r["success"]), key=lambda r: (r["_suite"], r["_task"], int(r["init_state_id"]))):
        tri = r.get("triage") or {}
        out += [f"## {r['episode_id']}: {r['instruction']}",
                f"- claimed {r.get('claimed_success')}, category {r.get('failure_category')}, {r['_calls']} calls, "
                f"{r.get('sim_steps')}/{r.get('step_budget')} steps, final-state success {r['_final']}",
                f"- triage: {tri.get('difficulty')} {r.get('knowledge')}"]
        for rd in r.get("rounds", []):
            st = rd.get("step") or {}
            odd = [e["name"] + (" (aborted)" if "aborted" in str(e.get("skipped", "")) else
                                " (lost grip)" if e.get("lost_grip") else " (stopped)")
                   for e in rd.get("execution", []) if e.get("lost_grip") or "aborted" in str(e.get("skipped", ""))
                   or (not e.get("reached", True) and not e.get("skipped"))]
            out.append(f"- round {rd['round']}: {(st.get('assessment') or '')[:420]}"
                       + (f"  [log anomalies: {', '.join(odd[:6])}]" if odd else ""))
        out.append("")
    return "\n".join(out)


def eval_report(runs: str, output: str) -> Dict[str, Any]:
    rows = load_rows(runs)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    n_infra = len(list(Path(runs, "_infra").glob("*"))) if Path(runs, "_infra").exists() else 0
    by_suite = {s: [r for r in rows if r["_suite"] == s] for s in SUITES if any(r["_suite"] == s for r in rows)}
    L = [f"# Evaluation report: {runs}", "",
         f"{len(rows)} scored episodes; {n_infra} infrastructure-failed attempts were set aside and redone, not scored.",
         "Success (standard) = LIBERO's goal predicate held at some control step within the budget. Final-state = it "
         "still holds after the agent finished. Intervals: Wilson 95% over episodes; bootstrap over tasks.", ""]
    S: Dict[str, Any] = {"n_episodes": len(rows), "infra_attempts": n_infra, "suites": {}}

    L += ["## 1. Success by suite", "", "| suite | episodes | success (standard) [95% CI] | task-bootstrap | success (final state) |",
          "|---|---|---|---|---|"]
    for s, rs in by_suite.items():
        blo, bhi = _task_bootstrap(rs)
        L.append(f"| {s} | {len(rs)} | {_fmt(rs)} | {100 * blo:.0f}-{100 * bhi:.0f} | {_fmt(rs, '_final')} |")
        k, n, lo, hi = _rate(rs)
        S["suites"][s] = {"n": n, "success": k, "success_rate": k / n, "wilson95": [lo, hi],
                          "final_state_success": sum(r["_final"] for r in rs)}
    if len(by_suite) > 1:
        rates = [np.mean([bool(r["success"]) for r in rs]) for rs in by_suite.values()]
        rates_f = [np.mean([r["_final"] for r in rs]) for rs in by_suite.values()]
        L.append(f"| **mean over suites** | {len(rows)} | {100 * np.mean(rates):.1f}% | | {100 * np.mean(rates_f):.1f}% |")
        S["mean_over_suites"] = {"standard": float(np.mean(rates)), "final_state": float(np.mean(rates_f))}
    L += ["", "Published baselines, fine-tuned on 50 demonstrations per task (success %, 500 trials per suite; "
          "from docs/results.md, not re-run and partly unchecked). SPAR uses no demonstrations and the sample here is "
          "much smaller, so differences within the intervals above mean nothing.", "",
          "| method | " + " | ".join(SUITES) + " |", "|---|" + "---|" * len(SUITES)]
    for m, v in BASELINES.items():
        L.append(f"| {m} | " + " | ".join(f"{x:.1f}" for x in v) + " |")
    ours = ["%.1f" % (100 * np.mean([bool(r['success']) for r in by_suite[s]])) if s in by_suite else "-" for s in SUITES]
    L += ["| **SPAR open agent (this run)** | " + " | ".join(ours) + " |", ""]

    L += ["## 2. Per task", "", "| suite | task | n | standard | final state | mean calls | mean steps used |", "|---|---|---|---|---|---|---|"]
    for s, rs in by_suite.items():
        by_t = collections.defaultdict(list)
        for r in rs:
            by_t[(r["_task"], r["task_name"])].append(r)
        for (tid, name), ts in sorted(by_t.items(), key=lambda kv: kv[0][0]):
            L.append(f"| {s} | {tid}: {name[:60]} | {len(ts)} | {sum(bool(r['success']) for r in ts)} | "
                     f"{sum(r['_final'] for r in ts)} | {_mean([r['_calls'] for r in ts]):.1f} | "
                     f"{_mean([r.get('sim_steps') for r in ts]):.0f} |")
    L.append("")

    L += ["## 3. Does the agent know when it has succeeded?", "",
          "Claim = the agent's own verdict at the end; judged = standard success. A false positive is only the agent's "
          "fault when its own evidence contradicts the claim (see failures.md); the judge's hidden definitions are not "
          "visible to a zero-demonstration agent.", "", "| suite | " + " | ".join(
              ["claimed success, judged success", "claimed success, judged failure (false positive)",
               "claimed failure, judged success (false negative)", "claimed failure, judged failure", "no claim"]) + " |",
          "|---|---|---|---|---|---|"]
    keys = ["claimed success, judged success", "claimed success, judged failure (false positive)",
            "claimed failure, judged success (false negative)", "claimed failure, judged failure", "no claim"]
    for s, rs in by_suite.items():
        v = verdict_table(rs)
        L.append(f"| {s} | " + " | ".join(str(v.get(k, 0)) for k in keys) + " |")
    disturbed = [r for r in rows if r["success"] and not r["_final"]]
    L += ["", f"Goal reached at some step but not held at the end (the agent or the arm undid it): {len(disturbed)} "
          f"episodes: " + (", ".join(r["episode_id"] for r in disturbed) or "none"), ""]

    L += ["## 4. Failures", "", "| suite | category | episodes |", "|---|---|---|"]
    for s, rs in by_suite.items():
        for cat, c in collections.Counter(r.get("failure_category") or "unknown" for r in rs if not r["success"]).most_common():
            L.append(f"| {s} | {cat} | {c} |")
    exhausted = [r for r in rows if r.get("budget_exhausted")]
    L += ["", f"Episodes that used the whole step budget: {len(exhausted)} "
          f"({sum(bool(r['success']) for r in exhausted)} of them still succeeded).", ""]

    L += ["## 5. Cost and speed", "", "| suite | calls/episode | model s/episode | wall s/episode | rounds/episode | "
          "cost (API-equivalent USD)/episode | first-success step (mean) | steps used / budget |", "|---|---|---|---|---|---|---|---|"]
    for s, rs in by_suite.items():
        L.append(f"| {s} | {_mean([r['_calls'] for r in rs]):.1f} | "
                 f"{_mean([r.get('usage', {}).get('latency_s') for r in rs]):.0f} | "
                 f"{_mean([r.get('timing_s', {}).get('episode_total') for r in rs]):.0f} | "
                 f"{_mean([r['_rounds'] for r in rs]):.1f} | "
                 f"{_mean([r.get('usage', {}).get('cost_usd') for r in rs]):.2f} | "
                 f"{_mean([r['_first'] for r in rs]):.0f} | "
                 f"{_mean([r.get('sim_steps') for r in rs]):.0f} / {_mean([r.get('step_budget') for r in rs]):.0f} |")
    L.append("")

    L += ["## 6. Initial states", "", "| initial state | n | standard | final state |", "|---|---|---|---|"]
    by_i = collections.defaultdict(list)
    for r in rows:
        by_i[int(r["init_state_id"])].append(r)
    for i, rs in sorted(by_i.items()):
        L.append(f"| {i} | {len(rs)} | {_fmt(rs)} | {_fmt(rs, '_final')} |")
    L.append("")

    L += ["## 7. Triage and knowledge library", "", "| triage difficulty | n | standard | calls/episode |", "|---|---|---|---|"]
    by_d = collections.defaultdict(list)
    for r in rows:
        by_d[r["_difficulty"]].append(r)
    for d, rs in sorted(by_d.items()):
        L.append(f"| {d} | {len(rs)} | {_fmt(rs)} | {_mean([r['_calls'] for r in rs]):.1f} |")
    L += ["", "| knowledge entry | episodes using it | standard success with it | without it |", "|---|---|---|---|"]
    used = collections.defaultdict(list)
    for r in rows:
        for k in r.get("knowledge") or []:
            used[k].append(r)
    for k, rs in sorted(used.items(), key=lambda kv: -len(kv[1])):
        rest = [r for r in rows if r not in rs]
        L.append(f"| {k} | {len(rs)} | {_fmt(rs)} | {_fmt(rest) if rest else '-'} |")
    la = [r for r in rows if r["_log_added"]]
    L += ["", f"`blocked_moves` added from the execution log in {len(la)} episodes: {_fmt(la) if la else '-'}.",
          "Entries are selected by the agent itself, not randomly assigned: these are associations, not effects.", ""]

    (out / "report.md").write_text("\n".join(L))
    (out / "summary.json").write_text(json.dumps(S, indent=2))
    (out / "failures.md").write_text(failure_digest(rows))
    cols = ["episode_id", "suite", "task_id", "task_name", "init_state_id", "success", "success_final_state",
            "first_success_step", "claimed_success", "failure_category", "calls", "rounds", "sim_steps", "step_budget",
            "difficulty", "knowledge", "wall_s", "model_s", "cost_usd"]
    with open(out / "episodes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r["episode_id"], r["_suite"], r["_task"], r["task_name"], r["init_state_id"], r["success"],
                        r["_final"], r["_first"], r.get("claimed_success"), r.get("failure_category"), r["_calls"],
                        r["_rounds"], r.get("sim_steps"), r.get("step_budget"), r["_difficulty"],
                        "|".join(r.get("knowledge") or []), r.get("timing_s", {}).get("episode_total"),
                        r.get("usage", {}).get("latency_s"), r.get("usage", {}).get("cost_usd")])
    _figure(by_suite, out / "success_by_suite.png")
    print("\n".join(L))
    return S


def _figure(by_suite, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    suites = list(by_suite)
    x = np.arange(len(suites))
    fig, ax = plt.subplots(figsize=(7, 4))
    for off, key, lab, col in ((-0.18, "success", "standard", "#2a6fbb"), (0.18, "_final", "final state", "#9bbbe0")):
        v = np.array([np.mean([bool(r[key]) for r in by_suite[s]]) for s in suites]) * 100
        ci = np.array([[100 * wilson(sum(bool(r[key]) for r in by_suite[s]), len(by_suite[s]))[i] for s in suites] for i in (0, 1)])
        ax.bar(x + off, v, 0.34, yerr=[v - ci[0], ci[1] - v], label=lab, color=col, capsize=3)
    for m, v in list(BASELINES.items())[:2]:
        ax.scatter([x[i] for i, s in enumerate(suites)], [v[SUITES.index(s)] for s in suites], marker="_", s=420, label=m + " (published)")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("libero_", "") for s in suites])
    ax.set_ylim(0, 105)
    ax.set_ylabel("success (%)")
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
