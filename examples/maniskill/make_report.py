"""Collect episode.json files under a run directory into REPORT.md (tables) and index.html (videos side by side).

    python examples/maniskill/make_report.py outputs/maniskill_spatial/hard_v1
"""
from __future__ import annotations

import glob
import html
import json
import os
import sys


def load(root):
    rows = []
    for p in sorted(glob.glob(os.path.join(root, "*", "*", "episode.json"))):
        r = json.load(open(p))
        m = r.get("metrics") or {}
        g = (r.get("evaluation") or {}).get("grader_details") or {}
        rows.append({
            "task": os.path.basename(os.path.dirname(os.path.dirname(p))), "seed": r.get("seed"),
            "dir": os.path.relpath(os.path.dirname(p), root), "success": r.get("success"),
            "success_once": (r.get("evaluation") or {}).get("success_once"), "claimed": r.get("claimed_success"),
            "failure": r.get("failure_category"), "detail": r.get("failure_detail", ""),
            "grader": {k: v for k, v in g.items() if any(s in k for s in ("move", "violation", "push", "deadlock", "optimal"))},
            "rounds": len(r.get("rounds") or []), "programs": sum(1 for x in r.get("rounds") or [] if "execution" in x),
            "rejected": sum(len(x.get("rejected_programs") or []) for x in r.get("rounds") or []),
            "waypoints": sum(len(x.get("execution") or []) for x in r.get("rounds") or []),
            "video": os.path.join(os.path.relpath(os.path.dirname(p), root), r["video"]) if r.get("video") else None,
            "instruction": r.get("instruction", ""), **m})
    return rows


def fmt_k(x):
    return f"{x / 1000:.1f}k" if isinstance(x, (int, float)) else "–"


def main(root):
    rows = load(root)
    tasks = list(dict.fromkeys(r["task"] for r in rows))
    L = [f"# Results: {os.path.basename(os.path.abspath(root))}", "",
         f"{len(rows)} episodes. Success = the task's own grader at the end of the episode (`success`); "
         "`once` = reached at any step. Tokens include prompt-cache reads and writes. Model time is the wall time of "
         "the planner calls; non-model time is simulation, rendering, perception and video writing.", "",
         "## Per task", "",
         "| task | success | once | agent claimed | calls / ep | tokens in / ep | tokens out / ep | cost / ep | "
         "model time / ep | steps used / budget | wall / ep |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in tasks:
        rs = [r for r in rows if r["task"] == t]
        n = len(rs)
        avg = lambda k: sum(float(r.get(k) or 0) for r in rs) / n  # noqa: E731
        L.append(f"| {t} | {sum(bool(r['success']) for r in rs)}/{n} | {sum(bool(r['success_once']) for r in rs)}/{n} "
                 f"| {sum(r['claimed'] is True for r in rs)}/{n} | {avg('model_calls'):.1f} | {fmt_k(avg('tokens_in'))} "
                 f"| {fmt_k(avg('tokens_out'))} | ${avg('cost_usd'):.2f} | {avg('model_latency_s') / 60:.1f} min "
                 f"| {avg('control_steps'):.0f} / {rs[0].get('step_budget')} | {avg('wall_s') / 60:.1f} min |")
    tot = lambda k: sum(float(r.get(k) or 0) for r in rows)  # noqa: E731
    L += ["", f"Total: {sum(bool(r['success']) for r in rows)}/{len(rows)} successes, {tot('model_calls'):.0f} model "
          f"calls, {fmt_k(tot('tokens_in'))} input + {fmt_k(tot('tokens_out'))} output tokens, ${tot('cost_usd'):.2f} "
          f"(API-equivalent, reported by the CLI), {tot('model_latency_s') / 3600:.2f} h of model time.", "",
          "## Per episode", "",
          "| episode | success | claimed | failure | grader | rounds | programs (rejected) | waypoints run | calls | "
          "tokens in / out (cache read) | cost | model s | steps | wall s | video |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        vid = f"[mp4]({r['video']})" if r["video"] else "–"
        L.append(f"| {r['dir']} | {r['success']} | {r['claimed']} | {r['failure'] or ''} | "
                 f"{json.dumps(r['grader']) if r['grader'] else ''} | {r['rounds']} | {r['programs']} ({r['rejected']}) | "
                 f"{r['waypoints']} | {r.get('model_calls')} | {fmt_k(r.get('tokens_in'))} / {fmt_k(r.get('tokens_out'))} "
                 f"({fmt_k(r.get('tokens_cache_read'))}) | ${float(r.get('cost_usd') or 0):.2f} | "
                 f"{r.get('model_latency_s')} | {r.get('control_steps')}/{r.get('step_budget')} | {r.get('wall_s')} | {vid} |")
    models = sorted({m for r in rows for m in (r.get("served_models") or [])})
    L += ["", f"Models reported by the CLI: {', '.join(models) or 'n/a'} (Claude Code also makes small Haiku calls "
          "of its own; their cost is included)."]
    open(os.path.join(root, "REPORT.md"), "w").write("\n".join(L) + "\n")

    cards = []
    for r in rows:
        badge = "ok" if r["success"] else "fail"
        meta = (f"{r.get('model_calls')} calls · {fmt_k(r.get('tokens_in'))} in / {fmt_k(r.get('tokens_out'))} out · "
                f"${float(r.get('cost_usd') or 0):.2f} · model {float(r.get('model_latency_s') or 0) / 60:.1f} min · "
                f"{r.get('control_steps')}/{r.get('step_budget')} steps")
        grader = html.escape(json.dumps(r["grader"])) if r["grader"] else ""
        v = f'<video src="{html.escape(r["video"])}" controls preload="metadata"></video>' if r["video"] else ""
        cards.append(f'<div class="card"><div class="h"><b>{html.escape(r["dir"])}</b> <span class="{badge}">'
                     f'{"success" if r["success"] else "failure"}</span> <span class="m">claimed: {r["claimed"]}'
                     f'{" · " + html.escape(str(r["failure"])) if r["failure"] else ""}</span></div>{v}'
                     f'<div class="m">{html.escape(meta)}</div><div class="m">{grader}</div></div>')
    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>SPAR ManiSkill runs</title><style>
:root{{--bg:#fafafa;--fg:#222;--card:#fff;--mut:#666;--line:#ddd}}
@media (prefers-color-scheme:dark){{:root{{--bg:#16171a;--fg:#e8e8e8;--card:#202226;--mut:#9aa;--line:#333}}}}
body{{background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif;margin:16px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:14px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px}}
video{{width:100%;border-radius:4px;margin:6px 0}} .m{{color:var(--mut);font-size:12px}}
.ok{{color:#1a8a3a;font-weight:600}} .fail{{color:#c0392b;font-weight:600}}
@media (max-width:560px){{.grid{{grid-template-columns:1fr}}}}
</style></head><body><h2>SPAR on ManiSkill: {html.escape(os.path.basename(os.path.abspath(root)))}</h2>
<p class="m">Tables: REPORT.md in this directory.</p><div class="grid">{''.join(cards)}</div></body></html>"""
    open(os.path.join(root, "index.html"), "w").write(page)
    print(f"wrote {root}/REPORT.md and index.html ({len(rows)} episodes)")


if __name__ == "__main__":
    main(sys.argv[1])
