"""Cost / time / outcome statistics of a run directory (Chinese tables) and a per-episode CSV.

    python examples/maniskill/make_stats.py outputs/maniskill_spatial/hard_v2

Writes <root>/STATS_zh.md and <root>/stats_episodes.csv.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import statistics as st
import sys

NAMES = {"hanoi_n3": "汉诺塔 N=3", "hanoi_n4": "汉诺塔 N=4", "klotski_lift_l3": "华容道(抬) L3",
         "klotski_push_l3": "华容道(推) L3", "sokoban_l3_cross": "推箱子 L3", "sokoban_l5_goal_column": "推箱子 L5",
         "sokoban_l7_open_four": "推箱子 L7"}


def episodes(root):
    rows, calls = [], []
    for p in sorted(glob.glob(os.path.join(root, "*", "*", "episode.json"))):
        r = json.load(open(p))
        m, ev = r["metrics"], r["evaluation"]
        g = ev.get("grader_details") or {}
        task = os.path.basename(os.path.dirname(os.path.dirname(p)))
        lat = m["model_latency_per_call_s"] or [0]
        calls += r["usage"]["calls"]
        rows.append(dict(
            task=task, name=NAMES.get(task, task), seed=r["seed"], success=int(bool(r["success"])),
            success_once=int(bool(ev.get("success_once"))), claimed=int(bool(r["claimed_success"])),
            moves=next((v for k, v in g.items() if k.endswith(("_moves", "_pushes")) and "optimal" not in k), None),
            optimal=next((v for k, v in g.items() if "optimal" in k), None),
            violations=next((v for k, v in g.items() if "violation" in k), None),
            rounds=len(r["rounds"]), programs=sum(1 for x in r["rounds"] if "execution" in x),
            waypoints=sum(len(x.get("execution") or []) for x in r["rounds"]),
            calls=m["model_calls"], tokens_in=m["tokens_in"], cache_read=m["tokens_cache_read"],
            cache_write=m["tokens_cache_write"], tokens_out=m["tokens_out"], thinking=m["tokens_thinking"],
            cost=m["cost_usd"], model_s=m["model_latency_s"], call_mean_s=round(st.mean(lat), 1), call_max_s=max(lat),
            steps=m["control_steps"], budget=m["step_budget"], sim_s=m["sim_time_s"], wall_s=m["wall_s"],
            non_model_s=m["wall_non_model_s"]))
    return rows, calls


def tables(rows, calls):
    S = lambda k, rs: sum(r[k] for r in rs)  # noqa: E731
    M = lambda k, rs: S(k, rs) / len(rs)  # noqa: E731
    order = list(dict.fromkeys(r["task"] for r in rows))
    L = ["## 按任务（每集平均）", "",
         "| 任务 | 成功（结束时） | 成功（任意一步） | 步数(评测器)/最优 | 轮数 | 调用 | 输入 token | 输出 token | 费用 | 模型时间 | "
         "总耗时 | 控制步数/预算 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in order:
        rs = [r for r in rows if r["task"] == t]
        L.append(f"| {rs[0]['name']} | {S('success', rs)}/{len(rs)} | {S('success_once', rs)}/{len(rs)} | "
                 f"{'、'.join(str(r['moves']) for r in rs)} / {rs[0]['optimal']} | {M('rounds', rs):.1f} | "
                 f"{M('calls', rs):.1f} | {M('tokens_in', rs) / 1e3:.0f}k | {M('tokens_out', rs) / 1e3:.1f}k | "
                 f"${M('cost', rs):.2f} | {M('model_s', rs) / 60:.1f} min | {M('wall_s', rs) / 60:.1f} min | "
                 f"{M('steps', rs):.0f}/{rs[0]['budget']} |")
    n, ti, to, wall, ms = len(rows), S("tokens_in", rows), S("tokens_out", rows), S("wall_s", rows), S("model_s", rows)
    L += ["", "## 总计", "", "| 项目 | 数值 |", "|---|---|",
          f"| 成功（结束时） | {S('success', rows)}/{n}（{S('success', rows) / n:.0%}） |",
          f"| 成功（任意一步达成过） | {S('success_once', rows)}/{n} |",
          f"| agent 自评与评测器一致 | {sum(r['claimed'] == r['success'] for r in rows)}/{n} |",
          f"| 模型调用 | {S('calls', rows)} 次（每集 {M('calls', rows):.1f}） |",
          f"| 输入 token | {ti / 1e6:.2f}M（缓存读 {S('cache_read', rows) / ti:.0%}，缓存写 {S('cache_write', rows) / ti:.0%}） |",
          f"| 输出 token | {to / 1e6:.2f}M（thinking {S('thinking', rows) / to:.0%}） |",
          f"| API 等价费用 | ${S('cost', rows):.2f}（每集 ${M('cost', rows):.2f}，每次调用 ${S('cost', rows) / S('calls', rows):.2f}） |",
          f"| 总耗时 | {wall / 3600:.2f} h，其中模型 {ms / 3600:.2f} h（{ms / wall:.0%}） |",
          f"| 机器人动作 | {S('sim_s', rows) / 60:.1f} min 仿真时间，{S('steps', rows)} 个控制步 |"]
    lat = sorted(float(c.get("latency_s") or 0) for c in calls)
    q = lambda v, p: v[min(len(v) - 1, int(p * len(v)))]  # noqa: E731
    L += ["", f"## 单次模型调用（{len(calls)} 次）", "", "| 指标 | 平均 | 中位数 | P90 | 最大 |", "|---|---|---|---|---|",
          f"| 延迟 | {st.mean(lat):.0f} s | {st.median(lat):.0f} s | {q(lat, .9):.0f} s | {lat[-1]:.0f} s |"]
    for k, lab, f in (("tokens_in", "输入 token", lambda x: f"{x / 1e3:.1f}k"),
                      ("tokens_out", "输出 token", lambda x: f"{x / 1e3:.1f}k"),
                      ("cost_usd", "费用", lambda x: f"${x:.2f}")):
        v = sorted(float(c.get(k) or 0) for c in calls)
        L.append(f"| {lab} | {f(st.mean(v))} | {f(st.median(v))} | {f(q(v, .9))} | {f(v[-1])} |")
    ok, bad = [r for r in rows if r["success"]], [r for r in rows if not r["success"]]
    L += ["", "## 成功 vs 失败（每集平均）", "", "| | 集数 | 调用 | 费用 | 模型时间 |", "|---|---|---|---|---|"]
    for lab, rs in (("成功", ok), ("失败", bad)):
        if rs:
            L.append(f"| {lab} | {len(rs)} | {M('calls', rs):.1f} | ${M('cost', rs):.2f} | {M('model_s', rs) / 60:.1f} min |")
    L += ["", "## 每一集", "", "| 任务 | seed | 成功 | 任意一步 | 步数/最优 | 违规 | 轮数 | 调用 | 输入 token（缓存读） | "
          "输出 token（thinking） | 费用 | 模型时间 | 单次调用平均/最长 | 控制步数 | 总耗时 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['name']} | {r['seed']} | {'✅' if r['success'] else '❌'} | {'✅' if r['success_once'] else '❌'} | "
                 f"{r['moves']}/{r['optimal']} | {r['violations']} | {r['rounds']} | {r['calls']} | "
                 f"{r['tokens_in'] / 1e3:.0f}k（{r['cache_read'] / 1e3:.0f}k） | {r['tokens_out'] / 1e3:.1f}k（{r['thinking'] / 1e3:.1f}k） | "
                 f"${r['cost']:.2f} | {r['model_s'] / 60:.1f} min | {r['call_mean_s']:.0f}/{r['call_max_s']:.0f} s | "
                 f"{r['steps']}/{r['budget']} | {r['wall_s'] / 60:.1f} min |")
    return "\n".join(L)


def main(root):
    rows, calls = episodes(root)
    with open(os.path.join(root, "stats_episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    head = [f"# {os.path.basename(os.path.abspath(root))} 统计（{len(rows)} 集）", "",
            "费用是 Claude Code CLI 按 API 价格折算的等价值（实际用的是订阅配额）。输入 token 含缓存读写。"
            "“成功（结束时）”是 episode 结束时评测器的结果；“任意一步”是过程中达成过。", ""]
    open(os.path.join(root, "STATS_zh.md"), "w").write("\n".join(head) + tables(rows, calls) + "\n")
    print(f"wrote {root}/STATS_zh.md and stats_episodes.csv ({len(rows)} episodes)")


if __name__ == "__main__":
    main(sys.argv[1])
