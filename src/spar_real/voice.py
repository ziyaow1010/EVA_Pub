"""Plan / go: the two-step way to run an instruction when nobody can type into SPAR's own [y/N] (voice, an assistant).

    python -m spar_real.voice plan --config ... [--skill parcels] [--one-pass] "instruction"
        looks, plans and prints the plan with its id; the arm is neither enabled nor moved
    python -m spar_real.voice go <plan id>
        runs exactly that plan (no new planning) and stays until it has ended or the next plan is waiting
    python -m spar_real.voice reject | stop | state | status

`plan` starts the run in its own process, which holds the plan and waits (`spar_real.approval.PlanGate`); `go` gives
the approval and then keeps the run alive: SIGTERM / SIGINT / SIGHUP to `go` stops the arm, and so does killing it.

Exit codes: 0 plan ready / run ended, 1 the agent says it did not succeed, 2 error, 3 plan refused or not valid,
10 another plan (next round) is waiting for approval, 130 interrupted (the arm was told to stop).
"""
from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from spar_real.approval import PlanGate, write_json

OK, FAILED, ERROR, REFUSED, NEXT_PLAN, INTERRUPTED = 0, 1, 2, 3, 10, 130
HEARTBEAT_S = 0.3
SERVE = [sys.executable, "-m", "spar_real.voice", "_serve"]
OTHER_ARM_PROGRAMS = ("spar-real", "spar_real.cli", "vr2x5.py", "vr2x5_slow.py")


# ------------------------------------------------------------------------------------------------ run directory
def _lock(out: Path):
    """The lock the run process holds for its lifetime, or None when another run has it."""
    out.mkdir(parents=True, exist_ok=True)
    f = open(out / "lock", "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except BlockingIOError:
        f.close()
        return None


def active(out: Path) -> bool:
    f = _lock(out)
    if f is None:
        return True
    f.close()
    return False


def current(out: Path) -> Optional[Path]:
    try:
        return out / json.loads((out / "current.json").read_text())["run"]
    except (FileNotFoundError, ValueError, KeyError):
        return None


def state(run: Path) -> Dict[str, Any]:
    try:
        return json.loads((run / "state.json").read_text())
    except (FileNotFoundError, ValueError):
        return {}


def other_arm_programs() -> List[str]:
    """Programs other than this module that may command the arm right now."""
    out = []
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = [a for a in p.read_bytes().decode(errors="replace").split("\0") if a]
        except OSError:
            continue
        if int(p.parent.name) != os.getpid() and any(os.path.basename(a) in OTHER_ARM_PROGRAMS for a in argv[:4]):
            out.append(f"pid {p.parent.name}: {' '.join(argv)[:100]}")
    return out


def connections_to(ip: str) -> int:
    """Established TCP connections from this machine to the arm's controller (any program's)."""
    want = bytes(int(x) for x in ip.split("."))[::-1].hex().upper()
    try:
        rows = Path("/proc/net/tcp").read_text().splitlines()[1:]
    except OSError:
        return 0
    return sum(r.split()[2].split(":")[0] == want and r.split()[3] == "01" for r in rows)


def check_calibration_age(path, max_days: Optional[float]) -> None:
    """Refuse a calibration file not written for longer than max_days: cameras are moved between cells here and
    only their serial numbers are compared, so a camera that is back from another cell would pass unnoticed."""
    if max_days is None:
        return
    from spar.config import resolve_path
    p = resolve_path(path)
    if not p.exists():
        raise FileNotFoundError(f"no calibration file at {p}")
    days = (time.time() - p.stat().st_mtime) / 86400
    if days > max_days:
        raise RuntimeError(f"标定文件 {p} 已经 {days:.0f} 天没更新（上限 {max_days:g} 天）：相机可能动过，先重新标定")


def limit_speed(cfg, percent: Optional[int]) -> str:
    """Cap the X5's global speed and acceleration (never raises them). Returns a line for the operator."""
    x5 = (cfg.real or {}).get("x5")
    if x5 is None:
        if percent is not None:
            raise RuntimeError("--speed only applies to a cell with a real.x5: section")
        return ""
    if percent is not None:
        if not 1 <= percent <= 100:
            raise RuntimeError("--speed must be 1..100")
        for k in ("speed_percent", "acc_percent"):
            x5[k] = min(int(x5.get(k, 30)), percent)
    return f"全局速度 {x5.get('speed_percent', 30)}%，加速度 {x5.get('acc_percent', 30)}%"


# ------------------------------------------------------------------------------------------------- run process
def serve(run: Path) -> int:
    from spar import SparConfig
    from spar_real.cell import load_calibration
    from spar_real.runner import run_instruction, summarize
    for _ in range(20):  # a concurrent `state` holds it for a moment
        lock = _lock(run.parent)
        if lock is not None:
            break
        time.sleep(0.05)
    else:
        print("another voice run is active", file=sys.stderr)
        return ERROR
    req = json.loads((run / "request.json").read_text())
    gate = PlanGate(run, run.name, timeout_s=req["timeout_s"])

    def interrupt(signum, frame):
        if not gate.stopping:
            raise KeyboardInterrupt(f"signal {signum}")
    for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(s, interrupt)
    gate.set_state("planning")
    code, text = ERROR, ""
    try:
        cfg = SparConfig.from_yaml(req["config"])
        speed = limit_speed(cfg, req["speed"])
        if req["calibration"]:
            cfg.real["calibration_file"] = req["calibration"]
        cal = load_calibration(cfg.real["calibration_file"])
        gate.home_deg = _home_deg(cfg)
        mode = (req["skill"] or "开放式 agent") + ("，一遍过" if req["one_pass"] or cfg.open_agent.get("one_pass")
                                                and not req["skill"] else "，分轮执行（每轮都要批准）")
        gate.info = {"instruction": req["instruction"], "mode": mode, "speed": speed,
                     "calibration": f"{cal['calibration_id']}（{str(cal.get('created', ''))[:10]}）"}
        rec = run_instruction(cfg, req["instruction"], out_root=str(run), plan_gate=gate, one_pass=req["one_pass"],
                              skill=req["skill"], fast_planner=req["planner"] == "fast")
        text = summarize(rec)
        code = (REFUSED if rec.get("failure_category") == "not_approved" else
                FAILED if rec.get("claimed_success") is False or rec.get("backend_fault") else OK)
    except KeyboardInterrupt:
        code = INTERRUPTED
        text = ("interrupted; the arm was told to stop" if gate.approved_any else
                "interrupted before any approval: the arm was never enabled")
    except Exception as e:  # noqa: BLE001  the operator's side only sees what is written here
        logging.getLogger("spar_real.voice").exception("run failed")
        text = f"{type(e).__name__}: {e}"
    finally:
        gate.stopping = True
        gate.close()
        gate.set_state("done", exit=code, summary=text, approved=gate.approved_any)
        lock.close()
    print(text)
    return code


def _home_deg(cfg) -> Optional[List[float]]:
    q = ((cfg.real or {}).get("home") or {}).get("joints_rad")
    return None if not q else [57.29577951308232 * x for x in q]


# ---------------------------------------------------------------------------------------------- operator's side
class _Interrupted(Exception):
    pass


def _raise_interrupted(signum, frame):
    raise _Interrupted


def _stop_run(out: Path, run: Path, wait_s: float = 4.0) -> bool:
    """SIGTERM to the run process; True once it has ended (it stops the arm first)."""
    pid = state(run).get("pid")
    if not active(out) or not pid:
        return True
    os.kill(int(pid), signal.SIGTERM)  # the lock is held, so this pid is the run's
    end = time.monotonic() + wait_s
    while time.monotonic() < end:
        if not active(out):
            return True
        time.sleep(0.05)
    return False


def _report_end(run: Path) -> int:
    s = state(run)
    if s.get("status") != "done":
        print(f"运行进程已退出，但没有写下结果，看 {run / 'log.txt'}", file=sys.stderr)
        return ERROR
    print(s.get("summary", ""))
    return int(s.get("exit", ERROR))


def _show_plan(run: Path, s: Dict[str, Any]) -> None:
    print((run / f"plan_{s['plan']}.txt").read_text(), end="")


def cmd_plan(a) -> int:
    out = Path(a.out).resolve()
    if active(out):
        run = current(out)
        s = state(run) if run else {}
        if s.get("status") == "waiting" and s.get("plan", "").endswith("-1"):  # nothing of it has moved: replace it
            (run / f"reject_{s['plan']}").touch()
            end = time.monotonic() + 15
            while active(out) and time.monotonic() < end:
                time.sleep(0.1)
        if active(out):
            print(f"已有一个任务在进行（{s.get('status')}，计划 {s.get('plan')}）：先 go、reject 或 stop", file=sys.stderr)
            return ERROR
    others = other_arm_programs()
    if others:
        print("别的程序可能正在用机械臂，不开始：\n  " + "\n  ".join(others), file=sys.stderr)
        return ERROR
    from spar import SparConfig
    cfg = SparConfig.from_yaml(a.config)
    check_calibration_age(a.calibration or cfg.real["calibration_file"], a.max_calibration_days)
    ip = cfg.real["arm"]["ip"]
    if connections_to(ip):
        print(f"本机已有程序连着控制器 {ip}（遥操、AMC 网页或别的会话？），不开始", file=sys.stderr)
        return ERROR
    run = out / datetime.datetime.now().strftime("%m%d%H%M%S")
    run.mkdir(parents=True)
    write_json(run / "request.json", {
        "config": str(Path(a.config).resolve()), "instruction": a.instruction, "skill": a.skill,
        "one_pass": a.one_pass, "speed": a.speed, "calibration": a.calibration, "timeout_s": a.timeout,
        "planner": a.planner})
    write_json(out / "current.json", {"run": run.name})
    with open(run / "log.txt", "w") as f:  # its own session: it must outlive this command, and end in its own time
        proc = subprocess.Popen([*SERVE, str(run)], stdin=subprocess.DEVNULL,
                                stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, _raise_interrupted)
    try:
        while True:
            s = state(run)
            if s.get("status") == "waiting":
                _show_plan(run, s)
                print(f"批准并执行：go {s['plan']}    不要：reject")
                return OK
            if proc.poll() is not None:
                print("没有产生可执行的计划：")
                return _report_end(run) or FAILED
            time.sleep(0.1)
    except _Interrupted:
        proc.terminate()
        print("规划被中断，机械臂没有使能", file=sys.stderr)
        return INTERRUPTED


def cmd_go(a) -> int:
    out = Path(a.out).resolve()
    run = current(out)
    s = state(run) if run else {}
    if not run or not active(out) or s.get("status") != "waiting" or s.get("plan") != a.plan:
        now = f"现在等批准的是 {s['plan']}" if s.get("status") == "waiting" and active(out) else "现在没有等批准的计划"
        print(f"计划 {a.plan} 不能执行（过期、已执行或编号不对）；{now}", file=sys.stderr)
        return REFUSED
    others = other_arm_programs()
    if others:
        print("别的程序可能正在用机械臂，不执行：\n  " + "\n  ".join(others), file=sys.stderr)
        return REFUSED
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, _raise_interrupted)
    lease = run / "lease"
    try:
        lease.touch()
        (run / f"approve_{a.plan}").touch()
        while True:
            os.utime(lease)
            s = state(run)
            if s.get("status") == "waiting" and s.get("plan") != a.plan:
                print("这一轮做完了，下一轮的计划：")
                _show_plan(run, s)
                print(f"批准并执行：go {s['plan']}    不要：reject")
                return NEXT_PLAN
            if not active(out):
                return _report_end(run)
            time.sleep(HEARTBEAT_S)
    except _Interrupted:
        if _stop_run(out, run):
            print("已中断，机械臂已收到停止命令；先看 status 再做下一步", file=sys.stderr)
        else:
            print("已发停止信号，但运行进程还没退出：拍急停", file=sys.stderr)
        return INTERRUPTED


def cmd_reject(a) -> int:
    out = Path(a.out).resolve()
    run = current(out)
    s = state(run) if run else {}
    if not run or not active(out) or s.get("status") != "waiting":
        print("没有等批准的计划")
        return OK
    (run / f"reject_{s['plan']}").touch()
    end = time.monotonic() + 15
    while active(out) and time.monotonic() < end:
        time.sleep(0.1)
    print(f"计划 {s['plan']} 已取消" if not active(out) else "已要求取消，运行进程还没退出")
    return OK


def cmd_stop(a) -> int:
    out = Path(a.out).resolve()
    run = current(out)
    if not run or not active(out):
        print("没有在进行的任务")
        return OK
    ok = _stop_run(out, run)
    print("已停止" if ok else "已发停止信号，但运行进程还没退出：拍急停", file=sys.stdout if ok else sys.stderr)
    return OK if ok else ERROR


def cmd_state(a) -> int:
    out = Path(a.out).resolve()
    run = current(out)
    if not run:
        print("还没有任务")
        return OK
    s = state(run)
    print(f"{run.name}: {s.get('status')}{'' if active(out) else '（进程已结束）'} 计划 {s.get('plan', '-')}")
    if s.get("status") == "done":
        print(s.get("summary", ""))
    return OK


def cmd_status(a) -> int:
    """Read-only: controller, alarms, posture against HOME, cameras, calibration."""
    import types

    import numpy as np
    from spar import SparConfig
    from spar.backends.realsense import list_devices
    from spar_real.approval import arm_alarms, joints_deg
    from spar_real.cell import connect_arm, load_calibration
    out = Path(a.out).resolve()
    if active(out):
        print("有任务在进行，不另外连控制器：")
        return cmd_state(a)
    cfg = SparConfig.from_yaml(a.config)
    arm = connect_arm(cfg)
    try:
        b = types.SimpleNamespace(arm=arm)
        q, home = joints_deg(b), _home_deg(cfg)
        alarms = arm_alarms(b)
        print(f"机械臂 {cfg.real['arm']['ip']}：{arm.get_version()[1]}，报警 {alarms or '无'}")
        if hasattr(arm, "client"):
            print(f"  控制器状态：{arm.client.state()}")
        off = "" if home is None else f"，离配置里的 HOME 最多 {np.abs(q[:len(home)] - home[:len(q)]).max():.1f}°"
        print(f"  关节（°）：{np.round(q, 1).tolist()}{off}")
    finally:
        arm.disconnect()
    present = {s for _, s, _ in list_devices()}
    for name, spec in cfg.real["cameras"].items():
        print(f"相机 {name}（{spec['serial']}）：{'已连接' if str(spec['serial']) in present else '没找到'}")
    cal = load_calibration(a.calibration or cfg.real["calibration_file"])
    print(f"标定：{cal['calibration_id']}（{str(cal.get('created', ''))[:10]}）")
    return 1 if alarms else OK


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["_serve"]:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        return serve(Path(argv[1]))
    ap = argparse.ArgumentParser(prog="spar_real.voice", description="plan, approve, run")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--out", default="outputs/real/voice")
        p.set_defaults(fn=fn)
        return p

    p = add("plan", cmd_plan, "look and plan; print the plan (nothing is enabled or moved)")
    p.add_argument("--config", required=True)
    p.add_argument("--skill", choices=["parcels"], default=None)
    p.add_argument("--one-pass", action="store_true", help="only with --skill parcels")
    p.add_argument("--speed", type=int, default=None, help="cap the X5's speed and acceleration, percent")
    p.add_argument("--calibration", default=None, help="calibration file instead of the cell config's")
    p.add_argument("--planner", choices=["clean", "fast"], default="clean",
                   help="clean: SPAR main's CLI planner (the model reads the image with a tool); fast: the real cell's "
                        "inline one, quicker. On the same 60 LIBERO-PRO scenes the inline transport scored lower "
                        "(39 and 44 against 51: main c95f273); not compared on a real cell")
    p.add_argument("--max-calibration-days", type=float, default=None, help="refuse an older calibration file")
    p.add_argument("--timeout", type=float, default=180.0, help="how long the plan waits for approval, s")
    p.add_argument("instruction")
    g = add("go", cmd_go, "approve a plan and run it")
    g.add_argument("plan")
    add("reject", cmd_reject, "drop the waiting plan")
    add("stop", cmd_stop, "stop the run")
    add("state", cmd_state, "what is waiting or running")
    st = add("status", cmd_status, "arm, cameras, calibration (read-only)")
    st.add_argument("--config", required=True)
    st.add_argument("--calibration", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "plan" and a.one_pass and not a.skill:
        ap.error("--one-pass needs --skill parcels (the open agent's one pass is a config)")
    from spar.config import ConfigError
    try:
        return a.fn(a)
    except (RuntimeError, ConfigError, FileNotFoundError) as e:
        print(f"{a.cmd}: {e}", file=sys.stderr)
        return ERROR
    except Exception as e:  # noqa: BLE001  the controller SDK's own exceptions
        logging.getLogger("spar_real.voice").debug("", exc_info=True)
        print(f"{a.cmd}: {type(e).__name__}: {e}", file=sys.stderr)
        return ERROR


if __name__ == "__main__":
    sys.exit(main())
