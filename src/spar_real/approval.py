"""Approve the plan, then run exactly that plan.

With a `plan_gate` on the backend (`spar_real.voice`), a run starts with motion disabled: nothing is enabled, moved
or gripped while the agent looks and plans. Right before a waypoint program would be executed the agent calls
`request_approval`, which shows the program (every waypoint, gripper action and an estimate of the joint turns) and
waits. Only an approval of that very plan enables motion; a refusal, a timeout, an arm that has moved meanwhile or a
pending controller alarm raises `PlanNotApproved` and the run ends without motion. A program executed without asking
would find motion disabled and be refused by the backend.

The gate talks to the approving process through files in the run directory:
    state.json      {"status": "planning"|"waiting"|"running"|"done", "plan": id, ...}   written here
    plan_<id>.json  the plan, plan_<id>.txt the same for a person                         written here
    approve_<id>, reject_<id>                                                            written by the operator's side
    lease           touched several times a second by the approving process while the arm may move; when it goes
                    stale (that process was killed) this process interrupts itself, which stops the arm
"""
from __future__ import annotations

import copy
import json
import logging
import os
import signal
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from spar.backends.xarm import T_to_pose_mm
from spar.geometry import invert_T

log = logging.getLogger("spar_real.approval")

ARM_MOVED_DEG = 0.5  # the arm turned further than this between planning and approval: the plan is not valid any more
AWAY_FROM_HOME_DEG = 5.0
MAX_TURN_DEG = 90.0  # a step that turns a joint further is pointed out: the arm swings

# (name, target TCP pose or None, gripper action "open" | "close" | None)
Item = Tuple[str, Optional[np.ndarray], Optional[str]]


class PlanNotApproved(RuntimeError):
    """The plan was refused, timed out or is no longer valid. Nothing of it was executed."""


def has_gate(b) -> bool:
    return getattr(b, "plan_gate", None) is not None


def request_approval(b, plan: Dict[str, Any]) -> None:
    """Return once the plan may be executed (at once when the backend has no plan gate); else PlanNotApproved."""
    gate = getattr(b, "plan_gate", None)
    if gate is not None:
        gate(b, plan)


def write_json(path: Path, doc: Dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1))
    os.replace(tmp, path)


def joints_deg(b) -> np.ndarray:
    return np.degrees(np.asarray(b.arm.get_servo_angle(is_radian=True)[1], float))


def arm_alarms(b) -> List[str]:
    """Pending controller alarms, read without resetting them."""
    client = getattr(b.arm, "client", None)  # the Topstar X5 (spar.backends.x5_xarm)
    if client is not None:
        return [f"{a.get('code')} {a.get('content', '')}".strip() for a in client.alarms()] \
            if client.state()["alarm"] else []
    err = int(b.arm.error_code or 0)
    return [f"controller error {err}"] if err else []


def no_gripper_feedback(b) -> bool:
    """The X5's gripper is send-only: its driver reports what was last commanded, 'open' for a new process."""
    return hasattr(getattr(b.arm, "S", None), "gripper_held_pulse")


class _PostureClient:
    """The X5's controller client with a pretended posture (kinematics questions only; it has no motion calls)."""

    def __init__(self, client):
        self._client, self.q = client, list(client.joints())

    def joints(self):
        return list(self.q)

    def ik(self, *a):
        return self._client.ik(*a)

    def fk(self, *a):
        return self._client.fk(*a)


def _chained_ik(b):
    """solve(T_base_flange, home) -> (code, joints in rad)."""
    if not hasattr(b.arm, "client") or not hasattr(b.arm, "_solve"):
        return lambda T, home: b.arm.get_inverse_kinematics(T_to_pose_mm(T), input_is_radian=True,
                                                            return_is_radian=True)
    start = list(b.arm.client.joints())
    arm = copy.copy(b.arm)  # shares everything but the client
    arm.client = _PostureClient(b.arm.client)

    def solve(T, home):
        if home:  # a joint move back to the posture the run starts in
            q = start
        else:
            q = arm._solve(T, arm.S.max_joint_change_deg)[0]
            if q is None:
                return 1, None
        arm.client.q = list(q)
        return 0, np.radians(q[:arm._n])

    return solve


def describe(b, kind: str, items: Sequence[Item], **extra) -> Dict[str, Any]:
    """The plan of a waypoint program. Joint turns are between the controller's inverse-kinematics solutions of
    consecutive waypoints: an estimate (nothing moves for it). On the X5 each waypoint is solved from the posture
    the one before ends in, as the driver will (2026-12-03: all solved from HOME, a plan whose largest turn is
    35 deg showed 325); on other arms all are solved from the current posture."""
    q_prev: Optional[np.ndarray] = joints_deg(b)
    solve = _chained_ik(b)
    steps, warnings, no_ik = [], [], []
    for name, T, gripper in items:
        s: Dict[str, Any] = {"name": name}
        if T is not None:
            s["xyz_cm"] = np.round(100 * np.asarray(T, float)[:3, 3], 1).tolist()
            if not b._in_workspace(T):
                warnings.append(f"{name}: 在工作空间外，执行时会被拒绝")
            code, q = solve(T @ invert_T(b._T_ctrl_tcp), name.startswith("home"))
            if code != 0 or q is None:
                s["no_ik"] = True
                no_ik.append(name)
                q_prev = None
            else:
                q = np.degrees(np.asarray(q, float))
                if q_prev is not None:
                    k = min(len(q), len(q_prev))
                    s["max_joint_turn_deg"] = round(float(np.abs(q[:k] - q_prev[:k]).max()), 0)
                q_prev = q
        if gripper:
            s["gripper"] = gripper
        steps.append(s)
    if no_ik:
        warnings.append(f"{len(no_ik)} 个路径点从当前姿态求不出逆解，可能到不了：{'、'.join(no_ik)}")
    zs = [s["xyz_cm"][2] for s in steps if "xyz_cm" in s]
    turns = [s["max_joint_turn_deg"] for s in steps if "max_joint_turn_deg" in s]
    far = [s["name"] for s in steps if s.get("max_joint_turn_deg", 0) > MAX_TURN_DEG]
    if far:
        warnings.append(f"这些步单个关节要转超过 {MAX_TURN_DEG:.0f}°，大臂会大幅摆动，不建议批准：{'、'.join(far)}")
    return {"kind": kind, "steps": steps, "warnings": warnings, "lowest_z_cm": min(zs) if zs else None,
            "grasps": sum(s.get("gripper") == "close" for s in steps),
            "largest_joint_turn_deg": max(turns) if turns else None, **extra}


def describe_moves(b, prog, kind: str, **extra) -> Dict[str, Any]:
    """The plan of a `spar_real.onepass.build_program` program (the gripper opens before its first waypoint)."""
    items: List[Item] = [("打开夹爪", None, "open")]
    for what, name, k, *rest in prog:
        if what == "grip":
            items.append((f"{k + 1}. {name}", None, "close" if rest[0] else "open"))
        else:
            items.append(("home（关节运动回起点）" if name == "home" else f"{k + 1}. {name}", rest[0], None))
    return describe(b, kind, items, **extra)


_GRIP = {"close": "闭合夹爪", "open": "张开夹爪"}


def plan_text(p: Dict[str, Any]) -> str:
    """The plan for the operator's screen."""
    out = [f"计划 {p['id']}（{p.get('valid_s', 0):.0f} 秒内有效；现在没有使能，什么都没动）"]
    for k, label in (("instruction", "指令"), ("mode", "方式"), ("speed", "速度"), ("calibration", "标定"),
                     ("says", "模型判断")):
        if p.get(k):
            out.append(f"{label}：{p[k]}")
    if p.get("targets"):
        out += ["目标："] + [f"  - {t}" for t in p["targets"]]
    out.append("步骤（TCP，基座坐标 cm）：")
    if p["kind"] != "open":
        return "\n".join(out + _moves_text(p) + _tail_text(p))
    for i, s in enumerate(p["steps"], 1):
        xyz = "" if "xyz_cm" not in s else "({:6.1f}, {:6.1f}, {:6.1f})".format(*s["xyz_cm"])
        turn = f"关节最多转 {s['max_joint_turn_deg']:.0f}°" if "max_joint_turn_deg" in s else ""
        out.append(f"  {i:2d} {s['name']:<24} {xyz} {_GRIP.get(s.get('gripper'), '')} {turn}".rstrip())
    return "\n".join(out + _tail_text(p))


def _moves_text(p: Dict[str, Any]) -> List[str]:
    """One line per pick-and-place of a `build_program` program (its nine steps are named "<k>. above" ...)."""
    moves: Dict[str, Dict[str, Any]] = {}
    for s in p["steps"]:
        k, dot, name = s["name"].partition(". ")
        if dot:
            moves.setdefault(k, {})[name] = s
    xyz = lambda m, n: "({:.1f}, {:.1f}, {:.1f})".format(*m[n]["xyz_cm"])  # noqa: E731
    out = ["   先张开夹爪"]
    for k, m in moves.items():
        turns = [s["max_joint_turn_deg"] for s in m.values() if "max_joint_turn_deg" in s]
        out.append(f"  {k}. 抓 {xyz(m, 'grasp')} → 抬到 z {m['carry']['xyz_cm'][2]:.1f} → 放 {xyz(m, 'lower')}"
                   + (f"  关节最多转 {max(turns):.0f}°" if turns else ""))
    return out + ["   最后关节运动回起点"]


def _tail_text(p: Dict[str, Any]) -> List[str]:
    out = []
    out.append(f"合计：{len(p['steps'])} 步，抓取 {p['grasps']} 次，最低点 z = {p['lowest_z_cm']} cm，"
               f"单步关节转角最大约 {p['largest_joint_turn_deg']}°（从当前姿态估算）")
    out += [f"注意：{w}" for w in p["warnings"]]
    if p.get("overlay"):
        out.append(f"标注图：{p['overlay']}")
    return out


class PlanGate:
    """Called by `request_approval` with (backend, plan). See the module docstring."""

    def __init__(self, run_dir, run_id: str, info: Optional[Dict[str, Any]] = None, timeout_s: float = 180.0,
                 lease_timeout_s: float = 3.0, home_deg: Optional[Sequence[float]] = None, poll_s: float = 0.1):
        self.dir, self.run_id, self.info = Path(run_dir), run_id, dict(info or {})
        self.timeout_s, self.lease_timeout_s, self.poll_s = timeout_s, lease_timeout_s, poll_s
        self.home_deg = None if home_deg is None else np.asarray(home_deg, float)
        self.n = 0
        self.approved_any = False
        self.stopping = False  # an interruption is being handled: a further signal must not break into it
        self.status = "planning"
        self._closed = threading.Event()
        self._watch: Optional[threading.Thread] = None

    # ------------------------------------------------------------------------------------------------- state
    def set_state(self, status: str, **kw) -> None:
        self.status = status
        write_json(self.dir / "state.json", {"status": status, "run": self.run_id, "pid": os.getpid(),
                                             "time": time.time(), **kw})

    def lease_age(self) -> float:
        try:
            return time.time() - (self.dir / "lease").stat().st_mtime
        except FileNotFoundError:
            return float("inf")

    def close(self) -> None:
        self._closed.set()

    # ---------------------------------------------------------------------------------------------- approval
    def __call__(self, b, plan: Dict[str, Any]) -> None:
        self.n += 1
        b._motion_enabled = False  # also between the programs of a run of several rounds
        pid = f"{self.run_id}-{self.n}"
        q0 = joints_deg(b)
        warnings = list(plan.get("warnings", []))
        steps = list(plan["steps"])
        # a program that closes the gripper at its very first point keeps holding what is in it (a pen to draw with,
        # 2026-12-09: opening first dropped it); a pick closes only at its object, and opens first as before
        holding = bool(plan.get("holding_at_start")) or (bool(steps) and steps[0].get("gripper") == "close")
        open_first = not self.approved_any and no_gripper_feedback(b) and not holding
        if holding and not self.approved_any and no_gripper_feedback(b):
            warnings.append("程序一开始就合着夹爪（拿着东西继续拿着）：不先张开；夹爪里要是空的，就是空着画/空着做")
        if open_first:
            if not (steps and steps[0].get("gripper") == "open" and "xyz_cm" not in steps[0]):
                steps.insert(0, {"name": "打开夹爪", "gripper": "open"})
            warnings.append("夹爪没有开度反馈，开始时一定先张开：如果现在夹着东西，会掉下来")
        alarms = arm_alarms(b)
        if alarms:
            warnings.append(f"控制器有报警 {alarms}：批准了也不会动，先在示教器上处理")
        if self.home_deg is not None:
            k = min(len(q0), len(self.home_deg))
            off = float(np.abs(q0[:k] - self.home_deg[:k]).max())
            if off > AWAY_FROM_HOME_DEG:
                warnings.append(f"机械臂不在配置里的 HOME（最大差 {off:.0f}°）：结束时会回到现在这个姿态")
        plan = {"id": pid, "valid_s": self.timeout_s, **self.info, **plan, "steps": steps, "warnings": warnings,
                "joints_deg": np.round(q0, 2).tolist()}
        write_json(self.dir / f"plan_{pid}.json", plan)
        (self.dir / f"plan_{pid}.txt").write_text(plan_text(plan) + "\n")
        self.set_state("waiting", plan=pid, expires=time.time() + self.timeout_s)
        try:
            self._wait(pid)
            self._still_valid(b, q0)
        except PlanNotApproved as e:
            b.fault = b.fault or f"plan {pid} not executed: {e}"  # no stop command: nothing of ours is moving
            raise
        self.set_state("running", plan=pid)
        if self._watch is None:
            self._watch = threading.Thread(target=self._watch_lease, daemon=True)
            self._watch.start()
        if self.approved_any:
            b._motion_enabled = True
        else:
            self.approved_any = True
            b.enable_motion()
            if open_first:  # its state is assumed, not read: an interrupted run may have left it closed
                b.arm.set_gripper_position(b.P.gripper_open_pulse, wait=True)
        log.info("plan %s approved", pid)

    def _wait(self, pid: str) -> None:
        end = time.monotonic() + self.timeout_s
        while True:
            if (self.dir / f"reject_{pid}").exists():
                raise PlanNotApproved("rejected by the operator")
            if (self.dir / f"approve_{pid}").exists():
                return
            if time.monotonic() > end:
                raise PlanNotApproved(f"not approved within {self.timeout_s:.0f} s")
            time.sleep(self.poll_s)

    def _still_valid(self, b, q0: np.ndarray) -> None:
        if self.lease_age() > self.lease_timeout_s:
            raise PlanNotApproved("the approving process is gone")
        moved = float(np.abs(joints_deg(b) - q0).max())
        if moved > ARM_MOVED_DEG:
            raise PlanNotApproved(f"the arm moved by {moved:.1f} deg since the plan was made")
        alarms = arm_alarms(b)
        if alarms:
            raise PlanNotApproved(f"controller alarm {alarms}")

    def _watch_lease(self) -> None:
        while not self._closed.wait(0.2):
            if self.status == "running" and self.lease_age() > self.lease_timeout_s:
                if self.stopping:
                    return
                log.error("the approving process is gone: stopping")
                os.kill(os.getpid(), signal.SIGTERM)  # handled like Ctrl-C: the runner stops the arm
                self._closed.wait(0.8)  # again, should the interruption have been swallowed somewhere
