"""`spar-real` command line: the real robot cell.

    spar-real cameras                                    # connected RealSense devices
    spar-real board --out calibration/board.pdf          # the calibration sheet to print
    spar-real status    --config configs/experiments/uf850_claude_code.yaml
    spar-real calibrate --config configs/experiments/uf850_claude_code.yaml --markerless   # no board, no motion
    spar-real calibrate --config configs/experiments/uf850_claude_code.yaml                # printed board (moves)
    spar-real calibrate --config ... --side-only --force   # only the fixed camera moved: board seen by both cameras,
                                                            # the wrist camera's pose is kept (nothing moves)
                                                            # either one is skipped while nothing moved; --force
                                                            # --record-board-reference: keep the board's place
    spar-real check-calibration --config ... [--hover]
    spar-real snapshot  --config ... --out outputs/real/snapshot
    spar-real run       --config ... "put the carrot in the bowl" [--dry-run] [--step | --yes] [--one-pass]
                        [--record --tag NAME --out outputs/real/<experiment>]   # videos + timeline + index row
    spar-real label     outputs/real/<experiment>/<episode> success|fail [--note ...]

Commands that move the arm ask first; `--yes` skips the question.
"""
from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import threading


def _stop_on_signal(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def _ask(question: str) -> bool:
    try:
        return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _board(a):
    from spar_real.board import MarkerBoard
    b = MarkerBoard()
    if getattr(a, "board_width_mm", None):
        return b.with_width(a.board_width_mm / 1000.0)
    return b.scaled(a.marker_mm / 1000.0) if getattr(a, "marker_mm", None) else b


def _size_given(a) -> bool:
    return bool(getattr(a, "marker_mm", None) or getattr(a, "board_width_mm", None))


def _cfg(a):
    from spar import SparConfig
    return SparConfig.from_yaml(a.config)


def _cmd_cameras(a):
    from spar.backends.realsense import list_devices
    for name, serial, usb in list_devices():
        print(f"{name}  serial {serial}  USB {usb}")
    return 0


def _cmd_board(a):
    from spar_real.board import PAPERS, MarkerBoard
    page, marker = PAPERS[a.paper]
    b = MarkerBoard().scaled(a.marker_mm / 1000.0 if a.marker_mm else marker)
    b.save(a.out, page_mm=page)
    w, h = b.size_m
    print(f"{a.out}: {b.cols}x{b.rows} markers of {1000 * b.marker_m:.0f} mm ({1000 * w:.0f}x{1000 * h:.0f} mm) on "
          f"{a.paper}. Print at actual size if you can. `calibrate --side-only` measures the printed size itself; "
          f"the full board calibration needs it: --marker-mm (one marker) or --board-width-mm (left edge of the "
          f"left marker to right edge of the right one) from a ruler.")
    return 0


def _cmd_status(a):
    import numpy as np
    from spar_real.cell import connect_arm, load_calibration, real_section
    from spar.backends.realsense import list_devices
    cfg = _cfg(a)
    real = real_section(cfg)
    arm = connect_arm(cfg)
    try:
        _, pose = arm.get_position(is_radian=True)
        print(f"arm {real['arm']['ip']}: {arm.get_version()[1]}  state {arm.get_state()[1]} mode {arm.mode} "
              f"error {arm.error_code} warn {arm.warn_code}")
        print(f"  controller tool pose (mm, rad): {np.round(pose, 3).tolist()}  controller TCP offset: "
              f"{np.round(arm.tcp_offset, 4).tolist()}")
        print(f"  gripper position: {arm.get_gripper_position()}")
    finally:
        arm.disconnect()
    present = {s for _, s, _ in list_devices()}
    for name, spec in real["cameras"].items():
        print(f"camera {name}: serial {spec['serial']} on the {spec['mount']}: "
              f"{'connected' if str(spec['serial']) in present else 'NOT FOUND'}")
    try:
        cal = load_calibration(real["calibration_file"])
        print(f"calibration {cal['calibration_id']} ({cal['created']}): cameras {sorted(cal['cameras'])}")
    except (FileNotFoundError, TypeError) as e:
        print(f"calibration: none ({e})")
    return 0


def _cmd_calibrate(a):
    import numpy as np
    from spar_real.reuse import check_reuse, record_reference
    cfg = _cfg(a)
    if a.out is None and not a.force:  # a calibration is kept while the cameras and the arm have not moved
        ok, lines = check_reuse(cfg)
        print("\n".join(lines))
        if ok:
            print("cameras and arm unchanged: the calibration is kept (`--force` to calibrate anyway)")
            return 0
        print("the cell changed or cannot be checked: calibrating")
    if a.robot:
        from spar_real.robot_target import run_robot_target
        run_robot_target(cfg, (lambda q: True) if a.yes else _ask, out_path=a.out)
    elif a.side_only:
        from spar_real.calibrate import run_fixed_camera
        run_fixed_camera(cfg, _board(a), out_path=a.out, size_given=_size_given(a),
                         record_reference=a.record_board_reference)
    elif a.markerless:
        from spar_real.markerless import run_markerless
        run_markerless(cfg, out_path=a.out)
    else:
        from spar_real.calibrate import run_calibration
        run_calibration(cfg, _board(a), (lambda q: True) if a.yes else _ask, out_path=a.out, speed_mm_s=a.speed)
    if a.out is None:
        m = record_reference(cfg)
        print("reference recorded for later reuse" + ("" if np.isfinite(m["fingertip_offset_mm"]).all() else
              "; the gripper is not in the fixed camera's view, so it cannot be reused: calibrate at HOME"))
    return 0


def _cmd_check(a):
    from spar_real.calibrate import check_calibration
    out = check_calibration(_cfg(a), None if a.no_board else _board(a), hover=a.hover,
                            confirm=(lambda q: True) if a.yes else _ask)
    print(json.dumps(out, indent=2))
    return 0


def _cmd_snapshot(a):
    from spar_real.runner import snapshot
    print(json.dumps(snapshot(_cfg(a), a.out), indent=2))
    return 0


def _cmd_run(a):
    from spar_real.runner import run_instruction, summarize
    gate = "none" if a.yes else "step" if a.step else "first"
    rec = run_instruction(_cfg(a), a.instruction, a.out, dry_run=a.dry_run, gate=gate, ask=_ask,
                          fast_planner=not a.baseline_planner, one_pass=a.one_pass,
                          skill=a.skill, record=a.record, tag=a.tag)
    print(summarize(rec))
    return 0 if a.dry_run or rec.get("claimed_success") is not False else 1


def _cmd_label(a):
    from spar_real.record import label
    print(json.dumps(label(a.episode_dir, a.outcome == "success", a.note, a.score)))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="spar-real", description="SPAR on a real robot cell")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_, config=True):
        p = sub.add_parser(name, help=help_)
        if config:
            p.add_argument("--config", required=True)
        p.set_defaults(fn=fn)
        return p

    add("cameras", _cmd_cameras, "list connected RealSense devices", config=False)
    b = add("board", _cmd_board, "write the calibration board to print", config=False)
    b.add_argument("--out", default="calibration/board.pdf")
    b.add_argument("--paper", choices=["letter", "a4"], default="letter")
    b.add_argument("--marker-mm", type=float, default=None, help="default: 75 on letter, 80 on a4")
    add("status", _cmd_status, "arm, cameras and calibration at a glance (nothing moves)")
    c = add("calibrate", _cmd_calibrate, "camera poses: --markerless (nothing moves) or with the printed board (moves)")
    c.add_argument("--robot", action="store_true",
                   help="nothing on the table: the arm moves its closed fingertips through a few points and the "
                        "fixed camera is located from them (spar_real.robot_target)")
    c.add_argument("--markerless", action="store_true",
                   help="no board, no motion: bracket's nominal pose + objects on the table seen by both cameras")
    c.add_argument("--side-only", action="store_true",
                   help="only the fixed camera (it was moved): the printed board flat on the table, seen by both "
                        "cameras at the current pose; the wrist camera's pose is kept. Nothing moves")
    c.add_argument("--marker-mm", type=float, default=None, help="measured marker side if the print is not 80 mm")
    c.add_argument("--board-width-mm", type=float, default=None,
                   help="the printed board measured with a ruler: left edge of the left marker to right edge of the "
                        "right one (instead of --marker-mm)")
    c.add_argument("--record-board-reference", action="store_true",
                   help="with --side-only: keep where the board lies (base frame) as the reference that later "
                        "side-only calibrations compare against (real.board_reference)")
    c.add_argument("--speed", type=float, default=60.0, help="mm/s")
    c.add_argument("--out", default=None, help="calibration file (default: real.calibration_file)")
    c.add_argument("--yes", action="store_true")
    c.add_argument("--force", action="store_true", help="calibrate even if the cameras and the arm have not moved")
    k = add("check-calibration", _cmd_check, "compare the two calibrated cameras on the same scene")
    k.add_argument("--marker-mm", type=float, default=None)
    k.add_argument("--no-board", action="store_true", help="table plane only")
    k.add_argument("--hover", action="store_true", help="move the fingertips 5 cm above the board centre (moves)")
    k.add_argument("--yes", action="store_true")
    s = add("snapshot", _cmd_snapshot, "save the current observation with the base frame drawn in")
    s.add_argument("--out", default="outputs/real/snapshot")
    r = add("run", _cmd_run, "execute one instruction (moves unless --dry-run)")
    r.add_argument("instruction")
    r.add_argument("--out", default="outputs/real")
    r.add_argument("--dry-run", action="store_true", help="perceive, plan and compile; do not move")
    r.add_argument("--step", action="store_true", help="ask before every motion")
    r.add_argument("--yes", action="store_true", help="do not ask before moving")
    r.add_argument("--one-pass", action="store_true",
                   help="plan once, ground every move in one image, execute the whole program without stopping")
    r.add_argument("--skill", choices=["parcels"], default=None,
                   help="parcels: soft parcels between the table and a box (spar_real.parcels). Other tasks "
                        "(hanging, wiping, pouring, ...) run on the open agent with the real cell's knowledge: "
                        "--config configs/experiments/uf850_open_claude_code.yaml")
    r.add_argument("--baseline-planner", action="store_true",
                   help="ask the CLI the original way (image read with a tool, default system prompt)")
    r.add_argument("--record", action="store_true",
                   help="video of both cameras + a timeline of model calls, captures and arm commands "
                        "(spar_real.record); a row in <out>/index.csv")
    r.add_argument("--tag", default="", help="task name for the index (trials are counted per tag)")
    lb = add("label", _cmd_label, "set the real outcome of a recorded episode", config=False)
    lb.add_argument("episode_dir")
    lb.add_argument("outcome", choices=["success", "fail"])
    lb.add_argument("--note", default="")
    lb.add_argument("--score", default="", help='partial completion, e.g. "2/3"')
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from spar.config import ConfigError
    if threading.current_thread() is threading.main_thread():
        # A parent that ends this process sends SIGTERM (Claude Code on Esc or a command timeout, then SIGKILL 5 s
        # later) or SIGHUP (terminal closed), not SIGINT. Treat them like Ctrl-C so the KeyboardInterrupt paths
        # stop the arm (runner: backend.stop("interrupted")) instead of the process dying mid-motion.
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, _stop_on_signal)
    try:
        return a.fn(a)
    except (RuntimeError, ConfigError, FileNotFoundError) as e:  # an operator-facing condition, not a bug
        print(f"spar-real {a.cmd}: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(f"spar-real {a.cmd}: interrupted; the arm was told to stop", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
