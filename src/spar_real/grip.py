"""Open or close the gripper, fast: connects the arm only, no cameras (about a second).

    python -m spar_real.grip open|close [--config CFG]

The operator hands the gripper a pen or takes one out ("松" / "合"). Nothing else moves.
"""
from __future__ import annotations

import argparse
import time

DEFAULT_CONFIG = "configs/experiments/tm004_x5_open_onepass_claude_code.yaml"
STAMP_FILE = "outputs/draw/last_grip"   # touched again after this: the pen may be another one


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("action", choices=["open", "close"])
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    a = ap.parse_args(argv)
    from spar.config import SparConfig
    from spar_real.cell import connect_arm
    t = time.monotonic()
    arm = connect_arm(SparConfig.from_yaml(a.config))
    pulse = arm.S.gripper_open_pulse if a.action == "open" else 0.0
    code = arm.set_gripper_position(pulse, wait=True)
    from spar.config import resolve_path
    stamp = resolve_path(STAMP_FILE)
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(f"{a.action} {time.time():.0f}\n")
    print(f"gripper {'opened' if a.action == 'open' else 'closed'} (code {code}) in {time.monotonic() - t:.1f} s")
    return 0 if code in (0, None) else 1


if __name__ == "__main__":
    raise SystemExit(main())
