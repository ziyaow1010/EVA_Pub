"""Side camera vs wrist camera on one parcel: side -> parcel top centre; wrist lens above it at table + 0.22 m;
wrist -> parcel top centre; back home. Prints the offset (wrist - side). Nothing is grasped."""
import json
import numpy as np
from PIL import Image
from spar import SparConfig
from spar.perception.scene import _base_points_image, estimate_table_z
from spar_real.cell import build_backend
from spar_real.onepass import wrist_look_pose

OUT = "outputs/real/"  # wrist_view.png, wrist_check.json


def parcel_top(cam, tz, near=None, rect=None):
    p = _base_points_image(cam)
    if rect is not None:  # native 1280x720 pixels -> this image
        k = cam.rgb.shape[1] / 1280.0
        p = p[int(rect[1] * k):int(rect[3] * k), int(rect[0] * k):int(rect[2] * k)]
    p = p.reshape(-1, 3)
    p = p[np.isfinite(p).all(1)]
    h = p[:, 2] - tz
    s = p[(h > 0.02) & (h < 0.15) & (p[:, 0] > 0.18) & (np.abs(p[:, 1]) < 0.32) & (np.hypot(p[:, 0], p[:, 1]) > 0.16)]
    if near is not None:
        s = s[np.linalg.norm(s[:, :2] - near, axis=1) < 0.18]
    H = np.percentile(s[:, 2] - tz, 95)
    top = s[(s[:, 2] - tz) > H - 0.015]
    return np.median(top[:, :2], 0), float(H), len(s)


cfg = SparConfig.from_yaml("configs/experiments/tm004_x5_open_onepass_claude_code.yaml")
b, cal = build_backend(cfg)
try:
    b.enable_motion()
    T_home = b.tcp_T_base()
    q_home = list(b.arm.get_servo_angle(is_radian=True)[1][:7])
    obs = b.observe()
    tz = estimate_table_z(obs)
    c_side, H, n = parcel_top(obs.cameras["side"], tz, rect=(630, 487, 810, 580))
    print("table z", round(tz, 4), "side: parcel top centre", c_side.round(4), "height", round(H, 3), "n", n)
    T = T_home.copy()
    T[:2, 3] = c_side
    T_look = wrist_look_pose(b, T, tz + 0.22)
    print("look TCP", T_look[:3, 3].round(3))
    ok, _ = b.servo_to(T_look, 0.01, 0.05, 200, False)
    print("at look pose:", ok)
    obs2 = b.observe()
    w = obs2.cameras["wrist"]
    Image.fromarray(w.rgb).save(OUT + "wrist_view.png")
    c_wrist, H2, n2 = parcel_top(w, tz, near=c_side)
    d = c_wrist - c_side
    print("wrist: parcel top centre", c_wrist.round(4), "height", round(H2, 3), "n", n2)
    print("OFFSET wrist - side (m):", d.round(4))
    json.dump({"side": c_side.tolist(), "wrist": c_wrist.tolist(), "offset": d.tolist(), "table_z": tz},
              open(OUT + "wrist_check.json", "w"))
finally:
    try:
        b.servo_to(T_home, 0.01, 0.05, 200, False)
        b.arm.set_servo_angle(angle=q_home, speed=0.5, mvacc=1.0, is_radian=True, wait=True)
    finally:
        b.close()
