"""articulated_skills, low_object_pick and handle_grasp add-ons: skills for articulated objects, written for
mechanisms and object categories (never for particular tasks or instructions).

  turn_on / turn_off      rotary knob that switches an appliance: grasp the knob's grip ridge from above (ridge found
                          from depth: the top level of the knob's depth region, its long side by a minimum-area
                          rectangle), turn about the knob's vertical axis; counter-clockwise (seen from above) to
                          switch on is tried first; the appliance's own indicator (red-orange area inside the
                          appliance's box, compared with the image before) decides whether it worked, else the other
                          direction is tried.
  open_drawer             pull a drawer out by its handle: the handle is the part of the planner's handle box that
                          sticks out of the front face (face = dominant vertical plane around the handle, from depth);
                          pull direction = the face's outward normal; the handle is gripped from the front and the arm
                          pulls along the normal until the drawer stops.
  close_drawer            push the open drawer back by its handle or front panel (replaces the close_drawer add-on's
                          cavity-based push, which stays as the fallback when no handle is found).
  open_door / close_door  hinged door (microwave, cabinet door): door panel and hinge from depth; swing about the hinge.

A plan may combine these with pick_place ("open the drawer and put the bowl in it"): such a plan runs every call
for that episode, a later call of an articulated skill points at its target again on the current view (the scene
has changed), and numbered_selection is skipped for articulated calls (and for the episode when the plan starts with
one). Each skill reports its own check from sensors as the claim; benchmark success is never visible.
The knob skill reads the robot's own wrist joint angle when the backend exposes it (LIBERO), to choose a wrist
orientation with room to turn; simulator object state is never read.

Two related pick fixes for low and wide objects, registered as their own add-ons:
  low_object_pick   the pick point lands on a part level with the support (the inside of a frying pan): the object's
                    box selects the depth region instead (see install_low_object_pick);
  handle_grasp      a wide, low object with a long narrow end (a pan's handle) is lifted by that handle (see
                    install_handle_grasp).
"""
from __future__ import annotations

import numpy as np

from spar import addons

# ============================================================================================ perception helpers
def _pb(obs, cam="side"):
    from spar.perception.scene import _base_points_image
    c = obs.cameras[cam]
    return c, _base_points_image(c)


def table_z(obs):
    from spar.perception.scene import estimate_table_z
    return estimate_table_z(obs)


def px_point(pb, uv, win=2):
    """median base-frame point of the valid pixels in a small window around uv (camera pixels)"""
    H, W = pb.shape[:2]
    u, v = int(round(uv[0])), int(round(uv[1]))
    for w in (win, win + 2, win + 5):
        p = pb[max(v - w, 0):min(v + w + 1, H), max(u - w, 0):min(u + w + 1, W)].reshape(-1, 3)
        p = p[np.isfinite(p).all(1)]
        if len(p):
            return np.median(p, 0)
    return None


def project(cam, p):
    from spar.geometry import apply_T, invert_T, project as prj
    pc = apply_T(invert_T(cam.T_base_camera), np.asarray(p, float).reshape(-1, 3))
    return prj(pc, cam.rgb_intrinsics)


def box_mask(shape, box, pad=0):
    H, W = shape[:2]
    m = np.zeros((H, W), bool)
    if box is None:
        m[:] = True
        return m
    u0, v0, u1, v1 = [int(round(x)) for x in box]
    m[max(v0 - pad, 0):min(v1 + pad + 1, H), max(u0 - pad, 0):min(u1 + pad + 1, W)] = True
    return m


def lit_fraction(rgb, box, pad=2):
    """share of strongly red-orange pixels (an appliance's 'on' indicator / glowing element) inside a box"""
    m = box_mask(rgb.shape, box, pad)
    r, g, b = [rgb[..., i].astype(int) for i in range(3)]
    lit = (r > 140) & (r - g > 70) & (r - b > 70)
    return float((lit & m).sum()) / max(int(m.sum()), 1), int((lit & m).sum())


# ============================================================================================ motion helpers
def R_down(closing_xy):
    """tool frame pointing straight down with the finger closing axis along closing_xy (base frame)"""
    y = np.array([closing_xy[0], closing_xy[1], 0.0])
    y /= np.linalg.norm(y) + 1e-12
    z = np.array([0.0, 0.0, -1.0])
    return np.stack([np.cross(y, z), y, z], axis=1)


def yaw_of(R):
    """yaw (rad) of the closing axis (tool y) in the base xy plane"""
    return float(np.arctan2(R[1, 1], R[0, 1]))


def T_of(R, p):
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = p
    return M


def servo(robot, p, R, closed, tol=0.01, rtol=0.08, steps=80):
    ok, k = robot.servo_to(T_of(R, p), tol, rtol, steps, closed)
    return ok, k


def go_home(agent=None, robot=None, T_home=None):
    if agent is not None:
        return agent._go_home()
    if robot is not None and T_home is not None:
        p = robot.tcp_T_base()[:3, 3].copy()
        p[2] = max(p[2], T_home[2, 3])
        robot.servo_to(T_of(robot.tcp_T_base()[:3, :3], p), 0.02, 0.5, 60, False)
        return robot.servo_to(T_home, 0.01, 0.1, 120, False)


def wrist_q(robot):
    try:
        return float(robot._s.raw_obs["robot0_joint_pos"][6])
    except Exception:
        return None


# ============================================================================================ knob (turn_on / turn_off)
def knob_geometry(obs, uv, box=None):
    """Rotary knob from depth around the pointed pixel: its above-table region (connected in the image, within 7 cm
    of the pointed point), the grip ridge = the region's top 1.5 cm, the ridge's long / short axes (minimum-area
    rectangle) and centre, the knob's top height. Returns (geo, info)."""
    from scipy import ndimage
    from spar.perception.grounding import min_area_rect_axes
    cam, pb = _pb(obs)
    tz = table_z(obs)
    p0 = px_point(pb, uv)
    info = {"table_z": round(tz, 4)}
    if p0 is None:
        return None, dict(info, error="no depth at the knob point")
    z = np.nan_to_num(pb[..., 2], nan=-9.0)
    xy = np.nan_to_num(pb[..., :2], nan=9.0)
    near = np.linalg.norm(xy - p0[:2], axis=-1) < 0.07
    cand = near & (z > tz + 0.006) & (z < p0[2] + 0.06)
    if box is not None:
        cand &= box_mask(z.shape, box, pad=6)
    lab, n = ndimage.label(cand)
    u, v = int(round(uv[0])), int(round(uv[1]))
    win = lab[max(v - 4, 0):v + 5, max(u - 4, 0):u + 5]
    if n == 0 or win.max() == 0:
        return None, dict(info, error="no above-table region at the knob point")
    vals, cnt = np.unique(win[win > 0], return_counts=True)
    comp = lab == vals[np.argmax(cnt)]
    P = pb[comp]
    P = P[np.isfinite(P).all(1)]
    zmax = float(np.percentile(P[:, 2], 98))
    ridge = P[P[:, 2] > zmax - 0.015]
    if len(ridge) < 8:
        return None, dict(info, error=f"ridge too small ({len(ridge)} px)")
    ax = min_area_rect_axes(ridge[:, :2])
    if ax is None:
        return None, dict(info, error="no ridge axes")
    short, long_ = np.asarray(ax[0], float), np.asarray(ax[1], float)
    a, b = ridge[:, :2] @ long_, ridge[:, :2] @ short
    la = np.percentile(a, 98) - np.percentile(a, 2)
    lb = np.percentile(b, 98) - np.percentile(b, 2)
    c = long_ * (np.percentile(a, 98) + np.percentile(a, 2)) / 2 + short * (np.percentile(b, 98) + np.percentile(b, 2)) / 2
    geo = {"center": c, "long": long_, "short": short, "len_long": float(la), "len_short": float(lb), "top_z": zmax,
           "table_z": tz, "n_comp": int(comp.sum()), "n_ridge": int(len(ridge))}
    return geo, dict(info, **{k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else (round(v, 4) if isinstance(v, float) else v))
                              for k, v in geo.items()})


def run_knob(robot, obs, knob_uv, knob_box, app_box, turn_on, rec, agent=None, T_home=None, max_deg=None):
    """Grasp the knob's ridge from above and turn it; check the appliance's indicator. Returns (claimed, failure)."""
    geo, info = knob_geometry(obs, knob_uv, knob_box)
    rec["knob"] = info
    if geo is None:
        return False, "segmentation_error"
    lit0 = lit_fraction(obs.cameras["side"].rgb, app_box)
    rec["lit_before"] = lit0
    c, short = geo["center"], geo["short"]
    z_grip = max(geo["top_z"] - 0.012, geo["table_z"] + 0.02)
    z_high = geo["top_z"] + 0.10
    # of the two tool frames with this closing axis, take the one that leaves the wrist joint room for the turn
    sgn = 1.0 if turn_on else -1.0                     # counter-clockwise (about +z, seen from above) = on, first try
    yaw_now = yaw_of(robot.tcp_T_base()[:3, :3])
    q7 = wrist_q(robot)
    cands = []
    for s in (short, -short):
        R = R_down(s)
        d = (yaw_of(R) - yaw_now + np.pi) % (2 * np.pi) - np.pi
        cands.append((R, d))
    # wrist joint 7 turns opposite to the tool yaw about +z (Panda, tool pointing down): q7_after ~ q7 - d - sgn*turn
    turn = np.deg2rad(max_deg or (80.0 if turn_on else 130.0))
    def q7_after(d, s):
        return None if q7 is None else q7 - d - s * turn
    best = None
    for R, d in cands:
        qa = q7_after(d, sgn)
        score = abs(d) + (10.0 if qa is not None and abs(qa) > 2.75 else 0.0)
        if best is None or score < best[0]:
            best = (score, R, d)
    R0 = best[1]
    rec["grasp"] = {"center": np.round(c, 4).tolist(), "z_grip": round(z_grip, 4), "yaw_deg": round(np.rad2deg(yaw_of(R0)), 1),
                    "q7": q7, "dyaw_deg": round(np.rad2deg(best[2]), 1)}
    p_hi = np.array([c[0], c[1], z_high])
    p_lo = np.array([c[0], c[1], z_grip])
    robot.actuate_gripper(close=False, steps=5)
    ok1, k1 = servo(robot, p_hi, R0, False, 0.02, 0.15, 100)
    ok2, k2 = servo(robot, p_lo, R0, False, 0.008, 0.08, 60)
    rec["approach"] = {"above_ok": ok1, "down_ok": ok2, "steps": [k1, k2],
                       "err_m": round(float(np.linalg.norm(robot.tcp_T_base()[:3, 3] - p_lo)), 4)}
    robot.actuate_gripper(close=True, steps=15)
    rec["width_closed"] = round(float(robot.gripper_width_m()), 4)

    def turn_by(sign, total, step_deg=15.0, check=True):
        """turn about the vertical axis through the ridge centre in steps; stop when the wrist stops following (end
        stop). Once the indicator shows the wanted state: 'on' turns 20 deg more (margin), 'off' goes on to the end stop
        (off = the knob's rest position)."""
        Rg = robot.tcp_T_base()[:3, :3]
        done, lag, extra = 0.0, [], None
        n = int(np.ceil(np.rad2deg(total) / step_deg)) + 8
        for i in range(1, n + 1):
            th = sign * np.deg2rad(step_deg) * i
            if extra is None and abs(th) > total + 1e-6:
                break
            Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1.0]])
            ok, k = servo(robot, p_lo, Rz @ Rg, True, 0.01, 0.06, 25)
            y_err = abs(((yaw_of(robot.tcp_T_base()[:3, :3]) - yaw_of(Rz @ Rg)) + np.pi) % (2 * np.pi) - np.pi)
            lag.append(round(float(np.rad2deg(y_err)), 1))
            done = th
            if robot.budget_exhausted():
                break
            if y_err > np.deg2rad(12):                 # blocked (end stop) -> stop pushing
                break
            if extra is not None:
                extra -= step_deg
                if extra <= 0:
                    break
                continue
            if check and indicator_done(sign):
                extra = 20.0 if turn_on else 90.0
        return float(np.rad2deg(done)), lag

    def indicator_done(sign):
        o = robot.observe()
        f, n = lit_fraction(o.cameras["side"].rgb, app_box)
        rec.setdefault("lit_trace", []).append(n)
        if turn_on:
            return n > max(30, 3 * lit0[1] + 20)
        return n < max(10, 0.2 * lit0[1])

    tries = []
    for sign in (sgn, -sgn):
        deg, lag = turn_by(sign, turn)
        o = robot.observe()
        lit = lit_fraction(o.cameras["side"].rgb, app_box)
        good = (lit[1] > max(30, 3 * lit0[1] + 20)) if turn_on else (lit[1] < max(10, 0.2 * lit0[1]))
        tries.append({"sign": sign, "turned_deg": deg, "lag_deg": lag, "lit_after": lit, "ok": bool(good)})
        if good or robot.budget_exhausted():
            break
        # wrong way (or no visible change): turn back to the start angle before trying the other way
        turn_by(-sign, abs(np.deg2rad(deg)), check=False)
    rec["turns"] = tries
    robot.actuate_gripper(close=False, steps=8)
    p = robot.tcp_T_base()[:3, 3].copy()
    servo(robot, np.array([p[0], p[1], z_high]), robot.tcp_T_base()[:3, :3], False, 0.02, 0.3, 40)
    go_home(agent, robot, T_home)
    o = robot.observe()
    lit = lit_fraction(o.cameras["side"].rgb, app_box)
    rec["lit_final"] = lit
    ok = (lit[1] > max(30, 3 * lit0[1] + 20)) if turn_on else (lit[1] < max(10, 0.2 * lit0[1]))
    if not ok and any(t["ok"] for t in tries):
        ok = True                                       # indicator seen during the turn (arm may hide it now)
    return (True, None) if ok else (False, "manipulation_pose_error")


# ============================================================================================ handle + face (drawers, doors)
def normals_image(pb):
    """per-pixel surface normals of the back-projected depth image (base frame), NaN where undefined"""
    dx = np.zeros_like(pb); dy = np.zeros_like(pb)
    dx[:, 1:-1] = pb[:, 2:] - pb[:, :-2]
    dy[1:-1, :] = pb[2:, :] - pb[:-2, :]
    n = np.cross(dx, dy)
    nn = np.linalg.norm(n, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        n = n / nn
    return n


def fit_vertical_planes(P, n_planes=3, tol=0.004, iters=300, rng=None):
    """RANSAC lines in the horizontal projection of points on vertical surfaces -> list of (point_xy, normal_xy, inliers)"""
    rng = rng or np.random.default_rng(0)
    out, rest = [], P[:, :2].copy()
    for _ in range(n_planes):
        if len(rest) < 30:
            break
        best = None
        for _ in range(iters):
            i, j = rng.integers(0, len(rest), 2)
            d = rest[j] - rest[i]
            L = np.linalg.norm(d)
            if L < 0.02:
                continue
            nrm = np.array([-d[1], d[0]]) / L
            dist = np.abs((rest - rest[i]) @ nrm)
            k = int((dist < tol).sum())
            if best is None or k > best[0]:
                best = (k, rest[i].copy(), nrm)
        if best is None or best[0] < 25:
            break
        k, p0, nrm = best
        inl = np.abs((rest - p0) @ nrm) < tol
        Q = rest[inl]                                         # refit by PCA
        c = Q.mean(0)
        w, V = np.linalg.eigh(np.cov((Q - c).T))
        nrm = V[:, 0]
        out.append((c, nrm, int(inl.sum())))
        rest = rest[~inl]
    return out


def handle_geometry(obs, uv, box=None, max_r=0.15, search_r=0.10, search_box=None, prefer="nearest"):
    """Handle on a vertical front face (drawer / door) from depth around the pointed pixel.
    face = the dominant vertical plane near the point that has points sticking out 1-7 cm on the camera side inside
    the handle box; handle = those points; outward normal n (horizontal, towards the camera side); bar axis by PCA.
    Returns (geo, info)."""
    cam, pb = _pb(obs)
    tz = table_z(obs)
    p0 = px_point(pb, uv)
    info = {"table_z": round(tz, 4)}
    if p0 is None:
        return None, dict(info, error="no depth at the handle point")
    valid = np.isfinite(pb).all(-1)
    P_all = np.where(valid[..., None], pb, 9.0)
    sbox = box_mask(pb.shape, search_box, pad=4) if search_box is not None else np.zeros(pb.shape[:2], bool)
    near = valid & ((np.linalg.norm(P_all - p0, axis=-1) < max_r) | sbox) & (P_all[..., 2] > tz + 0.01)
    nrm = normals_image(pb)
    vert = near & (np.abs(np.nan_to_num(nrm[..., 2], nan=1.0)) < 0.3)
    if vert.sum() < 40:
        return None, dict(info, error="too few vertical-surface points near the handle point")
    planes = fit_vertical_planes(pb[vert], n_planes=6 if search_box is not None else 5)
    cam_xy = cam.T_base_camera[:2, 3]
    from scipy import ndimage
    cands, info["handle_comps"] = [], []
    for c, nv, k in planes:
        nv = nv if (cam_xy - c) @ nv > 0 else -nv                     # outward = towards the camera
        d = (P_all[..., :2] - c) @ nv
        Hm = valid & (d > 0.008) & (d < 0.07) & (P_all[..., 2] > tz + 0.008) & \
            ((np.linalg.norm(P_all - p0, axis=-1) < search_r) | sbox)
        lab, nl = ndimage.label(Hm)
        bar_h = np.array([-nv[1], nv[0]])
        for l in range(1, nl + 1):
            m0 = lab == l
            if m0.sum() < 6:
                continue
            zs = np.sort(P_all[m0][:, 2])
            cuts = zs[1:][np.diff(zs) > 0.012]                         # stacked handles: split at height gaps
            edges = [-np.inf] + list(cuts) + [np.inf]
            for a_, b_ in zip(edges[:-1], edges[1:]):
                m = m0 & (P_all[..., 2] >= a_) & (P_all[..., 2] < b_)
                if m.sum() < 6:
                    continue
                Q = P_all[m]
                e_b = float(np.ptp(Q[:, :2] @ bar_h)); e_z = float(np.ptp(Q[:, 2])); e_n = float(np.ptp(d[m]))
                d_out = float(np.percentile(d[m], 97))
                like = e_n <= 0.05 and min(e_b, e_z) <= 0.045 and 0.03 <= max(e_b, e_z) <= 0.3 and 0.012 <= d_out <= 0.065
                dist = float(np.min(np.linalg.norm(Q - p0, axis=1)))
                cands.append({"c": c, "n": nv, "inliers": k, "mask": m, "d": d, "like": like, "dist": dist,
                              "out": float(c @ nv)})
                info["handle_comps"].append({"n": np.round(nv, 3).tolist(), "px": int(m.sum()), "dist_p0": round(dist, 4),
                                             "handle_like": like, "ext_bar_z_n": [round(e_b, 3), round(e_z, 3), round(e_n, 3)],
                                             "d_out": round(d_out, 4)})
    info["planes"] = [{"c": np.round(c, 3).tolist(), "n": np.round(nv, 3).tolist(), "inliers": k} for c, nv, k in planes]
    ok = [x for x in cands if x["like"]]
    if not ok:
        return None, dict(info, error="no handle-like protrusion from a vertical face near the point")
    if prefer == "outmost":
        # the drawer that sticks out: among handles on faces facing the same way as the majority, the farthest out
        ref = max(ok, key=lambda x: sum(abs(x["n"] @ y["n"]) > 0.97 for y in ok))["n"]
        same = [x for x in ok if abs(x["n"] @ ref) > 0.97]
        sg = lambda x: x["out"] * (1 if x["n"] @ ref > 0 else -1)
        top = max(sg(x) for x in same)
        f = min([x for x in same if sg(x) > top - 0.02], key=lambda x: x["dist"])   # outmost face, then nearest
        info["prefer"] = "outmost"
    else:
        f = min(ok, key=lambda x: (round(x["dist"], 2), -x["inliers"]))
    H, d, nv, c = f["mask"], f["d"], f["n"], f["c"]
    Ph, dh = pb[H], d[H]
    ctr = Ph.mean(0)
    w, V = np.linalg.eigh(np.cov((Ph - ctr).T))
    ax = V[:, 2]
    vertical_bar = abs(ax[2]) > 0.7
    if vertical_bar:
        bar = np.array([0.0, 0.0, 1.0])
    else:
        bar = np.array([-nv[1], nv[0], 0.0])
    s = (Ph - ctr) @ bar
    lo, hi = np.percentile(s, 5), np.percentile(s, 95)
    d_out, d_in = float(np.percentile(dh, 97)), float(np.percentile(dh, 5))
    d_c = (d_out + d_in) / 2 if d_out - d_in > 0.006 else d_out - 0.007
    z_c = float((np.percentile(Ph[:, 2], 5) + np.percentile(Ph[:, 2], 95)) / 2) if not vertical_bar else float(ctr[2])
    mid_along = ctr + bar * (lo + hi) / 2
    grasp = np.array([mid_along[0], mid_along[1], z_c])
    off = ((grasp[:2] - c) @ nv)
    grasp[:2] = grasp[:2] + nv * (d_c - off)                          # put the grasp at the bar's centre depth
    geo = {"grasp": grasp, "n": np.array([nv[0], nv[1], 0.0]), "bar": bar, "vertical_bar": bool(vertical_bar),
           "face_c": c, "d_out": d_out, "d_in": d_in, "len": float(hi - lo), "z_c": z_c, "n_pts": int(H.sum()),
           "table_z": tz, "p0": p0}
    info.update({k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else (round(v, 4) if isinstance(v, float) else v))
                 for k, v in geo.items()})
    return geo, info


def frame_from(a, c):
    """tool frame with approach a (tool z) and closing axis c (tool y)"""
    z = np.asarray(a, float); z = z / np.linalg.norm(z)
    y = np.asarray(c, float); y = y - z * (y @ z); y = y / np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


def rot_deg(Ra, Rb):
    from scipy.spatial.transform import Rotation
    return float(np.rad2deg(Rotation.from_matrix(Ra @ Rb.T).magnitude()))


def set_width(robot, w, max_steps=30):
    """open fully, then close step by step until the finger gap is about w"""
    robot.actuate_gripper(close=False, steps=8)
    for _ in range(max_steps):
        if robot.gripper_width_m() <= w:
            break
        robot.actuate_gripper(close=True, steps=1)
    return robot.gripper_width_m()


def front_grasp(robot, geo, rec, tilt_deg=0.0):
    """Grip a handle from the front: approach along -n (tilted down by tilt_deg), closing axis across the bar.
    Moves: up to a safe height, over the pre-grasp point, turn the wrist there, down, in, close. Returns (ok, R)."""
    n, bar, g = geo["n"], geo["bar"], geo["grasp"]
    t = np.deg2rad(tilt_deg)
    a = np.array([-n[0] * np.cos(t), -n[1] * np.cos(t), -np.sin(t)])
    c0 = np.cross(a, bar)
    R_now = robot.tcp_T_base()[:3, :3]
    Rs = sorted([frame_from(a, c0), frame_from(a, -c0)], key=lambda R: rot_deg(R, R_now))
    tcp = g - a * 0.006
    pre = tcp - a * 0.12
    p_now = robot.tcp_T_base()[:3, 3]
    safe_z = max(p_now[2], pre[2] + 0.05, geo["z_c"] + 0.08)
    mid = np.array([pre[0], pre[1], safe_z])
    rec["front_grasp"] = {"tcp": np.round(tcp, 4).tolist(), "pre": np.round(pre, 4).tolist(), "tilt_deg": tilt_deg, "tries": []}
    robot.actuate_gripper(close=False, steps=4)
    servo(robot, np.array([p_now[0], p_now[1], safe_z]), R_now, False, 0.02, 0.3, 40)
    servo(robot, mid, R_now, False, 0.02, 0.3, 80)
    for R in Rs:
        ok_r, k_r = servo(robot, mid, R, False, 0.02, 0.1, 45)
        err = rot_deg(R, robot.tcp_T_base()[:3, :3])
        tr = {"rot_ok": ok_r, "rot_steps": k_r, "rot_err_deg": round(err, 1)}
        rec["front_grasp"]["tries"].append(tr)
        if err > 12:
            continue
        ok_p, k_p = servo(robot, pre, R, False, 0.01, 0.08, 80)
        wid = 0.035 if geo["vertical_bar"] else 0.045
        set_width(robot, wid)
        ok_i, k_i = servo(robot, tcp, R, False, 0.006, 0.08, 70)
        e_in = float(np.linalg.norm(robot.tcp_T_base()[:3, 3] - tcp))
        robot.actuate_gripper(close=True, steps=15)
        w = float(robot.gripper_width_m())
        tr.update(pre_ok=ok_p, in_ok=ok_i, in_err_m=round(e_in, 4), width=round(w, 4))
        if w > 0.006 and e_in < 0.02:
            return True, R
        # missed: back off along +n, open, and try the other wrist frame
        robot.actuate_gripper(close=False, steps=8)
        servo(robot, pre, R, False, 0.02, 0.2, 40)
        servo(robot, mid, R, False, 0.02, 0.3, 40)
        if robot.budget_exhausted():
            break
    return False, None


def run_open_drawer(robot, obs, uv, box, rec, agent=None, T_home=None, pull_max=0.20):
    """Open a drawer by its handle: front grasp, pull along the face normal until it stops, release, back off."""
    geo, info = handle_geometry(obs, uv, box)
    rec["handle"] = info
    if geo is None:
        return False, "segmentation_error"
    ok, R = front_grasp(robot, geo, rec)
    if not ok:
        robot.actuate_gripper(close=False, steps=6)
        go_home(agent, robot, T_home)
        return False, "grasp_failure"
    n = geo["n"]
    p_start = robot.tcp_T_base()[:3, 3].copy()
    prog, slipped = [], False
    for i in range(1, int(np.ceil(pull_max / 0.03)) + 1):
        tgt = p_start + n * min(0.03 * i, pull_max)
        servo(robot, tgt, R, True, 0.008, 0.1, 22)
        prog.append(round(float((robot.tcp_T_base()[:3, 3] - p_start) @ n), 3))
        if robot.gripper_width_m() < 0.004:
            slipped = True
            break
        if robot.budget_exhausted():
            break
        lag = min(0.03 * i, pull_max) - prog[-1]
        if (lag > 0.015 and prog[-1] >= 0.15) or (len(prog) >= 2 and prog[-1] - prog[-2] < 0.006):
            break                                              # the drawer reached its end stop
    rec["pull"] = {"progress_m": prog, "slipped": slipped, "width_end": round(float(robot.gripper_width_m()), 4)}
    pulled = prog[-1] if prog else 0.0
    robot.actuate_gripper(close=False, steps=8)
    p = robot.tcp_T_base()[:3, 3]
    servo(robot, p + n * 0.06, R, False, 0.02, 0.2, 30)
    p = robot.tcp_T_base()[:3, 3]
    servo(robot, np.array([p[0], p[1], p[2] + 0.08]), R, False, 0.02, 0.3, 30)
    go_home(agent, robot, T_home)
    ok = pulled >= 0.10                                        # a slip at the end stop after >= 10 cm still opened it
    rec["claimed_open_m"] = pulled
    return (True, None) if ok else (False, "manipulation_pose_error")


def run_close_drawer_handle(robot, obs, uv, box, rec, agent=None, T_home=None, push_max=0.22, tilt_deg=35.0, search_box=None):
    """Close an open drawer by pushing its handle (or front panel) back along the face normal with the closed
    gripper (fingers down, closing axis along the face so the hand stays clear of the cabinet), until it stops."""
    geo, info = handle_geometry(obs, uv, box, search_box=search_box, search_r=0.15, prefer="outmost")
    rec["handle"] = info
    if geo is None:
        return False, "segmentation_error"
    n, bar = geo["n"], geo["bar"]
    g = geo["grasp"]
    tz = geo["table_z"]
    z_push = max(geo["z_c"], tz + 0.016)
    outer = g[:2] + n[:2] * (geo["d_out"] - (geo["d_out"] + geo["d_in"]) / 2)
    start = np.array([outer[0] + n[0] * 0.05, outer[1] + n[1] * 0.05, z_push])
    # tool tilted so the fingertips lead towards the face and the wrist stays out (the wrist would hit the
    # cabinet's top edge when pushing a low drawer home with a vertical tool)
    t = np.deg2rad(tilt_deg)
    a = np.array([-n[0] * np.sin(t), -n[1] * np.sin(t), -np.cos(t)])
    cax = bar if not geo["vertical_bar"] else np.array([-n[1], n[0], 0.0])
    Rn = robot.tcp_T_base()[:3, :3]
    R = min([frame_from(a, cax), frame_from(a, -cax)], key=lambda M: rot_deg(M, Rn))
    # the cabinet face behind the open drawer, if seen: a parallel vertical plane further in
    cam, pb = _pb(obs)
    behind = None
    for pl in rec["handle"].get("planes", []):
        nv, c = np.asarray(pl["n"], float), np.asarray(pl["c"], float)
        if abs(nv @ n[:2]) > 0.97:
            off = float((c - geo["face_c"]) @ n[:2])
            if -0.25 < off < -0.03:
                behind = off if behind is None else max(behind, off)
    push = min(push_max, (-behind + 0.015) if behind is not None else push_max)
    rec["close_push"] = {"start": np.round(start, 4).tolist(), "z_push": round(z_push, 4), "face_behind_m": behind,
                         "push_m": round(push, 3)}
    robot.actuate_gripper(close=True, steps=6)
    p_now = robot.tcp_T_base()[:3, 3]
    z_hi = max(z_push + 0.12, geo["z_c"] + 0.12)
    servo(robot, np.array([p_now[0], p_now[1], max(p_now[2], z_hi)]), robot.tcp_T_base()[:3, :3], True, 0.02, 0.3, 40)
    servo(robot, np.array([start[0], start[1], z_hi]), R, True, 0.02, 0.1, 80)
    ok_d, k_d = servo(robot, start, R, True, 0.01, 0.08, 60)
    rec["close_push"]["down_err_m"] = round(float(np.linalg.norm(robot.tcp_T_base()[:3, 3] - start)), 4)
    prog = []
    for i in range(1, int(np.ceil((push + 0.05) / 0.03)) + 1):
        tgt = start - n * min(0.03 * i, push + 0.05)
        servo(robot, tgt, R, True, 0.008, 0.1, 22)
        prog.append(round(float((start - robot.tcp_T_base()[:3, 3]) @ n), 3))
        if robot.budget_exhausted():
            break
        if len(prog) >= 3 and prog[-1] - prog[-3] < 0.006 and prog[-1] > 0.06:
            break                                          # stalled against the closed drawer
    rec["close_push"]["progress_m"] = prog
    p = robot.tcp_T_base()[:3, 3]
    servo(robot, p + n * 0.02, R, True, 0.02, 0.3, 15)
    p = robot.tcp_T_base()[:3, 3]
    servo(robot, np.array([p[0], p[1], z_hi]), R, True, 0.02, 0.3, 40)
    go_home(agent, robot, T_home)
    moved = (prog[-1] - 0.05) if prog else 0.0                 # 5 cm of free travel before the handle
    rec["close_push"]["moved_handle_m"] = round(moved, 3)
    ok = moved >= (0.8 * (-behind) if behind is not None else 0.08)
    return (True, None) if ok else (False, "manipulation_pose_error")


# ============================================================================================ hinged doors
def door_geometry(obs, uv, door_box, app_box, handle_xy=None, plane=None):
    """Hinged door from depth: the door panel = the dominant vertical plane among the points of the door's box (the
    appliance's box when the door's own box is missing); its horizontal extent [s0, s1] along the plane and top height;
    hinge = the panel end nearer the appliance body (body = above-table points of the appliance box off the door plane),
    or, when a handle position is known, the end farther from the handle. Returns (geo, info)."""
    cam, pb = _pb(obs)
    tz = table_z(obs)
    valid = np.isfinite(pb).all(-1)
    P_all = np.where(valid[..., None], pb, 9.0)
    box = door_box or app_box
    m_box = box_mask(pb.shape, box, pad=3) & valid & (P_all[..., 2] > tz + 0.02)
    if door_box is None and uv is not None:          # no own box for the door: also look around the pointed pixel
        m_box |= box_mask(pb.shape, [uv[0] - 45, uv[1] - 45, uv[0] + 45, uv[1] + 45]) & valid & (P_all[..., 2] > tz + 0.02)
    nrm = normals_image(pb)
    vert = m_box & (np.abs(np.nan_to_num(nrm[..., 2], nan=1.0)) < 0.3)
    info = {"table_z": round(tz, 4), "n_vert": int(vert.sum())}
    if vert.sum() < 40:
        return None, dict(info, error="too few vertical points in the door box")
    planes = fit_vertical_planes(pb[vert], n_planes=4, tol=0.006)
    if not planes:
        return None, dict(info, error="no vertical plane in the door box")
    p0 = px_point(pb, uv) if uv is not None else None
    # the door plane: the given one (the handle's face), else the biggest plane, unless the pointed pixel lies on another
    c, nv, k = planes[0]
    if plane is not None:
        c, nv, k = np.asarray(plane[0], float), np.asarray(plane[1], float), -1
    elif p0 is not None:
        for cc, nn, kk in planes:
            if abs((p0[:2] - cc) @ nn) < 0.012 and kk >= 40:
                c, nv, k = cc, nn, kk
                break
    u = np.array([-nv[1], nv[0]])
    on = m_box & (np.abs((P_all[..., :2] - c) @ nv) < 0.008)
    Q = P_all[on]
    sv = (Q[:, :2] - c) @ u
    # the panel = the contiguous run of plane points (gaps < 2 cm) containing the pointed pixel (else the longest run)
    ss = np.sort(sv)
    cuts = np.where(np.diff(ss) > 0.02)[0]
    runs = np.split(ss, cuts + 1)
    sp = float((p0[:2] - c) @ u) if p0 is not None else None
    run = None
    if sp is not None:
        run = next((r for r in runs if r[0] - 0.02 <= sp <= r[-1] + 0.02 and len(r) >= 20), None)
    if run is None:
        run = max(runs, key=len)
    keep = (sv >= run[0]) & (sv <= run[-1])
    Q, sv = Q[keep], sv[keep]
    s0, s1 = float(np.percentile(sv, 1)), float(np.percentile(sv, 99))
    z_hi = float(np.percentile(Q[:, 2], 98))
    z_lo = float(np.percentile(Q[:, 2], 2))
    e0, e1 = c + u * s0, c + u * s1
    am = box_mask(pb.shape, app_box, pad=3) & valid & (P_all[..., 2] > tz + 0.02) & \
        (np.abs((P_all[..., :2] - c) @ nv) > 0.02) if app_box is not None else None
    body = np.median(P_all[am][:, :2], 0) if am is not None and am.sum() > 30 else None
    if handle_xy is not None:
        hinge_is_0 = np.linalg.norm(e0 - handle_xy[:2]) > np.linalg.norm(e1 - handle_xy[:2])
    elif body is not None:
        hinge_is_0 = np.linalg.norm(e0 - body) < np.linalg.norm(e1 - body)
    else:
        return None, dict(info, error="cannot tell the hinge side")
    h, f = (e0, e1) if hinge_is_0 else (e1, e0)
    ud = (f - h) / (np.linalg.norm(f - h) + 1e-9)
    if plane is not None:                     # the pivot sits behind the outer face, near the inner face at the hinge end
        h = h - np.asarray(nv, float) * HINGE_DEPTH_M + ud * 0.005
    geo = {"hinge": h, "free": f, "u": ud, "n": nv, "length": float(np.linalg.norm(f - h)), "z_hi": z_hi, "z_lo": z_lo,
           "body": body, "table_z": tz, "n_door_px": int(on.sum())}
    info.update({kk: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else (round(v, 4) if isinstance(v, float) else v))
                 for kk, v in geo.items()})
    info["planes"] = [{"c": np.round(a, 3).tolist(), "n": np.round(b, 3).tolist(), "inliers": kk} for a, b, kk in planes]
    return geo, info


HINGE_DEPTH_M = 0.02


def _rz(th):
    return np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])


def run_close_door(robot, obs, uv, door_box, app_box, rec, agent=None, T_home=None, max_deg=135.0):
    """Swing an open hinged door shut: push its outer face near the top with the closed gripper along the arc about
    the hinge, towards the appliance body, until the door stops (shut)."""
    geo, info = door_geometry(obs, uv, door_box, app_box)
    rec["door"] = info
    if geo is None:
        return False, "segmentation_error"
    if geo["body"] is None:
        return False, "segmentation_error"
    h, u, L = geo["hinge"], geo["u"], geo["length"]
    if L < 0.08:
        return False, "segmentation_error"
    b = geo["body"] - h
    sgn = 1.0 if (u[0] * b[1] - u[1] * b[0]) > 0 else -1.0       # turning towards the body side shuts the door
    perp = np.array([-u[1], u[0]]) * sgn                           # direction the door face moves
    r_p = 0.72 * L
    z_push = geo["z_hi"] - 0.015
    z_hi = geo["z_hi"] + 0.10
    off0, off1 = 0.06, 0.018

    def pose(phi, off):
        v = _rz(sgn * phi) @ (u * r_p - perp * off)
        uu = _rz(sgn * phi) @ u
        return np.array([h[0] + v[0], h[1] + v[1], z_push]), R_down(uu)
    p_start, R0 = pose(0.0, off0)
    rec["close_door"] = {"sense": sgn, "r_push": round(r_p, 3), "z_push": round(z_push, 3), "start": np.round(p_start, 3).tolist()}
    robot.actuate_gripper(close=True, steps=6)
    p_now = robot.tcp_T_base()[:3, 3]
    servo(robot, np.array([p_now[0], p_now[1], max(p_now[2], z_hi)]), robot.tcp_T_base()[:3, :3], True, 0.02, 0.3, 40)
    servo(robot, np.array([p_start[0], p_start[1], z_hi]), R0, True, 0.02, 0.1, 80)
    servo(robot, p_start, R0, True, 0.01, 0.08, 60)
    p1, _ = pose(0.0, off1)
    servo(robot, p1, R0, True, 0.008, 0.08, 30)
    swept, lags = 0.0, []
    for i in range(1, int(max_deg / 6) + 1):
        phi = np.deg2rad(6.0 * i)
        tgt, Rt = pose(phi, off1)
        servo(robot, tgt, Rt, True, 0.01, 0.1, 18)
        lag = float(np.linalg.norm(robot.tcp_T_base()[:2, 3] - tgt[:2]))
        lags.append(round(lag, 3))
        swept = 6.0 * i
        if robot.budget_exhausted():
            break
        if lag > 0.03:
            break                                                # the door is shut against the body
    # last few degrees: a short straight push along the door's direction of motion (absorbs hinge-estimate errors)
    if not robot.budget_exhausted():
        Rc = robot.tcp_T_base()[:3, :3]
        th = np.deg2rad(swept)
        mv = _rz(sgn * th) @ perp
        p = robot.tcp_T_base()[:3, 3]
        servo(robot, np.array([p[0] + mv[0] * 0.05, p[1] + mv[1] * 0.05, p[2]]), Rc, True, 0.01, 0.2, 25)
    rec["close_door"].update(swept_deg=swept, lag_m=lags)
    p = robot.tcp_T_base()[:3, 3]
    servo(robot, np.array([p[0], p[1], z_hi]), robot.tcp_T_base()[:3, :3], True, 0.02, 0.3, 40)
    go_home(agent, robot, T_home)
    o = robot.observe()
    geo2, info2 = door_geometry(o, uv, door_box, app_box)
    rec["door_after"] = {k: info2.get(k) for k in ("u", "hinge", "length", "error")}
    shut = swept >= 30.0 and (geo2 is None or abs(geo2["u"] @ u) < 0.5 or geo2["length"] < 0.6 * L)
    return (True, None) if shut else (False, "manipulation_pose_error")


def run_open_door(robot, obs, uv, box, door_box, app_box, rec, agent=None, T_home=None, max_deg=110.0):
    """Swing a hinged door open by its handle: front grasp of the handle, then the gripper follows the circle about
    the hinge away from the appliance body (wrist turning with the door) until the door stops or the arm's reach
    ends; release."""
    from spar.perception.grounding import reach_margin
    hg, hinfo = handle_geometry(obs, uv, box)
    rec["handle"] = hinfo
    if hg is None:
        return False, "segmentation_error"
    geo, info = door_geometry(obs, uv, door_box or app_box, app_box, handle_xy=hg["grasp"], plane=(hg["face_c"], hg["n"][:2]))
    rec["door"] = info
    if geo is None:
        return False, "segmentation_error"
    h = geo["hinge"]
    ok, R = front_grasp(robot, hg, rec)
    if not ok:
        robot.actuate_gripper(close=False, steps=6)
        go_home(agent, robot, T_home)
        return False, "grasp_failure"
    p0 = robot.tcp_T_base()[:3, 3].copy()
    v0 = p0[:2] - h
    n_out = hg["n"][:2]
    sgn = 1.0 if (v0[0] * n_out[1] - v0[1] * n_out[0]) > 0 else -1.0   # the handle moves outwards first
    reach = dict(agent.cfg.robot.reach) if agent is not None and agent.cfg.robot.reach else None
    swept, lags = 0.0, []
    for i in range(1, int(max_deg / 6) + 1):
        phi = sgn * np.deg2rad(6.0 * i)
        v = _rz(phi) @ v0
        tgt = np.array([h[0] + v[0], h[1] + v[1], p0[2]])
        Rz = np.eye(3); Rz[:2, :2] = _rz(phi)
        Rt = Rz @ R
        if reach is not None and reach_margin(tgt, Rt[:, 2], reach) < -0.03:
            rec["open_door_stop"] = "reach"
            break
        servo(robot, tgt, Rt, True, 0.01, 0.1, 18)
        lag = float(np.linalg.norm(robot.tcp_T_base()[:2, 3] - tgt[:2]))
        lags.append(round(lag, 3))
        swept = 6.0 * i
        if robot.gripper_width_m() < 0.004 or lag > 0.03 or robot.budget_exhausted():
            break
    rec["open_door"] = {"sense": sgn, "radius": round(float(np.linalg.norm(v0)), 3), "swept_deg": swept, "lag_m": lags}
    robot.actuate_gripper(close=False, steps=8)
    p = robot.tcp_T_base()[:3, 3]
    servo(robot, p + np.r_[robot.tcp_T_base()[:2, 2] * -0.06, 0.0], robot.tcp_T_base()[:3, :3], False, 0.02, 0.3, 30)
    go_home(agent, robot, T_home)
    return (True, None) if swept >= 72.0 else (False, "manipulation_pose_error")


# ============================================================================================ low objects (pans)
def _long_handle(obs, mask):
    """A long narrow end of a wide, low object's region (the handle of a frying pan / pot): along
    the region's major axis (PCA in the table plane), the run of 1-cm slices from one end that are < 5 cm wide; a
    handle if that run is >= 8 cm long and the rest is wider than 9 cm. Returns (handle mask or None, info)."""
    cam, pb = _pb(obs)
    m = mask & np.isfinite(pb).all(-1)
    Q = pb[m]
    if len(Q) < 40:
        return None, {"handle": "too few points"}
    xy = Q[:, :2] - Q[:, :2].mean(0)
    w_, V = np.linalg.eigh(np.cov(xy.T))
    a, b = V[:, 1], V[:, 0]
    t, w = xy @ a, xy @ b
    lo, hi = t.min(), t.max()
    edges = np.arange(lo, hi + 0.01, 0.01)
    widths = []
    for e0 in edges:
        sel = (t >= e0) & (t < e0 + 0.01)
        widths.append(float(np.percentile(w[sel], 98) - np.percentile(w[sel], 2)) if sel.sum() >= 3 else np.nan)
    widths = np.array(widths)
    best = None
    for side in (1, -1):
        seq = widths if side == 1 else widths[::-1]
        L = 0
        for x in seq:
            if np.isfinite(x) and x < 0.05:
                L += 1
            elif np.isfinite(x):
                break
        body = np.nanmax(seq[L:]) if L < len(seq) else 0.0
        if L >= 8 and body > 0.09 and (best is None or L > best[1]):
            best = (side, L, body)
    if best is None:
        return None, {"handle": "no long narrow end", "len_m": round(float(hi - lo), 3)}
    side, L, body = best
    cut = lo + 0.01 * L if side == 1 else hi - 0.01 * L
    tt = np.full(pb.shape[:2], np.nan)
    tt[m] = t
    hm = m & ((tt <= cut) if side == 1 else (tt >= cut))
    return hm, {"handle": "found", "handle_len_m": round(0.01 * L, 3), "body_width_m": round(float(body), 3),
                "px": int(hm.sum())}


def install_handle_grasp():
    """handle_grasp -- an object wider than the gripper whose depth region has a long narrow end (frying pan,
    saucepan) is lifted by that handle (centre grasp across it) rather than pinched at the rim; tried first, the
    usual grasp is kept when no such handle is found or the handle grasp is not feasible."""
    from spar.perception.grounding import GeometricGrounder
    from spar.types import GeometryType, GroundingStatus
    prev = GeometricGrounder.ground

    def ground(self, req, obs):
        res = prev(self, req, obs)
        if req.geometry_type != GeometryType.GRASP_POSE or getattr(self, "_addon_in_handle", False):
            return res
        try:
            cam_id = res.camera_id or "side"
            if cam_id != "side":
                return res
            mask, info = self.segment(req, cam_id, obs)
            if mask is None:
                return res
            hm, hinfo = _long_handle(obs, mask)
            res.evidence_refs["handle_grasp"] = str(hinfo)[:200]
            if hm is None:
                return res
            extra = req.skill_requirements.extra
            s0 = extra.get("grasp_strategy")
            old = self.segment
            self.segment = lambda r, c, o: (hm, dict(info, handle_px=int(hm.sum())))
            self._addon_in_handle = True
            extra["grasp_strategy"] = "top_down_center"
            try:
                res2 = prev(self, req, obs)
            finally:
                self.segment = old
                self._addon_in_handle = False
                extra["grasp_strategy"] = s0
            if res2.status == GroundingStatus.OK:
                res2.evidence_refs["handle_grasp"] = "handle grasp: " + str(hinfo)[:200]
                res2.quality_features["handle_grasp"] = 1.0
                return res2
            res.evidence_refs["handle_grasp"] = "handle grasp not feasible: " + str(res2.message)[:150]
        except Exception as e:
            res.evidence_refs["handle_grasp_error"] = repr(e)
        return res
    addons.patch(GeometricGrounder, "ground", ground)


def install_low_object_pick():
    """low_object_pick -- the pick point lands on a part of the object that is level with the support (the inside of a
    frying pan: its bottom is < 1 cm above the table), so SPAR's point segmentation finds no above-support region and the
    episode ends before moving. Then the object's own box picks the depth region instead: the above-support component
    with the most pixels inside the box (the pan's rim and handle), uncut. Only fires on that failure."""
    from spar.agent.targets import PromptLocator
    from spar.perception.scene import _depth_components, estimate_table_z
    from scipy import ndimage
    prev = PromptLocator.locate

    def locate(self, slot, query, obs, camera="side"):
        mask, info = prev(self, slot, query, obs, camera)
        try:
            if mask is not None or slot != "pick" or camera != "side" or "above-support" not in str(info.get("error", "")):
                return mask, info
            bb = getattr(query, "bbox_hint_px", None)
            if not bb:
                return mask, info
            tz = estimate_table_z(obs)
            lab, above, _ = _depth_components(obs.cameras["side"], tz, 0.01, 0.015)
            inb = box_mask(lab.shape, bb, pad=2)
            ids, cnt = np.unique(lab[inb & (lab > 0)], return_counts=True)
            if len(ids) == 0:
                return mask, info
            comp = lab == ids[np.argmax(cnt)]
            if (comp & inb).sum() < 0.5 * comp.sum():
                return mask, dict(info, low_object_pick="largest component mostly outside the box")
            m = ndimage.binary_dilation(comp, iterations=1) & above
            out = {"component_px": int(m.sum()), "table_z_m": tz, "low_object_pick": f"box component ({int(cnt.max())} px in box)"}
            return m, out
        except Exception as e:
            return mask, dict(info, low_object_pick_error=repr(e))
    addons.patch(PromptLocator, "locate", locate)


# ============================================================================================ SPAR integration
DOCS = {
    "open_drawer": {"slots": {"pick": "the HANDLE of the drawer to open: an object entry whose point_px is on that "
                                      "drawer's handle bar and whose bbox_px tightly covers the handle",
                              "place": "the cabinet / dresser the drawer belongs to (use the handle's id if it is not listed)"},
                    "use_when": "the instruction asks to open or pull out a drawer: the robot grips the drawer's handle "
                                "from the front and pulls the drawer straight out until it stops. Give grasp_point_px on "
                                "the handle. For 'open the drawer and put X in it' give two calls in order: open_drawer, "
                                "then pick_place (X into the drawer). grasp_strategy, approach and placement are ignored."},
    "close_drawer": {"slots": {"pick": "the open drawer to close: an object entry whose bbox_px covers the drawer that "
                                       "sticks out of the cabinet",
                               "place": "the cabinet the drawer belongs to (use the drawer's id if the cabinet is not listed)"},
                     "use_when": "the instruction asks to close, shut or push in a drawer: the robot pushes the open "
                                 "drawer back into its cabinet with the closed gripper. Give grasp_point_px on the open "
                                 "drawer's handle (where the gripper pushes). For 'put X in the drawer and close it' give "
                                 "two calls in order: pick_place (X into the drawer), then close_drawer. grasp_strategy, "
                                 "approach and placement are ignored."},
    "turn_on": {"slots": {"pick": "the rotary knob / dial that switches the appliance: point_px on the knob, bbox_px "
                                  "tightly around the knob",
                          "place": "the appliance the knob switches (e.g. the stove or cooktop)"},
                "use_when": "the instruction asks to turn on / switch on an appliance that has a control knob: the robot "
                            "grips the knob from above and turns it until the appliance shows it is on. Give "
                            "grasp_point_px on the knob. For 'turn it on and then ...' give the calls in order. "
                            "grasp_strategy, approach and placement are ignored."},
    "open_door": {"slots": {"pick": "the HANDLE of the hinged door to open (microwave door, cabinet door): point_px on the "
                                    "handle, bbox_px tightly around the handle",
                            "place": "the appliance / cabinet the door belongs to, bbox_px around its whole body"},
                  "use_when": "the instruction asks to open a hinged door (microwave, oven, cabinet door): the robot grips the "
                              "handle from the front and swings the door open about its hinge. Give grasp_point_px on the "
                              "handle. grasp_strategy, approach and placement are ignored."},
    "close_door": {"slots": {"pick": "the open hinged door: an object entry whose point_px is on the door panel and whose "
                                     "bbox_px tightly covers the door panel",
                             "place": "the appliance / cabinet the door belongs to, bbox_px around its whole body"},
                   "use_when": "the instruction asks to close or shut a hinged door (microwave, oven, cabinet door): the "
                               "robot pushes the open door shut along its swing with the closed gripper. grasp_strategy, "
                               "approach and placement are ignored."},
    "turn_off": {"slots": {"pick": "the rotary knob / dial that switches the appliance: point_px on the knob, bbox_px "
                                   "tightly around the knob",
                           "place": "the appliance the knob switches (e.g. the stove or cooktop)"},
                 "use_when": "the instruction asks to turn off / switch off an appliance that has a control knob: the "
                             "robot grips the knob from above and turns it back until the appliance shows it is off. "
                             "Give grasp_point_px on the knob. grasp_strategy, approach and placement are ignored."},
}
ART_SKILLS = ("open_drawer", "close_drawer", "turn_on", "turn_off", "open_door", "close_door")


def _target(q, call, slot="pick", small_px=40, pad=12):
    """2D target of a call: (point, small box). Point = grasp_point_px if given, else the slot object's point; box =
    the object's own box when it is small (a handle / knob), else a +-pad px box around the point."""
    o = q.get(call.semantic_targets.get(slot))
    uv = call.grasp_point_px or (o.point_hint_px if o is not None else None)
    if uv is None and o is not None and o.bbox_hint_px:
        b = o.bbox_hint_px
        uv = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]
    box = None
    if o is not None and o.bbox_hint_px:
        b = o.bbox_hint_px
        if b[2] - b[0] <= small_px and b[3] - b[1] <= small_px and b[0] - 3 <= uv[0] <= b[2] + 3 and b[1] - 3 <= uv[1] <= b[3] + 3:
            box = list(b)
    if box is None and uv is not None:
        box = [uv[0] - pad, uv[1] - pad, uv[0] + pad, uv[1] + pad]
    return uv, box


def _retarget(agent, call, q, obs, task_id, instruction, tr, rec):
    """a later step of a multi-step plan: the scene has changed since the plan's image (a drawer moved), so the
    planner points at this step's target again on the current view (same prompt); returns (call, q) to use"""
    import copy
    with addons.episode_scope():
        p2 = agent.planner.plan(task_id, instruction, obs)
    agent._add_usage(tr, p2.usage or {"agent_calls": 1})
    cs = [c for c in p2.ordered_skill_calls if getattr(c, "addon_skill", None) == call.addon_skill]
    if not cs:
        rec["retarget"] = "no call of this skill in the new plan"
        return call, q
    c2 = cs[0]
    q2 = dict(q)
    by2 = {o.object_id: o for o in p2.object_queries}
    for slot in ("pick", "place"):
        o = by2.get(c2.semantic_targets.get(slot))
        if o is not None:
            q2[call.semantic_targets.get(slot)] = o
    nc = copy.copy(call)
    nc.grasp_point_px = c2.grasp_point_px
    rec["retarget"] = {"pick": c2.semantic_targets.get("pick"), "grasp_point_px": c2.grasp_point_px}
    return nc, q2


def run_art_call(agent, call, q, obs, tr, k=0, task_id="", instruction=""):
    """execute one articulated-skill call of the plan; returns (claimed, failure)"""
    name = call.addon_skill
    rec = {"skill": name, "pick": call.semantic_targets.get("pick"), "place": call.semantic_targets.get("place"), "step": k}
    tr.setdefault("articulated", []).append(rec)
    robot = agent.robot
    call0, q0 = call, q
    if k > 0:
        try:
            from spar.planning import VLMPlanner
            if isinstance(agent.planner, VLMPlanner):
                call, q = _retarget(agent, call, q, obs, task_id, instruction, tr, rec)
        except Exception as e:
            rec["retarget_error"] = repr(e)
    uv, box = _target(q, call)
    rec["target_px"], rec["target_box"] = uv, box
    if uv is None:
        rec["error"] = "no 2D target"
        return False, "segmentation_error"
    if name in ("turn_on", "turn_off"):
        po = q.get(call.semantic_targets.get("place"))
        app_box = list(po.bbox_hint_px) if po is not None and po.bbox_hint_px and \
            call.semantic_targets.get("place") != call.semantic_targets.get("pick") else [uv[0] - 70, uv[1] - 40, uv[0] + 70, uv[1] + 70]
        rec["appliance_box"] = app_box
        return run_knob(robot, obs, uv, box, app_box, name == "turn_on", rec, agent=agent)
    if name == "open_drawer":
        if rec.get("retarget") and isinstance(rec["retarget"], dict):
            g_, i_ = handle_geometry(obs, uv, box)
            if g_ is None:
                uv0, box0 = _target(q0, call0)
                rec["retarget_fallback"] = {"reason": i_.get("error"), "target_px": uv0}
                uv, box = uv0, box0
        return run_open_drawer(robot, obs, uv, box, rec, agent=agent)
    if name in ("open_door", "close_door"):
        po = q.get(call.semantic_targets.get("place"))
        pk = q.get(call.semantic_targets.get("pick"))
        app_box = list(po.bbox_hint_px) if po is not None and po.bbox_hint_px else None
        rec["appliance_box"] = app_box
        if name == "close_door":
            door_box = list(pk.bbox_hint_px) if pk is not None and pk.bbox_hint_px and pk is not po else None
            return run_close_door(robot, obs, uv, door_box, app_box, rec, agent=agent)
        return run_open_door(robot, obs, uv, box, None, app_box, rec, agent=agent)
    if name == "close_drawer":
        bs = [q[i].bbox_hint_px for i in (call.semantic_targets.get("pick"), call.semantic_targets.get("place"))
              if i in q and q[i].bbox_hint_px]
        sb = [min(b[0] for b in bs) - 10, min(b[1] for b in bs) - 10, max(b[2] for b in bs) + 10, max(b[3] for b in bs) + 10] if bs else None
        claimed, fail = run_close_drawer_handle(robot, obs, uv, box, rec, agent=agent, search_box=sb)
        if claimed or rec.get("handle", {}).get("error") is None:
            return claimed, fail
        # no handle found at the point: the cavity-based close (close_drawer add-on) with the drawer's own box
        try:
            from spar.addons.more_skills import run_close_drawer
            rec["fallback"] = "cavity-based close_drawer"
            return run_close_drawer(agent, call, q, obs, tr)
        except Exception as e:
            rec["fallback_error"] = repr(e)
            return False, "segmentation_error"
    return False, "unsupported"



def install():
    """articulated_skills: the six skills above in the skill library, the plan schema and SparAgent's execution."""
    import spar.agent.core as C
    import spar.planning.vlm as V
    from spar.addons import numbered_marks as NM
    names = list(ART_SKILLS)
    docs = addons.keep(V.SKILLS_DOC)
    enum = addons.keep(V.PLAN_SCHEMA["properties"]["skill_calls"]["items"]["properties"]["skill_name"]["enum"])
    for k in names:
        docs[k] = DOCS[k]
        if k not in enum:
            enum.append(k)
    prev_pfj = V.plan_from_json

    def plan_from_json(task_id, instruction, data, width, height, agent_id, model, usage):
        try:  # a call may name a cabinet / appliance that is not listed
            ids = {o.get("object_id") for o in data.get("objects", []) or []}
            for cc in data.get("skill_calls", []) or []:
                if cc.get("skill_name") in names:
                    if cc.get("place") not in ids and cc.get("pick") in ids:
                        cc["place"] = cc["pick"]
                    elif cc.get("pick") not in ids and cc.get("place") in ids:
                        cc["pick"] = cc["place"]
        except Exception:
            pass
        plan = prev_pfj(task_id, instruction, data, width, height, agent_id, model, usage)
        try:
            calls = plan.ordered_skill_calls
            # the calls keep the order of the answer's skill_calls (the close_drawer add-on may append / drop a close)
            for c in calls:
                nm = c.skill_name if c.skill_name in names else None
                if getattr(c, "addon_close", False):
                    nm = "close_drawer"
                if nm:
                    c.addon_skill = nm
                    c.skill_name = "pick_place"  # SparAgent.run only lets pick_place through; marked
                    c.relation_constraints = list(c.relation_constraints) + [f"addon:{nm}"]
            if calls and any(getattr(c, "addon_skill", None) for c in calls) and plan.status != "ok":
                plan.status = "ok"  # the planner said 'unsupported' but planned the new skill
            if len(calls) > 1 and any(getattr(c, "addon_skill", None) for c in calls):
                addons.override("multi_step", True)  # this episode only
            if calls and getattr(calls[0], "addon_skill", None):
                addons.override("numbered_selection", False)
            usage["articulated_calls"] = [getattr(c, "addon_skill", None) for c in calls]
        except Exception as e:
            usage["articulated_error"] = repr(e)
        return plan

    addons.patch(V, "plan_from_json", plan_from_json)
    prev_choose = NM.choose_pick

    def choose_pick(planner, obs, instruction, call, q, tr, hint=None, key="numbered_selection"):
        if getattr(call, "addon_skill", None):
            tr[key] = {"status": "skipped for an articulated skill"}
            return None
        return prev_choose(planner, obs, instruction, call, q, tr, hint=hint, key=key)

    addons.patch(NM, "choose_pick", choose_pick)
    prev_run, prev_call = C.SparAgent.run, C.SparAgent._run_call

    def run(self, *a, **k):
        with addons.episode_scope():
            return prev_run(self, *a, **k)

    def _run_call(self, call, k, q, plan, obs, prompts, task_id, instruction, tr):
        if getattr(call, "addon_skill", None):
            try:
                return run_art_call(self, call, q, obs, tr, k=k, task_id=task_id, instruction=instruction)
            except Exception:
                import traceback
                tr.setdefault("articulated_errors", []).append(traceback.format_exc()[-1500:])
                return False, "manipulation_pose_error"
        return prev_call(self, call, k, q, plan, obs, prompts, task_id, instruction, tr)

    addons.patch(C.SparAgent, "run", run)
    addons.patch(C.SparAgent, "_run_call", _run_call)
