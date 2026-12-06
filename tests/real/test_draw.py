"""spar_real.draw without an arm: contact felt in a slow descent from joint-torque changes, the touched plane, the
house's lines, and the drawing moves."""
from pathlib import Path

import numpy as np
import pytest

from spar_real import draw

WATCH = [3, 1, 2]                                   # J4, J2, J3: what a vertical tip force turns on the X5
PUSH = np.array([0.0, -3.0, 2.0, 10.0, 0.0, 0.0, 0.0])  # counts per N at the tip (J4 the most, as measured)
STIFF_N_PER_MM = 4.0                                 # felt tip on a board


class Clock:
    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        return self.t

    def sleep(self, s):
        self.t += s


class SimArm:
    """A pen coming down at `speed` once a line is started, meeting a surface at TCP z `surface`; the joint torques
    drift like the X5's in a slow descent (2026-12-05: the 1-2 s change had a standard deviation of 7 counts
    on J2, 1.5 on J3, 4.5 on J4)."""

    def __init__(self, clock, surface, start=(0.33, 0.0, -0.14), seed=3, stop_delay_s=0.05):
        self.clock, self.surface, self.rng = clock, surface, np.random.default_rng(seed)
        self.T = np.eye(4)
        self.T[:3, :3] = np.diag([1.0, -1.0, -1.0])
        self.T[:3, 3] = start
        self.target, self.v, self.t_start, self.t_stop = None, 0.0, None, None
        self.stop_delay_s = stop_delay_s
        self.drift = np.zeros(7)
        self.moves, self.min_z = [], start[2]

    # backend
    def tcp_T_base(self):
        self._advance()
        return self.T.copy()

    def servo_to(self, T, *a):
        self.T = np.asarray(T, float).copy()
        self.moves.append(self.T[:3, 3].copy())
        self.min_z = min(self.min_z, self.T[2, 3])
        return True, 1

    # line
    def start(self, T, speed_mm_s):
        self.target, self.v, self.t_start, self.t_stop = np.asarray(T, float), speed_mm_s / 1000, self.clock.t, None
        self.z0 = self.T[2, 3]

    def stop(self):
        if self.t_stop is None and self.target is not None:
            self.t_stop = self.clock.t + self.stop_delay_s

    def arrived(self):
        self._advance()
        return self.target is None

    def wait_still(self):
        self._advance()
        self.target = None

    def _advance(self):
        if self.target is None:
            return
        t = self.clock.t if self.t_stop is None else min(self.clock.t, self.t_stop)
        z = max(self.target[2, 3], self.z0 - self.v * (t - self.t_start))
        self.T[2, 3] = z
        self.min_z = min(self.min_z, z)
        if z <= self.target[2, 3] + 1e-9 or (self.t_stop is not None and self.clock.t >= self.t_stop):
            self.target = None

    # torques
    def read(self):
        self.clock.t += 0.009
        self._advance()
        self.drift += self.rng.normal(0, [0.3, 1.0, 0.25, 0.6, 1.5, 1.2, 0.6])
        self.drift *= 0.97
        force = STIFF_N_PER_MM * max(0.0, 1000 * (self.surface - self.T[2, 3]))
        return np.array([30, 140, 50, 250, 8, 16, 21.0]) + self.drift + self.rng.normal(0, 1.0, 7) + force * PUSH


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(draw, "time", c)
    return c


def pen_on(clock, surface, **kw):
    arm = SimArm(clock, surface, **kw)
    return draw.Pen(arm, arm.read, line=arm, joints=WATCH, say=lambda s: None), arm


def real_descent():
    """The X5 coming down 20 mm at 3 mm/s in free air (2026-12-05, pen held, drawing pose): t, TCP z, 7 torques."""
    d = np.load(Path(__file__).parent / "data" / "x5_descent_free_air.npz")
    return d["t"].astype(float), d["z"], d["tau"].astype(float)


def replay(t, z, tau):
    w = draw.ContactWatch(WATCH)
    for i in range(len(t)):
        if w.add(t[i], z[i], tau[i]):
            return w, i
    return w, None


def test_real_free_air_descent_is_not_contact():
    w, hit = replay(*real_descent())
    assert hit is None
    assert w.limit[0] < 25                                       # J4 stays sensitive: under 2.5 N at 10 counts/N


def test_one_side_joint_alone_is_not_contact():
    """2026-12-05: J2 drifted past its limit in free air while J4, the joint the force turns most, stayed still."""
    t, z, tau = real_descent()
    bump = np.where(t > 5.0, np.clip((t - 5.0) * 200, 0, 45), 0.0)
    w, hit = replay(t, z, tau + bump[:, None] * np.array([0, 1.0, 0, 0, 0, 0, 0]))
    assert hit is None


@pytest.mark.parametrize("when_s", [4.0, 5.0, 6.0])
@pytest.mark.parametrize("stiff_n_per_mm", [1.0, 2.0, 4.0])
def test_contact_on_real_noise_is_felt_at_a_steady_force(stiff_n_per_mm, when_s):
    """The touch is felt at about the same force wherever the joints' free-air ripple is: a soft surface is felt
    deeper, at the same force."""
    t, z, tau = real_descent()
    surface = z[np.searchsorted(t, when_s)]
    force = stiff_n_per_mm * np.clip(1000 * (surface - z), 0, None)
    w, hit = replay(t, z, tau + force[:, None] * PUSH)
    assert hit is not None
    assert 0.5 < force[hit] < 6.0                                 # the real touches: no harm to the marker


def test_free_air_descent_is_not_contact(clock):
    pen, arm = pen_on(clock, surface=-0.30)
    res = pen.touch(0.33, 0.0, -0.140, 0.030)
    assert not res["found"]
    assert res["stop_z"] == pytest.approx(-0.170)
    assert arm.T[2, 3] == pytest.approx(-0.170 + draw.BACKOFF_M)


def test_contact_stops_soon_and_finds_where_it_began(clock):
    pen, arm = pen_on(clock, surface=-0.1583)
    res = pen.touch(0.33, 0.0, -0.140, 0.030)
    assert res["found"]
    assert arm.min_z > -0.1583 - 0.0015                           # pressed less than 1.5 mm (6 N)
    assert -0.1583 - 0.0012 < res["detect_z"] < -0.1583
    assert res["tcp_z"] == pytest.approx(res["detect_z"] + draw.INK_ABOVE_FELT_M)
    assert arm.T[2, 3] == pytest.approx(res["stop_z"] + draw.BACKOFF_M)


def test_contact_while_learning_still_stops(clock):
    pen, arm = pen_on(clock, surface=-0.1425)                      # 2.5 mm below the start: inside the first seconds
    res = pen.touch(0.33, 0.0, -0.140, 0.030)
    assert res["found"] and arm.min_z > -0.1425 - 0.004


def test_needs_the_joints_to_watch(clock):
    arm = SimArm(clock, -0.2)
    with pytest.raises(RuntimeError, match="joints"):
        draw.Pen(arm, arm.read, line=arm).touch(0.33, 0.0, -0.14, 0.02)


def test_vertical_force_joints_from_the_jacobian():
    # a planar arm in z: joint 0 turns about z (no z motion), joints 1 and 2 pitch, joint 3 rolls the tool
    def fk(q):
        a, b = q[1], q[1] + q[2]
        return np.array([0.3 * np.cos(np.radians(a)) + 0.2 * np.cos(np.radians(b)), 0.0,
                         0.3 * np.sin(np.radians(a)) + 0.2 * np.sin(np.radians(b)) + 0.001 * q[3]])
    assert draw.vertical_force_joints(fk, [0.0, 10.0, 30.0, 0.0]) == [1, 2]   # the shoulder turns more


def test_tilted_tool_is_refused(clock):
    from scipy.spatial.transform import Rotation
    arm = SimArm(clock, -0.17)
    arm.T[:3, :3] = Rotation.from_euler("x", 10, degrees=True).as_matrix() @ arm.T[:3, :3]
    with pytest.raises(RuntimeError, match="tilted"):
        draw.Pen(arm, arm.read, line=arm, joints=WATCH)


def test_plane_through_touches():
    pts = [(0.3, 0.0, -0.17), (0.4, 0.0, -0.171), (0.35, 0.05, -0.1705)]
    p = draw.fit_surface(pts)
    for x, y, z in pts:
        assert draw.surface_z(p, x, y) == pytest.approx(z, abs=1e-9)
    assert draw.fit_surface(pts[:1]).tolist() == [-0.17, 0.0, 0.0]


def test_house_upright_toward_the_robot():
    lines = draw.house((0.33, 0.0), 0.08, "-x")
    allp = np.vstack(lines)
    assert np.allclose((allp.min(0) + allp.max(0)) / 2, [0.33, 0.0])
    walls, roof = lines[0], lines[1]
    assert roof[1][0] < walls[:, 0].min()                      # the roof's top is toward the robot (-x)
    assert np.allclose(roof[0], roof[-1])                       # the roof is closed
    assert np.ptp(walls[:, 1]) == pytest.approx(0.08)            # walls 8 cm wide
    for u, v in draw.UP.items():                                # the roof's top lies the `up` way from the walls
        w, r = draw.house((0.3, 0.1), 0.06, u)[:2]
        assert (r[1] - w.mean(0)) @ np.array(v) > 0.03
    corners = draw.house_touch_points(lines)
    assert len(corners) == 3 and corners[2] == tuple(roof[1])


def test_draw_presses_into_the_plane_and_lifts_between_lines(clock):
    pen, arm = pen_on(clock, surface=-0.17)
    lines = draw.house((0.33, 0.0), 0.08)
    pen.draw(lines, [(0.25, -0.1, -0.17), (0.4, 0.0, -0.17), (0.25, 0.1, -0.17)], 0.0005)
    zs = np.array([m[2] for m in arm.moves])
    assert zs.min() == pytest.approx(-0.1705)
    assert np.isclose(zs, -0.1705).sum() == sum(len(line) for line in lines)
    assert arm.T[2, 3] > -0.17 + draw.LIFT_M


def test_spread_touch_points_span_the_drawing():
    lines = [np.array([[0.0, 0.0], [0.1, 0.0], [0.1, 0.01]]), np.array([[0.05, 0.08], [0.05, 0.02]])]
    pts = draw.spread_touch_points(lines)
    verts = {tuple(v) for line in lines for v in line}
    assert len(set(pts)) == 3 and set(pts) <= verts               # on the drawing's own lines
    a, b, c = (np.array(p) for p in pts)
    assert abs(np.cross(b - a, c - a)) / 2 >= 0.9 * 0.004          # near the largest triangle, (0, 0) (0.1, 0) (0.05, 0.08)


def test_surface_follows_the_touches_near_each_point():
    flat = [(0.3, -0.1, -0.15), (0.4, -0.1, -0.15), (0.3, 0.1, -0.15), (0.4, 0.1, -0.15)]
    assert draw.surface_z_at(flat, 0.35, 0.0) == pytest.approx(-0.15)
    tilted = [(x, y, -0.15 + 0.02 * x) for x, y, _ in flat]
    assert draw.surface_z_at(tilted, 0.5, 0.0) == pytest.approx(-0.15 + 0.01)   # a plane carries on outside
    # bent like the X5's height error: near a touch the surface follows it, not the plane through all of them
    bent = flat + [(0.35, 0.0, -0.153)]
    assert draw.surface_z_at(bent, 0.35, 0.0) == pytest.approx(-0.153, abs=0.0006)
    assert draw.surface_z_at(bent, 0.4, 0.1) == pytest.approx(-0.15, abs=0.0006)


def test_touches_add_up_and_replace_close_ones(tmp_path):
    f = tmp_path / "surface.json"
    t = lambda x, y, z: {"found": True, "xy": [x, y], "tcp_z": z}
    draw.save_surface(f, [t(0.3, 0.0, -0.15), t(0.4, 0.0, -0.151)], np.eye(3))
    doc = draw.save_surface(f, [t(0.305, 0.0, -0.152), {"found": False, "xy": [0.5, 0.0]}], np.eye(3))
    assert sorted(map(tuple, doc["points"])) == [(0.305, 0.0, -0.152), (0.4, 0.0, -0.151)]
    doc = draw.save_surface(f, [t(0.2, 0.1, -0.149)], np.eye(3), fresh=True)
    assert doc["points"] == [[0.2, 0.1, -0.149]]


def test_touches_in_another_posture_do_not_add_up(tmp_path):
    """The arm's own height error differs between postures: touches from another one are dropped."""
    f = tmp_path / "surface.json"
    t = lambda x, y, z: {"found": True, "xy": [x, y], "tcp_z": z}
    draw.save_surface(f, [t(0.3, 0.0, -0.15)], np.eye(3), posture=(15.5, (0, 0, 0, 0)))
    doc = draw.save_surface(f, [t(0.4, 0.0, -0.152)], np.eye(3), posture=(60.0, [0, 0, 0, 1]))
    assert doc["points"] == [[0.4, 0.0, -0.152]] and doc["posture"] == [60.0, [0, 0, 0, 1]]
    doc = draw.save_surface(f, [t(0.3, 0.05, -0.151)], np.eye(3), posture=(60, (0, 0, 0, 1)))
    assert len(doc["points"]) == 2


def test_check_lists_points_out_of_reach(clock):
    pen, arm = pen_on(clock, surface=-0.17)
    arm.unreachable = lambda T: "J4 past its limit" if T[0, 3] < 0.27 else None
    lines = [np.array([[0.26, 0.0], [0.30, 0.0]])]
    bad = pen.check(lines, [(0.3, 0.0, -0.17)], 0.0)
    assert [(x, why) for x, y, z, why in bad] == [(0.26, "J4 past its limit")] * 2   # drawn and lifted
    assert arm.moves == []


def test_cubist_face_is_centred_and_sized():
    lines = draw.cubist_face((0.322, -0.005), 0.105)
    A = np.vstack(lines)
    assert np.allclose((A.min(0) + A.max(0)) / 2, [0.322, -0.005])
    assert np.ptp(A, 0).max() == pytest.approx(0.105)
    assert len(lines) == 11
