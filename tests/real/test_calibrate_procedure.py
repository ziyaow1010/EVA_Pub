"""The whole calibration procedure on a simulated cell: a fake arm that carries a camera rendering the printed
board, and a fixed camera rendering the same board. The cell's true camera poses and depth biases are known."""
import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from spar import SparConfig
from spar.backends.realsense import RGBDCapture
from spar.backends.xarm import CameraMount, XArmBackend, pose_to_T_mm
from spar.geometry import invert_T, make_T
from spar.types import CameraIntrinsics
from spar_real import calibrate, cell, handeye
from spar_real.board import MarkerBoard

from fakes import FakeArm
from test_calibration import render

cv2 = pytest.importorskip("cv2")

BOARD = MarkerBoard()
K_W = CameraIntrinsics(fx=923.3, fy=923.7, cx=649.6, cy=373.2, width=1280, height=720)
K_S = CameraIntrinsics(fx=908.7, fy=908.9, cx=636.8, cy=382.1, width=1280, height=720)
PRIOR_XYZ, PRIOR_RPY = [0.067, -0.031, 0.022], [0.0, 0.0, 1.59]
X_TRUE = make_T(Rotation.from_euler("xyz", [0.015, -0.02, 1.59 + 0.025]).as_matrix(), [0.070, -0.028, 0.026])
W_TRUE = make_T(Rotation.from_euler("xyz", [np.pi, 0.0, 1.45]).as_matrix(), [0.30, -0.02, -0.008])  # flat on the table
SIDE_TRUE = make_T(Rotation.from_euler("xyz", [np.radians(-116.6), 0, np.radians(92)]).as_matrix(), [1.02, 0.19, 0.42])
BIAS = {"wrist": 0.003, "side": -0.005}


class BoardCamera:
    """Renders the board lying at W_TRUE as seen from a camera whose base pose is given by `pose()`."""

    def __init__(self, name, K, pose, board=BOARD):
        self.serial, self.K, self.pose, self.name, self.board = f"fake-{name}", K, pose, name, board

    def start(self):
        return self

    def stop(self):
        pass

    @property
    def intrinsics_native(self):
        return self.K

    def _T_cam_board(self):
        return invert_T(self.pose()) @ W_TRUE

    def capture_rgb(self):
        return render(self.board, self._T_cam_board(), self.K)

    def capture_native(self):
        T = self._T_cam_board()
        n, p0 = T[:3, 2], T[:3, 3]
        vv, uu = np.mgrid[0:self.K.height, 0:self.K.width]
        rays = np.stack([(uu - self.K.cx) / self.K.fx, (vv - self.K.cy) / self.K.fy, np.ones(uu.shape)], -1)
        depth = ((n @ p0) / (rays @ n) + BIAS[self.name]).astype(np.float32)  # the table plane, read with a bias
        valid = (depth > 0.1) & (depth < 3.0)
        rgb = self.capture_rgb()
        return RGBDCapture(rgb_native=rgb, K_native=self.K, rgb=rgb, depth_m=depth, valid=valid, K=self.K)

    capture = capture_native


def make_cfg(tmp_path):
    return SparConfig.from_dict({"real": {
        "arm": {"ip": "0.0.0.0", "settle_s": 0.0},
        "cameras": {"side": {"serial": "fake-side", "mount": "base"},
                    "wrist": {"serial": "fake-wrist", "mount": "flange", "prior_xyz_m": PRIOR_XYZ,
                              "prior_rpy_rad": PRIOR_RPY}},
        "calibration_file": str(tmp_path / "cal.yaml")}})


def simulated_cell(cfg, start_pose_mm, printed=BOARD):
    arm = FakeArm(pose=start_pose_mm)
    wrist = BoardCamera("wrist", K_W, lambda: pose_to_T_mm(arm.pose) @ X_TRUE, printed)
    side = BoardCamera("side", K_S, lambda: SIDE_TRUE, printed)
    prior = cell.prior_T(cell.real_section(cfg)["cameras"]["wrist"])
    mounts = {"side": CameraMount(side, "base", np.eye(4)), "wrist": CameraMount(wrist, "flange", prior)}
    return XArmBackend(arm, mounts, cell.arm_params(cfg), cfg.robot.workspace_bounds_m), arm


def err(T, T_ref):
    return (1000 * np.linalg.norm(T[:3, 3] - T_ref[:3, 3]),
            np.degrees(Rotation.from_matrix(T[:3, :3].T @ T_ref[:3, :3]).magnitude()))


def test_procedure_recovers_both_cameras_and_their_depth_bias(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path)
    # the operator has brought the wrist camera roughly above the board, 40 cm up
    start = (350.0, 80.0, 420.0, np.pi, 0.0, 0.1)
    backend, arm = simulated_cell(cfg, start)
    monkeypatch.setattr(calibrate, "build_backend", lambda cfg, calibrated=False: (backend, None))
    said, asked = [], []
    doc = calibrate.run_calibration(cfg, BOARD, lambda q: asked.append(q) or True, say=said.append)

    assert len(asked) == 1 and "emergency stop" in asked[0]
    X, side = doc["cameras"]["wrist"], doc["cameras"]["side"]
    dx, rx = err(np.asarray(X["T_parent_camera"]), X_TRUE)
    ds, rs = err(np.asarray(side["T_parent_camera"]), SIDE_TRUE)
    assert X["stats"]["views"] >= 10 and X["stats"]["rms_px"] < 0.5, X["stats"]
    assert dx < 1.5 and rx < 0.15, (dx, rx)
    assert ds < 6.0 and rs < 0.4, (ds, rs)
    assert X["depth_bias_m"] == pytest.approx(BIAS["wrist"], abs=5e-4)
    assert side["depth_bias_m"] == pytest.approx(BIAS["side"], abs=1.5e-3)
    assert doc["table"]["tilt_deg"] < 0.5 and abs(doc["table"]["z_m"] - W_TRUE[2, 3]) < 0.003
    assert np.allclose(doc["board"]["centre_base_m"], (W_TRUE @ np.r_[BOARD.centre, 1])[:3], atol=0.0015)
    assert np.allclose(arm.pose[:3], start[:3], atol=1e-6)  # back where it started
    assert not [m for m in said if m.startswith("WARNING")], said
    # every commanded pose kept the fingertips well above the board and looked at it
    moves = [c for c in arm.calls if c[0] == "set_position"]
    assert len(moves) >= 11 and all(c[1][2] / 1000 - 0.172 * 0.85 > W_TRUE[2, 3] + 0.12 for c in moves)

    # the file is what the runtime loads: poses, serials and the depth bias reach the backend's mounts
    cal = cell.load_calibration(cfg.real["calibration_file"])
    assert cal["calibration_id"] == doc["calibration_id"] and cal["cameras"]["wrist"]["parent"] == "flange"
    assert np.allclose(cal["cameras"]["side"]["T_parent_camera"], side["T_parent_camera"], atol=1e-6)
    assert cell.depth_bias_of(cal["cameras"]["side"]) == pytest.approx(side["depth_bias_m"])


def test_procedure_refuses_to_move_when_the_board_is_not_in_view(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path)
    backend, arm = simulated_cell(cfg, (650.0, -350.0, 420.0, np.pi, 0.0, 0.0))  # looking at bare table
    monkeypatch.setattr(calibrate, "build_backend", lambda cfg, calibrated=False: (backend, None))
    with pytest.raises(RuntimeError, match="wrist camera sees 0"):
        calibrate.run_calibration(cfg, BOARD, lambda q: True, say=lambda m: None)
    assert not [c for c in arm.calls if c[0] in ("set_position", "motion_enable")]


def test_procedure_does_not_move_without_the_operators_yes(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path)
    backend, arm = simulated_cell(cfg, (350.0, 80.0, 420.0, np.pi, 0.0, 0.1))
    monkeypatch.setattr(calibrate, "build_backend", lambda cfg, calibrated=False: (backend, None))
    with pytest.raises(RuntimeError, match="cancelled"):
        calibrate.run_calibration(cfg, BOARD, lambda q: False, say=lambda m: None)
    assert not [c for c in arm.calls if c[0] in ("set_position", "motion_enable")]


def test_a_wrongly_scaled_print_is_caught_before_moving(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path)
    backend, arm = simulated_cell(cfg, (350.0, 80.0, 420.0, np.pi, 0.0, 0.1))
    monkeypatch.setattr(calibrate, "build_backend", lambda cfg, calibrated=False: (backend, None))
    with pytest.raises(RuntimeError, match="--marker-mm"):  # the sheet on the table is 80 mm; the model says 72
        calibrate.run_calibration(cfg, BOARD.scaled(0.072), lambda q: True, say=lambda m: None)
    assert not [c for c in arm.calls if c[0] == "set_position"]


def make_side_only_cfg(tmp_path, prior=X_TRUE, reference=None):
    rpy = Rotation.from_matrix(prior[:3, :3]).as_euler("xyz").tolist()
    real = {"arm": {"ip": "0.0.0.0", "settle_s": 0.0},
            "cameras": {"side": {"serial": "fake-side", "mount": "base"},
                        "wrist": {"serial": "fake-wrist", "mount": "flange", "prior_xyz_m": prior[:3, 3].tolist(),
                                  "prior_rpy_rad": rpy}},
            "calibration_file": str(tmp_path / "cal.yaml")}
    if reference:
        real["board_reference"] = str(reference)
    return SparConfig.from_dict({"real": real})


def test_side_only_places_the_fixed_camera_from_one_board_view_without_moving(tmp_path, monkeypatch):
    cfg = make_side_only_cfg(tmp_path)  # the config holds the measured wrist camera pose; no calibration file yet
    backend, arm = simulated_cell(cfg, (350.0, 80.0, 420.0, np.pi, 0.0, 0.1))
    monkeypatch.setattr(calibrate, "build_backend", lambda cfg, calibrated=False: (backend, None))
    said = []
    doc = calibrate.run_fixed_camera(cfg, BOARD, say=said.append)

    side, wrist = doc["cameras"]["side"], doc["cameras"]["wrist"]
    ds, rs = err(np.asarray(side["T_parent_camera"]), SIDE_TRUE)
    assert ds < 6.0 and rs < 0.4, (ds, rs)
    assert side["depth_bias_m"] == pytest.approx(BIAS["side"], abs=1.5e-3)
    assert np.allclose(wrist["T_parent_camera"], X_TRUE, atol=1e-6) and "cell config" in wrist["stats"]["method"]
    assert abs(doc["table"]["z_m"] - W_TRUE[2, 3]) < 0.003 and doc["board"]["tilt_deg"] < 0.5
    assert not [c for c in arm.calls if c[0] in ("set_position", "set_servo_angle", "motion_enable")]
    assert not [m for m in said if m.startswith("WARNING")], said
    cal = cell.load_calibration(cfg.real["calibration_file"])
    assert np.allclose(cal["cameras"]["side"]["T_parent_camera"], side["T_parent_camera"], atol=1e-6)


def test_side_only_keeps_the_wrist_camera_of_the_calibration_file_and_the_old_file(tmp_path, monkeypatch):
    cfg = make_side_only_cfg(tmp_path, prior=make_T(np.eye(3), [0.0, 0.0, 0.05]))  # a stale prior in the config
    old = cell.save_calibration(cfg.real["calibration_file"], {
        "wrist": {"serial": "fake-wrist", "parent": "flange", "T_parent_camera": X_TRUE, "depth_bias_m": 0.0,
                  "stats": {"method": "board, 15 views"}},
        "side": {"serial": "fake-side", "parent": "base", "T_parent_camera": np.eye(4), "depth_bias_m": 0.0}})
    backend, arm = simulated_cell(cfg, (350.0, 80.0, 420.0, np.pi, 0.0, 0.1))
    monkeypatch.setattr(calibrate, "build_backend", lambda cfg, calibrated=False: (backend, None))
    doc = calibrate.run_fixed_camera(cfg, BOARD, say=lambda m: None)

    assert np.allclose(doc["cameras"]["wrist"]["T_parent_camera"], X_TRUE, atol=1e-6)
    assert doc["cameras"]["wrist"]["stats"]["method"] == "board, 15 views"
    ds, rs = err(np.asarray(doc["cameras"]["side"]["T_parent_camera"]), SIDE_TRUE)
    assert ds < 6.0 and rs < 0.4, (ds, rs)
    backup = tmp_path / f"cal_{old['calibration_id']}.yaml"
    assert backup.exists() and cell.load_calibration(backup)["calibration_id"] == old["calibration_id"]


def test_side_only_refuses_when_the_kept_wrist_pose_does_not_fit(tmp_path, monkeypatch):
    bent = X_TRUE @ make_T(Rotation.from_euler("x", np.radians(9)).as_matrix(), [0, 0, 0])  # bracket knocked
    cfg = make_side_only_cfg(tmp_path, prior=bent)
    backend, arm = simulated_cell(cfg, (350.0, 80.0, 420.0, np.pi, 0.0, 0.1))
    monkeypatch.setattr(calibrate, "build_backend", lambda cfg, calibrated=False: (backend, None))
    with pytest.raises(RuntimeError, match="tilted"):
        calibrate.run_fixed_camera(cfg, BOARD, say=lambda m: None)
    assert not (tmp_path / "cal.yaml").exists()



def _synthetic_view(scale_xy, T_cam_board, K):
    """Corner pixels of a sheet printed at (x, y) scales and a depth image of its plane, seen by an ideal camera."""
    det = {}
    for i in range(BOARD.cols * BOARD.rows):
        c = BOARD.marker_corners(i) * np.r_[scale_xy, 1.0]
        det[i] = handeye.project_points(T_cam_board, c, K)
    n, p0 = T_cam_board[:3, 2], T_cam_board[:3, 3]
    vv, uu = np.mgrid[0:K.height, 0:K.width]
    rays = np.stack([(uu - K.cx) / K.fx, (vv - K.cy) / K.fy, np.ones(uu.shape)], -1)
    depth = ((n @ p0) / (rays @ n)).astype(np.float32)
    cap = RGBDCapture(rgb_native=None, K_native=K, rgb=None, depth_m=depth, valid=depth > 0.1, K=K)
    return det, cap


def test_the_printed_size_is_measured_without_a_ruler():
    T = make_T(Rotation.from_euler("xyz", [np.pi + 0.08, -0.05, 0.3]).as_matrix(), [-0.12, -0.09, 0.40])
    det, cap = _synthetic_view((0.965, 0.965), invert_T(T), K_W)  # "fit to page": 96.5 %
    m = calibrate.printed_scale(BOARD, det, cap)
    assert m["scale"] == pytest.approx(0.965, abs=0.002) and m["rms_mm"] < 0.5, m
    assert m["x_scale"] == pytest.approx(m["y_scale"], abs=0.003)
    det, cap = _synthetic_view((1.0, 0.97), invert_T(T), K_W)  # a printer that stretched one direction
    m = calibrate.printed_scale(BOARD, det, cap)
    assert m["x_scale"] == pytest.approx(1.0, abs=0.003) and m["y_scale"] == pytest.approx(0.97, abs=0.003), m


def test_side_only_measures_a_sheet_the_printer_shrank(tmp_path, monkeypatch):
    printed = BOARD.scaled(0.080 * 0.965)
    cfg = make_side_only_cfg(tmp_path)
    backend, arm = simulated_cell(cfg, (350.0, 80.0, 420.0, np.pi, 0.0, 0.1), printed=printed)
    monkeypatch.setattr(calibrate, "build_backend", lambda cfg, calibrated=False: (backend, None))
    said = []
    doc = calibrate.run_fixed_camera(cfg, BOARD, say=said.append)  # the 80 mm model, the size not given
    assert doc["board"]["marker_m"] == pytest.approx(printed.marker_m, rel=0.01)  # the wrist depth reads 3 mm long
    ds, rs = err(np.asarray(doc["cameras"]["side"]["T_parent_camera"]), SIDE_TRUE)
    assert ds < 10.0 and rs < 0.4, (ds, rs)
    assert any("measured by the wrist camera" in m for m in said), said
    assert not [c for c in arm.calls if c[0] in ("set_position", "set_servo_angle", "motion_enable")]


def test_side_only_with_a_wrong_ruler_reading_warns(tmp_path, monkeypatch):
    cfg = make_side_only_cfg(tmp_path)
    backend, arm = simulated_cell(cfg, (350.0, 80.0, 420.0, np.pi, 0.0, 0.1), printed=BOARD.scaled(0.080 * 0.965))
    monkeypatch.setattr(calibrate, "build_backend", lambda cfg, calibrated=False: (backend, None))
    said = []
    calibrate.run_fixed_camera(cfg, BOARD, say=said.append, size_given=True)
    assert any(m.startswith("WARNING: the wrist camera measures the markers") for m in said), said


def test_board_width_from_a_ruler_gives_the_marker_size():
    b = BOARD.scaled(0.075)
    assert BOARD.with_width(b.size_m[0]).marker_m == pytest.approx(0.075)
    assert BOARD.with_width(b.size_m[0]).gap_m == pytest.approx(b.gap_m)


def test_the_board_tilt_comes_from_the_depth_not_the_corners():
    T = invert_T(make_T(Rotation.from_euler("xyz", [np.pi + 0.08, -0.05, 0.3]).as_matrix(), [-0.12, -0.09, 0.40]))
    det, cap = _synthetic_view((1.0, 1.0), T, K_W)
    c = BOARD.centre
    # what one view's corners gave on 2026-12-05: the pose tilted 1.2 deg about an axis in the sheet
    tilt = make_T(Rotation.from_rotvec(np.radians(1.2) * np.array([0.6, 0.8, 0.0])).as_matrix(), [0, 0, 0])
    pnp = T @ make_T(np.eye(3), c) @ tilt @ make_T(np.eye(3), -c)
    fixed, info = calibrate.level_board(pnp, BOARD, det, cap)
    assert info["applied"] and info["deg"] == pytest.approx(1.2, abs=0.05), info
    d, r = err(fixed, T)
    assert r < 0.05 and d < 0.5, (d, r)  # level again, the centre where it was
    assert np.allclose(fixed[:3, :3] @ c + fixed[:3, 3], pnp[:3, :3] @ c + pnp[:3, 3], atol=1e-9)
    worse = T @ make_T(Rotation.from_rotvec(np.radians(6) * np.array([1.0, 0, 0])).as_matrix(), [0, 0, 0])
    same, info = calibrate.level_board(worse, BOARD, det, cap)  # 6 deg off: something else is wrong
    assert not info["applied"] and np.allclose(same, worse)


def test_the_board_reference_is_recorded_and_a_moved_board_is_reported(tmp_path, monkeypatch):
    ref = tmp_path / "configs" / "board_reference.yaml"
    cfg = make_side_only_cfg(tmp_path, reference=ref)
    backend, arm = simulated_cell(cfg, (350.0, 80.0, 420.0, np.pi, 0.0, 0.1))
    monkeypatch.setattr(calibrate, "build_backend", lambda cfg, calibrated=False: (backend, None))
    said = []
    doc = calibrate.run_fixed_camera(cfg, BOARD, say=said.append, record_reference=True)
    kept = yaml.safe_load(ref.read_text())
    assert kept["calibration_id"] == doc["calibration_id"] and kept["cameras"]["wrist"]["serial"] == "fake-wrist"
    assert np.allclose(kept["T_base_board"], W_TRUE, atol=2e-3)
    assert kept["yaw_deg"] == pytest.approx(calibrate.board_yaw_deg(W_TRUE), abs=0.2)
    kept["placement"] = "short edge against the plate"  # the operator's words survive a new recording
    ref.write_text(yaml.safe_dump(kept))

    said = []  # the same place again (another day): agrees
    doc = calibrate.run_fixed_camera(cfg, BOARD, say=said.append)
    assert doc["board"]["against_reference"]["same_place"], doc["board"]["against_reference"]
    assert not [m for m in said if m.startswith("WARNING")], said

    # laid 12 mm off and turned 2 deg: reported
    moved = make_T(Rotation.from_euler("z", np.radians(2.0)).as_matrix(), [0.012, 0.0, 0.0]) @ W_TRUE
    monkeypatch.setitem(globals(), "W_TRUE", moved)
    said = []
    doc = calibrate.run_fixed_camera(cfg, BOARD, say=said.append, record_reference=True)
    a = doc["board"]["against_reference"]
    assert not a["same_place"] and a["turn_deg"] == pytest.approx(2.0, abs=0.2), a
    assert any(m.startswith("WARNING: the board is more than") for m in said), said
    assert yaml.safe_load(ref.read_text())["placement"] == "short edge against the plate"

    # laid anywhere else (10 cm off): the calibration is as good, and no false alarm about the wrist camera
    monkeypatch.setitem(globals(), "W_TRUE", make_T(np.eye(3), [-0.10, 0.0, 0.0]) @ moved)
    said = []
    doc = calibrate.run_fixed_camera(cfg, BOARD, say=said.append)
    assert doc["board"]["against_reference"]["elsewhere"]
    assert any(m.startswith("board laid elsewhere") for m in said) and not [m for m in said if m.startswith("WARNING")]
    ds, rs = err(np.asarray(doc["cameras"]["side"]["T_parent_camera"]), SIDE_TRUE)
    assert ds < 6.0 and rs < 0.4, (ds, rs)
    assert not [c for c in arm.calls if c[0] in ("set_position", "set_servo_angle", "motion_enable")]
