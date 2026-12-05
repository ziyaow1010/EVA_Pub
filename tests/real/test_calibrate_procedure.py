"""The whole calibration procedure on a simulated cell: a fake arm that carries a camera rendering the printed
board, and a fixed camera rendering the same board. The cell's true camera poses and depth biases are known."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from spar import SparConfig
from spar.backends.realsense import RGBDCapture
from spar.backends.xarm import CameraMount, XArmBackend, pose_to_T_mm
from spar.geometry import invert_T, make_T
from spar.types import CameraIntrinsics
from spar_real import calibrate, cell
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

    def __init__(self, name, K, pose):
        self.serial, self.K, self.pose, self.name = f"fake-{name}", K, pose, name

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
        return render(BOARD, self._T_cam_board(), self.K)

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


def simulated_cell(cfg, start_pose_mm):
    arm = FakeArm(pose=start_pose_mm)
    wrist = BoardCamera("wrist", K_W, lambda: pose_to_T_mm(arm.pose) @ X_TRUE)
    side = BoardCamera("side", K_S, lambda: SIDE_TRUE)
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


def make_side_only_cfg(tmp_path, prior=X_TRUE):
    rpy = Rotation.from_matrix(prior[:3, :3]).as_euler("xyz").tolist()
    return SparConfig.from_dict({"real": {
        "arm": {"ip": "0.0.0.0", "settle_s": 0.0},
        "cameras": {"side": {"serial": "fake-side", "mount": "base"},
                    "wrist": {"serial": "fake-wrist", "mount": "flange", "prior_xyz_m": prior[:3, 3].tolist(),
                              "prior_rpy_rad": rpy}},
        "calibration_file": str(tmp_path / "cal.yaml")}})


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
