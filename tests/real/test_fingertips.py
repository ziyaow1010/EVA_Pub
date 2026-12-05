"""The workspace fingertip check: its summary, and that nothing is built or moved without the operator's yes."""
import pytest

from spar import SparConfig
from spar_real import fingertips


def test_the_summary_is_over_the_points_where_the_fingertips_were_seen():
    rows = [{"offset_mm": [26.1, 18.3, -1.2]}, {"offset_mm": [24.8, 14.6, -7.6]}, {"offset_mm": None},
            {"offset_mm": [23.0, 26.3, -4.6]}]
    s = fingertips.summarize(rows)
    assert s["points"] == 3 and s["mean_mm"][0] == pytest.approx(24.6, abs=0.05)
    assert s["spread_mm"][0] < 1.5 and s["max_mm"] > 30
    assert fingertips.summarize([{"offset_mm": None}]) == {"points": 0}


def test_nothing_moves_without_the_operators_yes(monkeypatch):
    cfg = SparConfig.from_dict({"real": {"arm": {"ip": "0.0.0.0"}, "cameras": {"side": {"serial": "s", "mount": "base"}},
                                         "home": {"joints_deg": [0, 0, 0, 90, 0, 90, 0]}}})
    monkeypatch.setattr(fingertips, "build_backend", lambda *a, **k: pytest.fail("connected to the arm"))
    asked = []
    with pytest.raises(RuntimeError, match="cancelled"):
        fingertips.run(cfg, lambda q: asked.append(q) or False)
    assert "close the gripper" in asked[0] and "(0.30, +0.15, -0.15)" in asked[0]


def test_registering_moves_the_fixed_camera_across_its_view_only(tmp_path):
    import numpy as np
    from spar.geometry import make_T
    from scipy.spatial.transform import Rotation
    from spar_real import cell
    # a camera looking along -y (base x across its image), as in the X5 lab
    T_side = make_T(Rotation.from_euler("xyz", [np.radians(-124), 0, np.pi]).as_matrix(), [0.33, 0.64, 0.13])
    cal = tmp_path / "cal.yaml"
    old = cell.save_calibration(cal, {"side": {"serial": "s", "parent": "base", "T_parent_camera": T_side,
                                               "depth_bias_m": 0.002}}, {"table": {"z_m": -0.244}})
    cfg = SparConfig.from_dict({"real": {"arm": {"ip": "0.0.0.0"}, "cameras": {"side": {"serial": "s", "mount": "base"}},
                                         "calibration_file": str(cal)}})
    rows = [{"point": "HOME", "offset_mm": [26.1, 18.3, -1.2]}, {"point": "P1", "offset_mm": [24.8, 14.6, -7.6]},
            {"point": "P2", "offset_mm": [23.0, 26.3, -4.6]}, {"point": "P3", "offset_mm": [42.1, -8.3, -33.1]},
            {"point": "P4", "offset_mm": [24.2, 15.8, -4.9]}]
    doc = fingertips.register(cfg, rows, say=lambda m: None)
    moved = np.asarray(doc["cameras"]["side"]["T_parent_camera"])[:3, 3] - T_side[:3, 3]
    assert 1000 * moved[0] == pytest.approx(-24.8, abs=0.3)  # the median across the view; the outlier P3 ignored
    assert abs(1000 * moved[1]) < 0.5 and moved[2] == 0.0      # along the view and up: not from this check
    assert doc["table"] == {"z_m": -0.244} and doc["cameras"]["side"]["depth_bias_m"] == 0.002
    assert (tmp_path / f"cal_{old['calibration_id']}.yaml").exists()
    with pytest.raises(RuntimeError, match="at least 3"):
        fingertips.register(cfg, rows[:2], say=lambda m: None)
