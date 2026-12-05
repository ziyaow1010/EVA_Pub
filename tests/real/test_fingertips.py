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
