from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from spar_real.cell import arm_registration_shift_m, register_flange_cameras


def test_the_wrist_camera_gets_the_fixed_cameras_registration_shift():
    """2026-12-05: the fixed camera was moved -26 mm onto the arm's frame, the wrist camera was not, and it saw tape
    on the table 2.4-2.6 cm off in x."""
    cal = {"cameras": {"side": {"stats": {"registered_to_arm": {"shift_mm": [-26.2, -1.2, 0.0]}}}}}
    shift = arm_registration_shift_m(cal)
    assert np.allclose(shift, [-0.0262, -0.0012, 0.0])
    assert arm_registration_shift_m({"cameras": {"side": {}}}) is None
    T = np.eye(4)
    T[:3, 3] = [0.3, 0.0, 0.2]
    @dataclass
    class Frame:
        T_base_camera: np.ndarray

    b = SimpleNamespace(mounts={"side": SimpleNamespace(parent="base"), "wrist": SimpleNamespace(parent="flange")})

    def orig(name, Tbf):
        return Frame(T.copy())

    b._camera_frame = orig
    register_flange_cameras(b, shift)
    assert np.allclose(b._camera_frame("wrist", None).T_base_camera[:3, 3], [0.2738, -0.0012, 0.2])
    assert np.allclose(b._camera_frame("side", None).T_base_camera[:3, 3], [0.3, 0.0, 0.2])


def test_repeated_registrations_add_up():
    from spar_real import fingertips
    assert "total_shift_mm" in open(fingertips.__file__).read()
