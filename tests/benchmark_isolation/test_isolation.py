"""The method package (spar) must not reach evaluator or oracle information (spar_bench)."""
import pathlib
import re

SRC = pathlib.Path(__file__).resolve().parents[2] / "src" / "spar"
ROBOT_DRIVER = {"libero.py"}  # reads the robot's own base/finger poses (robot self-state), nothing else


def _method_files():
    return list(SRC.rglob("*.py"))


def test_method_does_not_import_the_benchmark():
    for p in _method_files():
        assert not re.search(r"\bspar_bench\b", p.read_text()), p


def test_method_does_not_touch_privileged_sim_state():
    banned = [r"check_success", r"segmentation_instance", r"OracleSegmenter", r"OracleLocator",
              r"EvaluatorPort", r"LiberoSim\b", r"instances_to_ids"]
    for p in _method_files():
        txt = p.read_text()
        for b in banned:
            assert not re.search(b, txt), f"{p.name} references {b}"
        if p.name not in ROBOT_DRIVER:
            assert not re.search(r"\.sim\.data\.", txt), f"{p.name} reads simulator state"


def test_observation_schema_has_no_ground_truth_fields():
    import dataclasses
    from spar.types import CameraFrame, Observation, RobotState
    names = {f.name for c in (Observation, CameraFrame, RobotState) for f in dataclasses.fields(c)}
    assert not names & {"object_poses", "segmentation", "success", "object_ids", "contacts"}
