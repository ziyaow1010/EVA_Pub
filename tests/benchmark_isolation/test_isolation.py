"""Method code must not reach evaluator or oracle information."""
import pathlib
import re

SRC = pathlib.Path(__file__).resolve().parents[2] / "src" / "robot_agent"
HARNESS = {"run_episode.py", "run_suite.py"}  # harness may hold evaluator/oracle handles
BACKEND = {"libero_backend.py"}  # defines the evaluator/oracle ports


def _method_files():
    return [p for p in SRC.rglob("*.py") if p.name not in HARNESS | BACKEND]


def test_method_does_not_import_evaluator():
    for p in _method_files():
        assert not re.search(r"\brobot_eval\b", p.read_text()), p


def test_method_does_not_touch_privileged_sim_state():
    banned = [r"check_success", r"segmentation_instance", r"LiberoOracleSegmenter", r"LiberoEvaluatorPort",
              r"_LiberoShared", r"\.sim\.data\.body_xpos"]
    for p in _method_files():
        txt = p.read_text()
        for b in banned:
            assert not re.search(b, txt), f"{p.name} references {b}"


def test_observation_schema_has_no_ground_truth_fields():
    from robot_agent.schemas import CameraFrame, Observation, RobotState
    import dataclasses
    names = {f.name for c in (Observation, CameraFrame, RobotState) for f in dataclasses.fields(c)}
    assert not names & {"object_poses", "segmentation", "success", "object_ids", "contacts"}
