"""End-to-end LIBERO episodes (slow, CPU rendering ~40 s each). Run inside the LIBERO env:

    source scripts/libero_env.sh && $LIBERO_PY -m pytest -m libero tests/integration
"""
import pytest

libero = pytest.importorskip("libero.libero", reason="LIBERO environment not available")
pytestmark = pytest.mark.libero


@pytest.mark.parametrize("config,task,init", [
    ("configs/experiments/libero_object_oracle.yaml", 0, 0),
    ("configs/experiments/libero_object_annotations.yaml", 7, 0),  # tall carton: needs the wrist look
])
def test_episode_succeeds(tmp_path, config, task, init):
    from spar import SparConfig
    from spar_bench.runner import run_episode
    rec = run_episode(SparConfig.from_yaml(config), task, init, init, str(tmp_path))
    assert rec["success"], rec.get("failure_category")
    assert rec["agent_pose_count"] == 2  # sparse contract: pick and place only
    assert rec["oracle_components"] == (["segmentation"] if "oracle" in config else [])
