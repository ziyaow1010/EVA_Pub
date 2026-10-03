"""Evaluator package. Imports from robot_agent are allowed here; the reverse is forbidden
(see tests/benchmark_isolation)."""
from __future__ import annotations

from typing import Any, Dict


def evaluate_libero(evaluator_port) -> Dict[str, Any]:
    """Success = LIBERO's own BDDL goal predicate, evaluated on simulator state."""
    return {"success": evaluator_port.success(), "evaluator": "libero_bddl_check_success",
            **evaluator_port.task_info()}
