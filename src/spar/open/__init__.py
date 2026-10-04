"""Open-vocabulary agent: the model decides how to do the task and writes the waypoints itself.

The pick-and-place method (spar.agent) is unchanged; this package shares its backends, geometry and depth tools.
"""
from spar.open.agent import OpenAgent

__all__ = ["OpenAgent"]
