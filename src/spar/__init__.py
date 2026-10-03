"""SPAR: Sparse Planning for Agentic Robotics.

A semantic agent plans with a VLM, metric 3D grounding turns 2D target prompts into poses from RGB-D, and
reusable skills execute sparse contracts (a few key poses) with closed-loop control.

    from spar import SparAgent, SparConfig
    agent = SparAgent(SparConfig.from_yaml("configs/experiments/libero_object_claude_code.yaml"), robot)
    trace = agent.run("pick up the ketchup and place it in the basket")
"""
from spar.agent import SparAgent
from spar.config import SparConfig

__version__ = "0.2.0"
__all__ = ["SparAgent", "SparConfig", "__version__"]
