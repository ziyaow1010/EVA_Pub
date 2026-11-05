"""Rounds of self-improvement (RSI) for the SPAR agent on the real cell, without a VLA.

One experiment = a fixed task list (split into tasks the agent learns from and held-out tasks it never reviews), a few
arms (the same agent with different ways of improving itself), and rounds. In every round each arm runs every task;
a person sets the scene up and says whether the task was done. After the round each arm updates its own state from
its own episodes, and the next round runs with the updated state.

Ways of improving (`Arm.method`):
  none       the agent as it is (control; shows how much the cell drifts between rounds)
  lessons    the agent reviews its own attempts and edits a short list of notes shown next to the instruction; every
             note carries its use count and success rate, and a note that does clearly worse than the same tasks did
             before it existed is dropped (the coevo 10-14 self-improvement rule, M5)
  knowledge  the agent turns failures into general know-how entries in the open agent's knowledge library (the way
             the real cell's library was written by hand: general rules, never a task's recipe); triage picks them
  memory     successful episodes are kept and the closest one is shown as an example plan (per-task replay, the
             mechanism of the benchmark agents that evolve per task)
"""
