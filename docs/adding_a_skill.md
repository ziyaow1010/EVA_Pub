# Adding a skill

1. Subclass `spar.skills.Skill` in `src/spar/skills/<name>.py`:
   - `name`, `required_geometry` (slot → `GeometryType`), `preconditions`, `postconditions`, `internal_segments`;
   - `compile(groundings, params, workspace) -> SparseSkillCommand`: check groundings with `require_ok`, build the
     key poses, check them with `check_workspace`, and raise `ContractError` for anything that must not execute;
   - `execute(cmd, robot, max_obs_age_s)`: drive the robot through `spar.skills.base.Execution` (`move`, `grip`,
     `event`, `result`) so every segment is logged and counted.
2. Register it in `src/spar/skills/__init__.py` (`SKILL_REGISTRY`).
3. If it needs new geometry (an axis, a contact point, a surface normal), add that `GeometryType` branch to
   `spar.perception.grounding.GeometricGrounder.ground` and return quality features with it.
4. Describe it to the planner in `spar.planning.claude.SKILLS_DOC` and extend `PLAN_SCHEMA` if it has new slots.
5. Add parameters under `skills.<name>` in the experiment config.
6. Tests: a contract test (bad grounding is never executed, workspace limits) and a LIBERO integration test on a
   task that needs the skill.

Rules: no branches on object names, task ids or benchmark ids; parameters are tuned on the development split only;
record the engineering time, since skill cost is part of the comparison with demonstration-based methods.
