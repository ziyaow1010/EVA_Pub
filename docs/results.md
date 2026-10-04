# Results

Last updated 2026-10-03. Success is always LIBERO's own BDDL goal predicate.

## SPAR on LIBERO-Object: development split

30 scenes (10 tasks x initial states 0-2). **These scenes were used to find and fix failures, so the numbers are
optimistic and are not held-out results.** Initial states 3-49 have never been run.

| configuration | target prompts from | demos | success |
|---|---|---|---|
| `libero_object_oracle` | simulator instance masks (oracle ablation) | 0 | 30/30 |
| `libero_object_annotations` | points/boxes annotated by a Claude session | 0 | 29/30 |
| `libero_object_claude_code`, before the planner upgrade | planner (fully automatic) | 0 | 28/30 |

- 29/30: the one failure is a wrong manual annotation (t08 i0, a bottle was annotated as the pudding box).
- 28/30: both failures are the planner confusing the BBQ sauce and ketchup bottles. Geometry and execution did
  not fail in any of the 30 scenes. This run predates the 3x view upscaling, the task-understanding prompt and the
  discriminative self-check; those have not been run on the 30 scenes yet.
- Fully automatic cost per episode in that run: about 2 model calls, about 20 s of model latency, about $0.09;
  robot motion about 9 s of simulated time for about 170 control steps; 2 agent-level key poses.

## Published baselines (reported by the authors, not re-run by us)

Standard LIBERO protocol: 10 tasks x 50 trials per suite. All of these policies are trained or fine-tuned on
LIBERO demonstrations (50 per task). SPAR uses none.

| method | demos | Spatial | Object | Goal | Long | avg | source |
|---|---|---|---|---|---|---|---|
| OpenVLA (fine-tuned) | 50/task | 84.7 | 88.4 | 79.2 | 53.7 | 76.5 | OpenVLA-OFT paper abstract (avg); per-suite as cited in later papers |
| π0 (fine-tuned) | 50/task | 96.8 | 98.8 | 95.8 | 85.2 | 94.1 | as cited in 2026 VLA papers |
| OpenVLA-OFT | 50/task | 97.6 | 98.4 | 97.9 | 94.5 | 97.1 | OpenVLA-OFT paper (avg confirmed in abstract) |
| π0.5 @ 30k (fine-tuned) | 50/task | 98.8 | 98.2 | 98.0 | 92.4 | 96.85 | openpi `examples/libero/README.md` |

Per-suite numbers for OpenVLA, π0 and OpenVLA-OFT come from a search summary of papers that cite them; they
should be checked against the original tables before they go into a paper.

## Robustness: LIBERO-PRO (reported by its authors)

LIBERO-Object suite, success under each perturbation:

| model | original | object | position | semantic | task | environment |
|---|---|---|---|---|---|---|
| OpenVLA | 0.99 | 0.98 | 0.00 | 0.98 | 0.00 | 0.00 |
| π0 | 0.98 | 0.94 | 0.00 | 0.90 | 0.00 | 0.29 |
| π0.5 | 0.98 | 0.98 | 0.17 | 0.96 | 0.01 | 0.73 |

Under position perturbation the other suites show the same collapse (OpenVLA and π0: 0.00 on Spatial, Goal and
LIBERO-10; π0.5: 0.20, 0.38, 0.08). This is the comparison where a geometry-based zero-shot method should differ
most; SPAR has not been run on LIBERO-PRO yet.

## What is not covered
- LIBERO-Spatial (bowl rim grasps): strategy implemented, first probe pending.
- LIBERO-Goal and LIBERO-Long: need skills for drawers, stove knobs and pushing; not implemented.
- No baseline has been re-run under our protocol; no real-robot results.

Sources:
- OpenVLA-OFT: https://arxiv.org/abs/2502.19645
- openpi LIBERO results: https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/README.md
- LIBERO-PRO: https://arxiv.org/html/2510.03827v1
- Per-suite numbers as cited in: https://arxiv.org/pdf/2609.10915 , https://arxiv.org/pdf/2608.09771

## Target identification (offline, 30 development scenes, 2026-10-03)

`scripts/eval_identification.py`: does the planner point at the object the instruction names?

| planner view | plan correct | self-check switches |
|---|---|---|
| 256 px geometry image upscaled 3x | 16/21 (run stopped at 21) | 3: fixed 1, broke 2 |
| 1024 px view of the same camera | 30/30 | 0 |

Decision made on this development data, before any held-out run: the planner uses the 1024 px view and the
self-check is off in the main configuration (it is kept as an ablation).
