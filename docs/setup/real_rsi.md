# Rounds of self-improvement on the real cell (`spar-rsi`)

Does the SPAR agent, on its own (no VLA), keep getting better at a fixed set of real tasks when it improves itself
between rounds? `spar-rsi` runs that experiment on the UFACTORY 850 cell of [real_robot.md](real_robot.md): a few
**arms** (the same agent with different ways of improving itself) run the same **tasks** in **rounds**; a person sets
each scene up and says whether the task was done; after every round each arm updates its own state from its own
episodes, and the next round runs with the updated state.

## Arms: ways of improving

| method | what changes between rounds | where it comes from |
|---|---|---|
| `none` | nothing (control: shows how much the cell itself drifts between rounds) | |
| `lessons` | up to 15 short notes, shown in front of the instruction when their "when" words occur in it; the agent reviews its round and edits them (at most 5 edits); a note shown at least 6 times whose success rate is 25 points below that of the same tasks before it existed is dropped | the coevo Qwen3.5-9B self-improvement runs in LIBERO (notes rule M5) |
| `knowledge` | up to 10 general know-how entries (title, use_when, a few lines), written by the agent from its failures: never a task's recipe, never coordinates (entries that contain either are rejected). The open agent's triage picks them like the hand-written library; the pick-and-place agent sees all of them | how `spar_real/knowledge/` was written by hand on this cell |
| `memory` | the latest success of every task learned from, its plan without positions, shown as an example for the same or a similar instruction | per-task replay, as the benchmark agents that evolve per task |

The review is made by the arm's own model (the agent improves itself), with the experiment's `reviewer` planner
settings (for the 9B: thinking on). `label: human` (default) makes the updates learn from the person's verdict;
`label: self` (per experiment or per arm) from the agent's own claim only, for an arm without a person in the loop.
In simulation the agent's own claim was wrong in about a fifth of the episodes, so `self` is an ablation.

## Models

The same pick-and-place agent and cell settings throughout; an arm's config and `planner:` overrides choose the
model. The example experiment `configs/rsi/uf850_rsi.yaml` has three of them:

| arms | model | config |
|---|---|---|
| `9b_fixed`, `9b_lessons`, `9b_knowledge` | Qwen3.5-9B served by vLLM, with the settings of the coevo simulation runs | `uf850_pickplace_qwen35_9b.yaml` |
| `opus_fixed`, `opus_lessons`, `opus_knowledge` | Claude Opus through the Claude Code CLI on the robot host (effort low for planning, high for the review) | `uf850_claude_code.yaml` with `planner: {cli_path: claude}` |
| `captain` | CaPtain-4B served by vLLM, a fixed baseline: no updates, rounds 0 and 3 only | `uf850_pickplace_captain4b.yaml` |

An arm that updates itself is compared with its **control**: the `none` arm with the same config and planner (the
same agent and model), or the one named by `control:`. `rounds: [0, 3]` runs an arm in those rounds only (a fixed
baseline model; arms that update themselves run every round). `reviewer:` sets the arm's review settings over the
experiment's (`reviewer: {effort: high}` for Claude; `reviewer: {kind: claude_code, ...}` makes another model the
reviewer, a teacher rather than self-improvement).

CaPtain answers coordinates in 0-1 fractions of the image (the convention of its own harness);
`coord01_rescale: true` maps a reply whose coordinates are all within [0, 1] to SPAR's 0-1000 grid, as the coevo
simulation runs did (without it none of its plans could be used there).

Held-out tasks (`split: heldout`) are run every round but never enter an update: not in the review, not in the use
statistics. They measure whether what was learned carries over to tasks the agent did not learn from.

## Setup

GPU host (one card of about 24 GB holds both open models):

```bash
MODEL=/path/to/Qwen3.5-9B PORT=8301 GPU=0 UTIL=0.5 bash scripts/rsi/serve_vlm.sh
MODEL=/path/to/CaPtain-4B NAME=captain-4b PORT=8302 GPU=0 UTIL=0.3 bash scripts/rsi/serve_vlm.sh
```

The servers listen on 127.0.0.1 only. From the robot host, open an SSH tunnel to the GPU host and keep it open:

```bash
ssh -N -L 8301:127.0.0.1:8301 -L 8302:127.0.0.1:8302 <user>@<gpu-host>
```

(`HOST=0.0.0.0 API_KEY=<secret>` makes a server listen on the network instead; then `export SPAR_VLM_KEY=<secret>` on
the robot host.)

Robot host (the cell's environment from [real_robot.md](real_robot.md); `pip install -e .` registers `spar-rsi`; the
Claude Code CLI installed and logged in for the Opus arms):

```bash
export SPAR_VLM_URL=http://127.0.0.1:8301/v1 CAPTAIN_URL=http://127.0.0.1:8302/v1
spar-real status --config configs/experiments/uf850_pickplace_qwen35_9b.yaml
for c in uf850_pickplace_qwen35_9b uf850_claude_code uf850_pickplace_captain4b; do
  spar-real run --config configs/experiments/$c.yaml "put the carrot in the blue bowl" --dry-run; done
```

(`uf850_claude_code.yaml` names the CLI by its path on the cell's original host; the experiment's Opus arms use
`claude` from PATH.)

Edit `configs/rsi/uf850_rsi.yaml`: the tasks (the objects you have, a one-line set-up for each, which ones are
held out) and the arms. Every arm config is a normal SPAR experiment config; `planner:` overrides its planner
settings (another served model, e.g. `{model: <name>, base_url: "${OTHER_URL}"}`).

## Running a round

```bash
spar-rsi run --exp configs/rsi/uf850_rsi.yaml --round 0 --dry-run   # plans only, nothing moves; results kept apart
spar-rsi run --exp configs/rsi/uf850_rsi.yaml --round 0             # then --round 1, 2, 3
spar-rsi run --exp configs/rsi/uf850_rsi.yaml --round 0 --arms 9b_fixed,9b_lessons,9b_knowledge,captain   # a part
```

For every task (in an order fixed by the seed and the round), every arm runs back to back from the same set-up; the
arm that goes first rotates. Before each episode the terminal shows the arm, the task and its set-up: put the scene
back exactly as for the other arms, gripper at home, press Enter (`s` skips for now, `q` quits). The first arm move
is confirmed as with `spar-real run` (`--step`: every move; `--yes`: none). After the episode, answer `y` (done),
`n` (not done) or `x` (void: a set-up or hardware problem; the episode is run again later), then an optional
one-line note for the agent's review, e.g. "slipped out of the fingers when lifted", "placed next to the bowl".

An episode that stops with an error (for example a reply the agent's code cannot use) is reported and labelled like any
other: `n` if the arm did not do the task, `x` if it was the set-up or the hardware.

A round can be stopped and resumed at any time: labelled episodes are not run again; `--arms` runs some arms now and
the others later, and an arm's update is made as soon as its round is complete. When an arm has every episode
of the round, its update is made (a few minutes per arm for the 9B with thinking) and printed; the next round
starts with it. `spar-rsi evolve --round R` redoes or forces an update.

```bash
spar-rsi status --exp configs/rsi/uf850_rsi.yaml            # what is labelled, which states exist
spar-rsi state  --exp configs/rsi/uf850_rsi.yaml --arm lessons   # the notes / entries / memory an arm has now
spar-rsi report --exp configs/rsi/uf850_rsi.yaml --out report.md
```

## What is recorded

```
outputs/rsi/<name>/
  experiment.yaml              the experiment file as it was at the first run
  results.jsonl                one line per labelled episode: round, arm, task, split, verdict, note, the agent's
                               claim and failure category, seconds, what of the state was shown, the episode record
  arms/<arm>/state_r<R>.json   the state the arm used in round R (written once, by the update after round R-1)
  arms/<arm>/evolve_r<R>.json  the update after round R: statistics, what was dropped, the reviewer's raw answer,
                               what was applied or rejected
  episodes/<arm>/r<R>/<time>/  SPAR's episode records (episode.json, observations, overlays)
```

The report gives, per arm and round, the success rate on the tasks learned from and on the held-out tasks, seconds
per episode and the size of the state, with exact McNemar tests paired by task and trial against the arm's round 0
and against its control arm; then the updated rounds together against the control arm (one round of a handful of
tasks cannot show a difference; three can); then every arm that updates itself against every other arm in the last
round both ran (e.g. the 9B after three updates against CaPtain-4B); and every failure with the agent's category and
the person's note.

## Without the robot

```bash
spar-rsi selftest --exp configs/rsi/uf850_rsi.yaml --out /tmp/rsi_selftest --fake-reviewer
pytest tests/rsi
```

The self-test runs every round on a stand-in cell that builds the planner exactly as an episode does (so the arm's
state reaches the planner the same way) and succeeds when a learned hint was shown; without `--fake-reviewer` the
reviews go to the configured model.
