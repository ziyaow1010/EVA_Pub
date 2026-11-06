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
settings (for the 9B: thinking on).

## Who says whether the task was done

After every episode a **judge** (a VLM, `judge:` in the experiment) compares the side camera before the episode with
the side and wrist cameras after it and says done or not, with a confidence and what it sees. One judge for every
arm, so the arms are judged alike: in the example, Opus through the Claude Code CLI; `judge: {own: true}` makes every
arm's own model judge its own episodes instead. What the updates learn from is `label` (per experiment or per arm):

- `judge` (the example): the judge's verdict. The person does not need to say anything; when they see a wrong verdict
  they correct it on the page, at once or later, and the correction is what the report counts.
- `human`: the person's verdict on every episode (the page shows the judge's verdict as a suggestion).
- `self`: the agent's own claim only, an ablation (in simulation that claim was wrong in about a fifth of the
  episodes).

The report counts the person's verdict where there is one, else the judge's, and says how often the two agree.

## Models

The same pick-and-place agent and cell settings throughout; an arm's config and `planner:` overrides choose the
model. The example experiment `configs/rsi/uf850_rsi.yaml` has three of them:

| arms | model | config |
|---|---|---|
| `9b_fixed`, `9b_lessons`, `9b_knowledge` | Qwen3.5-9B served by vLLM, with the settings of the coevo simulation runs | `uf850_pickplace_qwen35_9b.yaml` |
| `opus_fixed`, `opus_lessons`, `opus_knowledge` | Claude Opus through the Claude Code CLI on the robot host (effort low for planning, high for the review) | `uf850_claude_code.yaml` with `planner: {cli_path: claude}` |
| `captain` | CaPtain-4B served by vLLM, a fixed baseline: no updates, rounds 0 and 3 only | `uf850_pickplace_captain4b.yaml` |
| `4b_fixed`, `4b_lessons`, `4b_knowledge` (commented out) | Qwen3.5-4B served by vLLM, the 9B's settings; its own server (`QWEN4B_URL`) | `uf850_pickplace_qwen35_4b.yaml` |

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

With the models served on a Jetson Thor next to the robot (no GPU host, no tunnel), and for running the
agent directly without RSI: [thor.md](thor.md).

`python3 scripts/rsi/check_vlm.py --url <server>/v1` (standard library only) checks from the robot host that a model
server can be reached and times a one-word reply, a camera-sized image and a long reply (a 9B planning call writes
about 960 tokens; on the coevo GPU server that is about 18 s).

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

## Small rounds, many of them

An update after every few episodes, rather than a large round: `tasks_per_round: k` makes a round run k of the tasks
learned from (in turn, from a fixed shuffled order, so that each comes back every few rounds), every arm on the same
tasks; `full_rounds` (default: the last round) run every task, the held-out ones too. A fixed baseline model with
`rounds: full` runs only there. The example: 10 rounds, 2 tasks a round, the last round full: 12 episodes a round with
the six arms (about half an hour), 56 in the last, 164 in all. The report adds a learning curve (success on the tasks
learned from over the last 3 rounds, per arm), drawn on the page's results tab.

## Running the rounds: the web page

```bash
spar-rsi web --exp configs/rsi/uf850_rsi.yaml --fake      # try the page first: no robot, no model
spar-rsi web --exp configs/rsi/uf850_rsi.yaml --dry-run   # plans only, nothing moves; results kept apart
spar-rsi web --exp configs/rsi/uf850_rsi.yaml             # then open http://127.0.0.1:8765/
```

The server needs nothing beyond the cell's environment. It listens on 127.0.0.1: open the page on the robot host, or
from a laptop through `ssh -N -L 8765:127.0.0.1:8765 <robot host>`. `--host 0.0.0.0` opens it on the network with a
token in the address (the page's buttons move the arm).

**Run** (one page per step):

1. Pick the round (the next one is preselected) and the arms, and start it.
2. **Set-up.** For every task (in an order fixed by the seed and the round), every arm runs back to back from the same
   set-up; the arm that goes first rotates. The page shows the instruction and the set-up line, the side image at the
   start of the first arm of this task in this round, and the live side camera; tick "叠加参考图" to overlay the two.
   Put the scene back, gripper at home, press "摆好了，开始" (or skip it for now, or leave the round; it resumes).
3. **Episode.** Both cameras live and the time; the first arm move is confirmed on the page (`--step`: every move;
   `--yes`: none). "停止本回合" refuses the next motion and stops the arm at once; the stop is recorded with its time
   (the emergency stop stays the hardware button).
4. **Verdict.** The judge's verdict is shown with the images before and after, and the next set-up follows; under
   "上一回合" it can be corrected (done / not done / void, a note for the agent's review). With `label: human`, or
   when the judge gave no verdict, the page asks for the verdict before going on.

"机械臂回起始位姿" moves the arm, slowly, to the cell's start joints (`real.home` in the cell config); "张开夹爪" opens
the gripper. Both only between episodes.

A void episode is run again later in the same round. An episode that stops with an error (for example a reply the
agent's code cannot use) is checked like any other. When an arm has every episode of the round with the verdicts its
updates learn from, its update is made (a few minutes per arm for the 9B with thinking); the next round starts with
it. `spar-rsi evolve --round R` redoes or forces an update; the page's "结果" tab can make the updates after the person
confirmed the last verdicts.

**Review** ("回看与标注"): every episode with the images before and after and the recorded frames of both cameras on a
timeline with the agent's moves and gripper actions; filters for episodes without the person's verdict and those
where the person and the judge disagree. Mark the moment the task was done or lost ("把当前时刻标为结束": `t_end`,
which the report then uses for the seconds per episode), set or clear the person's verdict, add a note, or void the
episode. Every change is a new line of results.jsonl (the last line wins).

**Round check** (`review_before_update: true`, the default): when a round is done, the page lists its episodes with
what the judge's model decided, each editable in place: the verdict, the end of the episode (seconds), the failure
note (the text the agent's review reads), the "perhaps void" hint, void. "确认，更新各组" then makes the updates from
the corrected round; "先不更新" leaves them to the start of the next round. With `label: judge` a person's verdict,
where given, is what the updates learn from. A changed verdict carries over: to done, the judge's failure note goes
and the end becomes the last release; to not done, the judge's model watches the recording and writes a note. What the
person wrote is never replaced by the model.

**What the judge's model decides instead of the person** (the person can change each of them):

- **The set-up.** When the set-up page opens, and again when start is pressed, it compares the live side camera with
  the first set-up of the task in the round (or, for the first arm, with the set-up line): "matches, start as it is"
  (after an episode that left the scene untouched, nothing needs to be set up again) or what to move where. A
  mismatch at start holds the episode until the person fixes it (checked again) or starts anyway (the episode is
  then marked as perhaps void). `judge: {setup_check: false}` turns it off.
- **The end of the episode** (`t_end`, the seconds the report counts): for a success, when the gripper let go after
  its last grasp (placed and released); for a failure, the moment it watched in the recording from which the task
  could no longer succeed.
- **The note for the agent's review**: for a failure, what went wrong, from the recording (side camera frames around
  the gripper actions, and the arm's motions); the person's note, if any, comes with it. `judge:
  {describe_failures: false}` turns it off. "让 AI 看录像说哪里出了问题" on the review tab asks for any episode.
- **Perhaps void**: an arm fault, a model that did not answer, an error of the program, or a set-up that did not match
  at the start mark the episode; the page shows why, and voiding it is one click.
- Verdicts given with low confidence are marked for a look.

The person still sets the scene up, starts each episode, confirms the first move (unless `--yes`), stops an episode
and moves the arm between episodes.

The same rounds run in the terminal with `spar-rsi run --exp ... --round R [--arms ...] [--dry-run]`: Enter starts an
episode, after it Enter takes the judge's verdict, `y` / `n` / `x` (void) give the person's, then an optional note.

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
  recordings/r<R>/<arm>/<task>_t<trial>_<time>/
    before.jpg, after_side.jpg, after_wrist.jpg   what the judge saw
    side/*.jpg, wrist/*.jpg    frames at 5 per second (`record: {fps, width}`), named by milliseconds since the start
    frames.jsonl               time, camera, file of every frame
    robot.jsonl                the arm's state as the SDK reported it, 10 times a second: TCP pose, joints, state, error
    actions.jsonl              every move (target pose, gripper closed or not, arrived) and gripper action, with times
    meta.json                  frames written and dropped, whether and when the person stopped the episode
```

While recording, each RealSense camera is read by one background thread (`spar_rsi.record.StreamingRealSenseCamera`):
the agent's captures take the frames that arrive after the call, as before, and every third frame (15 fps) also goes
to the recording. A dry run records too, which is the way to check it on the cell before anything moves.
`--no-record` (or `record: {enabled: false}`) turns it off.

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
