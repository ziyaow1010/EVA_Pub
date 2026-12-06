# X5 cell: reference material

The Topstar (拓斯达) TM004-850-X5 arm with the DH AG-160-95 gripper, a wrist D435 and a fixed D555. This folder
is for the operator and for Claude at the cell, in the lab or at the Atlanta booth. It holds what to read, what to
print, and what was measured.

The code is in `src/spar_real/` and the configs are in `configs/real/tm004_x5_lab.yaml` and
`configs/robot/tm004_850_x5_dh_gripper.yaml`. How the X5 driver plugs into SPAR is in
`docs/setup/real_topstar_x5.md`.

| File | Read it when |
|---|---|
| `handoff_2026-12-05.md` | you take over the cell: what was tested on 2026-12-05, what works, the open safety bug, next steps |
| `cell_record.md` | you need anything about the hardware: models, firmware, HOME, gripper, TCP, camera serials and poses, known offsets |
| `calibration/runbook.md` | setting up at a new site, or the fixed camera was moved: steps, commands, passing values, what to do when a check fails |
| `calibration/site_log.md` | comparing this site with earlier ones; add a row after every calibration |
| `calibration/board_reference.yaml` | not by hand: `calibrate --side-only` compares the board with it (its `placement:` words say where the sheet goes) |
| `calibration/board_Letter_75mm.pdf`, `board_A4_80mm.pdf` | printing a board: Letter in the US. Bring the sheet the reference was recorded with |
| `skills/*.md` | the open agent's knowledge for the booth tasks, in the knowledge-entry format (`title`, `use_when`, object-relative bullets; never a scene's coordinates). The X5 config loads the folder (`real.knowledge_dirs`) and triage picks entries by `use_when`. Now: `stacking_bowls.md`, `pen_from_holder.md`, `drawing_on_a_board.md`, `stacking_blocks.md` |

Planned for this folder:

- `booth/`: the props list and the demo runbook.
