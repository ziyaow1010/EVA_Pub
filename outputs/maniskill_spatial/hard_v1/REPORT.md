# Results: hard_v1

14 episodes. Success = the task's own grader at the end of the episode (`success`); `once` = reached at any step. Tokens include prompt-cache reads and writes. Model time is the wall time of the planner calls; non-model time is simulation, rendering, perception and video writing.

## Per task

| task | success | once | agent claimed | calls / ep | tokens in / ep | tokens out / ep | cost / ep | model time / ep | steps used / budget | wall / ep |
|---|---|---|---|---|---|---|---|---|---|---|
| hanoi_n3 | 2/2 | 2/2 | 2/2 | 3.0 | 173.9k | 12.0k | $0.74 | 2.1 min | 740 / 1600 | 2.4 min |
| hanoi_n4 | 2/2 | 2/2 | 2/2 | 5.0 | 364.3k | 40.9k | $2.17 | 6.5 min | 1474 / 3600 | 7.2 min |
| klotski_lift_l3 | 2/2 | 2/2 | 2/2 | 3.5 | 215.9k | 50.0k | $1.88 | 8.6 min | 597 / 1960 | 9.0 min |
| klotski_push_l3 | 1/2 | 1/2 | 1/2 | 8.5 | 605.4k | 79.3k | $3.70 | 14.4 min | 1032 / 5880 | 15.2 min |
| sokoban_l3_cross | 2/2 | 2/2 | 2/2 | 3.0 | 177.8k | 9.4k | $0.57 | 1.8 min | 282 / 4600 | 2.0 min |
| sokoban_l5_goal_column | 0/2 | 0/2 | 2/2 | 5.5 | 403.7k | 25.8k | $1.90 | 4.6 min | 541 / 6600 | 5.0 min |
| sokoban_l7_open_four | 0/2 | 0/2 | 2/2 | 6.0 | 456.1k | 56.9k | $2.62 | 10.0 min | 482 / 8600 | 10.4 min |

Total: 9/14 successes, 69 model calls, 4794.1k input + 548.7k output tokens, $27.17 (API-equivalent, reported by the CLI), 1.60 h of model time.

## Per episode

| episode | success | claimed | failure | grader | rounds | programs (rejected) | waypoints run | calls | tokens in / out (cache read) | cost | model s | steps | wall s | video |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hanoi_n3/AgenticGenerated-v0_s0 | True | True |  | {"hanoi_moves": 7, "hanoi_violations": 0, "hanoi_optimal_moves": 7} | 2 | 1 (0) | 42 | 3 | 209.7k / 10.8k (140.4k) | $0.82 | 114.9 | 760/1600 | 138.8 | [mp4](hanoi_n3/AgenticGenerated-v0_s0/episode.mp4) |
| hanoi_n3/AgenticGenerated-v0_s1 | True | True |  | {"hanoi_moves": 7, "hanoi_violations": 0, "hanoi_optimal_moves": 7} | 2 | 1 (0) | 42 | 3 | 138.1k / 13.2k (93.3k) | $0.66 | 131.6 | 721/1600 | 154.2 | [mp4](hanoi_n3/AgenticGenerated-v0_s1/episode.mp4) |
| hanoi_n4/AgenticGenerated-v0_s0 | True | True |  | {"hanoi_moves": 15, "hanoi_violations": 0, "hanoi_optimal_moves": 15} | 3 | 2 (1) | 71 | 5 | 335.8k / 41.8k (205.6k) | $1.96 | 394.3 | 1498/3600 | 442.6 | [mp4](hanoi_n4/AgenticGenerated-v0_s0/episode.mp4) |
| hanoi_n4/AgenticGenerated-v0_s1 | True | True |  | {"hanoi_moves": 15, "hanoi_violations": 0, "hanoi_optimal_moves": 15} | 3 | 2 (1) | 62 | 5 | 392.8k / 40.0k (203.1k) | $2.39 | 382.1 | 1449/3600 | 426.9 | [mp4](hanoi_n4/AgenticGenerated-v0_s1/episode.mp4) |
| klotski_lift_l3/K5liftl3_medium-v0_s0 | True | True |  | {"klotski_moves": 6, "klotski_violations": 0, "klotski_optimal_moves": 6} | 2 | 1 (0) | 24 | 4 | 244.3k / 65.0k (130.2k) | $2.27 | 669.1 | 591/1960 | 691.7 | [mp4](klotski_lift_l3/K5liftl3_medium-v0_s0/episode.mp4) |
| klotski_lift_l3/K5liftl3_medium-v0_s1 | True | True |  | {"klotski_moves": 6, "klotski_violations": 0, "klotski_optimal_moves": 6} | 2 | 1 (0) | 24 | 3 | 187.5k / 35.1k (93.2k) | $1.50 | 365.9 | 603/1960 | 386.6 | [mp4](klotski_lift_l3/K5liftl3_medium-v0_s1/episode.mp4) |
| klotski_push_l3/K5pushl3_medium-v0_s0 | False | False | manipulation_pose_error | {"klotski_moves": 5, "klotski_violations": 0, "klotski_optimal_moves": 6} | 7 | 6 (0) | 52 | 13 | 904.9k / 110.3k (495.1k) | $5.67 | 1227.0 | 1258/5880 | 1287.6 | [mp4](klotski_push_l3/K5pushl3_medium-v0_s0/episode.mp4) |
| klotski_push_l3/K5pushl3_medium-v0_s1 | True | True |  | {"klotski_moves": 9, "klotski_violations": 0, "klotski_optimal_moves": 6} | 3 | 2 (0) | 36 | 4 | 305.9k / 48.3k (219.2k) | $1.73 | 502.7 | 806/5880 | 530.6 | [mp4](klotski_push_l3/K5pushl3_medium-v0_s1/episode.mp4) |
| sokoban_l3_cross/SokobanE1cl3cross-v0_s0 | True | True |  | {"sokoban_pushes": 4, "sokoban_violations": 0, "sokoban_deadlock": -1, "sokoban_optimal_pushes": 4} | 2 | 1 (0) | 11 | 2 | 86.3k / 5.2k (58.8k) | $0.35 | 61.1 | 191/4600 | 69.8 | [mp4](sokoban_l3_cross/SokobanE1cl3cross-v0_s0/episode.mp4) |
| sokoban_l3_cross/SokobanE1cl3cross-v0_s1 | True | True |  | {"sokoban_pushes": 4, "sokoban_violations": 0, "sokoban_deadlock": -1, "sokoban_optimal_pushes": 4} | 3 | 2 (0) | 21 | 4 | 269.2k / 13.7k (213.3k) | $0.79 | 150.5 | 374/4600 | 167.6 | [mp4](sokoban_l3_cross/SokobanE1cl3cross-v0_s1/episode.mp4) |
| sokoban_l5_goal_column/SokobanE1cl5goalcolumn-v0_s0 | False | True | verification_error_or_unknown | {"sokoban_pushes": 4, "sokoban_violations": 1, "sokoban_deadlock": -1, "sokoban_optimal_pushes": 6} | 3 | 2 (0) | 35 | 5 | 357.8k / 23.8k (203.7k) | $1.78 | 252.3 | 468/6600 | 273.5 | [mp4](sokoban_l5_goal_column/SokobanE1cl5goalcolumn-v0_s0/episode.mp4) |
| sokoban_l5_goal_column/SokobanE1cl5goalcolumn-v0_s1 | False | True | verification_error_or_unknown | {"sokoban_pushes": 4, "sokoban_violations": 1, "sokoban_deadlock": -1, "sokoban_optimal_pushes": 6} | 4 | 3 (0) | 37 | 6 | 449.5k / 27.8k (278.7k) | $2.02 | 299.3 | 614/6600 | 326.4 | [mp4](sokoban_l5_goal_column/SokobanE1cl5goalcolumn-v0_s1/episode.mp4) |
| sokoban_l7_open_four/SokobanE1cl7openfour-v0_s0 | False | True | verification_error_or_unknown | {"sokoban_pushes": 5, "sokoban_violations": 2, "sokoban_deadlock": -1, "sokoban_optimal_pushes": 8} | 3 | 2 (0) | 35 | 5 | 332.9k / 40.9k (203.6k) | $1.93 | 435.9 | 529/8600 | 458.2 | [mp4](sokoban_l7_open_four/SokobanE1cl7openfour-v0_s0/episode.mp4) |
| sokoban_l7_open_four/SokobanE1cl7openfour-v0_s1 | False | True | verification_error_or_unknown | {"sokoban_pushes": 5, "sokoban_violations": 2, "sokoban_deadlock": -1, "sokoban_optimal_pushes": 8} | 4 | 3 (0) | 64 | 7 | 579.3k / 72.8k (363.5k) | $3.31 | 762.1 | 436/8600 | 786.8 | [mp4](sokoban_l7_open_four/SokobanE1cl7openfour-v0_s1/episode.mp4) |

Models reported by the CLI: claude-haiku-4-5-20251001, claude-opus-5-5 (Claude Code also makes small Haiku calls of its own; their cost is included).
