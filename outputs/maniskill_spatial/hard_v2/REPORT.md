# Results: hard_v2

14 episodes. Success = the task's own grader at the end of the episode (`success`); `once` = reached at any step. Tokens include prompt-cache reads and writes. Model time is the wall time of the planner calls; non-model time is simulation, rendering, perception and video writing.

## Per task

| task | success | once | agent claimed | calls / ep | tokens in / ep | tokens out / ep | cost / ep | model time / ep | steps used / budget | wall / ep |
|---|---|---|---|---|---|---|---|---|---|---|
| hanoi_n3 | 2/2 | 2/2 | 2/2 | 4.0 | 280.6k | 13.6k | $1.09 | 2.3 min | 744 / 1600 | 2.7 min |
| hanoi_n4 | 2/2 | 2/2 | 2/2 | 6.0 | 467.0k | 43.2k | $2.41 | 6.6 min | 1570 / 3600 | 7.4 min |
| klotski_lift_l3 | 1/2 | 1/2 | 2/2 | 11.0 | 911.1k | 138.1k | $5.43 | 24.4 min | 918 / 1960 | 25.1 min |
| klotski_push_l3 | 1/2 | 2/2 | 2/2 | 9.5 | 776.8k | 91.0k | $4.17 | 16.1 min | 890 / 5880 | 16.8 min |
| sokoban_l3_cross | 2/2 | 2/2 | 2/2 | 8.0 | 642.4k | 28.6k | $2.19 | 5.4 min | 388 / 4600 | 5.8 min |
| sokoban_l5_goal_column | 0/2 | 0/2 | 2/2 | 4.5 | 406.9k | 18.1k | $1.37 | 3.2 min | 361 / 6600 | 3.5 min |
| sokoban_l7_open_four | 0/2 | 0/2 | 1/2 | 11.5 | 966.7k | 111.5k | $5.43 | 19.6 min | 660 / 8600 | 20.2 min |

Total: 8/14 successes, 109 model calls, 8903.0k input + 888.4k output tokens, $44.18 (API-equivalent, reported by the CLI), 2.58 h of model time.

## Per episode

| episode | success | claimed | failure | grader | rounds | programs (rejected) | waypoints run | calls | tokens in / out (cache read) | cost | model s | steps | wall s | video |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hanoi_n3/AgenticGenerated-v0_s0 | True | True |  | {"hanoi_moves": 7, "hanoi_violations": 0, "hanoi_optimal_moves": 7} | 2 | 1 (0) | 42 | 4 | 303.9k / 13.2k (199.9k) | $1.16 | 130.4 | 716/1600 | 156.0 | [mp4](hanoi_n3/AgenticGenerated-v0_s0/episode.mp4) |
| hanoi_n3/AgenticGenerated-v0_s1 | True | True |  | {"hanoi_moves": 7, "hanoi_violations": 0, "hanoi_optimal_moves": 7} | 2 | 1 (0) | 42 | 4 | 257.3k / 14.0k (173.1k) | $1.02 | 143.7 | 772/1600 | 171.4 | [mp4](hanoi_n3/AgenticGenerated-v0_s1/episode.mp4) |
| hanoi_n4/AgenticGenerated-v0_s0 | True | True |  | {"hanoi_moves": 15, "hanoi_violations": 0, "hanoi_optimal_moves": 15} | 3 | 2 (1) | 90 | 6 | 446.2k / 43.2k (283.8k) | $2.27 | 390.9 | 1620/3600 | 446.8 | [mp4](hanoi_n4/AgenticGenerated-v0_s0/episode.mp4) |
| hanoi_n4/AgenticGenerated-v0_s1 | True | True |  | {"hanoi_moves": 15, "hanoi_violations": 0, "hanoi_optimal_moves": 15} | 3 | 2 (1) | 77 | 6 | 487.8k / 43.1k (289.5k) | $2.55 | 399.3 | 1520/3600 | 446.4 | [mp4](hanoi_n4/AgenticGenerated-v0_s1/episode.mp4) |
| klotski_lift_l3/K5liftl3_medium-v0_s0 | True | True |  | {"klotski_moves": 6, "klotski_violations": 0, "klotski_optimal_moves": 6} | 4 | 3 (0) | 28 | 8 | 703.6k / 75.8k (495.3k) | $3.34 | 802.1 | 686/1960 | 835.1 | [mp4](klotski_lift_l3/K5liftl3_medium-v0_s0/episode.mp4) |
| klotski_lift_l3/K5liftl3_medium-v0_s1 | False | True | verification_error_or_unknown | {"klotski_moves": 7, "klotski_violations": 0, "klotski_optimal_moves": 6} | 6 | 5 (1) | 52 | 14 | 1118.6k / 200.5k (712.3k) | $7.53 | 2123.3 | 1150/1960 | 2179.4 | [mp4](klotski_lift_l3/K5liftl3_medium-v0_s1/episode.mp4) |
| klotski_push_l3/K5pushl3_medium-v0_s0 | True | True |  | {"klotski_moves": 6, "klotski_violations": 0, "klotski_optimal_moves": 6} | 3 | 2 (0) | 33 | 7 | 562.6k / 59.9k (369.3k) | $2.88 | 627.1 | 661/5880 | 661.7 | [mp4](klotski_push_l3/K5pushl3_medium-v0_s0/episode.mp4) |
| klotski_push_l3/K5pushl3_medium-v0_s1 | False | True | verification_error_or_unknown | {"klotski_moves": 6, "klotski_violations": 0, "klotski_optimal_moves": 6} | 6 | 5 (0) | 48 | 12 | 990.9k / 122.2k (641.9k) | $5.47 | 1299.6 | 1118/5880 | 1352.9 | [mp4](klotski_push_l3/K5pushl3_medium-v0_s1/episode.mp4) |
| sokoban_l3_cross/SokobanE1cl3cross-v0_s0 | True | True |  | {"sokoban_pushes": 4, "sokoban_violations": 0, "sokoban_deadlock": -1, "sokoban_optimal_pushes": 4} | 3 | 2 (0) | 18 | 7 | 528.1k / 26.1k (365.3k) | $1.95 | 294.2 | 318/4600 | 316.4 | [mp4](sokoban_l3_cross/SokobanE1cl3cross-v0_s0/episode.mp4) |
| sokoban_l3_cross/SokobanE1cl3cross-v0_s1 | True | True |  | {"sokoban_pushes": 4, "sokoban_violations": 0, "sokoban_deadlock": -1, "sokoban_optimal_pushes": 4} | 4 | 3 (0) | 21 | 9 | 756.8k / 31.1k (552.1k) | $2.43 | 351.5 | 457/4600 | 379.7 | [mp4](sokoban_l3_cross/SokobanE1cl3cross-v0_s1/episode.mp4) |
| sokoban_l5_goal_column/SokobanE1cl5goalcolumn-v0_s0 | False | True | verification_error_or_unknown | {"sokoban_pushes": 4, "sokoban_violations": 1, "sokoban_deadlock": -1, "sokoban_optimal_pushes": 6} | 2 | 1 (0) | 24 | 4 | 342.9k / 20.4k (191.8k) | $1.69 | 220.5 | 454/6600 | 238.7 | [mp4](sokoban_l5_goal_column/SokobanE1cl5goalcolumn-v0_s0/episode.mp4) |
| sokoban_l5_goal_column/SokobanE1cl5goalcolumn-v0_s1 | False | True | verification_error_or_unknown | {"sokoban_pushes": 5, "sokoban_violations": 2, "sokoban_deadlock": -1, "sokoban_optimal_pushes": 6} | 2 | 1 (0) | 18 | 5 | 470.8k / 15.8k (394.3k) | $1.04 | 169.5 | 268/6600 | 183.8 | [mp4](sokoban_l5_goal_column/SokobanE1cl5goalcolumn-v0_s1/episode.mp4) |
| sokoban_l7_open_four/SokobanE1cl7openfour-v0_s0 | False | False | manipulation_pose_error | {"sokoban_pushes": 1, "sokoban_violations": 1, "sokoban_deadlock": -1, "sokoban_optimal_pushes": 8} | 7 | 6 (0) | 80 | 14 | 1174.1k / 162.7k (705.6k) | $7.26 | 1706.4 | 710/8600 | 1752.6 | [mp4](sokoban_l7_open_four/SokobanE1cl7openfour-v0_s0/episode.mp4) |
| sokoban_l7_open_four/SokobanE1cl7openfour-v0_s1 | False | True | verification_error_or_unknown | {"sokoban_pushes": 5, "sokoban_violations": 4, "sokoban_deadlock": -1, "sokoban_optimal_pushes": 8} | 5 | 4 (0) | 40 | 9 | 759.3k / 60.4k (481.8k) | $3.59 | 643.5 | 610/8600 | 675.1 | [mp4](sokoban_l7_open_four/SokobanE1cl7openfour-v0_s1/episode.mp4) |

Models reported by the CLI: claude-haiku-4-5-20251001, claude-opus-5-5 (Claude Code also makes small Haiku calls of its own; their cost is included).
