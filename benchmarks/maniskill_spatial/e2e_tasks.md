# e2e prompt-generated tasks (one row per distinct prompt)

123 distinct prompts from 317 evaluable runs (verdict `ok`) under `/workspace/ghsun/000_benchmark/0929_localvlm/runs`. `run` is the representative run (a replay-verified ee-delta dataset preferred); every run of the prompt is in `tasks.json` (`all_run_dirs`) and `raw/e2e_runs.json`. `held-out` = the prompt belongs to a frozen held-out set.

| id | prompt | success | mode | held-out | runs | dataset | run |
|---|---|---|---|---|---|---|---|
| e2e_000 | Catch the ball rolling down the ramp before it reaches the far edge. | generated | tabletop | - | 9 | ok 5ep | `r14/D4` |
| e2e_001 | Put the banana in the bowl. | all_in_container | house | HELDOUT3 | 2 | ok 5ep | `dev/auto_smoke1` |
| e2e_002 | Put the lemon to the left of the pear. | place_relative | house | - | 1 | ok 5ep | `dev/auto_smoke2` |
| e2e_003 | Stack the three wooden blocks. | stack_tower | house | - | 1 | ok_joint 5ep | `dev/auto_smoke4` |
| e2e_004 | Put the red cube on the green pad. | place | house | - | 19 | ok 5ep | `s1/S02_A1` |
| e2e_005 | Lift the smallest of the three cubes. | lift | tabletop | HELDOUT | 1 | ok 5ep | `h1/HA2` |
| e2e_006 | Put the green block behind the red block. | place_relative | tabletop | HELDOUT | 1 | ok 5ep | `h1/HA3` |
| e2e_007 | Stack the red cube on the blue cube. | stack_tower | tabletop | HELDOUT | 1 | ok 5ep | `h1/HA4` |
| e2e_008 | Put the lemon in the bowl. | all_in_container | tabletop | HELDOUT | 3 | ok 5ep | `h1/HA6` |
| e2e_009 | The soup can has fallen over. Set it upright. | upright | tabletop | HELDOUT | 1 | ok 5ep | `h1/HA7` |
| e2e_010 | Move the two red cubes onto the red pad and the blue cube onto the blue pad. | place_multi | tabletop | HELDOUT | 1 | ok 4ep | `h1/HA8` |
| e2e_011 | Put the apple to the right of the mug. | place_relative | tabletop | HELDOUT | 1 | ok 5ep | `h1/HB1` |
| e2e_012 | Put the tennis ball in the box. | all_in_container | tabletop | HELDOUT | 1 | ok 5ep | `h1/HB2` |
| e2e_013 | Place the marker pen on the plate. | place | tabletop | HELDOUT | 1 | ok 5ep | `h1/HB4` |
| e2e_014 | Pull the drawer open. | open_joint | tabletop | HELDOUT | 1 | ok_joint 4ep | `h1/HD1` |
| e2e_015 | Put the small cube into the drawer. | in_drawer | tabletop | HELDOUT | 1 | ok_joint 4ep | `h1/HD2` |
| e2e_016 | 把红色方块放到绿色垫子上。 | place | tabletop | HELDOUT | 1 | ok 5ep | `h1/HZ1` |
| e2e_017 | 把三个方块叠成一座塔，最大的在最下面。 | stack_tower | tabletop | HELDOUT | 1 | ok 5ep | `h1/HZ2` |
| e2e_018 | Put the purple cube onto the orange pad. | place | tabletop | HELDOUT2 | 2 | ok 5ep | `h2rag/JA1` |
| e2e_019 | Pick up the tallest cylinder. | lift | tabletop | HELDOUT2 | 2 | ok 5ep | `h2rag/JA2` |
| e2e_020 | Place the white block in front of the black block. | place_relative | house | HELDOUT2 | 4 | ok 5ep | `s1/S36_JA3` |
| e2e_021 | Put the green cube on top of the yellow cube. | stack_tower | tabletop | HELDOUT2 | 2 | ok 5ep | `h2rag/JA4` |
| e2e_022 | Remove both spheres from the blue mat. | count_in_zone | tabletop | HELDOUT2 | 2 | ok 5ep | `h2rag/JA5` |
| e2e_023 | Drop the peach into the bowl. | all_in_container | tabletop | HELDOUT2 | 2 | ok 5ep | `h2rag/JA6` |
| e2e_024 | The can is lying down; stand it up. | upright | tabletop | HELDOUT2 | 2 | ok 5ep | `h2rag/JA7` |
| e2e_025 | Put each cube on the pad of its own colour. | place_multi | tabletop | HELDOUT2 | 2 | ok 5ep | `h2rag/JA8` |
| e2e_026 | Put the pear to the left of the bowl. | place_relative | tabletop | HELDOUT2 | 2 | ok 5ep | `h2rag/JB1` |
| e2e_027 | Place the baseball in the bowl. | all_in_container | tabletop | HELDOUT2 | 2 | ok 5ep | `h2rag/JB2` |
| e2e_028 | Put the apple and the lemon into the box, and keep the orange out. | all_in_container | tabletop | HELDOUT2 | 1 | ok 5ep | `h2/JB3` |
| e2e_029 | Set the mug on the plate. | place | house | HELDOUT2,HELDOUT5 | 3 | ok 5ep | `h5/MA02` |
| e2e_030 | Place the red cube at the centre of the triangle formed by the three blue cubes. | generated | tabletop | HELDOUT2 | 1 | ok 5ep | `h2/JC3` |
| e2e_031 | Put the green cube closer to the robot than the red cube, and the red cube closer to the robot than the blue cube. | generated | tabletop | HELDOUT2 | 2 | ok 5ep | `h2/JC6` |
| e2e_032 | Open the drawer and drop the red cube into it. | in_drawer | tabletop | HELDOUT2 | 2 | ok 2ep | `h2/JD2` |
| e2e_033 | Catch the rolling ball. | generated | tabletop | HELDOUT2 | 2 | ok 5ep | `h2rag/JD3` |
| e2e_034 | 把蓝色的球放进碗里。 | all_in_container | tabletop | HELDOUT2 | 2 | ok 5ep | `h2rag/JZ1` |
| e2e_035 | 把绿色方块放在红色方块的左边。 | place_relative | tabletop | HELDOUT2 | 2 | ok 5ep | `h2/JZ2` |
| e2e_036 | Stack two of the cubes and put the third cube right next to the stack. | composite | tabletop | HELDOUT2 | 1 | ok 5ep | `h2rag/JC4` |
| e2e_037 | Put the orange cylinder on the purple pad. | place | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KA01` |
| e2e_038 | Lift the widest box. | lift | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KA02` |
| e2e_039 | Place the small sphere to the right of the large cube. | place_relative | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KA03` |
| e2e_040 | Put the blue block behind the yellow cylinder. | place_relative | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KA04` |
| e2e_041 | Stack the red, green and blue cubes with red at the bottom and blue on top. | stack_tower | tabletop | HELDOUT3 | 1 | ok 4ep | `h3/KA05` |
| e2e_042 | Take all the cubes off the grey mat. | count_in_zone | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KA06` |
| e2e_043 | Leave exactly one sphere on the mat. | count_in_zone | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KA07` |
| e2e_044 | Put the strawberry into the bowl. | all_in_container | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KA08` |
| e2e_045 | Stand the tipped-over soup can upright. | upright | tabletop | HELDOUT3 | 1 | ok 3ep | `h3/KA09` |
| e2e_046 | Put the two green cubes on the green pad and the red cube on the red pad. | place_multi | tabletop | HELDOUT3 | 1 | ok 4ep | `h3/KA10` |
| e2e_047 | Put the cube between the two spheres. | place_relative | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KA11` |
| e2e_048 | Pick up the cylinder that is not blue. | lift | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KA13` |
| e2e_049 | Move the yellow cube in front of the green cube. | place_relative | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KA14` |
| e2e_050 | Place the lemon to the left of the mug. | place_relative | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KB03` |
| e2e_051 | Put the pear and the plum in the basket. | all_in_container | tabletop | HELDOUT3 | 1 | ok 3ep | `h3/KB04` |
| e2e_052 | Put the strawberry and the lemon into the bowl but not the apple. | all_in_container | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KB06` |
| e2e_053 | Put the tennis ball into the mug. | all_in_container | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KB08` |
| e2e_054 | Put the toy airplane on the plate. | place | tabletop | HELDOUT3 | 1 | ok 1ep | `h3/KB09` |
| e2e_055 | Move the scissors onto the book. | place | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KB10` |
| e2e_056 | Put the golf ball between the two cans. | place_relative | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KB11` |
| e2e_057 | Put the peach on the coaster. | place | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KB12` |
| e2e_058 | Arrange the four cubes in a straight line. | generated | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KC01` |
| e2e_059 | Put the three spheres in a triangle with sides of about 10 cm. | generated | tabletop | HELDOUT3 | 1 | ok 4ep | `h3/KC03` |
| e2e_060 | Sort the cubes by size from left to right. | generated | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KC05` |
| e2e_061 | Put the green cube as far from the robot as possible. | generated | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KC07` |
| e2e_062 | Arrange the three cubes in a circle around the sphere. | generated | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KC10` |
| e2e_063 | Group the cubes on one side of the table and the spheres on the other side. | generated | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KC12` |
| e2e_064 | Put the small cube on top of the large cube and put a sphere to the left of the stack. | composite | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KC13` |
| e2e_065 | Place the two cubes 5 cm apart. | generated | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KC14` |
| e2e_066 | Turn the lying soup can upside down. | generated | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KC15` |
| e2e_067 | Put the three cubes in a row with the red one in the middle. | generated | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KC16` |
| e2e_068 | Open the drawer halfway. | open_joint | tabletop | HELDOUT3 | 1 | ok 2ep | `h3/KD01` |
| e2e_069 | Pull out the drawer and put the lemon in it. | in_drawer | tabletop | HELDOUT3 | 1 | ok_joint 5ep | `h3/KD02` |
| e2e_070 | Put the red cube in the drawer. | in_drawer | tabletop | HELDOUT3 | 1 | ok_joint 5ep | `h3/KD03` |
| e2e_071 | Catch the ball before it falls off the ramp. | generated | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KD04` |
| e2e_072 | Grab the ball as it rolls down the slope. | generated | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KD05` |
| e2e_073 | 把黄色的圆柱放到蓝色垫子上。 | place | tabletop | HELDOUT3 | 1 | ok 2ep | `h3/KZ01` |
| e2e_074 | 把最小的方块拿起来。 | lift | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KZ02` |
| e2e_075 | 把苹果放进碗里，把香蕉留在外面。 | all_in_container | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KZ03` |
| e2e_076 | 把三个方块排成一条直线。 | generated | tabletop | HELDOUT3 | 1 | ok 5ep | `h3/KZ04` |
| e2e_077 | Put the pink cube on the white pad. | place | tabletop | HELDOUT4 | 1 | ok 5ep | `h4/LA1` |
| e2e_078 | Place the green sphere to the left of the red box. | place_relative | tabletop | HELDOUT4 | 1 | ok 5ep | `h4/LA3` |
| e2e_079 | Stack the yellow cube on top of the purple cube. | stack_tower | house | HELDOUT4 | 1 | ok 5ep | `h4/LA4` |
| e2e_080 | Move every sphere off the orange mat. | count_in_zone | tabletop | HELDOUT4 | 1 | ok 5ep | `h4/LA5` |
| e2e_081 | Put the plum into the bowl. | all_in_container | house | HELDOUT4 | 1 | ok_joint 5ep | `h4/LA6` |
| e2e_082 | The soup can is on its side. Make it stand up. | upright | tabletop | HELDOUT4 | 1 | ok 5ep | `h4/LA7` |
| e2e_083 | Put the blue cube between the red block and the green block. | place_relative | house | HELDOUT4 | 1 | ok_joint 5ep | `h4/LA8` |
| e2e_084 | Put the apple on the plate. | place | tabletop | HELDOUT4 | 1 | ok 5ep | `h4/LB1` |
| e2e_085 | Put the mug to the right of the bowl. | place_relative | tabletop | HELDOUT4 | 1 | ok_joint 5ep | `h4/LB3` |
| e2e_086 | Put the strawberry in the mug. | all_in_container | tabletop | HELDOUT4 | 1 | ok 5ep | `h4/LB5` |
| e2e_087 | Place the orange between the two cans. | place_relative | house | HELDOUT4 | 1 | ok 5ep | `h4/LB6` |
| e2e_088 | Arrange the four cubes in a square. | generated | tabletop | HELDOUT4 | 1 | ok 5ep | `h4/LC1` |
| e2e_089 | Put the red cube so that it touches the green cube. | generated | tabletop | HELDOUT4 | 1 | ok 5ep | `h4/LC3` |
| e2e_090 | Put the two blue cubes on either side of the red cube, all in a row. | composite | tabletop | HELDOUT4 | 1 | ok 5ep | `h4/LC5` |
| e2e_091 | Open the drawer. | open_joint | tabletop | HELDOUT4 | 1 | ok_joint 4ep | `h4/LD1` |
| e2e_092 | Put the green cube in the drawer. | in_drawer | tabletop | HELDOUT4 | 1 | ok_joint 4ep | `h4/LD2` |
| e2e_093 | Catch the ball rolling down the ramp. | generated | tabletop | HELDOUT4 | 1 | ok 5ep | `h4/LD3` |
| e2e_094 | 把绿色方块放到红色垫子上。 | place | house | HELDOUT4 | 1 | ok_joint 5ep | `h4/LZ1` |
| e2e_095 | Put the apple in the bowl. | all_in_container | house | HELDOUT5 | 1 | ok_joint 4ep | `h5/MA01` |
| e2e_096 | Put the strawberry and the lemon into the bowl. | all_in_container | house | HELDOUT5 | 1 | ok 5ep | `h5/MA05` |
| e2e_097 | Put the sponge to the right of the bowl. | place_relative | house | HELDOUT5 | 1 | ok 5ep | `h5/MA07` |
| e2e_098 | Put the apple on the red pad and the lemon on the yellow pad. | place_multi | house | HELDOUT5 | 1 | ok 5ep | `h5/MA14` |
| e2e_099 | Put the plum between the apple and the pear. | place_relative | house | HELDOUT5 | 1 | ok 5ep | `h5/MC01` |
| e2e_100 | Stack the green block on top of the orange block. | stack_tower | house | HELDOUT5 | 1 | ok_joint 5ep | `h5/MP01` |
| e2e_101 | Put the marker to the left of the roll of tape. | place_relative | house | HELDOUT5F | 1 | ok_joint 5ep | `h5f/FA05` |
| e2e_102 | Stack the three cubes with the largest at the bottom and the smallest on top. | stack_tower | house | - | 15 | ok 5ep | `s1/S09_A3` |
| e2e_103 | Put the yellow cube between the two white cylinders. | place_relative | house | - | 15 | ok 5ep | `s1/S11_A4` |
| e2e_104 | Sort the red and the blue cube onto the mat of the matching colour. | place_multi | tabletop | - | 16 | ok 5ep | `r14/A5` |
| e2e_105 | Pick up the mug and set it down on the coaster. | place | tabletop | - | 13 | ok 3ep | `r14/B1` |
| e2e_106 | Put the three cans into the crate. | all_in_container | tabletop | - | 4 | ok 5ep | `r11/B5` |
| e2e_107 | Split the objects into two groups by size, one group on each mat. You decide where the cutoff is. | generated | tabletop | - | 4 | ok 5ep | `r11/C8` |
| e2e_108 | Put the object in the box. | all_in_container | tabletop | - | 12 | ok 5ep | `r14/E2` |
| e2e_109 | Pick up the only sphere on the table. | lift | tabletop | - | 13 | ok 5ep | `r14/A2` |
| e2e_110 | Leave exactly two blocks on the mat and take the others off it. | count_in_zone | tabletop | - | 10 | ok 5ep | `r14/A6` |
| e2e_111 | Put all the food into the bowl and nothing else. | all_in_container | tabletop | - | 3 | ok 4ep | `r11/A7` |
| e2e_112 | The bottle is lying on its side. Stand it upright. | upright | house | - | 12 | ok 5ep | `s1/S18_A8` |
| e2e_113 | Set the place: put the fork to the left of the plate and the knife to its right. | composite | tabletop | - | 4 | ok 4ep | `r12/B4` |
| e2e_114 | Arrange the three cubes in a straight line, evenly spaced. | generated | house | - | 9 | ok 5ep | `s1/S27_C1` |
| e2e_115 | Build a pyramid: three cubes side by side, with one cube resting on top of the middle one. | generated | tabletop | - | 4 | ok 5ep | `r14/C6` |
| e2e_116 | Of the fruit on the table, put only the citrus into the basket. | all_in_container | tabletop | - | 8 | ok 5ep | `r13/B6` |
| e2e_117 | Push the red block to the edge of the table but do not let it fall off. | generated | tabletop | - | 4 | ok 5ep | `r13/C7` |
| e2e_118 | Open the drawer and put the small box inside it. | in_drawer | tabletop | - | 9 | ok 1ep | `r8/D1` |
| e2e_119 | Put the screwdriver into the toolbox. | all_in_container | tabletop | - | 3 | ok 5ep | `r14/B2` |
| e2e_120 | Place the four blocks in a ring around the centre marker, roughly evenly spaced. | generated | tabletop | - | 5 | ok 4ep | `r14/C2` |
| e2e_121 | Lay the long rod across the two blocks so that it bridges them and does not touch the table. | generated | tabletop | - | 3 | ok 5ep | `r14/C3` |
| e2e_122 | Push the two spheres together until they touch, without putting one on top of the other. | generated | tabletop | - | 1 | ok 2ep | `r9/C5` |
