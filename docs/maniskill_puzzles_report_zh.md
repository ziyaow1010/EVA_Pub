# SPAR 在 ManiSkill 智力题任务上的试跑报告：汉诺塔、华容道、推箱子

日期：2026-10-04 至 10-05。所有结果、视频和原始数据都在 `outputs/maniskill_spatial/` 下（本地，未上传）。

版本说明：
- **hard_v1** 用的是 SPAR 提交 `1fec9ba`。第 1–10 节讲的都是它。
- **hard_v2** 用的是最新提交 `90b4453`，其他设置和 v1 完全相同。v2 的结果和两版对比在第 11 节。

## 0. 两版对比一览

| | hard_v1（`1fec9ba`） | hard_v2（`90b4453`，最新） |
|---|---|---|
| 成功（结束时） | 9/14 | 8/14 |
| 成功（任意一步达成过） | 9/14 | 9/14 |
| 模型调用 | 69 次 | 109 次 |
| API 等价费用 | $27.17 | $44.18 |
| 模型时间 | 1.60 h | 2.58 h |

结论：新代码的成功率和 v1 持平，差的 1 集在 2 次试跑的噪声范围内；成本则高了约 60%。详见第 11 节。

## 1. 结论（hard_v1）

- **SPAR 能做这三类任务。** 在较难的关卡上跑了 14 集，成功 9 集。汉诺塔 N=3 / N=4、华容道（抬）L3、推箱子 L3 都是 2/2，而且每集都正好走了最优步数、0 违规。
- **失败分两类：**
  - 推箱子 L5 / L7（0/4）：agent 一次把箱子连推多格，评测器判为违规。最后箱子其实基本都推到了目标上。
  - 华容道（推）L3 有 1 集：夹不稳棋子上直径约 1.6 cm 的小柱子。
- **成本：** 平均每集 $1.94，模型思考约 5–10 分钟。时间的 94% 花在模型上，仿真、感知、录视频合计只占 6%。
- **样本很小：** 每个配置只跑了 2 次，所以只能说明"能不能做"，不能当成功率报告。

## 2. 测了什么、怎么测

### 2.1 方法

用的是 SPAR 的开放词表 agent（`spar.open.OpenAgent`），没有任何针对这些任务的技能。每一轮的流程是：

1. **看：** agent 得到一张侧视相机的图，以及从深度图测出的物体表（每个物体的 3D 位置和尺寸）。
2. **测：** 需要更多几何信息时，agent 在图上点几个像素，系统返回这些点的 3D 位置、表面法向和局部形状。
3. **写程序：** agent 根据测出的数字写一串 waypoint，包括夹爪到哪、朝向如何、何时开合、精度要求、被挡住时继续还是中止。
4. **执行：** 按程序执行，然后机械臂回到起始姿态。
5. **复核：** 下一轮 agent 对比执行前后的两张图和执行日志，判断任务是否已完成；没完成就继续规划。

模型是 `claude-opus-5-5`，通过本机的 Claude Code CLI 调用。

### 2.2 任务

任务目录见 `benchmarks/maniskill_spatial/`，任务配置来自 maniskill3-spatial-benchmark 的 `tasks_agentic`。

| 任务 | 关卡 | 最优步数 | 步数预算 | 评测器要求 | oracle 验证过 |
|---|---|---|---|---|---|
| 汉诺塔 | N=3 | 7 | 1600 | 必须正好最优步数，0 违规 | ✅ |
| 汉诺塔 | N=4 | 15 | 3600 | 同上 | ✅ |
| 华容道（抬棋子） | v7 L3 | 6 | 1960 | 0 违规（棋子只能沿一个方向滑过空格） | ✅ |
| 华容道（推棋子） | v7 L3 | 6 | 5880 | 同上 | ✅ |
| 推箱子 | L3 十字 | 4 推 | 4600 | 0 违规（只能由推块从正后方推一格） | ❌ |
| 推箱子 | L5 | 6 推 | 6600 | 同上 | ❌ |
| 推箱子 | L7 | 8 推 | 8600 | 同上 | ❌ |

- 三个评测器都**看过程**，不只看最终状态：汉诺塔会检查每一步是否合规，华容道和推箱子会统计步数和违规次数。
- 推箱子所有关卡都没有 oracle 成功过的记录。但这次 L3 的成功说明它的评测器能正常判出成功。
- 华容道还有 v6 的 L4 / L5 两关，但没有 demo（没被 oracle 验证过），所以这次没测。

### 2.3 设置，以及和基准默认值的不同

| 项目 | 本次设置 | 基准默认 | 原因 |
|---|---|---|---|
| 相机分辨率（侧视和腕部） | 512 px | 128 px | 棋盘在画面里只占约 1/4，128 px 下模型看不清 |
| agent 最多轮数 | 6 | 3 | 默认上限下一集最多做十几步，汉诺塔 N=4 需要 15 步 |
| 每个程序最多 waypoint | 48 | 24 | 同上 |
| 步数预算 | 任务自己的 | — | 没改 |
| 机械臂起始姿态 | 任务自己的 | — | 没改。汉诺塔和推箱子开局时，机械臂会挡住一部分棋盘 |
| prompt 和其他参数 | 没改 | — | — |
| 每个配置跑几次 | 2 次（seed 0、1） | — | 只做可行性检查。这几个关卡的布局是固定的，两次之间的差异只来自模型的随机性 |

用到的配置文件是 `examples/maniskill/configs/spar_maniskill_open_long.yaml`。

## 3. 结果

### 3.1 较难关卡（hard_v1）

| 任务 | 成功 | 评测器（步数 / 违规） | agent 自评 |
|---|---|---|---|
| 汉诺塔 N=3 | **2/2** | 7/0，7/0 | 2 次都说成功，正确 |
| 汉诺塔 N=4 | **2/2** | 15/0，15/0 | 2 次都说成功，正确 |
| 华容道（抬）L3 | **2/2** | 6/0，6/0 | 2 次都说成功，正确 |
| 华容道（推）L3 | 1/2 | 成功那次 9/0（多走了 3 步，但这关不要求最优）；失败那次 5/0 | 2 次都判断正确 |
| 推箱子 L3 | **2/2** | 4/0，4/0 | 2 次都说成功，正确 |
| 推箱子 L5 | 0/2 | 4/1，4/1 | 2 次都说成功，**判断错误** |
| 推箱子 L7 | 0/2 | 5/2，5/2 | 2 次都说成功，**判断错误** |

总计 9/14。agent 自评和评测器结论一致的有 10/14。不一致的 4 集全部是推箱子：箱子到位了，但过程中有违规。

### 3.2 最简单关卡的快速测试（v0，默认 3 轮）

| 任务 | 成功 | 每集费用 |
|---|---|---|
| 汉诺塔 N=2 | 2/2 | $0.89、$0.91 |
| 推箱子 L1 | 2/2 | $1.06、$0.68 |
| 华容道（推）L1 | 0/2 | $1.51、$1.28 |

v0 是在修复 token 统计之前跑的，所以它的 token 数偏低。费用不受影响，因为费用一直直接取自 CLI 的报告。

## 4. 成本统计（hard_v1）

### 4.1 总计

| 项目 | 数值 |
|---|---|
| 模型调用 | 69 次，每集平均 4.9 次 |
| 输入 token | 4.79M（其中缓存读 61%，缓存写 39%） |
| 输出 token | 0.55M（其中 thinking 占 74%） |
| 费用 | **$27.17**：每集 $1.94，每次调用 $0.39 |
| 总耗时 | 1.71 h，其中模型 1.60 h（94%）；仿真、感知、渲染、录视频共 6.5 min（6%） |
| 机器人实际动作 | 8.6 min 仿真时间，共 10,298 个控制步（20 Hz） |

- 费用是 Claude Code CLI 按 API 价格折算的，里面也包含 CLI 自己调用 Haiku 的少量费用。
- 7 个配置是并行跑的，最长的那个配置两集加起来约 30 分钟。

### 4.2 按任务（每集平均）

| 任务 | 轮数 | 调用 | 输入 token | 输出 token | 费用 | 模型时间 | 总耗时 | 控制步数 / 预算 |
|---|---|---|---|---|---|---|---|---|
| 汉诺塔 N=3 | 2.0 | 3.0 | 174k | 12.0k | $0.74 | 2.1 min | 2.4 min | 740 / 1600 |
| 汉诺塔 N=4 | 3.0 | 5.0 | 364k | 40.9k | $2.17 | 6.5 min | 7.2 min | 1474 / 3600 |
| 华容道（抬）L3 | 2.0 | 3.5 | 216k | 50.0k | $1.88 | 8.6 min | 9.0 min | 597 / 1960 |
| 华容道（推）L3 | 5.0 | 8.5 | 605k | 79.3k | $3.70 | 14.4 min | 15.2 min | 1032 / 5880 |
| 推箱子 L3 | 2.5 | 3.0 | 178k | 9.4k | $0.57 | 1.8 min | 2.0 min | 282 / 4600 |
| 推箱子 L5 | 3.5 | 5.5 | 404k | 25.8k | $1.90 | 4.6 min | 5.0 min | 541 / 6600 |
| 推箱子 L7 | 3.5 | 6.0 | 456k | 56.9k | $2.62 | 10.0 min | 10.4 min | 482 / 8600 |

所有集用掉的控制步数都不到预算的一半，步数预算不是限制因素。

### 4.3 单次模型调用（69 次）

| | 平均 | 中位数 | P90 | 最大 |
|---|---|---|---|---|
| 延迟 | 83 s | 58 s | 208 s | 341 s |
| 输入 token | 69.5k | 69.8k | 93.4k | 105.8k |
| 输出 token | 8.0k | 5.2k | 19.9k | 35.0k |
| 费用 | $0.39 | $0.38 | $0.68 | $0.87 |

### 4.4 成功集 vs 失败集（每集平均）

| | 集数 | 调用 | 费用 | 模型时间 |
|---|---|---|---|---|
| 成功 | 9 | 3.7 | $1.38 | 5.1 min |
| 失败 | 5 | 7.2 | $2.94 | 9.9 min |

失败的集要反复重试，费用和时间大约是成功集的两倍。

### 4.5 摊到每一步（只算成功的集，按最优步数平均）

| 任务 | 每步费用 | 每步模型时间 | 每步控制步数 |
|---|---|---|---|
| 汉诺塔 N=3 | $0.11 | 18 s | 106 |
| 汉诺塔 N=4 | $0.14 | 26 s | 98 |
| 华容道（抬）L3 | $0.31 | 86 s | 100 |
| 华容道（推）L3 | $0.29 | 84 s | 134 |
| 推箱子 L3 | $0.14 | 26 s | 71 |

华容道每步花的模型时间是汉诺塔的 3–4 倍：模型要先在 4×4 的格子里把整盘棋解出来，thinking token 明显更多。

## 5. 失败分析

下面每个失败都对照过评测器代码、agent 的程序和执行日志。

### 5.1 推箱子 L5 / L7：一口气连推多格（4 集）

- **评测器怎么判：** 箱子停稳后才登记它所在的格子。每次换格必须同时满足三条：只移动一格、方向是直线、推块正好在箱子刚离开的那一格。
- **agent 做了什么：** 以 L5 seed 0 为例，第 1 轮的程序里有一个 waypoint `push_o9_x`，把箱子沿 +x 一口气推了 3 格才停。评测器只看到箱子从一格直接到了 3 格之外，于是记 **1 次推动加 1 次违规**。这也是为什么记下的推动次数（4 次）比最优解（6 次）还少。
- **算谁的问题：** 指令原文是 "Drive the red handled block into a crate to move it one square"，明确说了一次推一格，所以主要是 agent 没照字面执行。另一方面，按推箱子本身的规则，连推 3 格就等于连续 3 次合法推动，只是这个评测器要求每推一格都停稳。
- **agent 自评为什么错：** 它只检查了箱子最后是不是都在目标上，没有检查过程是否合规。

### 5.2 华容道（推）L3 seed 0：夹不稳小柱子（1 集）

- 前 5 步都按规则走对了（0 违规），卡在最后一步：把 2×2 的红块推到出口。
- 第 2 到第 6 轮，agent 每轮都换一种办法去夹或推红块上的小柱子（直径约 1.6 cm），每次都失败：
  - 手指夹偏，滑动时柱子从指间脱出；
  - 手指闭合后的间隙只有 1.4 cm，柱子是从手指中间穿过去的；
  - 推的时候手指往下沉，把整块棋子压在底板上，推不动。
- agent 每轮的诊断都是对的，但测出来的柱子位置有几毫米误差，达不到稳稳夹住所需的精度。6 轮用完后，agent 自己也判了失败。
- 这是全场最贵的一集：13 次调用，$5.67，模型时间 20.5 分钟。

### 5.3 华容道（推）L1（快速测试，2 集，原因不同）

- **seed 0：** agent 夹着红块先往 +x 滑，再往 +y 滑，中间没有松开。评测器只在棋子松开并停稳后才读位置，所以把这一下看成"斜着跳两格"，判 1 次违规。指令只写了 "pieces may only slide through empty cells"，没说每走一步要松开。这一条属于指令和评测器对不上，不完全是 agent 的问题。"抬"模式每走一步都会把棋子放下，所以不会遇到这个问题。
- **seed 1：** agent 认错了出口，把红块推到了 −y 那边的墙边（出口其实在 +y 那边），还自评成功了。这是看图识别出错。

## 6. 视频和数据在哪

视频和数据都在 `outputs/maniskill_spatial/hard_v1/` 目录下：

| 文件 | 内容 |
|---|---|
| [index.html](../outputs/maniskill_spatial/hard_v1/index.html) | 14 个视频放在一页，用浏览器直接打开 |
| [SUMMARY_zh.md](../outputs/maniskill_spatial/hard_v1/SUMMARY_zh.md) | 结果摘要 |
| [STATS_zh.md](../outputs/maniskill_spatial/hard_v1/STATS_zh.md) | 全部统计表，包括每一集的明细 |
| [stats_episodes.csv](../outputs/maniskill_spatial/hard_v1/stats_episodes.csv) | 每集一行、26 个字段，可以直接用 Excel 打开 |
| [REPORT.md](../outputs/maniskill_spatial/hard_v1/REPORT.md) | 脚本自动生成的英文表格 |
| `<任务>/<集>/episode.mp4` | 视频 |
| `<任务>/<集>/episode.json` | 这一集的完整记录：每轮的判断、程序、测量值、执行日志、每次模型调用的用量、评测器计数 |
| `<任务>.log` | 运行日志 |

**视频画面：** 左边是侧视相机，右边是腕部相机。顶部状态栏实时显示步数、仿真时间、模型调用次数、累计 token 和费用。每次模型调用后插入一张 2.5 秒的卡片，显示这次调用的耗时、token、费用，以及 agent 的判断、策略和要执行的 waypoint。视频按 20 fps 实时播放，每段 0.2–1.6 分钟。

每个视频的直接链接：

| 任务 | seed 0 | seed 1 |
|---|---|---|
| 汉诺塔 N=3 | [✅](../outputs/maniskill_spatial/hard_v1/hanoi_n3/AgenticGenerated-v0_s0/episode.mp4) | [✅](../outputs/maniskill_spatial/hard_v1/hanoi_n3/AgenticGenerated-v0_s1/episode.mp4) |
| 汉诺塔 N=4 | [✅](../outputs/maniskill_spatial/hard_v1/hanoi_n4/AgenticGenerated-v0_s0/episode.mp4) | [✅](../outputs/maniskill_spatial/hard_v1/hanoi_n4/AgenticGenerated-v0_s1/episode.mp4) |
| 华容道（抬）L3 | [✅](../outputs/maniskill_spatial/hard_v1/klotski_lift_l3/K5liftl3_medium-v0_s0/episode.mp4) | [✅](../outputs/maniskill_spatial/hard_v1/klotski_lift_l3/K5liftl3_medium-v0_s1/episode.mp4) |
| 华容道（推）L3 | [❌](../outputs/maniskill_spatial/hard_v1/klotski_push_l3/K5pushl3_medium-v0_s0/episode.mp4) | [✅](../outputs/maniskill_spatial/hard_v1/klotski_push_l3/K5pushl3_medium-v0_s1/episode.mp4) |
| 推箱子 L3 | [✅](../outputs/maniskill_spatial/hard_v1/sokoban_l3_cross/SokobanE1cl3cross-v0_s0/episode.mp4) | [✅](../outputs/maniskill_spatial/hard_v1/sokoban_l3_cross/SokobanE1cl3cross-v0_s1/episode.mp4) |
| 推箱子 L5 | [❌](../outputs/maniskill_spatial/hard_v1/sokoban_l5_goal_column/SokobanE1cl5goalcolumn-v0_s0/episode.mp4) | [❌](../outputs/maniskill_spatial/hard_v1/sokoban_l5_goal_column/SokobanE1cl5goalcolumn-v0_s1/episode.mp4) |
| 推箱子 L7 | [❌](../outputs/maniskill_spatial/hard_v1/sokoban_l7_open_four/SokobanE1cl7openfour-v0_s0/episode.mp4) | [❌](../outputs/maniskill_spatial/hard_v1/sokoban_l7_open_four/SokobanE1cl7openfour-v0_s1/episode.mp4) |

快速测试（v0）的结果在 `outputs/maniskill_spatial/v0/`，那批没有录视频。

如果要在自己的电脑上看，把整个 `hard_v1` 目录拷下来，`index.html` 里的视频链接才能正常工作。

## 7. 怎么复现

环境是 `SB`（`/opt/conda/envs/SB/bin/python`）。接入说明见 [eval_on_maniskill.md](eval_on_maniskill.md)。

```bash
cd /workspace/ghsun/000_ziyao_spar
PY=/opt/conda/envs/SB/bin/python
B=/workspace/ghsun/000_benchmark/maniskill3-spatial-benchmark/tasks_agentic
C=examples/maniskill/configs/spar_maniskill_open_long.yaml

# 一个配置：汉诺塔 N=4，两次，录视频，步数预算用任务自己的
$PY examples/maniskill/run_episode.py --task $B/e1d_flat_hanoi_n4/output/deterministic_tabletop/config.yml \
    --config $C --camera-px 512 --max-steps 3600 --seeds 0-1 --video --out outputs/maniskill_spatial/hard_v1/hanoi_n4

# 全部 7 个配置并行跑：tasks.txt 每行是 "名字 配置路径 步数预算"
while read tag yml steps; do
  $PY examples/maniskill/run_episode.py --task $yml --config $C --camera-px 512 --max-steps $steps \
      --seeds 0-1 --video --out outputs/maniskill_spatial/hard_v1/$tag > outputs/maniskill_spatial/hard_v1/$tag.log 2>&1 &
done < outputs/maniskill_spatial/hard_v1/tasks.txt; wait

# 汇总：生成 REPORT.md 和 index.html
python3 examples/maniskill/make_report.py outputs/maniskill_spatial/hard_v1
```

- 已经有 `episode.json` 的集会被跳过，所以中断后重跑同一条命令就会接着跑。
- 换一个输出目录（`--out`）就会从头重跑。
- 要测其他关卡，把 `--task` 换成别的配置即可。可用的关卡见 `benchmarks/maniskill_spatial/tasks.json`。

## 8. 本地代码改动（都没有 commit）

SPAR 是 ziyao 的仓库，下面这些改动都只在本地：

| 文件 | 改动 |
|---|---|
| `src/spar/planning/claude.py` | （v2 起基于最新的 `90b4453`）**修了 token 统计。** 原来只记录没走缓存的那部分输入 token，一次调用的输入实际约 5.5 万，记下来的只有几个。现在加上了缓存读写、thinking token、API 延迟和实际使用的模型 id。只改记账，不影响方法的行为 |
| `examples/maniskill/` | ManiSkill 接入层（新增）：backend、`run_episode.py`（支持 `--video`，记录费用、时间和评测器计数）、`video.py`、`make_report.py`、`make_stats.py`、各个配置文件、示例任务 |
| `docs/eval_on_maniskill.md` | 接入使用文档 |
| `docs/maniskill_puzzles_report_zh.md` | 本文 |

## 9. 局限和注意事项

- **样本量：** 每个配置只跑了 2 次，关卡布局又是固定的，所以这些结果不能当成功率。要报成功率，需要更多次数和更多关卡，并且先冻结方法再在没看过的 seed 上测。
- **和基准设置不同：** 相机分辨率和 agent 上限都改过，见 2.3 节。和别的方法对比时必须注明。
- **起始姿态遮挡：** 汉诺塔和推箱子开局时机械臂挡住了一部分棋盘。这次 agent 靠测点拿到了需要的 3D 位置，没受影响，但遮挡本身是存在的。
- **规划器隔离：** 之前代码检查时指出过，Claude Code CLI 规划器没有沙箱，模型理论上能读这台机器上的任何文件。这次把本机上全部 97 个规划器会话（包括 v0、hard_v1 和接入测试）的记录都审计了一遍：每次只用 Read 读了本次调用目录下的输入图片（`image_0.png` / `image_1.png`），没有读其他文件，也没有调用 Bash、Grep 等其他工具，所以没有信息泄露。不过机制上仍然没有隔离，正式评测时最好改用 API 规划器，或者给 CLI 限制可读路径。
- **v0 的 token 数：** 统计有缺陷，只有费用可信。

## 10. 下一步建议（都还没做）

1. **推箱子：** 让 agent 每推一格停一下，可以在程序层面拆成单格 waypoint，或者在 prompt 里强调"一推一格、每格停稳"。预计能修好 L5 和 L7。改完需要在新的 seed 上重测。
2. **华容道推模式：** 夹柱子之前先用腕部相机凑近测一次位置（pick_place agent 已经有这个功能，开放 agent 还没有），或者改成从侧面推棋子本身，不去夹柱子。
3. **agent 自评：** 复核时除了看最终状态，还要检查过程是否合规（比如每步是不是只走了一格）。
4. **扩大测试：** 更多 seed，再加上华容道 v6 的 L4 / L5（需要先确认能用 oracle 解出来）以及其他任务类别。

## 11. hard_v2：用最新代码重跑（`90b4453`）

### 11.1 新代码改了什么

ziyao 在 10-04 晚上的提交 `90b4453` 改的是开放 agent：
- **分诊调用：** 规划前先调用一次模型，评估任务难度，再从知识库 `src/spar/open/knowledge/*.md`（11 个条目）里挑相关条目放进 prompt。规划过程中 agent 也可以按 id 再要更多条目。
- **复核轮：** 判断任务完成之前可以先做测量。
- **执行检查：** 到达每个 waypoint 时检查手指开度，发现抓丢了就中止当前程序。

知识库检查过了：内容全是通用操作经验（推、滑、夹稳、手的避让、容器、多步任务等），没有提到汉诺塔、华容道、推箱子，也没有这些任务的解法，所以没有泄露。

v2 的其他设置和 v1 完全一样，见 2.3 节。

### 11.2 结果对比

| 任务 | v1 成功 | v2 成功 | v1 任意一步 | v2 任意一步 | v1 每集调用 | v2 每集调用 | v1 每集费用 | v2 每集费用 | v1 每集模型时间 | v2 每集模型时间 |
|---|---|---|---|---|---|---|---|---|---|---|
| 汉诺塔 N=3 | 2/2 | 2/2 | 2/2 | 2/2 | 3.0 | 4.0 | $0.74 | $1.09 | 2.1 min | 2.3 min |
| 汉诺塔 N=4 | 2/2 | 2/2 | 2/2 | 2/2 | 5.0 | 6.0 | $2.17 | $2.41 | 6.5 min | 6.6 min |
| 华容道（抬）L3 | 2/2 | 1/2 | 2/2 | 1/2 | 3.5 | 11.0 | $1.88 | $5.43 | 8.6 min | 24.4 min |
| 华容道（推）L3 | 1/2 | 1/2 | 1/2 | 2/2 | 8.5 | 9.5 | $3.70 | $4.17 | 14.4 min | 16.1 min |
| 推箱子 L3 | 2/2 | 2/2 | 2/2 | 2/2 | 3.0 | 8.0 | $0.57 | $2.19 | 1.8 min | 5.4 min |
| 推箱子 L5 | 0/2 | 0/2 | 0/2 | 0/2 | 5.5 | 4.5 | $1.90 | $1.37 | 4.6 min | 3.2 min |
| 推箱子 L7 | 0/2 | 0/2 | 0/2 | 0/2 | 6.0 | 11.5 | $2.62 | $5.43 | 10.0 min | 19.6 min |
| **合计** | **9/14** | **8/14** | **9/14** | **9/14** | 69 次 | 109 次 | $27.17 | $44.18 | 1.60 h | 2.58 h |

- **成功率：** 按"任意一步达成过"算，两版都是 9/14。按"结束时"算 v2 少 1 集，在每个配置只跑 2 次的噪声范围内。
- **成本：** v2 多出 40 次调用。其中 14 次是分诊（每集 1 次），其余 26 次来自测量轮变多（带测量的轮次从 23 增加到 37）和 agent 额外请求知识条目（共 9 次）。
- **分诊没有区分度：** 14 集全部被判成 `hard`。每集都选了 `multi_step` 条目，10 集选了 `pushing_sliding`。

### 11.3 v2 的失败原因

| 集 | 原因 |
|---|---|
| 推箱子 L5 seed 0、seed 1，L7 seed 1 | 和 v1 一样，被判违规（分别 1、2、4 次）。v2 的 agent 已经把推动拆成一格一个 waypoint，但机械臂到了一格马上推下一格，箱子在中间格没停稳。评测器要求速度低于 0.05 m/s 才登记格子，所以看到的仍是一次跨多格。光拆细动作不够，每推一格都必须真的停下来 |
| 推箱子 L7 seed 0 | 第一轮执行出了状况，红色推块似乎被碰倒了。之后每一轮都在尝试抓它，6 轮都没抓到，agent 最后自己判了失败。这一集用了 14 次调用、$7.26、28 分钟 |
| 华容道（推）L3 seed 1 | **其实已经成功过一次**：第 1 轮就把红块推到了出口格，评测器当时判成功。但 agent 把 "slide the red block to the marked exit" 理解成"从出口推出去"，又花了 4 轮把红块推出了棋盘，结束时被判失败 |
| 华容道（抬）L3 seed 1 | 也把指令理解成"从出口出去"，过程中把红块撬翻在墙上，最后推出了棋盘，全程没有达到过成功状态。这一集用了 14 次调用、$7.53、35 分钟，是 v2 里最贵的一集 |

### 11.4 v2 的亮点和新问题

- **亮点：** 华容道（推）L3 seed 0 在 v1 里卡在夹不住小柱子，用了 13 次调用、$5.67 仍然失败；v2 用 7 次调用、按最优步数完成了。可能和"抓丢就中止"或 `grip_security` 知识条目有关，但只有 1 集，不能下结论。
- **新问题：** "to the marked exit"有歧义。评测器要求红块停在出口格上，agent 却两次理解成"从出口出去"（真实的华容道规则里曹操确实要走出去）。建议在任务指令里写清楚，比如 "onto the marked exit cells, staying on the board"。在此之前，华容道的结果最好同时报"结束时"和"任意一步"两个口径。

### 11.5 v2 的文件

都在 `outputs/maniskill_spatial/hard_v2/` 下：
- [SUMMARY_zh.md](../outputs/maniskill_spatial/hard_v2/SUMMARY_zh.md)：v2 总结和对比
- [STATS_zh.md](../outputs/maniskill_spatial/hard_v2/STATS_zh.md)：全部统计
- [stats_episodes.csv](../outputs/maniskill_spatial/hard_v2/stats_episodes.csv)：每集一行的原始数据
- [index.html](../outputs/maniskill_spatial/hard_v2/index.html)：14 个视频（视频卡片上会显示分诊结果和选中的知识条目）

每集的视频和完整记录在 `<任务>/<集>/episode.mp4` 和 `episode.json`。

复现时，把第 7 节命令里的 `--out` 换成 `hard_v2`，并确认代码是 `90b4453` 即可。统计用 `python3 examples/maniskill/make_stats.py <目录>` 生成。
