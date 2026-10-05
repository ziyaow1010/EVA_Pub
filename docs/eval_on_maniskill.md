# 在 ManiSkill3 上评测 SPAR

本文说明怎样把 SPAR 接到 ManiSkill3 仿真器上，在你自己的任务上跑评测。接入代码在 `examples/maniskill/`，已在本机的 `SB` 环境（mani_skill 3.0.1 / sapien 3.0.3）上跑通。验证日期：2026-10-04。

## 1. 已验证的结果

示例任务为 `examples/maniskill/tasks/put_red_cube_on_tray.yml`：红、绿两个方块，要求把红方块放到 3 cm 高的托盘上。

| 检查 | 结果 |
|---|---|
| 标定：SPAR 从深度测出的物体 vs 仿真真值 | 中心 xy 误差 1.8 mm，顶面高度误差 +2.0 mm |
| 伺服：平移 15 cm 加转 45°，再回到原位 | 每段 22 步到位，位置误差小于 3 mm，转角误差 0.5° |
| 夹爪 | 闭合宽度 0.000 m，张开宽度 0.080 m |
| 管线检查：目标点由仿真真值投影给出，不调用模型 | 10/10，每集约 180 个控制步 |
| 完整方法：Claude Code CLI 规划，pick_place 技能 | 3/3（seed 0-2）。每集 1 次模型调用，延迟 16-17 s，费用 0.08-0.36 USD |
| 开放词表 agent（`spar.open`），由模型自己写 waypoint | 1/1（seed 3）。2 轮，费用 0.58 USD，延迟 34 s |

这些数字只能说明接入代码跑通了，不是评测结果：样本太少，而且示例任务是我们自己写的。

## 2. 结构

```
任务 YAML（maniskill3-spatial-benchmark 格式）或任意 ManiSkill env id
   │  sb_tasks.load_task：注册任务，取出指令（task_description）
   ▼
ManiSkillSim（harness 侧）── 持有 gym env、最后一次 info（其中有 success）、步数和步数预算
   │
   ├─ ManiSkillBackend（方法侧，实现 spar.backends.RobotBackend）
   │     只读取 sensor_data、sensor_param 和机器人自身状态；用 pd_ee_delta_pose 控制手臂
   │        ▼
   │   SparAgent（pick_place）或 OpenAgent（spar.open）
   │
   └─ ManiSkillEvaluatorPort ── agent 跑完后才读取 success 和 success_once
```

LIBERO 接入用的是同一种拆分（`spar_bench/libero/env.py`）。`env.step` 返回的 `info` 里有评测器的 `success`，这个字段只能留在 harness 里，任何情况下都不能传给 agent。

## 3. 环境

不需要另建环境，直接用 `SB` 即可。SPAR 只依赖 numpy、scipy、pyyaml 和 pillow，这些 `SB` 里都有。

```bash
PY=/opt/conda/envs/SB/bin/python
cd /workspace/ghsun/000_ziyao_spar
# 脚本会自行把 src/ 加进 sys.path，不需要安装。如果想安装，用 --no-deps，避免改动 SB 的 numpy 1.26：
# $PY -m pip install -e . --no-deps
```

- **规划器为 Claude Code CLI**（默认配置）：在配置里写 `agent.planner.cli_path`，本机是 `/root/.local/bin/claude`。消耗的是这台机器上 Claude Code 账号的额度。`local_work_dir` 必须在本地盘上，放在 NFS 上 CLI 会卡住。
- **规划器为 Anthropic API**：先 `$PY -m pip install anthropic`，再把 `kind` 改成 `claude_api`，并在 `model` 里写死具体的模型 id。
- **规划器为开源 VLM**（vLLM 部署）：`kind: openai_compat`，写法参照 `configs/experiments/libero_object_qwen3vl.yaml`。
- **渲染**：使用 `render_backend="cuda:0"`。不要设置 `SAPIEN_DISABLE_RAY_TRACING`。如果报 "Render Error" 或 "failed to find a rendering device"，先检查宿主机驱动版本和容器里的图形库版本是否一致。

## 4. 快速开始（三条命令）

```bash
T=examples/maniskill/tasks/put_red_cube_on_tray.yml
C=examples/maniskill/configs

# 1) 检查接入层，并打印依赖相机和机器人的配置值（约 1 分钟）
$PY examples/maniskill/check_backend.py --task $T --gt-actor obj_red

# 2) 管线检查，不调用模型：目标点由仿真真值投影得到。这是特权信息，只能用于检查管线
$PY examples/maniskill/run_episode.py --task $T --config $C/spar_maniskill_gtprompts.yaml \
    --gt-prompts obj_red tray --seeds 0-9 --out outputs/maniskill/gt_check

# 3) 完整方法
$PY examples/maniskill/run_episode.py --task $T --config $C/spar_maniskill_claude_code.yaml \
    --seeds 0-2 --out outputs/maniskill/demo
```

每集一个目录，内容包括：
- `episode.json`：plan、每次 attempt 的 grounding、执行和 verification、`usage`（模型调用次数、延迟、费用）、`evaluation`；
- `obs_*.npz` 和 `overlay_*.png`；
- `events_*.jsonl`。

`--out` 目录下还有一个 `summary.jsonl`。已经有 `episode.json` 的 seed 会被跳过，所以中断后直接重跑同一条命令即可续跑。

## 5. 接入你自己的任务

### 5.1 任务从哪来

**方式 A：SB 格式的 YAML**（推荐）。把示例任务 YAML 复制一份来改。

- `task_description` 就是传给 agent 的指令，要写成自然语言，并且包含完成任务所需的全部信息。
- `success` 是官方评测，可以使用 SB 支持的任意类型（`all_in_container`、`place_relative`、`lift` 等）。
- 加载器要求 YAML 里有 `solver` 和 `data` 两个块。SPAR 不用它们，按示例写占位内容即可。
- `robot.uid` 应为 `panda_wristcam`。`panda` 也能用，但没有腕部相机，SPAR 的 wrist look 会被跳过。

**方式 B：ManiSkill 内置任务或已注册的 env id。** 这类 env 自身没有语言指令，需要自己提供：

```bash
$PY examples/maniskill/run_episode.py --env-id StackCube-v1 --instruction "put the red cube on the green cube" \
    --config $C/spar_maniskill_claude_code.yaml --seeds 0-4 --out outputs/maniskill/stackcube
```

### 5.2 相机

- **SPAR 依赖侧视相机的 RGB-D。** 默认使用 `base_camera`。如果名字不同，在配置的 `benchmark.maniskill.side_camera` 里改。
- **分辨率至少 256 px。** SB 的默认值 128 px 对规划器太小。可以在 YAML 的 `camera.base_camera.width/height` 里改，也可以加 `--camera-px 256`，这个参数会同时作用于侧视相机和腕部相机。SPAR 的几何计算对分辨率没有要求。
- **规划器看到的是侧视 RGB 放大 3 倍后的图。** LIBERO 接入里规划器看的是重新渲染的 1024 px 原生高清图，这里没有实现这一步。如果需要，可以加一个与侧视相机同位姿、只出 RGB 的高分辨率 sensor，再把它的名字传给 `ManiSkillBackend(hires_camera=...)`。
- **规划器 prompt 里写死了一句** "The robot base is the grey pedestal at the far side of the scene (top of the image)"（`src/spar/planning/vlm.py`）。SB 默认相机位于 +x、朝 -x 看，机器人底座投影到 (128, 86) 附近，这句话成立。如果你的相机从侧面或背面拍，这句话就错了，要么调整相机位置，要么改 prompt（改 prompt 就是改方法本身，需要记录下来）。
- **`perception.view_dir_xy`** 是侧视相机朝向在底座坐标系水平面上的投影，`check_backend.py` 会打印出来。相机位置变了，这个值要跟着改。

### 5.3 先跑 check_backend

```bash
$PY examples/maniskill/check_backend.py --task 你的任务.yml --gt-actor 某个物体名
```

依次核对以下几项：

1. `nominal_tool_quat_xyzw` 是否等于 `examples/maniskill/configs/maniskill_panda.yaml` 里的值。初始关节角不同时，这个值会变，变了就改。
2. `view_dir_xy` 改到实验配置的 `perception.view_dir_xy`。
3. table z：SB 桌面任务的桌面在底座坐标系 z≈0。如果是 scene 模式（放在家具上），桌面高度不同，要检查 `workspace_bounds_m.z` 是否仍然覆盖物体。
4. 标定误差应为几个毫米。超过 1 cm 说明相机内参或外参的约定不对，需要先修好再往下跑。
5. 伺服应在几十步内到位。

`--gt-actor` 会读取仿真里的真实位姿，只能用于标定，不能出现在方法里。

### 5.4 选择 agent

| agent | 配置 | 适用任务 |
|---|---|---|
| `SparAgent` | `spar_maniskill_claude_code.yaml` | 恰好一次 pick-and-place（"put/place X in/on Y"）。规划器的技能库只有 `pick_place`，任务不是这种形式时，规划器会返回 `unsupported` |
| `OpenAgent` | `spar_maniskill_open_claude_code.yaml`（`open_agent.enabled: true`） | 其他任务：推、拉抽屉、多物体、堆叠等。每轮由模型自己写 waypoint，每集 2 到 7 次调用 |

两者都可以先用 `--gt-prompts` 做管线检查，但只有 `SparAgent` 走的是 prompt 路径。`OpenAgent` 不使用 `--gt-prompts`。

### 5.5 读结果

- `success`：agent 结束时任务的 success flag，是主指标。
- `evaluation.success_once`：过程中任意一步达成过 success，对应 ManiSkill 的 `success_once` 约定。报告时要说明用的是哪一个。
- `claimed_success`：agent 自己的判断，`None` 表示无法验证。与评测器的一致性记在 `verifier_vs_evaluator`。
- `failure_category`：方法侧的失败分类，例如 `grasp_failure`、`segmentation_error`、`unsupported`、`timeout`、`infrastructure_failure`。
- 成功率可以用 `summary.jsonl` 统计，也可以 `grep success */episode.json`。仓库里的 `spar report` 是给 LIBERO 写的，但读的也是 `episode.json`，可以直接试 `spar report --runs <out> --output <dir>`。

## 6. 公平评测清单（防止信息泄露）

正式评测之前逐项核对：

- **不要把评测信息传给 agent。**
  - `info`（含 success 和 SB 的评测字段）、`obs["extra"]`（内置任务里常有 `goal_pos` 或 `obj_pose`），以及 `env.unwrapped` 上的物体位姿，都只能由 harness 读取。
  - `ManiSkillBackend` 只读 `sensor_data`、`sensor_param`、`agent.robot` 和 `agent.tcp`。以后修改 backend 时也要遵守这一点。
- **`--gt-prompts` 和 `--gt-actor` 属于 oracle。** 结果里会标成 `targeting_source: oracle_gt_prompts`，不能作为方法结果报告。
- **Claude Code CLI 没有沙箱。** `ClaudeCodePlanner` 用 `--allowedTools Read` 启动 CLI，模型理论上能读这台机器上的任何文件，CLI 也会加载 `~/.claude` 下的用户配置。跑完之后审计一次：

  ```bash
  grep -ho '"file_path":"[^"]*"' ~/.claude/projects/-tmp-spar-agent-io-ask*/*.jsonl | sort | uniq -c
  ```

  每次调用都应该只读了自己的 `image_N.png`。本文的 3 集已经审计过，结果干净。如果是正式评测，更好的做法是用 API 规划器，或者给 CLI 设置单独的 `CLAUDE_CONFIG_DIR` 并限制 Read 的路径。
- **步数预算会进入 prompt。** `OpenAgent` 的 prompt 会告诉模型 "you have N steps left"，N 来自 `benchmark.maniskill.max_steps`。这一点要在论文里说明，或者固定为方法自己的常数。
- **冻结之后再测。** 调 prompt 或参数用一组 seed（dev），报告用另一组没看过的 seed（test）。根据 test 结果修改了 prompt 之后，那组 test 就不再算 held-out。
- **模型版本。** CLI 配置里的 `model: opus` 是别名，不固定版本。正式结果要用 API 规划器并写死模型 id，或者至少记录 CLI 版本和日期。
- **报告分辨率。** 写清规划器看到的图像分辨率，以及对比方法看到的分辨率。

## 7. ManiSkill 与 LIBERO 的约定差异

下表是写接入层时遇到的差异，都已经在 `backend.py` 里处理。换机器人或换 ManiSkill 版本时，需要重新核对。

| 项目 | LIBERO（robosuite） | ManiSkill3 |
|---|---|---|
| 深度 | 用 `get_real_depth_map` 转换，单位 m | `sensor_data[cam]["depth"]`，int16，单位 **mm** |
| 图像方向 | 原点在左下，需要 `[::-1]` 翻转 | 已经是左上原点，不用翻转 |
| 相机参数 | 从 MuJoCo 模型读取，主点要加 (-0.5, -1.0) 的偏移 | `intrinsic_cv`；`extrinsic_cv`（world→OpenCV 相机坐标，3x4），不需要偏移（实测误差 2 mm） |
| 四元数 | xyzw | ManiSkill 的 `Pose.q` 是 **wxyz**；SPAR 内部统一用 xyzw |
| TCP | `grip_site` | `panda_hand_tcp`（z 轴为接近方向，y 轴为夹爪闭合方向，与 SPAR 的工具坐标系约定一致） |
| 初始姿态下的工具朝向 | `[1, 0, 0, 0]`，夹爪沿底座 y 轴闭合 | `[0.7071, 0.7071, 0, 0]`，夹爪沿底座 **x** 轴闭合 |
| 手臂控制 | OSC_POSE delta，每步最多 5 cm | `pd_ee_delta_pose`，归一化到 ±0.1 m / ±0.1 rad；backend 把每步限制在 2 cm / 0.1 rad |
| 旋转增量的符号 | 与命令一致 | 实测为**反号**：动作 v 会让 TCP 转 -v，backend 发送前已取反 |
| 夹爪动作 | +1 闭合 | **+1 张开，-1 闭合** |
| 夹爪宽度 | `qpos[0] - qpos[1]` | `qpos[-2] + qpos[-1]` |
| 手掌和手指几何 | 手掌底面在 TCP 上方 0.031 m | 手掌底面在 TCP 上方 0.037 m；手指伸到 TCP 下方 0.0095 m（已写入 `maniskill_panda.yaml`） |
| 控制频率 | 20 Hz | 20 Hz |

臂展参数 `reach.max_wrist_distance_m: 0.74` 是在 LIBERO 里测的。两边是同一条 Panda 手臂，但如果你的物体离底座很远，最好重新测一次。

## 8. 常见问题

- **加载 YAML 时报 `KeyError: 'solver'`**：SB 加载器要求 YAML 里有 `solver` 和 `data` 两个块，按示例补上即可。
- **不是 Panda 的机器人**：需要修改三处：
  - 在 robot yaml 里重测 `gripper_occupancy`。方法见 check 脚本的写法：取手掌和手指 link 的碰撞网格，变换到 TCP 坐标系后取范围。
  - 确认 TCP 坐标系满足 z 轴为接近方向、y 轴为闭合方向。
  - 重新确认夹爪动作的符号和旋转增量的符号。
- **GPU 仿真或多环境并行**：backend 只支持 `num_envs=1`、`sim_backend="physx_cpu"`。要并行，就开多个进程，每个进程跑不同的 seed。
- **规划器返回 `unsupported` 或 `ambiguous`**：任务不是一次 pick-and-place，或者指令有歧义。前者换用 `OpenAgent`，后者改写 `task_description`。
- **CLI 卡住**：`local_work_dir` 放在了 NFS 上，改到 `/tmp` 下。
- **一开始就已经成功的场景**：harness 会把 settle 阶段结束前的 `success_once` 清零，但 `success`（结束时的值）仍可能为真。生成任务时应该排除这类 seed。

## 9. 文件

| 文件 | 内容 |
|---|---|
| `examples/maniskill/backend.py` | `ManiSkillSim`、`ManiSkillBackend`、`ManiSkillEvaluatorPort`、`make_maniskill_environment` |
| `examples/maniskill/sb_tasks.py` | 注册 SB YAML 任务或内置 env id，取出指令 |
| `examples/maniskill/check_backend.py` | 坐标系、标定、伺服和夹爪的检查，打印需要填入配置的值 |
| `examples/maniskill/run_episode.py` | 跑多个 seed，支持续跑；写 `episode.json` 和 `summary.jsonl` |
| `examples/maniskill/configs/maniskill_panda.yaml` | 机器人配置（实测值） |
| `examples/maniskill/configs/spar_maniskill_*.yaml` | 实验配置：Claude Code / 开放 agent / GT prompt 管线检查 |
| `examples/maniskill/tasks/put_red_cube_on_tray.yml` | 示例任务 |
