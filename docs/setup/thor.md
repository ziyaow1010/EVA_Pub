# 在 Jetson Thor 上跑 SPAR + 本地 Qwen3.5（9B，可换 4B）：RSI 和直接测试

这份文档写给在 Thor 上做部署的 agent，也写给做实验的人。

**部署一次**（第 1–4 节）：
- 模型服务跑在 Thor 本机；
- 真机代码装好，相机和机械臂连上；
- 标定在位。agent 用 RealSense 深度做三维定位，这就是 SPAR 的深度方案。

**之后两种跑法用的是同一套部署**：
- **真机 RSI（多轮自我改进，主线）**：第 6 节，网页 `spar-rsi web`。
- **直接测试（分支）**：第 5 节，`spar-real run` 一条指令跑一个回合，什么都不学；第 7 节是用网页连续测多个任务。

9B 和 4B 两种跑法都支持，换模型只换配置和服务端的权重。

怎么装（容器还是 pip、用哪个镜像）由部署的人定。下面写的是**必须满足的要求**和**验收方法**。

## 0. 验收：四步都过就算部署好了

| # | 命令 | 应该看到 |
|---|---|---|
| 1 | `python3 scripts/rsi/check_vlm.py --url http://127.0.0.1:8301/v1` | 连得上，模型名是 `Qwen3.5-9B`（或 `Qwen3.5-4B`），并给出每秒词元数 |
| 2 | `.venv/bin/python scripts/rsi/check_planner.py --image <一张桌面照片> "put the carrot in the bowl"` | 最后一行是 `USABLE plan`，标注图上的圈落在对应物体上 |
| 3 | `.venv/bin/spar-real status --config configs/experiments/uf850_pickplace_qwen35_9b.yaml` | 两台相机和机械臂都连上，标定文件存在 |
| 4 | `.venv/bin/spar-real run --config configs/experiments/uf850_pickplace_qwen35_9b.yaml "put the carrot in the bowl" --dry-run` | 跑完不报错，打印出物体的三维位置和抓放位姿；机械臂不动 |

第 1、2 步不需要机器人，第 3、4 步需要接上相机和机械臂。

## 1. 模型权重：要和仿真实验用的完全一致

| | 9B | 4B |
|---|---|---|
| Hugging Face 仓库 | `Qwen/Qwen3.5-9B` | `Qwen/Qwen3.5-4B` |
| 版本（revision） | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| 大小 | 19 GB | 8.8 GB |

```bash
hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --local-dir ~/models/Qwen3.5-9B
hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --local-dir ~/models/Qwen3.5-4B
# 老版本 huggingface_hub 用 huggingface-cli download，参数相同

cd ~/models/Qwen3.5-9B && sha256sum -c - <<'EOF'
db6f444b43d318c92f360a13a25561a6a65b10c0631b8ed305a426dbaa6c380e  model.safetensors-00001-of-00004.safetensors
31c7d7e2dd5d207840b31cc59083c8f4c4718959149e0358c0364052bb9a0330  model.safetensors-00002-of-00004.safetensors
7ec36ba3a4176a44c3c0876ad80c56a2f70c84bf008d82e9501df642f17dadec  model.safetensors-00003-of-00004.safetensors
b62b0c4cd7e44edee103ee8f4fe225f246d5e768e07bfd5f25b63a8aa1fdd0c6  model.safetensors-00004-of-00004.safetensors
EOF
cd ~/models/Qwen3.5-4B && sha256sum -c - <<'EOF'
26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61  model.safetensors-00001-of-00002.safetensors
cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188  model.safetensors-00002-of-00002.safetensors
EOF
```

**不要用量化版做主测试**，包括 NVFP4、FP8 和 W4A16。Jetson AI Lab 给 Thor 推荐的是 NVFP4 版本，但那是另一份权重，结果没法和仿真里的 9B 对比。真想试速度，单独跑一组，结果分开记。

## 2. 模型服务：要求

**vLLM**：
- 版本要支持 `Qwen3_5ForConditionalGeneration`（带图像输入）。GPU 服务器上用的是 vLLM 0.31.0。
- Thor 上可用的来源：
  - Jetson AI Lab 的镜像 `ghcr.io/nvidia-ai-iot/vllm:latest-jetson-thor`（社区反映在 Thor 上比 NGC 镜像快）；
  - NGC 的 `nvcr.io/nvidia/vllm:<yy.mm>-py3`（多架构）。
- 也可以自己用 pip 装。

**启动参数**：和 `scripts/rsi/serve_vlm.sh` 一致。最省事的办法是在装了 `vllm` 的环境里直接运行这个脚本：

```bash
MODEL=~/models/Qwen3.5-9B PORT=8301 UTIL=0.3 bash scripts/rsi/serve_vlm.sh
MODEL=~/models/Qwen3.5-4B NAME=Qwen3.5-4B PORT=8301 UTIL=0.3 bash scripts/rsi/serve_vlm.sh     # 换 4B
```

它实际执行的是：

```
vllm serve <MODEL> --served-model-name Qwen3.5-9B --host 127.0.0.1 --port 8301 --max-model-len 32768 \
  --gpu-memory-utilization 0.3 --max-num-seqs 16 --default-chat-template-kwargs '{"enable_thinking": false}' \
  --reasoning-parser qwen3 --limit-mm-per-prompt '{"image": 8}'
```

**必须满足的**：
- **模型名**：`--served-model-name` 要和配置里的 `model` 一致，9B 是 `Qwen3.5-9B`，4B 是 `Qwen3.5-4B`。名字不对会返回 404 `model ... does not exist`。
- **端口**：只在本机 127.0.0.1:8301 监听。agent 跑在同一台机器上，不用开放到网络。如果 agent 在另一台机器上，用 `HOST=0.0.0.0 API_KEY=<口令>` 启动，再在 agent 那边设置 `SPAR_VLM_KEY=<口令>` 和 `SPAR_VLM_URL=http://<thor地址>:8301/v1`。
- **思考模式**：规划请求本身就带 `enable_thinking: false` 和 temperature 0。所以如果镜像里的 vLLM 不认 `--default-chat-template-kwargs`，去掉这个参数就行。

**Thor 上要注意的**：
- **显存**：Thor 的 CPU 和 GPU 共用内存，`UTIL` 设 0.3 左右（128 GB 的 30%，9B 够用）。
- **起不来**：报内存不够时，先 `sync && echo 3 | sudo tee /proc/sys/vm/drop_caches` 再起。
- **第一次请求很慢**：要编译、建 CUDA graph。先用第 0 节第 1 步预热一次。

**容器写法参考**（不强制）：

```bash
docker run -d --name spar-vlm --runtime nvidia --network host --shm-size 16g \
  -v ~/models:/models -v "$PWD":/spar ghcr.io/nvidia-ai-iot/vllm:latest-jetson-thor \
  bash -lc 'MODEL=/models/Qwen3.5-9B UTIL=0.3 bash /spar/scripts/rsi/serve_vlm.sh'
docker logs -f spar-vlm          # 看到 "Application startup complete" 就是起好了
docker stop spar-vlm && docker rm spar-vlm
```

**速度**：

| 在哪跑 | 每秒词元 | 一次规划（约 900 个词元） |
|---|---|---|
| GPU 服务器上的 9B（实测） | 53 | 约 18 秒 |
| Thor 上的 9B 原精度（粗估，按内存带宽 273 GB/s 算） | 十几个 | 1 分钟左右 |
| Thor 上的 4B（粗估） | 约快一倍 | — |

用第 0 节第 1 步的脚本实测后，把数字记下来。

**可选的加速**：Qwen3.5 自带多词元预测，可以做投机解码：

```
--speculative-config '{"method":"qwen3_next_mtp","num_speculative_tokens":2}'
```

- 在 temperature 0 下，输出理论上和不开时一样。
- 社区报告过：Thor 镜像加载某些 Qwen3.5 权重时，开这个会出错。
- 所以先不开。等一切跑通后再试，并用 `check_planner.py` 对比开和不开时的回答：物体和角色要一样，点的位置相差几十个像素以内。

## 3. 真机这边的 Python 环境

```bash
git clone -b real_RSI git@github.com:ziyaow1010/SPAR.git && cd SPAR
python3 -m venv .venv && .venv/bin/pip install -e ".[real,dev]"
```

- **pyrealsense2**：
  - Ubuntu 24.04（JetPack 7，glibc 2.39）：系统自带的 Python 3.12 加 PyPI 上的 pyrealsense2 就行。
  - Ubuntu 22.04：用 Python 3.10，并装 `pyrealsense2==2.56.5.9235`，见 `docs/setup/real_robot.md`。
- **不需要 GPU，也不需要 torch**：深度定位是 RealSense 深度加标定、纯 numpy 计算；模型只通过 HTTP 调用。
- **相机**：

  ```bash
  .venv/bin/python -c "import pyrealsense2 as rs; print([d.get_info(rs.camera_info.serial_number) for d in rs.context().devices])"
  # 应该有 215222078407（侧面）和 845112070404（手腕）
  ```

  一台都找不到时，装上 RealSense 的 udev 规则，再重新插拔相机：

  ```bash
  sudo curl -fsSL -o /etc/udev/rules.d/99-realsense-libusb.rules \
    https://raw.githubusercontent.com/IntelRealSense/librealsense/master/config/99-realsense-libusb.rules
  sudo udevadm control --reload-rules && sudo udevadm trigger
  ```

- **机械臂**：`ping 192.168.1.230`。
- **仓库测试**：`.venv/bin/python -m pytest -q tests` 应该全部通过，只有 LIBERO 那一个跳过。

## 4. 标定（深度方案的前提）

相机位姿在 `calibration/uf850_lab.yaml` 里，这个文件不在 git 里。

- **以前用过**：这台机器上以前用这套设备跑过 SPAR 的话，把旧目录里的 `calibration/` 整个拷过来。
- **没用过**：按 `docs/setup/real_robot.md` 的 "Calibration" 一节做。无标定板的方式 `spar-real calibrate --markerless` 机械臂不动。`spar-real calibrate` 会先检查已有的标定还能不能用，能用就不重做。
- **检查标定**：运行 `spar-real snapshot --config <配置>`，打开 `outputs/real/snapshot/side_base_frame.png`，看 10 cm 网格是不是平铺在桌面上、TCP 圈是不是落在夹爪指尖上。

## 5. 直接测试：一条指令一个回合（不带 RSI）

```bash
export SPAR_VLM_URL=http://127.0.0.1:8301/v1
CFG=configs/experiments/uf850_pickplace_qwen35_9b.yaml      # 4B：uf850_pickplace_qwen35_4b.yaml，服务端换成 4B
.venv/bin/spar-real status --config $CFG
.venv/bin/spar-real run --config $CFG "put the carrot in the blue bowl" --dry-run   # 只感知和规划，不动
.venv/bin/spar-real run --config $CFG "put the carrot in the blue bowl"             # 第一次移动前会问一次
.venv/bin/spar-real run --config $CFG "put the carrot in the blue bowl" --step      # 每一步都问
```

- **开始前**：机械臂放在起始位姿（`configs/real/uf850_lab.yaml` 里的 `home`），夹爪不要挡住侧面相机看物体。
- **停止**：Ctrl-C 会让机械臂停下，急停放在手边。
- **9B 和 4B 的配置**：只有模型名不同，其余设置完全一样，所以对比的就是模型本身。
- **同时起两个服务**：4B 可以起在另一个端口（例如 `PORT=8303`），跑 4B 时把 `SPAR_VLM_URL` 指过去。

**每个回合存在 `outputs/real/<时间>/`**：

| 文件 | 内容 |
|---|---|
| `episode.json` | 规划、每个物体的三维位置、抓放位姿、各阶段用时、agent 自己判断的成没成（`claimed_success`） |
| `overlay_grounding_a0.png` | 侧面画面，叠加用深度分割出的物体区域；圈是三维位置投回画面的位置。**看深度方案准不准主要看这张**：色块应盖住物体，圈应落在物体上 |
| `overlay_after_a0.png` | 执行后的画面 |
| `obs_*.npz` | 当时的彩色图、深度图、相机内参和位姿 |

**记成功率**：程序里没有自动评分，`claimed_success` 只是 agent 自己的说法。成没成由人记，建议每个任务跑 2 到 3 次，记成功与否和用时。想让网页帮你记，见第 7 节。

## 6. 真机 RSI：多轮自我改进（网页）

完整说明见 `docs/setup/real_rsi.md`。这里只写在 Thor 上要多准备的东西。

```bash
export SPAR_VLM_URL=http://127.0.0.1:8301/v1      # 9B 服务，同第 2 节
claude --version                                  # Opus 的组和成败判定走 Claude Code 命令行，要装好并登录
.venv/bin/spar-rsi web --exp configs/rsi/uf850_rsi.yaml --fake      # 先不接机器人把网页点一遍
.venv/bin/spar-rsi web --exp configs/rsi/uf850_rsi.yaml --dry-run   # 只规划不动，检查录像和判定用的图
.venv/bin/spar-rsi web --exp configs/rsi/uf850_rsi.yaml             # 浏览器打开 http://127.0.0.1:8765/，从第 0 轮开始
```

- **跑哪些组**：开始一轮时在网页上勾选。只跑 9B 就勾 `9b_fixed`、`9b_lessons`、`9b_knowledge` 三组，每轮 6 个回合。
- **换成 4B**：配置里 4B 的三组（`4b_fixed`、`4b_lessons`、`4b_knowledge`）是注释掉的，去掉注释就能用。它们读 `QWEN4B_URL`，所以 4B 和 9B 两个服务可以同时开着，例如 4B 在 8303 端口：

  ```bash
  MODEL=~/models/Qwen3.5-4B NAME=Qwen3.5-4B PORT=8303 UTIL=0.2 bash scripts/rsi/serve_vlm.sh
  export QWEN4B_URL=http://127.0.0.1:8303/v1
  ```

  只跑 4B 的话，就只勾 4B 的三组。
- **每轮的复盘也是这个模型做的**：开思考模式，最多 12000 个词元。在 Thor 上按每秒十几个词元算，9B 每组可能要 10 分钟以上，4B 大约快一倍。复盘在每轮跑完后进行，不占机械臂的时间。
- **CaPtain 组**：要另起 CaPtain-4B 服务，并设置 `CAPTAIN_URL`。不跑的话不勾这一组就行。

## 7. 可选：用网页连续测多个任务（直接测试的批量版）

```bash
.venv/bin/spar-rsi web --exp configs/rsi/uf850_9b_eval.yaml --fake    # 先不接机器人把网页点一遍
.venv/bin/spar-rsi web --exp configs/rsi/uf850_9b_eval.yaml           # 浏览器打开 http://127.0.0.1:8765/
```

- **和第 6 节的区别**：用的是同一个网页，但这份配置只有一组、只跑一轮，什么都不学。默认 8 个任务，每个跑 2 次。
- **网页做的事**：
  - 每个回合提示怎么摆场景，并录下两路相机的画面和机械臂动作；
  - 由 Opus 判定成没成，人可以改判。用 Opus 需要本机装好并登录 Claude Code；没有的话，把配置里的 `label` 改成 `human`，并删掉 `judge` 一段。
- **结果页**：给出每个任务的成功率和失败类别。
- **加 4B**：把配置里 4B 那一行的注释去掉。需要 4B 和 9B 两个服务同时起着，并设置 `QWEN4B_URL`。
- **换任务**：任务清单要换成桌上实际摆的物体。

## 8. 出问题时

| 现象 | 原因和办法 |
|---|---|
| `model ... does not exist`（404） | 服务端的模型名和配置不一致，见第 2 节 |
| 第 0 节第 2 步出现 `NOT usable` | 看打印出的 rationale。如果模型先写了一段文字、没给 JSON，多半是思考模式没关，或者 chat template 不对 |
| 规划超时（配置里上限 300 秒） | 速度太慢。看第 0 节第 1 步测出的每秒词元数；不到 10 的话，先试第 2 节的投机解码 |
| `spar-real status` 找不到相机 | udev 规则（第 3 节），或者 USB 没插在 USB 3 口上 |
| 物体的三维位置明显不对 | 先看标定（第 4 节的 snapshot），再看 `overlay_grounding_a0.png` 里的色块是不是盖住了物体 |
