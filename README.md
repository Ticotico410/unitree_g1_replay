# G1 参考数据回放

可迁移交付包见同级目录 [`../unitree_sonic_reply`](../unitree_sonic_reply/README.md)（含 SONIC + 本仓库 + 环境/复现说明；可用 `scripts/package_unitree_sonic_reply.sh` 重新同步）。

## 环境配置

本仓库 + 同级 SONIC（`GR00T-WholeBodyControl`）创建 `.venv`

```bash
cd unitree_g1_replay

# 创建 .venv，安装回放依赖，并以 editable 方式安装 SONIC 自带的 unitree_sdk2py（含 cyclonedds）
bash scripts/setup_venv.sh --sonic-root ../GR00T-WholeBodyControl

source .venv/bin/activate
python -m pip install -U huggingface_hub   # 仅下载数据/模型时需要
```

所有命令都先 `source .venv/bin/activate`（不要用 conda `base`：其 pyarrow 过旧，读 LeRobot v3 parquet 会报 `Repetition level histogram size mismatch`）。若 SONIC 不在默认相对路径，改传 `--sonic-root`。

## 数据下载

```bash
# 从 Hugging Face 下载公开回放数据
git lfs install
git clone https://huggingface.co/datasets/Ticotico410/g1_ref_data data/g1_ref_data
```

## 505_smpl_885 & SONIC 数据回放

### 两种 action 的差异

| 运控 | 505_smpl_885 | SONIC |
| --- | --- | --- |
| 关节旋转 | `actions.frame_axis` 为 24×3 Y-up 轴角，单位弧度。第 0 项是根朝向，其余项是相对父关节的局部旋转 | `smpl_pose[N,21,3]` 取关节 1–21，根朝向单独走 `body_quat_w` |
| 关节点 | `actions.frame_pos` 为 82D 兼容字段，包含 24 点、根四元数与 6 路 885 腕参考 | `smpl_joints[N,24,3]` 使用 SONIC 自带的骨架做 FK，包含 22 个身体点与 SMPL-X 关节 39、54 两个拇指末端，最后变换到 SONIC 的根局部坐标 |
| 根朝向 | Y-up 根轴角在 `frame_axis[:3]` | `body_quat_w[N,4]` 为 WXYZ，按 `Rx(+90°) × R_root_y × R_smpl_base⁻¹` 转换。局部点保留上游 FK 根点偏置 |
| 腕参考 | 可选的 `wrist_q_ref` 为 885 GMR 顺序（Lr,Lp,Ly,Rr,Rp,Ry） | `joint_pos[N,29]` 优先写入录制的 GMR `wrist_q_ref`（Isaac 索引 23–28：左 roll、右 roll、左 pitch、右 pitch、左 yaw、右 yaw），仅在缺失参考的帧用肘 swing + 腕欧拉估计。`smpl_joints` 的腕和拇指端点由标准 SONIC 骨架 FK 生成 |
| 时间 | 优先读取 `sample_time_ns`。采集帧率以时间戳和元数据为准 | 控制频率 50 Hz，轴角用 SLERP 重采样。编码器读取从当前帧起连续 10 帧，片尾保持最后一帧 |

参考 [885 录制字段](../wbc_505_smpl_885_cpp/src/record.cpp#L1330)、[SONIC PICO 输入处理](../GR00T-WholeBodyControl/gear_sonic/scripts/pico_manager_thread_server.py#L461)、[SONIC v3 协议](../GR00T-WholeBodyControl/docs/source/tutorials/zmq.md#protocol-v3--joint--smpl-combined-encode-mode-2)。

### 运行工作流

在 `unitree_g1_replay` 下运行。脚本默认使用同级 `GR00T-WholeBodyControl`；`deploy_sonic.sh` 若发现 `policy/release` / `planner` 缺 ONNX，会自动从本机 Hugging Face 缓存（`nvidia/GEAR-SONIC`）软链过去。 [SONIC 模型下载](../GR00T-WholeBodyControl/docs/source/getting_started/download_models.md)

离线 MuJoCo rollout 从 MCAP 第一帧的 `states.robot_q_current` 初始化 G1 浮动基座和 29 个关节。SONIC decoder 的关节观测和动作历史使用 IsaacLab 顺序，输出的 29 路动作转回 Unitree 电机顺序后再驱动 MuJoCo。`--encoder-mode g1` 也会把录制关节重排为 IsaacLab 顺序后送入 encoder。旧版转换脚本生成的数据需要从原始 MCAP 重新转换。

转换使用 885 原始身体局部旋转，在 SONIC 模板上做 FK，保留标准骨长；GMR 腕参考通过 `joint_pos` 输入 encoder。MuJoCo/`robot_qpos` 与真机 token 回放的腰部由 SONIC decoder 输出。

885 MCAP 转换默认使用 SONIC v1.1 encoder。转换器按 v1.1 的 1751 维观测布局，以当前机器人的航向计算参考根朝向，保留参考本身的俯仰和横滚。生成的 token 需配套 v1.1 decoder，episode 元数据中的 `sonic_policy` 记录了模型版本。 [SONIC v1.1 模型与部署说明](https://huggingface.co/nvidia/GEAR-SONIC#sonic-v11-inference)

```bash
hf download nvidia/GEAR-SONIC \
  sonic_v1_1/model_encoder.onnx sonic_v1_1/model_decoder.onnx sonic_v1_1/observation_config.yaml \
  --local-dir ../GR00T-WholeBodyControl/gear_sonic_deploy/policy
```

```bash
source .venv/bin/activate

# 将 885 MCAP 转成 LeRobot v3.0 格式
python 885_to_sonic_convert.py \
  --input ../../datasets/data_convert/data/episode_0000.mcap \
  --output data/sonic_demo/episode_0000_lerobot_v3 \
  --format lerobot_v3 \
  --model-dir ../GR00T-WholeBodyControl/gear_sonic_deploy/policy/sonic_v1_1

# 885：四路相机 + 录制 G1 + 885 SMPL 骨骼
python replay.py \
  --replay 885 \
  --885-data ../../datasets/data_convert/data/episode_0000.mcap

# sonic：885 相机 + SONIC G1 + SONIC SMPL 骨骼
python replay.py \
  --replay sonic \
  --885-data ../../datasets/data_convert/data/episode_0000.mcap \
  --sonic-data data/sonic_demo/episode_0000_lerobot_v3

# sync：同窗对比 885 录制 G1/SMPL 与 SONIC G1/SMPL
python replay.py \
  --replay sync \
  --885-data ../../datasets/data_convert/data/episode_0000.mcap \
  --sonic-data data/sonic_demo/episode_0000_lerobot_v3 \
  --log logs/episode_0000.png
```

省略 `--input` 时优先使用 `data/episode_0000.mcap`，其次工作区样例。可传多个 MCAP 写入同一个 `--output` 数据集。可用 `--model-dir` 指定模型目录。三种 `--replay` 都自带 MuJoCo，无需 `--mujoco`；默认暂停，空格后播放；左右键步进，`Q` 退出。

### Unitree HF LeRobot → SONIC LeRobot v3

将已下载的 Unitree G1 LeRobot v3（含 `action.frame_axis` / `robot_q_current` / `robot_wrist_ref` / `action.hand`）转成与上面相同的 SONIC token 数据集，供 `replay.py` / `replay_real_sonic.py` 使用。若源数据把浮动基座高度 `qpos[2]` 置 0（仅保留平面里程计），转换时会用 G1 FK 把脚抬到地面附近，避免 MuJoCo 从地下起步后整体漂起：

```bash
source .venv/bin/activate

# 默认转换 episode 0 → data/sonic_demo/episode_0000_lerobot_v3
python unitree_lerobot_to_sonic_convert.py \
  --input ../../datasets/data_convert/G1_WBT_SMPL_Brainco_Walk_To_Table_Put_Cups_And_Rack_Plates_In_Dishwasher \
  --episodes 0 \
  --output data/sonic_demo/episode_0000_lerobot_v3

# 多集写入同一数据集，或 --per-episode 拆成 episode_XXXX_lerobot_v3
# python unitree_lerobot_to_sonic_convert.py --episodes 0-3 --output data/sonic_demo/unitree_g1_wbt_lerobot_v3
# python unitree_lerobot_to_sonic_convert.py --episodes 0,2,5 --per-episode --output data/sonic_demo

# MuJoCo 回放：自动读转换时记录的 Unitree 四路相机（也可 --camera-data 指定源数据集）
python replay.py --replay sonic --sonic-data data/sonic_demo/episode_0000_lerobot_v3
# python replay.py --replay sonic --sonic-data data/sonic_demo/episode_0000_lerobot_v3 \
#   --camera-data ../../datasets/data_convert/G1_WBT_SMPL_Brainco_Walk_To_Table_Put_Cups_And_Rack_Plates_In_Dishwasher
python replay_real_sonic.py --data-dir data/sonic_demo/episode_0000_lerobot_v3 --dry-run
```

## 885 MCAP to SONIC 真机 token 回放

```bash
source .venv/bin/activate

# 校验 LeRobot v3 token 并打印发送计划
python replay_real_sonic.py \
  --data-dir data/sonic_demo/episode_0000_lerobot_v3 \
  --dry-run
```

### 终端 1：启动 SONIC C++ deploy

在 `unitree_g1_replay` 下运行。默认使用同级 `../GR00T-WholeBodyControl` 中的 SONIC v1.1 encoder/decoder 和对应观测配置启动真机控制器，与 v1.1 转换出的 motion token 配套。使用 release token 时加 `--model release`。等待终端显示 `Init done`，`O` 为急停键。 [上游真机操作](../GR00T-WholeBodyControl/docs/source/tutorials/vr_wholebody_teleop.md)

```bash
cd unitree_g1_replay

# 启动真机 deploy（zmq_manager + SONIC v1.1）
bash scripts/deploy_sonic.sh

# 指定 DDS 网卡 / release 模型 / 低延迟模型 / 其他 SONIC 路径
# bash scripts/deploy_sonic.sh deploy enp5s0
# bash scripts/deploy_sonic.sh deploy --model release
# bash scripts/deploy_sonic.sh deploy --low-latency
# bash scripts/deploy_sonic.sh deploy --sonic-root /path/to/GR00T-WholeBodyControl

# 停止 SONIC 并交还机器人内置 ai 运控（Ctrl+C 杀不干净时用）
# bash scripts/stop_sonic_deploy.sh        # 默认 enp7s0
# bash scripts/stop_sonic_deploy.sh enp7s0
```

### 终端 2：使能 PLANNER（可选）

在 `unitree_g1_replay` 下运行。此步可选，终端 3 也会执行 PLANNER 启动握手。等待脚本退出并释放端口，再启动终端 3。

```bash
source .venv/bin/activate

# 使能控制并进入 PLANNER IDLE
python replay_real_sonic.py --enable-control --confirm REPLAY_SONIC
```

### 终端 3：回放 token（身体 ZMQ + Brainco/Dex1 DDS）

在 `unitree_g1_replay` 下运行，按 Enter 开始。与 Psi-0 `replay_real.py` 一样：身体走 ZMQ pose v4，手走 DDS（Brainco 原始 12D）。脚本启动前等待 C++ 订阅就绪，先 PLANNER IDLE 再切入 STREAMED_MOTION。

```bash
source .venv/bin/activate

# 身体 token (ZMQ) + Brainco 手 (DDS 原始 6D×2，来自 LeRobot v3)
python replay_real_sonic.py \
  --data-dir data/sonic_demo/episode_0000_lerobot_v3 \
  --input_type zmq_manager \
  --zmq_port 5556 \
  --mode token \
  --eef brainco \
  --dds-interface enp7s0 \
  --start-paused \
  --confirm REPLAY_SONIC
```

也可用 `--episode /path/to/episode_0000.mcap` 现场转成 LeRobot v3 再回放。`--no-hand` / `--eef none` 可只回放身体。手部初始化会先探测 `rt/brainco/*/state`（默认 `--dds-interface enp7s0`），最多等 `--hand-timeout`（默认 20s），Ctrl+C 可中断。

若机器人本机 `test_brainco_hand_server` 正常、主机却等不到 DDS：检查主机有线网卡与机器人同网段，**不要让 WiFi 也占 `192.168.123.0/24`**（双网卡同网段会打乱 CycloneDDS 组播；可 `sudo ip link set wlp6s0 down`）。结束或 Ctrl+C 后默认切回 PLANNER IDLE；`--stop-on-exit` 改为发 stop。
