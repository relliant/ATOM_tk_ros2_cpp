# SuperMimic Walker (`S4_34k`, `730 → 30`) 真机部署与 PICO 遥操作指南

本文档描述 `ATOM_tk_ros2_cpp` 中新增的 **SuperMimic Walker** 部署模式（`observation.mode: supermimic_rep_state`），独立于原有 Tienkung（20 维）与 ATOM Walker（1477 维），不破坏现有配置或启动入口。

## 0. 快速上手：工控机从零拉代码到 Dry-Run 完整流程

适用于 Ubuntu 22.04 x86-64 + ROS 2 Humble 真机工控机。示例工作目录为 `~/ws_walker`，按实际路径替换。

### 0.1 拉取代码并同步权重与测试片段

```bash
mkdir -p ~/ws_walker/models ~/ws_walker/motions
cd ~/ws_walker

# 首次拉取（如已存在则改为 fetch + checkout walker-supermimic-s4 + pull）
git clone --branch walker-supermimic-s4 git@github.com:relliant/ATOM_tk_ros2_cpp.git

# 从开发机拷贝 S4_34k ONNX（28 MB）和一份 50 Hz 离线测试片段
scp vega@100.105.135.118:/home/vega/lsy_ws/Humanoid/Teleoperation/supermimic/checkpoints/SuperMimic-GenCoord-Walker/sim2sim/baseline_s4_pdv2_34k_20261226.onnx \
  ~/ws_walker/models/
scp vega@100.105.135.118:/home/vega/lsy_ws/Humanoid/Teleoperation/datasets/bones_seed/walker/npz/Idle_Left_001__A017.npz \
  ~/ws_walker/motions/

# 校验 ONNX SHA-256（应为 7115a050b3a5392b5e19e05ae1c01271c39b3e1ab19b66b0b1021eb6843f0836）
sha256sum ~/ws_walker/models/baseline_s4_pdv2_34k_20261226.onnx
```

### 0.2 检查系统依赖并隔离 Conda

```bash
# 系统依赖（缺项才需安装；source_mode:=redis 需要 python3-redis）
sudo apt-get update && sudo apt-get install -y \
  python3-redis python3-yaml python3-numpy python3-colcon-common-extensions \
  libeigen3-dev libyaml-cpp-dev ros-humble-joy

# 确认 ONNX Runtime C++ 已安装（若缺少可从开发机 scp /opt/onnxruntime）
ls /opt/onnxruntime/include/onnxruntime_cxx_api.h /opt/onnxruntime/lib/libonnxruntime.so

# 确认 ROS 2 系统 Python 3.10 可导入依赖
/usr/bin/python3 -c "import redis, yaml, numpy; print('OK')"
```

### 0.3 纯净环境编译与 ONNX 契约校验

```bash
cd ~/ws_walker/ATOM_tk_ros2_cpp

# 清除 Conda 路径，避免 Python 3.13 / 旧版 libstdc++ 污染 ROS 2 Humble
export PATH="/opt/ros/humble/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export ONNXRUNTIME_ROOT=/opt/onnxruntime
source /opt/ros/humble/setup.bash
# 若 bodyctrl_msgs 在独立工作空间，取消下一行注释并填写实际路径：
# source /path/to/bodyctrl_msgs/install/setup.bash

colcon build --symlink-install \
  --cmake-args -DONNXRUNTIME_ROOT=/opt/onnxruntime -DPython3_EXECUTABLE=/usr/bin/python3
source install/setup.bash

# 校验 ONNX 输入/输出、PD-v2 metadata 与 SHA-256
/usr/bin/python3 src/tienkung_bringup/check_supermimic_walker_policy.py \
  ~/ws_walker/models/baseline_s4_pdv2_34k_20261226.onnx \
  --manifest src/tienkung_bringup/config/walker_supermimic_manifest.yaml
```

### 0.4 只读传感器与标定核对（吊架上，零命令输出）

```bash
# 确认硬件反馈与里程计话题在线（ros2 topic hz 每次只能传单个话题，按需分次检查）
ros2 topic list | grep -E "leg|arm|waist|head|imu|sbus|odom"
ros2 topic hz /leg/status
ros2 topic hz /imu/status

# 启动只读输入监控节点（复用 walker_supermimic_config.yaml 标定与并联踝传动，不发布电机命令）
ros2 launch tienkung_bringup input_monitor.launch.py \
  robot_config_path:="$PWD/install/tienkung_bringup/share/tienkung_bringup/config/walker_supermimic_config.yaml" \
  print_hz:=2.0 verbose:=true
```

> [!NOTE]
> 若真机未发布 `/state_estimator/odom`（`odom=0`），`walker_supermimic_config.yaml` 默认的 `odometry_with_fk_fallback` 会自动切换为 `fk_fallback`（基于板载腿部编码器 + IMU 估计骨盆高度 `z` 与速度 `v_b`），可在 `input_monitor` 的 `Estimator:` 行实时核对估计值。

请对照[第 6 节上电前安全清单](#6-上电前必须逐项核对的标定与安全清单)逐项确认 30 关节零点/方向、并联踝符号、IMU 坐标系与遥控器按键解码后再进入下一步。

### 0.5 第一阶段：离线 `.npz` Dry-Run

```bash
cd ~/ws_walker/ATOM_tk_ros2_cpp
export PATH="/opt/ros/humble/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
source /opt/ros/humble/setup.bash
# source /path/to/bodyctrl_msgs/install/setup.bash
source install/setup.bash

mkdir -p ~/ws_walker/dry_run_logs
ros2 launch tienkung_bringup walker_supermimic_dry_run.launch.py \
  policy_path:="$HOME/ws_walker/models/baseline_s4_pdv2_34k_20261226.onnx" \
  source_mode:=npz \
  motion_file:="$HOME/ws_walker/motions/Idle_Left_001__A017.npz" \
  odom_topic:=/state_estimator/odom \
  enable_runtime_log:=true \
  log_dir:="$HOME/ws_walker/dry_run_logs"
```

### 0.6 第二阶段：实时 PICO Redis Dry-Run

在 PICO 发布端主机确认 Redis DB 15 与 XRoboToolkit PC Service 正常并启动发布器：

```bash
redis-cli -h 127.0.0.1 -p 6379 -n 15 PING
cd ~/lsy_ws/Humanoid/Teleoperation/ATOM_Teleop && source .venv/bin/activate
bash scripts/teleop.sh walker-supermimic --actual-human-height 1.70
```

若 PICO 发布机与工控机分离，先在工控机建 SSH 隧道将发布机 Redis 映射到本地 `16379`（同机则直接使用 `6379`）：

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:16379:127.0.0.1:6379 <pico_user>@<pico_host_ip>
redis-cli -h 127.0.0.1 -p 16379 -n 15 PING
```

在工控机启动实时 Redis Dry-Run：

```bash
cd ~/ws_walker/ATOM_tk_ros2_cpp
export PATH="/opt/ros/humble/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
source /opt/ros/humble/setup.bash
# source /path/to/bodyctrl_msgs/install/setup.bash
source install/setup.bash

ros2 launch tienkung_bringup walker_supermimic_dry_run.launch.py \
  policy_path:="$HOME/ws_walker/models/baseline_s4_pdv2_34k_20261226.onnx" \
  source_mode:=redis \
  redis_url:=redis://127.0.0.1:16379/15 \
  preview_steps:=5 \
  gmr_pose:=true \
  odom_topic:=/state_estimator/odom \
  enable_runtime_log:=true \
  log_dir:="$HOME/ws_walker/dry_run_logs"
```

> [!CAUTION]
> Dry-Run 中 `STOP` 发布 `kp=0`，`POLICY` 仅推理记录不发策略命令，但切到 **`ZERO` 会发布真实 `PD-v2` 五次多项式归零命令并驱动机器人**。务必在完成标定核对、机器人悬吊且有人握持急停开关后再触发 `ZERO`。

---

## 1. 默认策略契约

- 基线：`baseline_s4_pdv2_34k_20261226`
- ONNX：`baseline_s4_pdv2_34k_20261226.onnx`
  - `ONNX SHA-256`: `7115a050b3a5392b5e19e05ae1c01271c39b3e1ab19b66b0b1021eb6843f0836`
  - `actor.pt SHA-256`: `424fd75a8005d9122eaa9d03fd6ffcc80dc9564beb8ad4ed2c8a11b81ac38114`
- 输入 `obs`: `(1, 730)` float32 = `70` 维 `rep_state` + `660` 维 `goal`
  - `rep_state = [z(1), g_b(3), v_b(3), w_b(3), qj(30), vj(30)]`（原始关节角/速，无默认位偏移或速度缩放）
  - `goal = [10 × (joint_pos(30), joint_vel(30)), 10 × rel_ori_rot6d(6)]`，帧偏移 `[0, 5, 10, 15, 20, 25, 30, 35, 40, 45]`（50 Hz）
  - 四元数顺序统一为 `wxyz`；`rot6d` 取旋转矩阵前两列按行展平 `[R00, R01, R10, R11, R20, R21]`
- 输出 `actions`: `(1, 30)` float32，`50 Hz`，`target = default_dof_pos + 0.5 * action`（`action_clip_enabled: false`，`torque_scale: 0.9`）
- 全关节 **`PD-v2`**：`ankle_pd = [90.0, 5.5, 60.0, 4.2]`，其余增益与 ONNX metadata 完全一致并会在启动时 fail-closed 校验。
- 头部策略：与 `walker_config.yaml` 保持一致，`head_indices: [13, 14, 15]` 仍保留在 30 维推理中，但 `blocked_action_indices: [13, 14, 15]` 将目标固定为默认位且 `RobotIo` 不发布头部命令。

## 2. 真机 `z` 与 `v_b` 状态估计链路

`bodyctrl_msgs/msg/Imu` 仅提供 `orientation`、`angular_velocity`、`linear_acceleration`、`euler`，不含骨盆高度 `z` 与机体系线速度 `v_b`。通过 `walker_supermimic_config.yaml` 的 `supermimic_estimator.mode` 配置：

- `odometry`（推荐在具备稳定外部里程计/VIO/动捕时使用）：订阅 `odom_topic`（默认 `/state_estimator/odom`，`nav_msgs/msg/Odometry`），读取 `pose.pose.position.z + odom_z_offset_m` 与 `twist.twist.linear`（可设 `odom_velocity_in_world: true/false`）。超时（`odom_timeout_sec: 0.15`）时 fail-closed 返回 `valid=false`，FSM 安全退回 `STOP`。
- `odometry_with_fk_fallback`（默认）：优先使用新鲜的 `odom_topic`；若无里程计或超时，自动回退到基于实机 30-DoF 腿部编码器与 IMU 的解析正向运动学（FK）支撑脚估计。
- `fk_stance`：仅使用板载腿部编码器 + IMU 姿态/角速度，基于从 MJCF 提取的精确 6-DoF 腿部连杆与足底圆柱接触点（`[0.035±0.115, ±0.025, -0.057]`）计算最低接触点高度 `z` 与雅可比支撑脚速度 `v_b`（带双支撑平滑加权、低通滤波及边界限幅）。
- `fixed_standing`：**仅限悬吊台架/dry-run 调试**，固定 `z=0.89, v_b=0`；生产节点默认拒绝启动。

全部模式下均对 `z`（`[0.35, 1.25] m`）与 `v_b`（`±4.0 m/s`）做有限性与边界限幅。

## 3. PICO 遥操作输入契约

`tienkung_motion_source/supermimic_motion_source_node` 通过 `tienkung_interfaces/msg/SuperMimicReference`（50 Hz）向 C++ 节点发布未来 10 帧参考：

- `source_mode: redis`（默认）：读取 `ATOM_Teleop` 发布的 Redis DB 15（`redis://127.0.0.1:6379/15`）：
  - `action_body_walker`（36 维或 72 维）
  - `gmr_pose_walker`（默认 `gmr_pose: true`，支持段对齐与 `"hold"` 暂停语义）
  - `t_action`（启用 `wait_for_fresh: true` 启动残留帧过滤及 `stale_ticks: 25` ≈ 0.5 s 卡死保护）
  - `motion_done_walker`
  - **默认 `walk_assist: false`**：关闭步行辅助，保持自然迈步裸策略。
  - 超时/断连/暂停/未就绪时自动回退到本地对称默认站立帧（`valid: false`），并在 C++ 运行时对齐当前机器人偏航角。
- `source_mode: npz`：回放 SuperMimic 50 Hz `.npz` 动作文件用于安全联调。
- `source_mode: stand`：仅输出本地站立帧。

## 4. 编译与校验（目标机）

> [!IMPORTANT]
> **避免 Conda / Anaconda 污染 ROS 2 Humble**：编译和运行前请先 `conda deactivate`，确保 `/usr/bin/python3`（Python 3.10）排在 `PATH` 最前，否则 `tienkung_interfaces` 可能被编成非 3.10 扩展（触发 `UnsupportedTypeSupport`），或 C++ 节点链接到 Conda 旧版 `libstdc++.so.6`（报错 `GLIBCXX_3.4.30 not found`）。
>
> 使用 `source_mode:=redis` 时，ROS 2 系统 Python 3.10 需安装 Redis 客户端：`sudo apt install -y python3-redis`（或 `/usr/bin/python3 -m pip install redis`）。

```bash
export PATH="/opt/ros/humble/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export ONNXRUNTIME_ROOT=/opt/onnxruntime
source /opt/ros/humble/setup.bash
colcon build --symlink-install \
  --cmake-args -DONNXRUNTIME_ROOT=/opt/onnxruntime -DPython3_EXECUTABLE=/usr/bin/python3
source install/setup.bash

# 校验 ONNX 输入/输出、PD-v2 metadata 与 SHA-256
/usr/bin/python3 src/tienkung_bringup/check_supermimic_walker_policy.py \
  /home/vega/lsy_ws/Humanoid/Teleoperation/supermimic/checkpoints/SuperMimic-GenCoord-Walker/sim2sim/baseline_s4_pdv2_34k_20261226.onnx \
  --manifest src/tienkung_bringup/config/walker_supermimic_manifest.yaml
```

## 5. Dry-Run 启动步骤

离线 `.npz` 动作源 dry-run（推荐先做）：

```bash
ros2 launch tienkung_bringup walker_supermimic_dry_run.launch.py \
  policy_path:=/abs/path/to/baseline_s4_pdv2_34k_20261226.onnx \
  source_mode:=npz \
  motion_file:=/abs/path/to/clip.npz \
  enable_runtime_log:=true
```

实时 PICO Redis 遥操作 dry-run（先确认 `ATOM_Teleop` 的 `walker-supermimic` / `teleop_supermimic.yaml` 已运行在 DB 15）：

```bash
ros2 launch tienkung_bringup walker_supermimic_dry_run.launch.py \
  policy_path:=/abs/path/to/baseline_s4_pdv2_34k_20261226.onnx \
  source_mode:=redis \
  redis_url:=redis://127.0.0.1:6379/15 \
  preview_steps:=5 \
  gmr_pose:=true \
  odom_topic:=/state_estimator/odom \
  enable_runtime_log:=true
```

安全语义保持严格不变：
- `STOP`：发布 `kp=0` 命令。
- `ZERO`：发布真实 `PD-v2` 五次多项式归零命令（**会驱动机器人**）。
- `POLICY`：dry-run 中仅执行推理与日志记录，不发布策略电机命令。

## 6. 上电前必须逐项核对的标定与安全清单

> [!CAUTION]
> `walker_supermimic_config.yaml` 中的 `zero_pos_offset`、`zero_offset`、`motor_dir`、`ct_scale`、`ankle_transmission` 均为**占位值**，严禁未经实测标定直接上电执行 `ZERO` 或 `POLICY`！

1. **逐关节零点与方向核对**：在吊架上以 `STOP` 监听反馈，确认 30 个关节的 `zero_pos_offset`、`zero_offset`、`motor_dir`（±1）与 MuJoCo 正方向定义完全一致（特别是双腿屈伸、左右肩横滚与髋横滚）。
2. **电流-力矩比例 `ct_scale` 核对**：确认每个关节的 `ct_scale` 与实机电机型号及减速比一致。
3. **踝关节并联传动 `ankle_transmission` 核对**：确认 `libfuncSPTrans.so.1.0.0` 与实机连杆尺寸及左右踝电机索引 `[4, 5, 10, 11]` 正逆解一致（先小角度手动验证 `motor_to_joint` / `joint_to_motor` 符号）。
4. **IMU 安装方向与四元数契约核对**：确认 `/imu/status` 的 `orientation` (xyzw)、`euler` (rpy) 与 `angular_velocity` 坐标系为前-左-上（x前、y左、z上），且 `||orientation|| ≈ 1`。
5. **状态估计话题核对**：确认 `/state_estimator/odom` 是否在线、频率 ≥ 50 Hz、`z` 相对地面高度（站立约 `0.89 m`）及 `twist.twist.linear` 坐标系（机体系 vs 世界系，对应 `odom_velocity_in_world`）。若暂用 `fk_stance`，先在地面静止站立验证估计 `z ≈ 0.89 m` 且 `||v_b|| < 0.05 m/s`。
6. **头部驱动策略确认**：确认当前硬件无需主动控制头部（`blocked_action_indices: [13, 14, 15]`，不发头部命令），且 `/head/status` 在线状态符合 `require_head_status`。
7. **急停与遥控器按键确认**：实测遥控器 `STOP` / `ZERO` / `POLICY` / `disable` 组合键及外部硬件急停。
8. **PD-v2 增益首次上电保护**：`knee_pitch Kp=400, hip Kp=350, ankle_pd=[90, 5.5, 60, 4.2]` 较高，首次必须在吊架下以低限幅、有人看护急停的方式确认无震荡或方向反转。
