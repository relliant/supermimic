# 独立 MuJoCo 中的 ONNX 策略可视化

本工作流遵循 `WholeBodyControl-PolicyTraining` 的模型/动作分离：一次性导出 checkpoint，然后在仿真时选择或更换参考动作。ONNX 图绝不内嵌行走/舞蹈片段。默认工作流先加载 ONNX 和仿真器，然后等待独立的 Redis 参考生产者。控制器从不打开发送器的动作文件。也提供直接文件模式用于离线比较。

实心机器人由真实 MuJoCo 物理中的 ONNX 动作驱动。半透明蓝色机器人仅是参考几何；它不能施加力或碰撞。这不是对原始 Isaac Lab 评估器的录制，也不是硬件测试。本工作流不需要 SDK2、DDS、机器人接口、GPU 或 C++ 构建。独立的 [DDS 部署桥接](SIMULATION.md)保持不变并仍可用。

## 依赖

在仓库根目录使用 `.venv/bin/python` 运行。NumPy、torch、ONNX、ONNX Runtime CPU、MuJoCo 和 Redis 客户端列于 `deployment/requirements.txt`：

```bash
uv pip install --python .venv/bin/python -r deployment/requirements.txt
```

GUI 需要可用的桌面 OpenGL 显示。视频还需要 ffmpeg。机器人资源必须已存在于 `data/g1_description/g1_29dof.xml`，动作位于 `data/lafan1_g1/*.csv`。仿真期间不会下载任何内容。

`--visual-hands revo2`（默认）绘制 BrainCo Revo2 手部而不是模压橡胶手。它们作为纯视觉几何加入，因此质量、自由度、关节顺序和接触不变，策略 bundle 无需修改；传 `--visual-hands none` 可恢复绘制原厂手部。资源及重新生成方法见 [REVO2_HANDS.md](REVO2_HANDS.md)。

## 1. 仅导出策略

```bash
.venv/bin/python -m deployment.export_policy \
  --checkpoint checkpoints/1026_baseline_lafan/ckpt_020000.pt \
  --output checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --parity-samples 12
```

不需要 `--motion` 或 `--mjcf`。输出必须尚不存在；导出不会覆盖。仅导出 checkpoint 的 `pi` 和冻结的归一化器，使用安全的 `weights_only=True` checkpoint 加载和 FP32 推理。导出器检查图，并在已安装时与 ONNX Runtime 比较非零输入；跳过的检查会显式报告，而不是当作通过。维度和 checkpoint SHA256 嵌入在 ONNX 的 `supermimic` 元数据键下。默认形状为 `obs_hist [1,10,99]`、`goal [1,730]`、`action [1,29]`；历史长度和目标前瞻从 checkpoint 读取，不在运行器中硬编码。

旧的 `--motion ... --mjcf ... --output BUNDLE_DIRECTORY` 调用方式仍会为 C++/DDS 部署路径创建完整的参考 bundle。

## paper93 独立策略支持

现有 sim2sim 和 Python 机器人入口同时识别 legacy99 的 `[batch,H,99]` 契约和独立 paper93 的 `[batch,H,93]` 契约。paper93 产物必须携带严格的 `supermimic` 元数据和一致的动态 batch 轴；推理仍使用 batch 1。它刻意**不**兼容 schema-v1 部署 bundle/原生导出器契约。

离线 paper93 播放使用相同的入口：

```bash
.venv/bin/python -m deployment.sim2sim \
  --policy checkpoints/1105_aligned_bones_seed/policy_paper93.onnx \
  --motion data/lafan1_g1/walk1_subject1.csv \
  --src-fps 30 --mjcf data/g1_description/g1_29dof.xml \
  --visual-hands none --headless --no-realtime --seconds 10
```

现有 LAFAN CSV 使用 `--src-fps 30`，转换后的 SOMA CSV 使用 `--src-fps 120`。观测宽度不能决定源 FPS。当前 paper93 模型使用静止的合成尾部默认值，因此不要添加旧的 `--hold-final-velocity` 选项。支持软件路径并不构成硬件安全验证；请保留离线预检、站立诊断、武装和现有安全状态机。

## 2. 先启动模型，再发送动作

使用本地 Redis 服务器（`redis-cli ping` 应返回 `PONG`）。若未运行，在另一个终端启动一个，仅绑定 loopback：

```bash
redis-server --bind 127.0.0.1 --port 6379 --protected-mode yes --save "" --appendonly no
```

不要把 Redis 暴露在 `0.0.0.0` 上。接收器目前只接受本地 Redis 主机；未来的 Pico 网络接收应放在独立的本地适配器中。

**终端 1：一次加载 ONNX 并打开查看器。不传动作参数：**

```bash
.venv/bin/python -m deployment.sim2sim \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx
```

窗口初始显示冻结的中立机器人和 `WAITING`。没有有效参考时它不会持续步进物理或推理动作。实时模式在等待前执行一次丢弃的预热步并重置；这不是站立 rollout。**`WAITING` 中静止的机器人不是策略能平衡或原地站立的证据。** `--listen` 是此默认模式的可选显式写法。

**终端 2：在模型就绪后发送动作：**

```bash
.venv/bin/python -m deployment.send_motion \
  --motion data/lafan1_g1/walk1_subject1.csv \
  --hold-final-velocity
```

结束时控制器冻结并等待；它不会退出。用另一个文件再次运行发送器，保持终端 1 及其 ONNX 会话存活：

```bash
.venv/bin/python -m deployment.send_motion \
  --motion data/lafan1_g1/dance1_subject1.csv \
  --hold-final-velocity
```

动作/来源选择和片段尾部约定属于**发送器**。发送器上的 `--seconds 10` 将该次播放限制为 10 个仿真秒。全新 start 会显式重置仿真机器人和策略历史；普通帧更新绝不会传送机器人。此重置仅用于仿真，不是真实机器人启动流程。

两个进程都接受 `--redis-host`、`--redis-port`、`--redis-db` 和 `--channel`。默认为 `127.0.0.1:6379`、DB 0、channel `supermimic:g1`；全部必须匹配。使用不同的 channel 隔离多组实验。短暂的 owner 租约防止两个发送器或两个控制器拥有同一 channel。

空格键同时暂停控制器和文件发送器。**R 停止当前流会话**；启动另一个发送器以重置并恢复。G/F/Esc 保持通常含义。[ / ] 键仅适用于下文直接文件模式。

发送器在每次 20 ms 物理转移**之后**等待确认，因此慢速渲染不会跳过 CSV 参考帧。这刻意是仿真时钟驱动的播放，不是硬实时遥操作保证。参考缺失（默认超时 0.5 s）、非法值、错误维度、未来时间戳和重放序列都不能继续驱动物理。超时后启动**新会话**；旧流不能悄悄恢复。停止/超时冻结的是仿真，不是物理机器人安全控制器。

`--video`、`--record` 和 `--metrics` 在流模式下同样可用。等待/暂停的墙钟时间不会插入视频；NPZ 记录包含来源序列和 segment ID。控制器上的 `--seconds` 限制跨会话的总活动仿真时间；否则进程保持存活直到关闭。

文件数据包契约见 [REFERENCE_STREAM.md](REFERENCE_STREAM.md)。独立的带缓冲 Pico/GMR 生产者和实时控制时钟见 [PICO.md](PICO.md)。Pico 需要 `--stream-mode live`；CSV 默认值不变。

## 2b. 可选的直接文件模式

```bash
.venv/bin/python -m deployment.sim2sim \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --motion-dir data/lafan1_g1 \
  --clip walk1_subject1 \
  --hold-final-velocity
```

对于单个片段，将 `--motion-dir ... --clip ...` 替换为
`--motion data/lafan1_g1/walk1_subject1.csv`。同一个 ONNX 可用于所有兼容的 CSV。切换片段时模型保持加载。

键盘控制（查看器获得焦点时）：

- **Space**：暂停/恢复物理和参考时间。
- **R**：重置当前片段并继续。
- **[ / ]**：按排序顺序上一个/下一个 CSV，并重置整个控制器。
- **G**：切换半透明参考。
- **F**：切换相机跟随；MuJoCo 鼠标控制保持可用。
- **Esc** 或关闭窗口：退出并刷新请求的输出。

片段结束时，GUI 停止物理并保持最终显示状态，直到重置或切换片段。不会悄悄循环。`--loop` 显式启用结束时的完整状态重置。`--paused` 以冻结的初始位姿启动。重置/切换会清空历史和上一动作，恢复参考帧 0（含速度），并同时重置参考/物理时钟。

参考 XY 默认锚定到仿真机器人，与现有高亮渲染器一致，以便于局部位姿比较。这不改变物理或目标。添加 `--global-reference` 可显示世界位置漂移。RMSE 始终测量真实世界位置，与幽灵放置无关。

### 片段尾部兼容性

Job 74284 的 checkpoint 早于上游静止尾部目标修复。该 checkpoint 使用 `--hold-final-velocity` 以复现其旧的目标约定。对于用当前 `MotionLib.goal` 训练的 checkpoint，请省略该标志：片段结束后的未来位姿以**零**线速度/角速度/关节速度保持，同时保留实际记录的端点速度。这改变的是运行时目标，而不是 ONNX 网络，且只影响片段的最后一个目标前瞻。

## 3. 录制实际的 ONNX 闭环

```bash
mkdir -p .cache/deployment/sim2sim
.venv/bin/python -m deployment.sim2sim \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --motion data/lafan1_g1/walk1_subject1.csv \
  --hold-final-velocity --seconds 10 \
  --video .cache/deployment/sim2sim/walk.mp4 \
  --record .cache/deployment/sim2sim/walk.npz \
  --metrics .cache/deployment/sim2sim/walk.json
```

所有输出父目录必须已存在，输出路径必须互不相同，已存在的输出会被拒绝。`--seconds` 计量总**仿真**时间，不含暂停。不加时，无头运行在片段结束时结束；GUI 运行会等待用户。

`--headless --no-realtime` 无窗口运行更快。对于受支持 NVIDIA EGL 驱动的离屏视频，设置 `MUJOCO_GL=egl`。在没有可用 EGL 的机器上，软件/虚拟显示回退（需安装 Xvfb 和 Mesa）如下：

```bash
xvfb-run -a -s "-screen 0 1280x720x24" \
  env MUJOCO_GL=glfw LIBGL_ALWAYS_SOFTWARE=1 \
  .venv/bin/python -m deployment.sim2sim \
    --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
    --motion data/lafan1_g1/walk1_subject1.csv \
    --hold-final-velocity --headless --no-realtime --seconds 10 \
    --video .cache/deployment/sim2sim/walk-software.mp4
```

视频按仿真时间以 25 FPS 采样，不是每个策略步或每次 GUI 渲染一帧。慢速渲染/推理改变的是墙钟时间，不是播放速度。`--fps` 接受 50 的正因数。NPZ 与 `evaluate.py --record` 是不同格式：包含控制率的 `time`、`segment`、`clip`、`frame`、`root_pose_wxyz`、`joint_position`、`reference`（71D）和 `action`。每次显式重置/片段切换都会递增 `segment`，因此不连续不会被悄悄拼接。使用 `np.load(..., allow_pickle=False)` 加载。

JSON 包含逐段关节/根 RMSE、最小根高度、力矩裁剪次数、推理 p95、策略/动作/MJCF 哈希以及时序/建模假设。它刻意报告 `success_evaluated=false`：不崩溃或一段好看的短视频并不是完整的 40 片段评估，也不是可安全部署的声明。

## 纯仿真站立诊断

使用这个独立的无头模式测试真实的站立反馈，而不是依赖冻结的 `WAITING` 画面。它本地运行，不需要 Redis、DDS、SDK2、Pico 或电机发布器。它不连接机器人，也不修改 ONNX。

使用相同的策略、MJCF 和增益配置档运行两种情况，每次运行使用新的输出名：

```bash
mkdir -p .cache/deployment/standing

.venv/bin/python -m deployment.sim2sim \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --stand-diagnostic direct-policy --headless --seconds 20 \
  --gains-profile deployment/config/g1_gains.json \
  --record .cache/deployment/standing/direct.npz \
  --metrics .cache/deployment/standing/direct.json

.venv/bin/python -m deployment.sim2sim \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --stand-diagnostic robot-startup --headless --seconds 20 \
  --gains-profile deployment/config/g1_gains.json \
  --record .cache/deployment/standing/startup.npz \
  --metrics .cache/deployment/standing/startup.json
```

- `direct-policy` 使用静态站立参考立即开始学习闭环控制。它是诊断基线，不是硬件启动选项。
- `robot-startup` 复用实测 q 准备和配置的策略交接，然后在不带 Pico 会话的情况下持续运行站立策略。一个有界的笛卡尔根弹簧/阻尼器在此诊断中支持准备阶段，并在仿真确认边界处释放。确认和该支持/释放机制**仅在此显式仿真模式下**自动进行；二者都不作为自动真实硬件操作存在。
- 此模式下 `--seconds` 为必填，指定混合后的站立时长；准备和混合时间另计。物理在所有阶段都会推进，包括固定位姿准备。交接时不重置状态。
- `--headless` 为必填。此诊断不支持 GUI/视频、动作播放、流/监听、暂停/循环以及仅播放选项。它按算力允许的速度运行，不声称实时截止。
- 已存在的输出会被拒绝，输出父目录必须存在，路径必须互不相同。诊断 NPZ 记录是有界的同周期启动轨迹：实测状态、策略输入/动作、混合状态和最终目标一起采集，直到配置的样本上限。它们不是常规动作播放 schema；请检查 JSON 的录制/截断和支持/释放字段。

检查按阶段分离的位移、倾斜、根高度、足部运动/接触和力矩饱和指标，以及实际物理和推理计数。在 `robot-startup` 中，准备阶段使用上述有界的仅仿真根支撑，报告会记录其限值、峰值力旋量、释放时间和释放后测量值。`direct-policy` 仍不受支持。这种合成支撑不是悬挂模型、操作流程或硬件特性；成功释放不能验证真实支撑、接触、执行器行为或站立稳定性。足部运动包含合理的平衡动作，本身不能证明有指令步进或接触打滑。

诊断报告 `success_evaluated=false`：完成一次 rollout **不是**站立通过。如果两种情况都漂移或跌倒，说明静态参考/checkpoint 在该模型中没有证明站立能力。如果仅启动失败，在修改控制器之前先比较准备、支撑释放和交接历史。如果两者都稳定，硬件 IMU、接触、时序和执行器差异仍需要单独验证。此版本仅用于仿真；未执行真实硬件验证，仿真成功既不确立硬件稳定性也不确立安全性。

### 本地站立比较（2026-11-01）

使用 `ckpt_020000.onnx`（SHA256
`6e50c20f94829364416a60be423a363886c6e06d9e8ab32582fe402322e9a05e`）、仓库 G1 MJCF 和默认增益配置档：

| 情况 / 阶段 | 策略 tick 数 | 最大水平漂移 | 最大倾斜 | 最小根高度 |
| --- | ---: | ---: | ---: | ---: |
| 直接策略，20 s | 1000 | 0.0381 m | 0.01283 rad | 0.7531 m |
| 无支撑启动，准备阶段 | 0 | 0.9260 m | 1.8570 rad | 0.0735 m |

直接运行推进了 10,000 个物理步，无力矩饱和。双脚在 1000 个步后样本中的 997 个有地面接触。这是一次短暂的站立诊断，不是位置调节或硬件稳定性的证明。

启动运行在**任何策略推理之前**就跌倒了，当时仅固定 PD 在起作用。因此其后的混合和 20 s 策略段并不是对受支撑真实机器人交接的干净测试。没有添加任何隐藏重置或支撑来改善该结果。每次运行各取 12 个样本保存的历史/目标输入，独立通过 ONNX 重放，动作差异为零。

## 建模差异与验证

- 推理为 50 Hz 的 CPU FP32，而原始 GPU 评估使用 bf16。
- 物理为 2 ms 的显式限力矩 PD，而训练仿真器使用隐式 PD 和 5 ms 子步。增益/动作缩放和命名关节顺序来自部署契约；原始动作不裁剪到 `[-1,1]`。
- 自碰撞保持禁用。独立运行器保留原有的非碰撞视觉网格和足部接触球，而不是把装饰性网格变成额外接触。旧版 DDS 桥接默认值不变。
- 未来目标和观测使用现有 SuperMimic 契约。不施加额外的关节速度/陀螺仪缩放、物理机器人的参考传送或参考驱动的物理步进。

使用实际 `ckpt_020000.pt` 的本地验证：独立导出通过 12 样本 ORT 一致性检查（最大绝对动作误差 `1.90735e-6`）。10 秒行走 rollout 完成 500 个控制步；25 FPS 输出在 10 秒内恰好包含 250 帧。关节位置 RMSE 约 0.0875 rad，零电机力矩裁剪；这是一次短暂的单一诊断，不是对所有动作的声明。被动查看器、幽灵场景和文字叠加也在 Xvfb 下运行过。物理桌面的键盘/鼠标可用性仍需操作员确认。

无需显示或 DDS 即可运行针对性测试：

```bash
python -m pytest deployment/tests/test_sim2sim.py \
  deployment/tests/test_export_model.py deployment/tests/test_contract.py -q
```
