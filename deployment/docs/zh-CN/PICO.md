# Pico 带缓冲遥操作：仅本地 MuJoCo

ONNX 控制器和 Pico 生产者是两个独立进程。Pico 身体跟踪由现有的 WholeBodyControl GMR 检出转换为完整机器人状态；控制器消费延迟的、已经观测过的未来目标。这不会使用 SONIC token 或另一个仓库的 35D Redis 观测。不涉及面向机器人的 SDK2 通道、电机指令或物理机器人。

## 快速开始：已确认的仿真调试路径

所有命令都在仓库根目录运行。前提条件：已导出的 ONNX 策略、兼容的 SDK/GMR Python 环境、本地 Redis（`redis-cli ping` 返回 `PONG`），以及连接到**手动启动**的 XRoboToolkit PC Service 的 Pico 应用。若使用 Mac 转发设置，请保持其可用状态，并保持 SDK 共享库环境（包括 `LD_LIBRARY_PATH`）完整。不要启动重复的 Redis 或 PC Service，也不要清空共享的 Redis 数据库。

Pico -> Mac -> Linux 工作区拓扑见[英文快速开始](../../README.md)或[中文快速开始](../../README.zh-CN.md)的第 0 步。在 Mac 上运行 SSH `-L` 设备端口隧道，将 PC Service 和生产者保留在工作区，并让 Pico 通过 TCP 63901 连接 Mac 的局域网地址（或使用文档中记录的 USB/ADB reverse 变体）。SDK 的 127.0.0.1:60061 仍仅在工作区内有效，它并不是 Pico 应用的服务器端口。

终端 1：启动本地控制器/查看器：

```bash
.venv/bin/python -m deployment.sim2sim \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --stream-mode live --channel supermimic:pico
```

终端 2：使用装有可用 SDK 和 GMR 的解释器/环境：

```bash
.venv/bin/python -m deployment.teleop_pico \
  --wbc-root "$HOME/Project/WholeBodyControl-PolicyTraining" \
  --human-height 1.6 --channel supermimic:pico \
  --ignore-sdk-timestamps --run
```

`1.6` 是以米为单位的占位值：请替换为操作者的实际身高。等待 `WAITING`，然后按右 **A** 武装；再按 A 暂停/停止，按左 **X** 退出生产者。操作者在安装 SDK 后确认了此时间戳旁路的运行路径；这**不是**完整的实时跟踪资格认证。该可选调试标志会禁用 SDK 采集新鲜度校验：`sdk_timestamps_ignored=true`、`acquisition_freshness_verified=false`。缓存的位姿可能看起来是新鲜的。默认的时钟校验路径请省略该标志，其设备时间戳兼容性仍需操作者验证。完整检查、看门狗和限制见下文。

## 1. 在不连接设备的情况下检查依赖

在 SuperMimic 仓库根目录：

```bash
.venv/bin/python -m deployment.teleop_pico \
  --wbc-root "$HOME/Project/WholeBodyControl-PolicyTraining" --check
```

这会报告解释器/模块可用性、外部 GMR 源码/模型/配置哈希、预期 SDK API、仿真器 MJCF 身份和落地假设。它不会导入 SDK/GMR、调用 `xrt.init()`、启动 PC Service 或接触 Redis。检查命令成功仅表示生成了报告，**不**表示每个依赖或设备都已就绪；请检查每个 `available` 字段。

外部检出版本原地读取；只导入其 `data_processing` 路径，避免其无关的 `deployment` 包。不会自动复制或安装任何内容。可选的生产者包单独列出：

```bash
uv pip install --python .venv/bin/python -r deployment/requirements-pico.txt
```

`xrobotoolkit_sdk` 是针对你已安装的 XRoboToolkit PC Service 单独构建的原生绑定。请使用与生产者 Python 次版本和 CPU 架构匹配的构建；不要把 CPython 3.10 ARM64 的 `.so` 复制到 Python 3.12 x86_64 环境中。现有 SDK 构建说明见参考仓库。若已有可用的 SDK/GMR 解释器，请在 SuperMimic 根目录用该解释器调用**本仓库的** `python -m deployment.teleop_pico`；Redis 会将其 ABI 与 ONNX 进程隔离。

2026-10-27 的初步检查发现 PC Service 的启动脚本位于 `/opt/apps/roboticsservice/runService.sh`，但 SuperMimic 的 `.venv` 或参考检出的 `.venv` / `.venv-gmr` 中都没有 SDK 绑定。SuperMimic 的 `.venv` 还缺少 `mink` 和 OpenCV。`.venv-gmr` 有 mink/daqp 但仍缺 SDK。这是历史设置检查，不是当前安装状态：操作者随后安装了 SDK 并确认了上述时间戳旁路运行。初步检查未修改任何依赖/服务；请在打算使用的环境中重新运行 `--check`。

手动启动/连接 Pico 应用和 PC Service，使用你知道可用的设置。本程序绝不启动、重启或杀死 PC Service。它优先使用 `get_body_timestamp_ns()`。某些 Pico 客户端省略 `Body.timeStampNs` 但提供 `Body.joints[i].t`：若聚合值初始为零，适配器会选择最新的正关节时间戳一次，并在生产者生命周期内固定该关节。它绝不使用全局/控制器时钟作为替代。若所选时钟变为零或倒退，跟踪仍会解除武装。冻结的时钟不产生新样本并报告为停滞，但不再基于经过时间解除武装。其他关节变新不会改变时钟。

`PICO DIAG` 报告 `selected_body_clock`、`selected_joint_index` 和 `selected_joint_name`。因此，当所选关节的纳秒时钟在推进时，永久为零的聚合值也可以是兼容的。在回退模式下，快照检查会比较位姿前后的整个关节时间戳数组；时钟未变化不会仅因操作者按 A 而变为新鲜。

仅用于仿真调试时，可在生产者命令中添加 `--ignore-sdk-timestamps`。这会跳过所有 SDK 时间戳读取/检查（包括诊断时钟读取）和 `BodyClock` 映射，以最高 50 Hz 使用主机单调时间采样位姿。位姿校验、Redis/控制看门狗和身体可用性检查仍启用。**如果 `is_body_data_available()` 保持为 true，缓存/冻结的 SDK 位姿与新鲜样本无法区分。** 启动警告和诊断会显式报告 `sdk_timestamps_ignored=true` 和 `acquisition_freshness_verified=false`。不要把这当作已验证的实时跟踪。

## 2. 启动模型和本地查看器

使用现有本地 Redis（`redis-cli ping`）；不要在已占用端口上启动另一个实例，也不要清空其他项目使用的数据库。

```bash
.venv/bin/python -m deployment.sim2sim \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --stream-mode live --channel supermimic:pico
```

模型不需要动作文件。在一次丢弃的仅仿真预热和完整重置后，它宣告 `WAITING`。预热在控制时序被监控之前初始化惰性推理和物理工作；它不是收到的指令。

用旧命令启动的已运行控制器必须关闭并用 `--stream-mode live` 重启。默认 `csv` 模式仍是 ACK 时钟驱动的文件播放，刻意不接受实时协议。

## 3. 启动独立的 Pico/GMR 生产者

在另一个终端，从同一仓库根目录：

```bash
.venv/bin/python -m deployment.teleop_pico \
  --wbc-root "$HOME/Project/WholeBodyControl-PolicyTraining" \
  --human-height 1.6 --channel supermimic:pico --run
```

设置操作者的实际身高，而不是任意复制的默认值。两个进程都接受 `--redis-host`、`--redis-port`、`--redis-db` 和 `--channel`；它们必须匹配。仅接受 loopback Redis 主机。Pico 到 PC 的网络连接留在 XRoboToolkit 内，而不是暴露的 Redis 服务器。

- 右控制器 **A 上升沿**：武装并填充**新的**样本缓冲。
- 再次按右 **A**：停止/暂停会话，清空缓冲，冻结仿真。
- 左控制器 **X**：停止并退出生产者；优先于 A。
- 查看器 **Space** 暂停/解除实时输入武装。取消暂停后，再按 A 从新鲜样本重新武装。查看器 **R** 停止会话。G/F 切换幽灵/跟随。

停止、时间倒退、跟踪丢失或接收器故障后，不会自动重新武装。恢复有效身体跟踪后松开再按 A。重启会话会显式将**仿真**机器人重置到缓冲的参考初始状态并清空策略历史；后续目标更新绝不传送物理。这不是真实机器人启动策略。

## 4. 坐标、重定向与时序约定

- 原始 SDK 身体为 `[x,y,z,qx,qy,qz,qw]`；位姿和身体时间戳在匹配的身体时钟样本之间读取，拒绝撕裂快照。
- 复用现有 WBC 的 `coordinate_transform_unity_data()`（wxyz 输出），而不是 SONIC 不同的三点转换。SDK 单位必须为米。
- GMR 使用 `src_human="xrobot"`、`tgt_robot="unitree_g1"`、求解器 `daqp`。其 `offset_to_ground=True` 行为包含 **0.1 m** 的足部目标偏移。此值保留/记录以保证可复现性，不会自动校准到训练 MJCF。改动前请在查看器中检查足部/根跟踪。
- GMR 铰链按名称映射到 29 关节契约。每个输出位姿必须同时满足 GMR 和仿真器 MJCF 范围；错误会解除武装而不是裁剪。生产者上的 `--mjcf` 必须指定与控制器相同的机器人 XML。
- 初始根 XY 和偏航每会话重定心一次；高度保持不变。`--no-recenter` 保留原始 GMR 世界坐标系。关节零点位置、观测缩放、策略动作缩放和 PD 增益不会被重新定义。

[deployment.teleop.reference.BufferedReference](../../teleop/reference.py)在精确的 20 ms 网格上应用源 dt 指数滤波（`--filter-tau .03`）、位置/关节插值和四元数 SLERP。它在重采样之后计算关节/世界线速度和 SO(3) 世界角速度。每个输出行之后都有一个实测导数保护样本；任何端点都不会被扩展成声称的真实未来。

对于 K=10，最小启动跨度为 `K*.02 + jitter_margin + .02`：在默认 40 ms 抖动余量下，必须先有 **260 ms** 的实测数据可用。采集、IK、因果滤波和传输会增加延迟；启动跨度不是端到端响应时间。生产者发送有界的重叠块；接收器以 50 Hz 独立推进延迟的参考游标。

## 5. 实时参考缺失与显式停止

在 `PLAYING` 中，每个 20 ms 控制 tick 构造新的机器人观测和历史并运行 ONNX；收到数据包本身不会导致物理步进。在 2 ms 物理 dt 下，每个 tick 运行十个显式带力矩裁剪的 PD 子步。

当下一个完整前瞻窗口缺失时，`HOLDING` 复用最后一个**完整参考窗口**，而不是最后一个动作。参考游标停止，但新的反馈/历史/动作/物理会无限继续。实时参考不再有来源年龄截止、最大采集/处理间隔、有界欠载保持或最大参考延迟。缺失行不会被外推；当后续缓冲块不再与游标重叠时，播放从其可用行恢复。时间戳倒退、畸形位姿和显式停止仍会结束会话。仿真单独的 `--max-control-lateness` 衡量控制/渲染执行时间，而非参考年龄，且保持不变。旧的仿真 CLI 参考超时标志不会对实时模式施加截止。

这些是仿真诊断，不是硬实时保证。轻微超限会在不跳步物理的情况下减慢墙钟仿真；过度卡顿会解除武装。Redis 断开会在记录失败后结束运行器；重启它并重新武装生产者。没有参考年龄停止机制能检测长时间来源中断；请使用来源年龄诊断和操作员停止，而不是假定自动退出。

## 6. 录制与验证

查看器显示状态、来源年龄、参考延迟、缓冲行数和实测控制频率。`--record` NPZ 额外写入 `source_sequence`、`source_time`、`reference_time`（该 tick 所用窗口的第 0 行时间）和 `holding`。实际/参考位置在物理之后按窗口的下一行记录。JSON 保留实时状态、保持步数和最大 tick 时间；现有的策略/动作模型哈希和建模差异仍然适用。

无硬件测试：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest \
  deployment/tests/test_teleop_reference.py deployment/tests/test_teleop_pico.py \
  deployment/tests/test_live_reference.py -q

SUPERMIMIC_ONNX=checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m unittest deployment.tests.test_live_integration -v
```

可选集成测试使用**录制的位姿作为仿真采集源**、临时隔离的 Redis 端口、实际 ONNX 推理和 MuJoCo。它验证独立 tick、重叠缓冲消费、持续保持、不过期的 owner/reference 键、显式停止、重放拒绝和 NPZ 录制。它绝不初始化 XRoboToolkit SDK。临时服务和输出在退出时清理。

实时 Pico/GMR 跟踪**尚未**完成资格认证。安装 SDK 后，操作员日志显示聚合身体时间戳为零而逐关节时间戳在推进；适配器现在为该客户端格式支持固定关节时钟的回退。操作员确认用 `--ignore-sdk-timestamps` 运行，而不是默认的时钟校验回退，也不是完整的硬件跟踪质量。该回退仍需操作员用设备验证。合成时钟、模拟 SDK 测试和录制位姿重放不能确立实际 Pico 延迟、IK 质量、校准或全动作跟踪性能。未访问任何物理机器人。

## 7. 离线修复与运行时诊断

生产者现在在等待 Redis 状态**之后**读取最新的身体邮箱，而不是处理网络往返之前拍摄的快照。GMR 返回后它会报告样本年龄，但不再因此解除武装。操作者随后要求移除参考时间限制，而不仅仅是放宽默认值：`--max-gap`、`--stale-timeout` 和生产者 `--timeout` 已被移除。就绪/启动 ACK 等待不再有经过时间截止。板载优先站立的启动记录在 ORIN_TELEOP.md 中。

实时生产者/控制器所有权使用持续的所有者校验锁，而不是三秒租约或续约。正常关闭会释放自己的锁；崩溃可能留下需要确认无进程拥有后手动清理的键。实时参考键也没有 TTL。心跳和关节范围检查保持独立且启用。范围化的实时运行时在 ORIN_TELEOP.md 第 17 节记录的影子延续期间部署；合成功能通过，但时序和实际 Pico 资格认证仍不完整。

`PICO DIAG` 增加以下有界诊断（时长为秒）：

- `body_reader.state`：`waiting`、`fresh`、`stalled` 或 `error`，基于已接受身体的单调接收年龄，而不仅仅是 `is_body_data_available`。重复的身体时间戳不会刷新该年龄。
- 读取器计数：`accepted_samples`、`unchanged_clock_reads`、`empty_or_torn_reads`、`read_errors`；以及最近/最大 SDK 轮询时长。
- `timings`：当相应阶段已运行时，`redis_status`、`retarget`、`buffer`、`redis_start_ack`、`redis_publish` 和 `redis_stop` 的最近/最大时长及调用次数。阻塞的阶段在返回前无法报告其时长；这不是后台网络看门狗。
- `retarget_input_gap_seconds` 和 `sample_age_after_retarget_seconds` 区分稀疏处理与旧采集，且不施加时间限制。这些值描述最后处理的样本，而 `body_reader` 描述当前采集邮箱。

这些本地代码改动和无硬件回归测试不能修复或认证上游 Pico/PC Service 流。网络调用仍为同步；过大的 RTT 仍可能跳过中间样本并延迟操作员输入。在声称端到端影子验收之前，请测试真实跟踪和时序。重启 PC 生产者以使用这些改动；不会自动启动任何 SDK 服务。
