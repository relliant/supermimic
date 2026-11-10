# 独立参考生产者协议（仅仿真）

`deployment.sim2sim --policy POLICY.onnx` 启动常驻接收器和查看器。`deployment.send_motion --motion CLIP.csv` 是独立的生产者。接收器绝不读取 CSV，也不会在片段切换时加载新的 ONNX。两者默认使用本地 Redis；这与另一个仓库的 Redis 字段是不同协议，后者代表不同的策略观测和机器人布局。

## 版本 2 带缓冲的 Pico 实时模式

使用 `deployment.sim2sim --stream-mode live` 配合独立的 `deployment.teleop_pico --wbc-root ... --run` 生产者。完整设置与限制见 [PICO.md](PICO.md)。文件/CSV 模式仍为下文的版本 1；选择实时模式不会改变 ONNX 模型，也不接受另一个仓库的消息。

版本 2 使用相同的 schema 名和 `control_dt=0.02`，但承载：

- `controller_id`、`session_id`、`sequence`、`state`、`name`、`sent_at`；
- `source_sequence`：所选 SDK 身体时钟（纳秒）（聚合身体时间戳，或聚合值缺失时一个固定的正的身体关节时间戳）；
- `source_time`：映射到主机 Unix 秒的身体采集时钟；
- `reference_time`：第一条参考行的延迟时间；
- `reference`：K+1..128 条重叠的完整 71D 行，位于 20 ms 时间线上，停止时为 null。无 `horizon_mode` 字段：所有实时行都是缓冲的测量值。

可选的仿真调试路径 `--ignore-sdk-timestamps` 改用主机采样时间，并显式报告 `acquisition_freshness_verified=false`；它无法区分缓存的 SDK 位姿与新鲜采集。使用该旁路前请阅读 [Pico 时间戳限制](PICO.md)。

发布、来源新鲜度与参考时间是三个不同的概念。刷新发布无法刷新旧的身体样本。行必须不晚于最新观测到的采集时间结束。数据包限制为 256 KiB。启动/重置在首个控制 tick 之前 ACK；普通接收/序列变化不会驱动物理时钟。重叠行在固定的会话网格上合并，重复和乱序的数据包序列被忽略，不连续需要重新武装。

独立的 50 Hz 控制 tick 选择当前 + K 未来行，然后运行十个 2 ms 物理子步，使用新鲜的反馈/历史/动作推理。短暂欠载会保持最后一个完整**参考窗口**和参考游标，同时控制继续运行。超过保持预算（默认 0.12 s）、来源超时（0.5 s）、过度延迟（1 s），或控制/渲染延迟过大（0.15 s）后，仿真冻结并要求新会话。这些不是硬件安全保障。查看器实时暂停会解除武装并清空参考缓存；恢复需要新填充的来源缓冲区并显式按 A 重新武装。

实时状态包括 `stream_mode`、来源年龄、参考延迟、缓冲区深度、保持/控制步计数和控制频率。录制会额外写入 `source_sequence`、`source_time`、`reference_time` 和 `holding`。`reference_time` 是窗口第 0 行的时间；物理之后记录的实际状态/参考使用第 1 行。

接收器在宣告就绪前执行一次丢弃的仅仿真预热和完整重置；这不是来源数据包，也不是计入的控制 tick。

## 版本 1 CSV/ACK 模式

## 传输与生命周期

默认值：`127.0.0.1:6379`、DB 0、channel `supermimic:g1`。

- `<channel>:status`：JSON 心跳，2 秒后过期。包含 `controller_id`、`goal_frames`、`control_dt=0.02`、`state`、`session_id`、`sequence`、`updated_at`（Unix 秒）和 `paused`。
- `<channel>:reference`：最新的参考数据包，不是不断增长的队列。
- `<channel>:controller` 和 `<channel>:publisher`：3 秒所有权租约，仅由所有者续约和删除。并行实验请使用不同的 channel；绝不要清空共享 Redis 数据库来重置本程序。

文件发送器读取控制器宣告的前瞻长度；它不假定 K=10。它发布一个数据包，并等待状态在推理和一次 20 ms 物理转移**之后**确认该序列。暂停的控制器保持心跳；发送器刷新其待处理数据包但绝不推进它。这确保文件播放在慢速渲染器上也按仿真时间进行。

每次发送器调用都使用新的会话 ID。显式 start 序列零会重置仿真的完整状态、历史、上一动作和本地时钟。后续帧保留物理状态/历史，只改变参考输入。普通 `stop` 只是确认而不步进，冻结仿真器并保持模型加载。该会话之后的帧会被拒绝。

输入缺失/过期会在配置的参考超时（默认 0.5 秒）后冻结物理。非法数据包也会终止会话；重复序列绝不会刷新其看门狗或执行另一次物理步。恢复需要新的 start/会话 ID。控制器 ID 变化会使旧生产者和缓存数据包失效。这不隐含任何自动机器人恢复或真实硬件安全。

## 数据包契约

使用 `deployment.streaming.protocol.ReferencePacket` 和 `.encode()` 创建有界 JSON。接收器使用 `decode()` 并拒绝未知字段、非法维度、非有限值、错误四元数范数、负数/乱序序列、过期数据包，或超过未来 0.5 秒的时间戳。最大编码大小为 256 KiB。本地进程使用相同的主机时钟。

必需字段：

- `schema="supermimic.reference"`、`version=1`、`control_dt=0.02`。
- `controller_id`：来自当前状态；`session_id`：每次播放一个新的 UUID。
- `sequence`：start 时为零，帧/stop 严格递增。
- `sent_at`：Unix 秒；使用最新来源样本的时间，而不仅仅是重新发布陈旧缓存传感器样本的时间。
- `state`：`start`、`frame` 或 `stop`。
- `name`：显示标签，绝不是控制器会打开的路径。
- `horizon_mode`：`recorded`、`hold` 或 `predicted`，保留在诊断中。
- `reference`：float32 兼容数组 `[K+1,71]`（stop 时为 null）。

第 0 行是当前期望状态；第 1..K 行是 `t+20ms .. t+K*20ms` 处的期望状态。每一行使用 SI 单位和以下布局：

1. 根世界位置（3）；
2. 归一化根四元数 **wxyz**（4）；
3. 按 `deployment.common.contract.G1_JOINT_NAMES` 顺序的 G1 29 个关节位置；
4. 对应的 29 个关节速度；
5. 根世界线速度（3）；
6. 根世界角速度（3）。

接收器自行构造策略的相对、航向系目标和当前参考朝向观测。生产者不得发送 ONNX 动作、原始 Pico 位姿、另一个仓库预处理过的观测，或约定不明的 730D 向量。四元数 xyzw、体轴根速度、角度的关节值和替代电机顺序均不兼容。

## Pico 集成边界

已实现的 `teleop_pico` 适配器使用现有的 XRoboToolkit PC Service 和外部 GMR，重定向到本机器人的 29 自由度坐标，检查命名关节限位，估计速度，并缓冲真实的未来窗口。它使用版本 2，而不是下文所述的版本 1 CSV 时间戳刷新。未实现独立的未来预测器或物理机器人传输。

SuperMimic 对其参考是非因果的：K=10 意味着 200 ms 的未来前瞻。实时 Pico 跟踪不提供真正的未来样本。可行的适配器策略包括缓冲/延迟窗口、显式预测或零速度位姿保持。每种都会改变延迟或训练输入分布，必须经过测试；仅启用协议并不能建立遥操作质量。

对于简单的 **hold** 窗口，为 K 个未来行重复当前位姿，并将未来行的速度列（36..70）置零，第 0 行保留实测当前速度。设置 `horizon_mode="hold"`。预测器则提供自身一致的位置/朝向/速度行并设置 `"predicted"`。CSV 播放使用 `"recorded"` 并保留所选片段尾部约定。

可复用的生产者辅助函数位于 `deployment.streaming.motion.MotionPublisher`：`acquire()`、`wait_ready()`、`send_and_wait(packet)` 和 `close(interrupted=...)`。它们管理所有者租约、控制器身份、暂停感知确认以及中断时的停止。对于真正的实时输入，不要用其文件播放时间戳刷新来替代检查上游传感器时间戳：Pico 跟踪变陈旧时就应停止。自定义的最新样本生产者可以不等待 ACK 就发布更新的序列；未消费的中间样本会被刻意覆盖，而不是排队。

查看器录制包含 `reference_sequence`、每会话的 `segment`、实际状态、期望状态和动作。实时来源标签和窗口约定是诊断元数据，不是动作文件来源的证明。

## 已执行的验证

使用隔离的临时 Redis 服务器和实际导出的 `ckpt_020000.onnx`，配合独立的控制器/发送器进程。控制器无动作启动，接受来自两次独立发送器调用的 50 个行走步和随后 50 个舞蹈步，确认两次停止，并保持相同的控制器 ID。另外两个适配器风格窗口测试了 `predicted` 和 `hold` 模式、流过期、物理冻结和新会话恢复。从 NPZ/JSON 记录中验证了全部 102 个实际控制步和四个片段。临时测试进程、服务器、脚本和输出均已移除；未修改任何现有 Redis 服务。这不验证真实 Pico 数据或硬件行为。
