# 隔离的 MuJoCo SDK2 桥接

`python -m deployment.sim_bridge` 启动一个独立的无头仿真进程，实现在 [simulation/dds_bridge.py](../../simulation/dds_bridge.py)。它不导入 Isaac Lab、训练包、导出器或硬件运行时。它不执行策略：需要独立的控制器消费 `rt/lowstate` 并写入 HG `rt/lowcmd` 消息。本桥接中没有直接的 ONNX Runtime 传输通道。

## 安全边界

- 仅接受 DDS 接口 `lo`。非 loopback 接口会在导入 SDK2 或初始化任何 participant 之前被拒绝。
- 默认 domain 为 **42**。禁止 domain 零；可接受的 domain 为 1 到 232 的整数。控制器必须使用相同的非零 domain。
- 任何 `CYCLONEDDS_URI` 环境覆盖都会被拒绝，包括空白或看似仅 loopback 的 XML。include 和互相竞争的接口规则使得接受任意 DDS 配置不安全。使用前请显式 unset。
- 作为独立进程运行，不要放在其他应用已初始化的 SDK2 channel factory 内部。不要连接机器人或选择硬件接口。
- 实现或测试期间未初始化任何 DDS participant。

使用已装有 NumPy、提供 `MjSpec` 的 MuJoCo、以及官方 `unitree_sdk2py` 包及其 CycloneDDS 依赖的 Python 环境。本地物理测试使用 MuJoCo 3.11.0 和 3.14.0。SDK2 由 `connect()` 惰性导入；辅助测试和 `--help` 不需要它。桥接不安装任何包，也不下载或复制任何模型/网格文件到仓库。

## 输入与调用

提供生成的**机器人** XML，而不是带独立地面的场景文件。`MjSpec.from_file()` 从原始绝对路径加载，因此嵌套 XML include 和 compiler 相对网格保持原有解析基准。桥接在世界 z=0 处添加一个地平面；已有场景地面不会被移除。

明确请求的隔离本地运行示例：

```bash
python -m deployment.sim_bridge \
  --bundle /absolute/path/to/exported_bundle \
  --mjcf /absolute/path/to/g1_29dof.xml \
  --interface lo --domain 42 \
  --freeze-before-command --seconds 10 \
  --metrics /existing/output/directory/simulation.json
```

以仿真模式在独立的控制器中启动，使用相同的 loopback 接口/domain。绝不要为了迁就使用硬件默认值的控制器而放宽桥接的隔离门限。指标始终打印到 stdout；`--metrics` 还会把 JSON 写入已存在的父目录。启动警告输出到 stderr。

bundle 必须包含 schema 版本 1 的 `manifest.json`，其中 `control_dt` 等于 0.02、`frame_count` 为正、29 个 `joint_names` 按固定 G1 SDK 顺序排列，并且 29 元素的 `default_joint_position`、`kp`、`kd`、`effort_limit`、`velocity_limit`、`action_scale`、`joint_lower`、`joint_upper` 数组均为有限值。增益、力矩/速度限位和动作缩放必须严格为正。下限必须严格小于上限。与 `deployment.common.contract.verify_bundle` 一致，`history_length` 和 `goal_frames` 为正整数，`observation_dim=99`、`action_dim=29`、`goal_dim=73*goal_frames`。文件名必须是固定的 `policy.onnx`、`reference.bin`、`goals.bin`。

SHA256 校验是强制的，不是可选的仿真旁路。manifest 的 `sha256` 对象必须恰好包含 `policy.onnx`、`reference.bin`、`goals.bin` 和 `parity.json`；每个载荷必须是非符号链接的普通文件且 SHA256 匹配。两个二进制文件必须具有声明的维度且为有限 float32 值。此校验本地实现，以避免导入 contract 模块的 torch 依赖。它不对 manifest 本身做认证，也不执行/校验 ONNX 图或一致性样本。

`reference.bin` 必须恰好是 `frame_count * 71 * 4` 字节的小端 float32 行，列顺序如下：

1. 世界坐标系中的根位置：3 个值。
2. 根四元数，归一化 **wxyz**：4 个值。
3. 按 manifest 顺序的关节位置：29 个值。
4. 按 manifest 顺序的关节速度：29 个值。
5. 世界坐标系中的根线速度：3 个值。
6. 世界坐标系中的根角速度：3 个值。

桥接使用 manifest 和 reference 进行仿真，但要求完整包以完成完整性校验。独立的策略控制器使用 `goals.bin`；本桥接只检查其声明维度和有限值，既不生成目标也不解释其特征。关节地址和根 freejoint 通过查找获得，绝不依据固定的 qpos/dof 偏移推断。必须恰好有一个 freejoint；每个命名电机必须是其下的标量关节。

## 物理与指令语义

- 重力为 `[0, 0, -9.81]`。物理和 lowstate 发布为 **500 Hz**，`dt=0.002`；策略控制仍为 50 Hz，`control_dt=0.02`。这与原始参考仿真的 `dt=0.005` 刻意不同。
- 机器人自碰撞被禁用：所有机器人 geom 使用 `contype=1` 和 `conaffinity=2`；地面/环境使用 2 和 1。掩码在编译前设置。显式的机器人-机器人接触对会被拒绝，因为它们绕过这些掩码。所有机器人 geom（包括原本仅视觉的 geom）都会获得这些掩码；请据此选择所提供的机器人 XML。规格祖先链遍历在 `worldbody` 处显式停止：MuJoCo 3.11 在其之上不暴露安全的空父节点。越过该边界遍历会破坏规格状态并导致可复现的编译段错误。
- 各关节 armature 为 `kp / (20*pi)^2`。其他被动阻尼、摩擦、限位、惯量和接触设置保持所提供 XML 中的值。这并不声称与 Isaac Lab 或真实硬件动力学等价。
- 移除所有原生 XML 执行器。每个物理步通过 `qfrc_applied` 显式施加 `kp*(q_target-q) + kd*(dq_target-dq) + tau_feedforward`，最终力矩裁剪到 `+-effort_limit`。这是对原始仅位置桥接的刻意偏离。
- HG 指令必须使用 `mode_pr=0`（PR）。电机模式 1 启用控制；模式 0 禁用该电机的 PD 和前馈；其他电机模式会被拒绝。
- 非有限目标、力矩或增益，以及负增益，会拒绝整条消息并立即清空旧邮箱。目标被限制在关节位置和速度边界内；非负增益被限制在 manifest 的 `kp` 和 `kd` 内；前馈力矩在最终力矩裁剪之前也被限制。
- 默认指令看门狗为 0.1 墙钟秒，可通过 `--command-timeout` 配置。缺失、非法或过期的指令会产生经力矩裁剪的 `-manifest.kd*dq` 阻尼，绝不继续沿用旧的位置跟踪/前馈。物理速度本身不会被人为裁剪。

状态发布使用 HG lowstate、PR 模式、可配置的 `--mode-machine`（默认 5）、命名关节 q/dq/ddq，并将实际指令力矩作为 `tau_est`。未使用的电机条目和温度置零。四元数为根 **wxyz**。陀螺仪是根的体轴角速度，通过 `mj_objectVelocity(..., mjOBJ_XBODY, ..., local=1)` 获取：MuJoCo 返回角速度再线速度分量，而 `mjOBJ_BODY` 会改用惯性主轴。未标定的加速度计显式置零，而不是物理 IMU 模型。Lowstate CRC 使用 SDK2 CRC 辅助函数填充。每次写入器迭代 tick 前进 2 ms，包括起始位姿冻结期间。

## 重置、时序与故障

初始化将完整状态重置为**参考帧 0**，包括根位姿、命名关节 q/dq、根世界线速度，以及转换为自由关节局部 qvel 约定的世界角速度。仿真时间从零开始；不从外部控制器相位初始化。

`--freeze-before-command` 保持该完整初始状态直到首个有效指令，期间发布实时 tick 但不推进物理/参考时间。首个有效指令之后，指令丢失会触发阻尼；不会重新冻结。不加此标志时，机器人会立即在看门狗阻尼下开始仿真。

`--seconds` 是**墙钟**经过时间，包含任何冻结区间。单调时钟调度固定的 2 ms 物理步；物理 dt 绝不调整或跳步来掩盖延迟。循环落后时可以追赶，但会在墙钟截止时退出并报告最大调度延迟。Python/DDS 时序不是硬实时。

故障注入选项是从循环开始的墙钟阈值：

- `--drop-state-after 2`：两秒后停止 lowstate 发布。控制器必须独立检测过期/缺失状态并停止；本桥接仅通过继续运行无法证明该行为。
- `--drop-command-after 2`：两秒后忽略接收到的指令。桥接的指令看门狗随后必须切换到阻尼。

请在每个故障注入中单独进行明确授权的 loopback 测试。仅桥接的单元测试不能认证独立控制器的看门狗。

## 指标与验证范围

JSON 包含接受/拒绝/丢弃的指令数、发布的状态数、过期/冻结步数、实际力矩裁剪次数与最大值、调度延迟、指令到达间隔分布，以及接收到物理步之间的指令年龄。后者**不是**端到端的控制器/传输延迟：本实现中 HG 指令不携带匹配的控制器时间戳。

根 XYZ/朝向和 29 个关节位置 RMSE 针对仿真时间所选参考帧测量。片段结束后保持最后一帧并报告 `reference_exhausted`；参考播放不会悄悄循环。最终实际关节/根状态和施加的力矩也会包含。指标始终报告 `success_evaluated=false`：不崩溃不是跟踪、FK 一致性或闭环验收标准。没有匹配的外部 FK oracle 和机器人资源时，不存在跨引擎连杆 FK 比较。

在没有 DDS 的情况下运行针对性测试：

```bash
python -m pytest deployment/tests/test_sim_bridge.py -q
python -m deployment.sim_bridge --help
```

测试在运行时创建临时的 29 关节 XML/网格/include 夹具；不提交任何机器人模型。它们覆盖带非零根偏移的乱序命名关节映射、帧 0 重置、世界/体轴角速度转换、碰撞掩码、原生执行器移除、力矩/增益/目标上限、非法指令拒绝、过期阻尼、loopback/domain/环境门限、冻结 tick 递增、实测离线物理误差，以及使用测试消息填充 HG 字段。它们还覆盖每个载荷的 SHA256 与符号链接拒绝、包 schema 不匹配、非法哈希目标，以及 100 次连续模型构建（显式垃圾回收）以捕获规格生命周期/遍历回归。它们不初始化 DDS，也不能替代 SDK2 线缆测试、真实 G1 资源运行、ONNX 策略闭环或硬件测试。

MuJoCo 3.11 遍历修复后，使用 `/home/sia_luo/miniconda3/envs/haic/bin/python` 并禁用插件自动加载的验证通过了 **62 个桥接测试**，合并的 `deployment/tests` 套件通过了 **81 个测试**，另有三条既有的 torch ONNX 弃用警告。62 个桥接测试在 MuJoCo 3.14.0 上也通过。这些检查未执行任何 DDS 初始化或机器人连接。
