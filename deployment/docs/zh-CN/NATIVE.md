# G1 EDU 29 自由度板载部署

这是一个面向 **x86_64 板载计算机**的独立 C++17 / ONNX Runtime CPU / SDK2 控制器。运行时它不使用 Isaac Lab、CUDA、TensorRT、世界模型、critic、SONIC 的编码器或云端推理服务。

**状态：开发阶段的实现，尚未通过硬件资格验证。** 源码级一致性和合成测试并不能证明训练好的策略能让真实的 G1 保持平衡。实现过程中没有连接或驱动任何机器人。实际执行的检查与尚未通过的关卡见 [VALIDATION.md](VALIDATION.md)。

## 独立 ONNX sim2sim 查看器

仅用 checkpoint 导出 ONNX 并做交互式 MuJoCo 验证（不需要 SDK2/DDS）的流程见 [SIM2SIM.md](SIM2SIM.md)。模型导出与动作选择相互独立：先启动 ONNX，再从独立的 Redis 生产者发送参考窗口，或使用直接文件模式。查看器支持参考幽灵模型、暂停/重置、文件模式下的片段切换，以及视频/轨迹录制。下文中的 bundle 流程仍然服务于原生板载控制器。独立的 Pico/GMR 生产者、带缓冲的真实未来窗口和独立实时时钟见 [PICO.md](PICO.md)。SDK 可用性与真实设备跟踪必须单独检查；离线 sim2sim 测试不构成 Pico 资格认证。

## 1. 导出指定 checkpoint 和参考片段

在仓库根目录下运行，所用环境需已安装 `deployment/requirements.txt`。导出器本身不依赖 Isaac；它不会导入 `supermimic.robot`，也不会实例化仿真器。其仅用于推理的策略定义已在测试中与原始训练源码做过比对。

```bash
python -m deployment.export_policy \
  --checkpoint /path/to/ckpt_014000.pt \
  --motion /path/to/lafan1_g1/SELECTED_VALIDATED_CLIP.csv \
  --mjcf /path/to/g1_description/g1_29dof.xml \
  --output /existing/parent/g1-policy-bundle \
  --parity-samples 12
```

checkpoint 必须包含 `pi` 与 `args.hist` / `args.goal_frames`，且归一化器已初始化。只应使用来源可信的 checkpoint；加载使用 `weights_only=True`，绝不回退到不安全的 pickle。输出路径必须尚不存在。一个 bundle 包含：

- `policy.onnx`：float32 确定性策略，内嵌冻结的归一化。
- `reference.bin`：小端 float32，形状 `[frames, 71]`。
- `goals.bin`：小端 float32，形状 `[frames, 73 * goal_frames]`。
- `parity.json`：非平凡输入/状态/历史/动作的一致性样本。
- `manifest.json`：schema、SHA256 哈希、来源/checkpoint/CSV 身份、关节顺序、限位、训练时的执行器常数及时序。

71 维参考行**不是** `MDP.flatten_state`，而是：根位置 3、根四元数 **wxyz** 4、关节位置 29、关节速度 29、世界线速度 3、世界角速度 3。板载端不需要完整数据集副本或 USD。每个 bundle 应保持不可变并在多次运行间共享；应改变的是运行配置，而不是复制代码目录。请遵守 LAFAN1 的许可证限制。

训练可以使用 bf16，但导出和 CPU 推理使用 float32。上硬件前，请比较所选学习模型原始评估与导出后闭环行为；合成 FP32 一致性通过不能覆盖这一差异。

## 2. 构建原生运行时

原生源码、头文件和 C++ 测试位于 [native/](../../native/)。CMake 入口仍是 `deployment`；下文构建命令与二进制路径仍相对于仓库根目录。

安装编译器、CMake、Eigen3、nlohmann-json 和 OpenSSL 开发包。Ubuntu 上的包名是 `build-essential cmake libeigen3-dev nlohmann-json3-dev libssl-dev`。获取与板载 x86_64 机器匹配的 **CPU ONNX Runtime C/C++ SDK**，其中包含 `include/` 和 `lib/`。记录其版本。CMake 不会自动拉取任何依赖。

```bash
cmake -S deployment -B .cache/deployment/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DORT_ROOT=/path/to/onnxruntime-linux-x64
cmake --build .cache/deployment/build -j
ctest --test-dir .cache/deployment/build --output-on-failure
```

若需 SDK2，额外提供已有的 SDK2 源码/安装前缀：

```bash
cmake -S deployment -B .cache/deployment/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DORT_ROOT=/path/to/onnxruntime-linux-x64 \
  -DSUPERMIMIC_WITH_SDK2=ON \
  -DSDK2_ROOT="$HOME/Project/GR00T-WholeBodyControl/gear_sonic_deploy/thirdparty/unitree_sdk2"
cmake --build .cache/deployment/build -j
```

外部参考代码树不会被修改或复制。必须存在与架构匹配的 SDK2 库以及 CycloneDDS 头文件/库。所有二进制文件都必须与实际的板载 ABI 和库匹配；桌面构建不能作为板载延迟的资格证明。参见 [THIRD_PARTY.md](THIRD_PARTY.md)。

## 3. 验证数值等价性与推理耗时

```bash
.cache/deployment/build/supermimic_offline \
  --bundle /path/to/g1-policy-bundle \
  --parity /path/to/g1-policy-bundle/parity.json \
  --benchmark 1000
.cache/deployment/build/test_safety /path/to/g1-policy-bundle
python -m pytest deployment/tests -q
```

离线程序验证载荷哈希，并比较观测、目标、历史与动作数值。它报告观测到推理的 p50/p95/p99/最大延迟，并统计 **20 ms** 超限次数。请在预期负载下的真实板载计算机上重复。若最坏情况耗时不满足预算，不得启用控制。ORT 选项在创建 session 前应用；张量已预分配。仅测试核心模块时可用 `-DSUPERMIMIC_WITH_ORT=OFF` 构建，无需 SDK2 或 ONNX Runtime。

以下契约细节不得更改：

- 策略 50 Hz；默认输入 `obs_hist[1,10,99]`、`goal[1,730]`，输出 29 维。实际历史长度/前瞻由 checkpoint 决定。
- 历史为最旧在前；首个观测重复填充，上一动作为零。
- 原始关节速度和陀螺仪**不会**再被 `OBS_SCALE` 缩放。
- 旋转 6D 为 `R00,R01,R10,R11,R20,R21`，不是完整列拼接。
- 未来目标从 `f+1` 开始，到 `f+K` 结束，并在所选片段内截断。
- 指令为 `q0 + action_scale * action`，使用按关节导出的常数。`[-1,1]` 动作裁剪和 SONIC 的动作缩放均不兼容。
- 限位/变化率限制是显式的安全偏差。上一动作输入在同一无量纲约定下由限幅后的目标更新。
- 初始偏航对齐在播放开始时固定，不会逐帧重算。

## 4. 隔离的 DDS + MuJoCo 闭环

桥接与指标见 [SIMULATION.md](SIMULATION.md)。需要 MuJoCo 及官方 Python SDK2 包及其兼容的 CycloneDDS 库。桥接仅接受 **`lo` 接口和非零 DDS domain**；两个进程都会拒绝 `CYCLONEDDS_URI` 覆盖。不要使用机器人网络接口。

第一个终端，在仓库根目录：

```bash
python -m deployment.sim_bridge \
  --bundle /path/to/g1-policy-bundle \
  --mjcf /path/to/g1_description/g1_29dof.xml \
  --interface lo --domain 42 --seconds 60 --freeze-before-command \
  --metrics /existing/output/bridge.json
```

第二个终端（之后上机使用的**同一个控制器可执行文件**）：

```bash
.cache/deployment/build/supermimic_g1 \
  --mode simulation --bundle /path/to/g1-policy-bundle \
  --interface lo --domain 42 \
  --safety-profile deployment/config/simulation.json \
  --simulation-autostart
```

提供的配置档**仅用于仿真**，无法通过硬件校验。桥接使用 2 ms 的显式带力矩裁剪 PD，而训练使用隐式 PD 和 5 ms 子步；这些是被记录的建模差异，而非等价性声明。原始"禁用自碰撞"的设置被保留以便比较，但它本身就是一个 sim-to-real 风险。桥接报告跟踪误差以及物理是否推进；它刻意不会自动宣称学习策略成功。

如需可选的本地集成测试，设置 `SUPERMIMIC_DDS_TEST=1` 并将 `SUPERMIMIC_NATIVE_BINARY` 指向已构建的可执行文件，然后顺序运行 `deployment/tests/test_native_integration.py`。这些变量不包含也不启用任何硬件测试。

## 5. 硬件监控与审查模板

**默认模式是监控。** 它只订阅 `rt/lowstate`，强制校验 CRC，绝不创建指令发布者或运动切换客户端。操作员必须选择正确的板载接口/domain；示例刻意不猜测机器人的网络配置：

```bash
.cache/deployment/build/supermimic_g1 \
  --bundle /path/to/g1-policy-bundle \
  --interface YOUR_VERIFIED_INTERFACE --domain YOUR_VERIFIED_DOMAIN

python -m deployment.make_safety_profile \
  --bundle /path/to/g1-policy-bundle --output /existing/output/g1-review.json \
  --imu-frame torso_as_pelvis
```

生成的模板**不是**已批准的配置：模型推导的限位/增益、示例变化率以及全部三个校验标志都需要人工审查。硬件配置档必须显式设置全部 29 个关节数组以及时序/退出阈值，保持在模型硬限位之内，并匹配精确的 manifest SHA256。模板会拒绝覆盖已存在的审查文件。

适配器接受两种明确的 IMU 约定：

- `imu_frame: "pelvis"`：将测量值解释为骨盆朝向/角速度。
- `imu_frame: "torso_as_pelvis"`：直接将躯干朝向/角速度作为策略的基座/骨盆状态，不做腰部关节补偿。这是新生成的硬件审查模板的默认值，遵循用户既有的 G1 部署约定。仿真配置档仍为 `pelvis`。

两者都读取 **`rt/lowstate.imu_state`**。该约定不会选择不同的 topic，也不会订阅 `rt/secondary_imu`。`sensor_to_pelvis_wxyz` 为兼容性保留原名，表示固定的传感器到策略基座轴系标定：单位 `[1,0,0,0]` 表示直接使用、无轴旋转。朝向与角速度接受相同的固定标定；腰部关节角/速度不用于重建骨盆运动。

`imu_convention_verified` 记录的是来源、四元数顺序、轴系和所选基座状态解释已被检查，而不是 IMU 在物理上安装于骨盆。旧的 `pelvis` 配置档仍可使用 `pelvis_imu_verified`；`torso_as_pelvis` 则必须显式使用新标志。生成的模板中标志保持 false。腰部运动时躯干与骨盆在物理上并不相同，因此应评估所选 checkpoint 在该约定下的跟踪效果，而不是把这种近似当作硬件不兼容。关节零点标定仍必须与训练模型一致。

## 6. 硬件执行边界

这里刻意不提供无人值守的硬件启动示例。经单独授权和监督验证后，程序要求以下全部条件：

- 显式 `--mode hardware --enable-motors`、非 loopback 接口，以及含 `hardware_validated`、`imu_convention_verified`、`safe_exit_verified` 的配置档。
- 终端操作员输入 **ARM**、状态新鲜有效，并确认原厂控制器处于非活动状态。程序**绝不会释放**原厂控制器；请在本程序之外按厂商的受监督接管流程操作。
- 接近静止的参考与机器人、有界的准备斜坡，然后是单独的 **PLAY** 确认及匹配的初始关节位姿。

电机发布为 500 Hz；写入器独立检查状态/指令的时效、电机故障、速度/力矩的双向符号、温度、有限值、预测 PD 力矩，以及相对参考的倾斜。倾斜监督在准备阶段和 PLAY 等待期间同样生效。变化率限制使用实际的目标更新间隔，防止循环延迟后的追赶突发。不会发生隐式重放或片段循环。

输入 `x` 后回车、Ctrl-C 或故障都会停止跟踪。写入器会尝试**仅在反馈新鲜且有限时**施加有界阻尼，随后停止发布。状态过期时它会停止发送，而不是合成基于反馈的指令。这**不保证**能安全站立或恢复原厂控制器：指令丢失行为和阻尼必须在有防护设备及独立硬件急停的条件下验证。SIGKILL、断电以及卡住的 DDS Write 无法仅靠本进程中的软件看门狗变得安全。

在任何无保护操作之前，请审查电机增益、固件、负载、安装、关节限位/零点、启动速度、自碰撞、位姿过渡、退出与时机。不要从跳跃、对抗、跌倒/起身或高动态片段开始。位姿斜坡无法复现参考中的非零初始速度。

## 产物

将导出的 bundle 和审查配置档保存在受版本跟踪的源码之外，或测试期间放在被忽略的 `.cache/` 下。保存源码版本/补丁、模型/参考哈希、审查配置、时序与仿真结果。不要保留仓库、SDK 或训练环境的完整逐次实验副本。本实现不修改远程训练代码或任何机器人文件。
