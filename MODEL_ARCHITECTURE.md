# SuperMimic 模型输入输出与训练架构分析

## 1. 分析范围与结论

本文依据本仓库当前源码，解释模型输入输出、网络结构、训练数据流及部署边界。
**未加载某个具体 checkpoint，不代表对已训练权重、模型质量或真机效果的验收。**

以下尺寸使用默认配置：

- `hist=10`：策略使用最近 10 帧观测。
- `goal_frames=10`：目标包含未来 10 帧参考动作。
- `horizon=32`：训练时在世界模型中想象 32 步。
- `CONTROL_DT=0.02 s`：策略控制频率 50 Hz。

具体 checkpoint 的配置以其 `args` 和参数张量形状为准。不同代码版本的参考动作
预处理也可能不同，部署时应匹配训练版本。

核心结论：**训练时更新 Policy、WorldModel、Critic 三个网络；部署时只运行 Policy，
但仍须提供参考动作、历史观测和关节控制参数。** 这是参考动作条件的反馈控制器，
不是视觉/语言动作模型，也不是部署时执行在线优化的 MPC。

主要源码入口：

- [networks.py](supermimic/networks.py)：策略、世界模型、价值网络及归一化。
- [mdp.py](supermimic/mdp.py)：状态、观测、奖励、终止及 critic 特征。
- [motion.py](supermimic/motion.py)：参考动作预处理与未来目标。
- [train.py](supermimic/train.py)：采集、动力学学习、策略更新及 checkpoint。
- [buffer.py](supermimic/buffer.py)：仿真 transition 与历史采样。
- [env.py](supermimic/env.py)、[robot.py](supermimic/robot.py)：动作转换与执行。

## 2. 策略 Policy 的输入输出

默认接口为：

```python
action = policy(obs_hist, goal)

obs_hist.shape = [B, 10, 93]
goal.shape = [B, 730]
action.shape = [B, 29]
```

`B` 为批量大小。训练时多个环境并行，单台真机推理通常为 `B=1`。
一般形式为 `obs_hist[B, hist, observation_dim]`、`goal[B, 73 * goal_frames]`。
当前默认 `paper93` 的 `observation_dim=93`；`legacy99` 仅用于兼容旧 checkpoint 和现有
schema-v1 部署产物。

### 2.1 单帧观测：默认 93 维

以下切片为 Python 左闭右开切片，严格按 `MDP.obs()` 的拼接顺序列出。

1. **`[0:29]`，29 维关节位置偏差**

   `q - q_default - calibration_offset`，单位 rad。
   训练时减去随机标定偏置；标称评估中的偏置为零。

2. **`[29:58]`，29 维关节速度**

   `qdot`，单位 rad/s。这里没有额外乘以 `0.1`。

3. **`[58:61]`，3 维机体角速度**

   `R.T @ omega_world`，即 base 坐标系下的角速度，单位 rad/s。
   训练中从仿真状态计算，部署中由采用的 IMU/base 解释约定提供。

4. **`[61:64]`，3 维投影重力**

   `-R[2, :]`，即世界单位重力方向投影到 base 坐标系。

5. **`[64:93]`，29 维上一时刻动作**

   上一步无量纲策略动作 `a_prev`，不是上一帧的绝对关节位置目标。

`legacy99` 在以上 93 维之后追加 `[93:99]` 的 6 维参考相对姿态：
`mat_to_6d(R.T @ reference_root_R[f])`。默认 `paper93` 不包含该字段；critic 中独立的
参考相对姿态特征保持不变。

策略没有直接读取机器人实测 root 的全局位置、线速度、摩擦系数或质心偏移。
这些信息可用于训练中的世界模型和 critic，但不等于部署策略也需要它们。

训练时，关节位置、速度、角速度和重力按各自配置加入观测噪声；上一动作不加观测
噪声。`legacy99` 的追加姿态也有对应噪声。独立评估使用无噪声观测。

### 2.2 历史观测：10 帧

历史按最旧到最新排列：`o[t-9], ..., o[t]`。首次推理时将初始观测重复填满窗口，
之后每个控制步移除最旧帧并加入最新帧。

默认 10 帧共 `10 * 93 = 930` 个数值（`legacy99` 为 990）。50 Hz 下常称为约 0.2 秒
历史，但严格说首尾采样点相隔 `9 * 0.02 = 0.18 s`。

这是固定长度窗口的拼接，**不是 RNN 隐藏状态，也没有 Transformer attention**。

### 2.3 未来参考目标：730 维

`MotionLib.goal()` 默认读取参考动作的 `f+1 ... f+10`，即未来 20–200 ms。
每帧 73 维，依次为：

- `[0:3]`：3 维参考 root 位移，相对当前参考 root 位置，以当前参考的 yaw frame 表达。
- `[3:9]`：6 维参考 root 姿态，以当前参考的 yaw frame 表达。
- `[9:12]`：3 维参考 root 线速度，以该未来参考 root 的局部坐标系表达。
- `[12:15]`：3 维参考 root 角速度，以该未来参考 root 的局部坐标系表达。
- `[15:44]`：29 维参考关节位置。
- `[44:73]`：29 维参考关节速度，乘以 `0.1`。

因此总维度为 `10 * (3 + 6 + 3 + 3 + 29 + 29) = 730`。

**参考动作的未来是已知目标，不是机器人未来实际状态。** 推理时不需要先预测机器人
未来的真实传感器数据。当前代码在越过片段尾部时保持最后参考姿态，并将合成延长
部分的线速度、角速度及关节速度置零；录制范围内最后一帧的速度仍保留。

源码的 6D 旋转排列是旋转矩阵前两列按行展开：
`R00, R01, R10, R11, R20, R21`，不能换成两整列依次拼接的另一种约定。

### 2.4 输出：29 维当前动作

策略输出 `a[B,29]` 是当前一个控制步的归一化关节位置偏移，不是力矩、绝对角度，
也不是未来 10 帧动作序列。仿真中转换为：

```text
q_target[j] = q_default[j] + calibration_offset[j] + action_scale[j] * a[j]
action_scale[j] = 0.25 * effort_limit[j] / Kp[j]
```

标称评估中的 calibration offset 为零。部署需保证物理零位/标定与模型约定一致。
各关节的缩放不同，不是统一乘以 `0.25`。位置目标由底层 PD 控制执行。

输出层为线性层，**没有 tanh，不天然限制在 `[-1,1]`**。训练采集阶段对动作加入
标准差 `0.1` 的高斯噪声后裁剪到 `[-20,20]`；`Policy.forward()` 和独立评估不做
这一裁剪。真机安全限幅是另外的控制约束，不能与策略本身的输出范围混为一谈。

关节顺序：左腿 0–5、右腿 6–11、腰 yaw/roll/pitch 12–14、左臂 15–21、右臂
22–28。每侧手臂包含肩 pitch/roll/yaw、肘、腕 roll/pitch/yaw；完整名称以
`robot.py` 的 `G1_JOINT_NAMES` 为准。

## 3. 策略网络内部结构

Policy 由 motion encoder 和 action decoder 构成，两者都是 MLP。

### 3.1 Motion encoder

```text
goal[730]
  -> goal_norm
  -> Linear 730 -> 2048 -> 1024 -> 512 -> 256 -> 32
  -> tanh
  -> latent z[32]
```

隐藏层使用 ELU，最后的 32 维 latent 经过 tanh。它将未来动作编码为紧凑的动作意图。
这里没有随机 latent 采样、KL loss 或 VAE 的均值/方差分支，是确定性编码。

### 3.2 Action decoder

```text
obs_hist[10,93] -> obs_norm -> flatten[930]
concat(latent[32], history[930]) -> input[962]
Linear 962 -> 2048 -> 1024 -> 512 -> 256 -> 29
-> action[29]
```

隐藏层使用 ELU，最后一层线性输出。encoder 表示“目标要做什么”，历史观测表示
“机器人当前和近期是什么状态”，decoder 综合两者生成反馈控制动作。

### 3.3 归一化

`obs_norm`、`goal_norm` 使用：

```text
normalized = (input - mean) / sqrt(var + 0.01^2)
```

`mean`、`var`、`count` 是随 `pi.state_dict()` 保存的 buffers，不是可训练参数。
部署时必须保留且冻结。训练通过显式 `update()` 更新统计，达到计数阈值后冻结。

`mdp.py` 虽然定义了 `OBS_SCALE`，但实际 `obs()` 没有应用它；不要在部署时照搬
其他项目，再额外缩放关节速度或角速度。

## 4. 世界模型 WorldModel

世界模型学习的是：**给定当前状态、动作和仿真物理参数，下一控制步的状态如何变化**。
它是策略训练所需的可微动力学近似，不是部署时的动作生成器。

### 4.1 输入：133 维

输入由以下内容拼接：

- 71 维不变状态特征：root 高度 1、去 yaw 后姿态 6、局部线速度 3、局部角速度 3、
  关节位置 29、关节速度 29。
- 29 维执行动作。
- 33 维归一化仿真上下文：摩擦 1、关节偏置 29、torso 质心偏移 3。

总计 `71 + 29 + 33 = 133`。

没有输入参考动作，所以同一动力学模型可以服务不同 motion：不同动作片段共享同一
机器人动力学。

### 4.2 网络与输出：70 维增量

```text
133 -> 2048 -> 2048 -> 2048 -> 70
```

每个隐藏层是 Linear + LayerNorm + SiLU，输出层初始化为零。70 维输出为归一化的：

```text
delta_position[3], delta_rotation_vector[3],
delta_linear_velocity[3], delta_angular_velocity[3],
delta_joint_position[29], delta_joint_velocity[29]
```

反归一化后积分：位置增量通过当前 heading frame 旋转回世界坐标，速度增量通过
当前 body frame 旋转回世界坐标，关节量直接相加；姿态采用 SO(3) 更新：

```text
R_next = R_current * exp(delta_rotation)
```

replay 保存的原始 state 也恰好是 71 维，但布局是
`position3 + quaternion4 + linear_velocity3 + angular_velocity3 + joints29 + joint_velocity29`，
**与上述 71 维网络特征不是同一种编码**。

当前 reward、observation、termination heads 由解析函数计算，不额外用 MLP 预测。

## 5. Critic 价值网络

Critic 估计“从当前状态继续执行策略，未来还能获得多少折扣奖励”，补足有限想象
窗口之外的收益。

默认输入 914 维：

```text
71 不变状态特征
+ 29 参考关节误差
+ 42 身体位置误差（14 个 body * 3）
+ 3 root 位置误差
+ 6 参考相对姿态
+ 33 仿真上下文
+ 730 future goal
= 914
```

结构为 `914 -> 256 -> 128 -> 1`，输入有 RunningNorm，隐藏层 ELU，输出标量价值。
它不是动作、分类标签或成功概率。critic 的输入包含部署策略没有的特权物理信息，
但 critic 本身不上机器人。

## 6. 训练流程

三个网络在线交替更新，而不是先把世界模型训练完，再单独训练策略。

### 6.1 采集仿真 transition

- 4096 个并行环境，当前策略根据历史和参考目标生成动作。
- 加入动作噪声，由 MuJoCo-Warp 仿真器执行，记录真实状态转移。
- replay 容量为每环境 1000 步，覆盖最旧数据。
- UTD 默认 0.4，因此每 iteration 平均采集 2.5 个向量化控制步，通常交替 2/3 步。
- 采集阶段不通过仿真器反向传播。

### 6.2 更新世界模型

每 iteration 做 10 批更新，每批 2048 个长度为 8 的 replay 窗口。由首个真实状态
出发，输入记录的执行动作，自回归预测 8 步，与记录的真实状态对比。

这部分是监督式动力学学习。误差在局部/旋转几何表示中计算，并按运行增量标准差
与分量 floor 归一化；窗口遇到 episode 结束时屏蔽后续跨 reset 的转移。

### 6.3 在想象轨迹中更新策略

- 从 replay 选取 4096 个有效起点及其历史、仿真上下文。
- 冻结世界模型和 critic 的参数，但保留它们对输入状态/动作的导数。
- 当前策略通过世界模型滚动 32 步，覆盖 `32 * 0.02 = 0.64 s`。
- 解析计算跟踪奖励、动作变化与关节限位惩罚、软终止概率。
- 对累计折扣奖励与末端 critic 价值做 BPTT，更新策略的 encoder 和 decoder。

目标可写作：

```text
maximize E[sum(t=0..31, gamma^t * survival_t * reward_(t+1))
           + gamma^32 * survival_32 * V(state_32, goal_32, context)]
```

冻结权重不等于 `detach()` 整条模型计算路径；策略需要世界模型的导数来优化动作。
这是本实现区别于在仿真中直接做 PPO 或行为克隆的核心。

### 6.4 更新 critic

在刚才的想象轨迹上计算固定的 lambda-return targets，再对 critic 拟合：

- discount `gamma=0.99`。
- GAE 参数 `lambda=0.95`。
- 每轮 5 个 epoch，每 epoch 4 个打乱的 minibatch。
- target 在该轮拟合前计算一次，不是每次优化器更新都重新计算。

replay 至少有 `wm_window=8` 步后，世界模型、策略和 critic 即开始联合更新；当前没有
先采集 64 步或前 500 iteration 仅更新世界模型的阶段。三个优化器默认均使用 Adam、
学习率 `2e-4`，策略的 betas 为 `(0.9, 0.95)`。正式默认训练长度为 320,000 iteration，
学习率在前 250,000 iteration 余弦衰减。默认使用 FP32 张量和 TF32 CUDA matmul；
`--amp bf16` 才启用可选 MLP BF16 autocast，状态积分、FK 和奖励保持 FP32。

**参考 CSV 是目标，不是监督动作标签。** 世界模型拟合的是策略在仿真中真正执行
动作后产生的状态转移；策略通过想象回报学习怎样跟踪参考。

## 7. 三种时间窗口不要混淆

- **10 帧历史**：已经发生的传感器/控制状态，供策略反馈控制使用。
- **10 帧 future goal**：未来 20–200 ms 的已知参考动作，供策略理解目标。
- **32 步想象**：训练优化时通过世界模型展开的 0.64 s 轨迹，不是策略输出长度。

世界模型拟合的 **8 步窗口**又是另一项：它规定动力学监督训练的自回归长度，
不要求与策略想象长度相同。

## 8. 默认网络参数规模

根据源码层宽计算，包含 Linear bias 和世界模型 LayerNorm 参数，不含运行统计、
优化器、replay 或参考数据：

- Motion encoder：4,259,616 个可训练参数。
- Action decoder：4,733,981 个可训练参数。
- Policy 合计：8,993,597，约 8.99M。
- WorldModel：8,822,854，约 8.82M。
- Critic：267,265，约 0.27M。
- 三个网络合计：18,083,716，约 18.08M。

相对 `legacy99`，默认 `paper93` 的 decoder 首层输入少 60 个历史值，因此恰好减少
`60 * 2048 = 122,880` 个权重。Policy 的 FP32 可训练权重约 34.31 MiB；实际文件另含
归一化 buffers、元数据及
格式开销，不能据此认定 ONNX/checkpoint 文件大小完全相同。规模会随历史长度、
未来参考帧数或网络结构的修改而变化。

## 9. Checkpoint 与部署

### 9.1 保存内容

- `ckpt_XXXXXX.pt`：`pi`、`wm`、`args`、iteration、wall_time、sim_steps、saved_at。
- `last.pt`：除上述内容外，含 critic 和三个 optimizer state，服务训练恢复。
- `pi` 的归一化 buffers 已包含在 state dict 中。
- **参考动作不包含在策略权重中，必须另行提供。**

### 9.2 真机实际运行

部署保留 encoder、decoder、冻结归一化、参考数据、关节参数及历史缓存。每 20 ms：

1. 读取关节与 IMU 状态，按部署约定构造 base 状态。
2. 按 checkpoint schema 更新观测及 10 帧历史（新默认 93 维；现有部署产物为 99 维）。
3. 获取当前参考相位对应的 future goal。
4. 执行一次策略前向，输出当前 29 维动作。
5. 转换成位置目标，经独立安全约束后交给低层控制。

**没有世界模型 rollout、critic 计算或在线 BPTT。** 机载低层命令发送线程可以以
更高频率工作，但不等于策略推理频率也必须相同。

当前独立 schema-v1 部署链路使用 CPU FP32，并保留 `legacy99` 合约；它会明确拒绝新
`paper93` checkpoint，而不是错误解释输入。训练当前默认 FP32/TF32，BF16 为可选项。
应对指定学习模型验证导出数值、真实 G1 模型的闭环跟踪及机载时延，不能用未训练
合成策略的通过记录替代。部署接口、保护及验证边界见
[deployment/README.md](deployment/README.md)。

## 10. 能力边界与容易误解的地方

1. 这是动作片段条件的反馈跟踪策略，不是自由生成未来动作的模型。
2. 没有图像、点云、文本或语言指令输入。
3. 当前只有 motion encoder；没有 velocity encoder，不能直接用 `(vx, vy, omega_z)`
   替代 730 维目标。
4. 32 维 latent 是确定性动作表示，不是 VAE 随机变量，也不是硬件控制指令。
5. 策略输出当前控制动作，不输出完整轨迹，不在部署时执行 MPC。
6. 策略不直接用实测全局位置/线速度；只有显式 `legacy99` schema 的策略观测还包含参考相对姿态。
7. 世界模型与 critic 使用特权状态，不意味着这些特权量也要在真机供给策略。
8. 模型结构、数值对齐、仿真成绩及真机稳定性是不同层次的验收，不能互相替代。
