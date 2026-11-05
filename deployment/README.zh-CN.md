# 部署：模型导出、仿真与 Pico 遥操作

[English](README.md) | [简体中文](README.zh-CN.md)

所有命令从 **SuperMimic 仓库根目录**运行。模型导出与参考生成相互独立：
ONNX 控制器加载策略后，再启动 CSV sender 或 Pico/GMR producer。
本地 sim2sim 不连接机器人；板上 G1 真机部署是独立流程，**尚未完成真机安全与稳定性验收**。

## 真机遥操作 QUICK START

### 0. Pico 经 Mac 转发到工作区（全程保持连接）

本机方案中，**XRoboToolkit PC Service 和 Python producer 都运行在 Linux 工作区**，
Mac 只做网络中转。已核对当前安装的服务：Pico 设备 TCP 入口为 **63901**，
Python SDK 连接的是**工作区本机 `127.0.0.1:60061`**，不要混淆两种端口。
工作区到机器人 Redis 的连接是另一条链路。

先在 **Linux 工作区**确认 PC Service 已运行并监听：

```bash
pgrep -af RoboticsServiceProcess
ss -lntp '( sport = :63901 or sport = :60061 )'
```

只有未运行时才手动启动一次，不要重复启动：

```bash
bash /opt/apps/roboticsservice/runService.sh
```

然后在 **Mac 单独开一个终端**，输入你平时从 Mac 登录工作区用的 SSH 地址或 Mac
上的 SSH 别名。这里填的是**工作区机器，不是 `mondo-g1-6514` 机器人**：

```bash
printf '请输入工作区 SSH 目标（user@host 或 Mac 的 SSH 别名）：'
read -r WORKSPACE_SSH
ssh -N -T \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
  -L 0.0.0.0:63901:127.0.0.1:63901 \
  "$WORKSPACE_SSH"
```

SSH 不是默认端口时，使用你已有的 Mac SSH 别名，或在命令中添加 `-p 端口`。
保持该终端运行：`0.0.0.0:63901` 是 **Mac 的监听端口**，后面的
`127.0.0.1:63901` 指的是 **Linux 工作区上的 PC Service**。
若提示端口被占用，先检查已有转发，不要再启动一条抢同一端口的隧道。
这个绑定会允许 Mac 所在局域网的其他主机访问设备入口。

在 **Pico 的 XRoboToolkit 应用**里，手动填写 **Mac 面向 Pico 的局域网/Wi-Fi IP**，
端口 **63901**，连接并开启/校准身体追踪。Pico 必须能访问这个 Mac 地址；不要填
机器人 IP 或工作区 loopback。Mac 地址从系统“网络”设置中的实际活动接口查看。
**SSH 不转发广播发现或 UDP**；本命令用于手动地址的 TCP 连接，不依赖自动发现列表。

如果你原来使用的是 **USB/ADB 连接 Mac**，而不是 Pico 通过 Wi-Fi 访问 Mac，
则在保留上述 SSH 隧道的同时，在 **Mac** 上授权 USB 设备并添加：

```bash
adb devices
adb -s PICO_SERIAL reverse tcp:63901 tcp:63901
adb -s PICO_SERIAL reverse --list
```

把 `PICO_SERIAL` 替换为实际已授权的设备序列号。这个 USB 分支中，Pico 应用填写
**`127.0.0.1:63901`**，由 ADB 送到 Mac 的监听端口；仅插 USB 并不等于已经转发。
按实际接线选 USB 或上面的局域网方式。结束后如需清理，只移除这一条映射：
`adb -s PICO_SERIAL reverse --remove tcp:63901`。

在 **Mac 另一个终端**检查监听和隧道：

```bash
lsof -nP -iTCP:63901 -sTCP:LISTEN
nc -vz 127.0.0.1 63901
```

TCP 可连接不代表身体追踪有效。启动下文 producer 后，还需确认 accepted body 时间戳
持续前进、样本年龄较低；`body_available=true` 可能只是 SDK 缓存。
这个布局**不需要把工作区 60061 转发到 Mac，也不在 Mac 再起一个 PC Service**。
上述是启动说明，不是本次已复验 Mac/Pico 的声明；你所用客户端若还有额外要求，
保留原来已工作的设置。先停止 producer/控制器，再用 Ctrl-C 结束 Mac 隧道。
两个快速启动脚本不会自动建立转发、启动 PC Service 或在断线后恢复连接。

### 两个脚本快速启动

先完成第 0 步的 Mac 转发，再确认 Redis 和依赖就绪，可用下面脚本代替手动长命令。脚本从自身路径定位仓库，
自动使用仓库的 `.venv/bin/python`，不要求当前工作目录固定。

**机器人端交互 SSH 终端：**

```bash
cd /home/unitree/lsy/supermimic
python3 deployment/scripts/start_robot.py                # 默认 shadow + twin
# 退出 shadow / producer，现场确认后，改为：
python3 deployment/scripts/start_robot.py --mode teleop  # 显式授权电机控制
```

上面两个机器人命令二选一，不能同时运行。控制器保留终端输入，日志同时显示并写入文件。
等 `STAND_HOLD` 后检查实际姿态和支撑，在**同一终端**输入 `s` + Enter；
到 `STANDING` 后再接入 Pico。**teleop 在 s/A 之前就会使能并向固定站姿移动。**

**PC / Linux 工作区终端（不是 Mac）：**先手动运行 PC Service 并经 Mac 接入 Pico，
开启身体追踪，然后执行：

```bash
cd /home/sia_luo/Project/supermimic
python3 deployment/scripts/start_pico.py                 # 提示输入实际身高
# 或：python3 deployment/scripts/start_pico.py --human-height 1.6
```

示例身高必须替换为实际测量值。PC 脚本自动设置共享库路径、检查 Python Redis 连接，
随后替换为 producer 进程，不加入时间戳绕过参数。A 开始/暂停，X 退出。

机器人每次运行自动创建源码外目录 `../supermimic-runs/shadow-*` 或 `teleop-*`，
包含 `launch.json` 命令/哈希、`controller.log`、`session.npz`、`session.json`，
以及自己启动的 twin 对应 `twin.log` / `twin.json`。保留的每个控制记录均来自同一周期内
有界采集的实测状态、策略输入/action 和最终目标，不是异步重采样后重建。录制和最终
metrics 通常在正常退出时写入，强杀可能留下不完整结果。可用 `--output-root /已有父目录/runs` 修改输出根目录。

默认先起 twin，等待 HTTP/渲染就绪才启动控制器。8080 被占用会拒绝重复启动；
确认是已有 twin 时显式加 `--reuse-twin`，或用 `--no-twin` 关闭默认 twin。
支持 `--interface`、`--domain`、`--http-host`、`--http-port`、`--channel`、
`--redis-port`、`--policy`、`--mjcf`、`--gains`、`--python` 覆盖默认参数。
PC 支持 `--redis-host`、`--redis-port`、`--channel`、`--wbc-root`、`--python`。

`q` + Enter / Ctrl-C 正常退出控制器；脚本等待控制器完成清理后，**只停止它自己启动的
twin**，不停止复用的 twin 或 Redis。SIGTERM 转为控制器 SIGINT，重复中断不会触发
脚本强杀电机控制器。脚本不启动系统服务、不清库、不删除占用锁，不替代硬件急停。

只查看命令，不连接设备、不起进程、不创建输出目录：

```bash
python3 deployment/scripts/start_robot.py --dry-run
python3 deployment/scripts/start_pico.py --human-height 1.6 --dry-run
```

### 完整手动步骤

本节用于 G1 板上 Orin，不是下文的本地 MuJoCo 仿真。此前真机测试出现过异常动作；
新版平滑启动和退出修复不等于已验证物理稳定性。操作前准备好吊装/支撑、活动空间和
硬件急停，由其他控制任务的负责人停止其进程。**以下命令由操作员手动执行。**

已确认参数：

- SSH：`mondo-g1-6514`，板上用户 `unitree`。
- 板上代码：`/home/unitree/lsy/supermimic`。
- DDS：`eth1`，已验证 domain `0`；机器人网络配置变化后需重新确认。
- 管理地址：`192.168.103.74`，Redis `6379`，twin HTTP `8080`。
- PC 代码：`/home/sia_luo/Project/supermimic`。
- 策略：`checkpoints/1026_baseline_lafan/ckpt_020000.onnx`。

使用三个前台终端：板上 twin、板上控制器、PC Pico producer。
**不要重复启动控制器或 producer。**

### 1. 板上：检查 Redis 和离线环境

```bash
ssh mondo-g1-6514
cd /home/unitree/lsy/supermimic
unset CYCLONEDDS_URI

systemctl is-active redis-server
ss -ltn '( sport = :6379 or sport = :8080 )'
pgrep -af 'deployment.twin|deployment.teleop_g1'
.venv/bin/python -c 'from deployment.streaming.protocol import connect_redis; client = connect_redis(); assert client.ping(); client.close(); print("Board Redis OK")'

MUJOCO_GL=egl .venv/bin/python -m deployment.twin --check \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --gains deployment/config/g1_gains.json
```

系统 Redis 未运行时执行 `sudo systemctl start redis-server`，然后重新检查。
6379 已占用时不要再起另一实例，不清库。按操作员指定，系统 Redis 使用：

```conf
bind 0.0.0.0
protected-mode no
```

它无认证、监听所有 IPv4 接口。板上客户端仍连接 `127.0.0.1`，PC 连接
`192.168.103.74`；**不要把客户端的 `--redis-host` 写成 `0.0.0.0`**。
预检应输出 `READY`；它不会连接 DDS、Redis 或发送电机命令，不代表真机已站稳。

### 2. 板上终端 A：只读 twin

已有 twin 占用 8080 时，复用它，或先在它所属终端正常退出；不要重复启动。

```bash
cd /home/unitree/lsy/supermimic
unset CYCLONEDDS_URI
MUJOCO_GL=egl .venv/bin/python -u -m deployment.twin \
  --interface eth1 --domain 0 \
  --mjcf data/g1_description/g1_29dof.xml \
  --gains deployment/config/g1_gains.json \
  --show-command --channel supermimic:pico \
  --redis-host 127.0.0.1 --redis-port 6379 \
  --http-host 192.168.103.74 --http-port 8080 --render-fps 15
```

浏览器打开 **http://192.168.103.74:8080/**。

- 实心模型：机器人实测关节和 IMU，shadow 不会使其跟随人运动。
- 蓝色 ghost：参考包最新的已缓冲姿态，不是控制器当前播放游标。
- 橙色 ghost：只读订阅到的 DDS 命令目标，不一定来自本项目。
- 停止、缺失或停滞的参考会隐藏蓝色 ghost；显示参考不代表策略已接收或验证安全。

twin 只执行 `mj_forward`，不步进物理、不发布电机命令，也没有 HTTP 控制接口。
世界 XY 和高度不是实测；页面采用固定根高度和 torso IMU 作为策略基座。

### 3. 板上终端 B：先跑 shadow，不发送电机命令

```bash
ssh mondo-g1-6514
cd /home/unitree/lsy/supermimic
unset CYCLONEDDS_URI
RECORD_ROOT=/home/unitree/lsy/supermimic-acceptance-20261028
test -d "$RECORD_ROOT" || exit 1
SHADOW_DIRECTORY="$(mktemp -d "$RECORD_ROOT/pico-shadow-XXXXXXXX")" || exit 1
printf 'Shadow output: %s\n' "$SHADOW_DIRECTORY"

.venv/bin/python -u -m deployment.teleop_g1 \
  --mode shadow --interface eth1 --domain 0 \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --mjcf data/g1_description/g1_29dof.xml \
  --gains deployment/config/g1_gains.json \
  --channel supermimic:pico --redis-host 127.0.0.1 --redis-port 6379 \
  --metrics "$SHADOW_DIRECTORY/shadow.json"
```

默认启动顺序为 **PREPARING → STAND_HOLD → STANDING**：

1. `PREPARING`：每个 20 ms 控制周期都用**最新实测 q**与固定站姿目标做线性混合，
   默认 3 秒。它不是冻结起点的轨迹，也不使用策略输出驱动这段过渡。
2. `STAND_HOLD`：无限保持固定目标，**不会按时间自动切入策略**。
   shadow 中目标被丢弃，不会执行真机动作。查看诊断后，在控制器终端输入
   `s` + Enter 确认交接；提前输入会被忽略，Pico A 不能代替该确认。
3. 默认 `policy_blend_seconds=0`，s 会在重置历史和 previous action 后直接交给
   standing policy。只有显式配置非零值才增加 `POLICY_BLEND`，它不是默认路径。
4. `STANDING/input_ready=true` 后才开放 Pico。s 与该软件标记都**不是脚底接触、
   实际站稳、平衡能力或稳定性的测量结论**。

真机无交互终端时不会自动确认 s。可设置 `standing_joint_position`；未指定时使用训练
默认关节姿态。

### 4. PC 终端 C：启动 Pico producer（真机时复用同一命令）

先在工作区手动启动已有 **XRoboToolkit PC Service**，经第 0 步 Mac 转发连接 Pico、
开启身体追踪。在 **Linux 工作区终端**执行，不是在 Mac 或机器人的 SSH 中：

```bash
cd /home/sia_luo/Project/supermimic
export LD_LIBRARY_PATH="$PWD/XRoboToolkit-PC-Service-Pybind/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

timeout --signal=INT --kill-after=2s 10s .venv/bin/python -c \
  'from deployment.streaming.protocol import connect_redis; client = connect_redis("192.168.103.74", allow_remote=True); assert client.ping(); client.close(); print("PC Redis OK")'
```

只有输出 `PC Redis OK`、控制器已就绪时，再启动：

```bash
read -r -p '请输入实际身高，单位米：' HUMAN_HEIGHT
.venv/bin/python -u -m deployment.teleop_pico \
  --wbc-root /home/sia_luo/Project/WholeBodyControl-PolicyTraining \
  --human-height "$HUMAN_HEIGHT" --channel supermimic:pico \
  --redis-host 192.168.103.74 --redis-port 6379 --allow-remote-redis \
  --run
```

右手 **A** 开始/暂停参考，左手 **X** 退出 producer。真机不要使用
`--ignore-sdk-timestamps`。确认身体时间戳和参考序号持续前进、蓝色 ghost 左右和方向
正确、进入 TRACKING、推理结果有限，并演练暂停/重入。
首次接入不要求人匹配吊挂姿态，后续重入仍保留关节误差检查。
**shadow 通过不代表策略能使真实机器人平衡。**

### 5. 板上：由操作员启动真机遥操并录制

先退出 PC producer（X/Ctrl-C），再退出 shadow（`q` + Enter/Ctrl-C）。
**不要同时运行 shadow 和 teleop。** 在板上执行：

```bash
cd /home/unitree/lsy/supermimic
unset CYCLONEDDS_URI
.venv/bin/python -c 'from deployment.streaming.protocol import connect_redis; client = connect_redis(); assert client.ping(); assert not client.exists("supermimic:pico:controller", "supermimic:pico:publisher"), "Old controller/producer still owns channel"; client.close()'
```

检查失败先核实旧进程及 owner，不要直接删锁。检查通过且现场条件确认后执行：

```bash
RECORD_ROOT=/home/unitree/lsy/supermimic-acceptance-20261028
test -d "$RECORD_ROOT" || exit 1
TELEOP_DIRECTORY="$(mktemp -d "$RECORD_ROOT/teleop-XXXXXXXX")" || exit 1
printf '本次录制目录：%s\n' "$TELEOP_DIRECTORY"

.venv/bin/python -u -m deployment.teleop_g1 \
  --mode teleop --interface eth1 --domain 0 \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --mjcf data/g1_description/g1_29dof.xml \
  --gains deployment/config/g1_gains.json \
  --channel supermimic:pico --redis-host 127.0.0.1 --redis-port 6379 \
  --record "$TELEOP_DIRECTORY/session.npz" \
  --metrics "$TELEOP_DIRECTORY/session.json"
```

**启动 teleop 即授权释放原厂控制权并使能电机。** 在 s/Pico A 之前就会向固定站姿过渡。
在 `STAND_HOLD` 检查实际姿态、速度、载荷和支撑；有异常不要输入 s。
现场确认后输入 **s + Enter**，观察策略交接与实际站立，再在 PC 重跑第 4 节的
producer 命令并按 A。首段只做低动态动作。

### 6. 停止与已知边界

- 机器人控制器：**q + Enter 或 Ctrl-C**。PC producer：X 或 Ctrl-C。
- A 只是暂停/恢复，不是急停；只退出 Pico 不会停止机器人控制器。
- 清理先完成 writer 在途写入、阻尼和线程 join，再关闭 publisher、状态订阅和 Redis
  客户端。重复 Ctrl-C 在清理期间延后处理；SDK 永久阻塞时可能一直等待，请使用现场
  硬件急停流程，不能靠继续按 Ctrl-C 解决。
- 软件退出不会自动恢复原厂控制模式。
- 按操作员要求，live 参考时间限制和 3 秒租约已删除。断流可能无限保持上一参考窗口；
  owner 锁及参考 key 不设置 TTL。异常退出可能残留占用锁，须确认进程已结束后再清理
  对应的遗留 key，不清库、不自动抢占。
- 独立 heartbeat/状态检查保留；诊断阈值不自动夹紧目标或停止发布。
  之前并行 shadow 存在超过 20 ms 的 tick，平滑插值和离线预检不能消除该边界。
- 保留 NPZ、metrics、实际部署版本/补丁。控制器退出后可用 Ctrl-C 结束自己的前台 twin；
  不必每次停止系统 Redis。没有设置 teleop 自动重启或开机自启。

环境安装、协议细节及历史记录见 [ORIN_TELEOP.md](docs/ORIN_TELEOP.md)。

## 板上工具说明

- `deployment.twin`：只读显示实测关节/IMU、参考 ghost、DDS 命令 ghost，提供 MJPEG/JSON。
- `deployment.teleop_g1`：shadow 丢弃目标，不创建 writer；只有 teleop 才发布 `rt/lowcmd`。
- `deployment.domain_probe`：每个候选 domain 使用独立子进程，只订阅、不发布。

```bash
python -m deployment.domain_probe --interface eth1 --domains 0-32
```

SDK2 lowstate IMU 的规范字段是 `imu_state`；迁移期仅通过兼容别名接收旧的 camel-case
绑定。稳态策略目标为 `q0 + policy_action_scale * action`，无额外 `[-1,1]` 裁剪；
SONIC 风格的真机 PD `kp`/`kd` 与训练策略 action scale 分开，不能用前者替换后者。
准备阶段逐周期使用最新实测 q；默认 s 后直接接管，HOLD 冻结参考但继续反馈推理。
`--check` 的 OK/WARN/FAIL 报告只证明被检查的软件条件；出现 FAIL 返回非零，
s 与软件 `STANDING` 都不证明真机稳定。
平滑启动与退出修复文件必须一起部署，并核对实际版本，不以旧进程的日志判断新版生效。

## 本地 Pico + MuJoCo 快速开始（不连接机器人）

以下流程与真机分开，Redis 默认使用 PC loopback。先确认 SDK、GMR、模型资产、导出 ONNX
和手动运行的 PC Service；保留你已有的 Pico 转发及共享库环境，不重复启动共享服务。

### 1. 离线检查依赖与本地 Redis

```bash
cd /home/sia_luo/Project/supermimic
export LD_LIBRARY_PATH="$PWD/XRoboToolkit-PC-Service-Pybind/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
.venv/bin/python -m deployment.teleop_pico \
  --wbc-root "$HOME/Project/WholeBodyControl-PolicyTraining" --check
redis-cli -h 127.0.0.1 -p 6379 ping
```

检查报告中的 `available`，不能只看命令退出码。若本地没有 Redis，才另开终端运行：

```bash
redis-server --bind 127.0.0.1 --port 6379 --protected-mode yes --save "" --appendonly no
```

可选依赖（SDK 原生绑定需另行安装匹配 ABI 的版本）：

```bash
uv pip install --python .venv/bin/python -r deployment/requirements-pico.txt
```

### 2. 本地终端 A：策略和 MuJoCo viewer

```bash
.venv/bin/python -m deployment.sim2sim \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --stream-mode live --channel supermimic:pico
```

等待 `Stream waiting`，不需要 motion 文件。旧 viewer 若不是 live 模式，正常退出后重启。

### 3. 本地终端 B：仿真调试 producer

下面保留操作员曾确认的时间戳绕过路径，**仅用于仿真调试，禁止作为真机输入验收**。
`1.6` 为示例身高，替换成实际值。

```bash
cd /home/sia_luo/Project/supermimic
export LD_LIBRARY_PATH="$PWD/XRoboToolkit-PC-Service-Pybind/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
.venv/bin/python -m deployment.teleop_pico \
  --wbc-root "$HOME/Project/WholeBodyControl-PolicyTraining" \
  --human-height 1.6 --channel supermimic:pico \
  --ignore-sdk-timestamps --run
```

省略 `--ignore-sdk-timestamps` 才会使用默认身体/关节时钟顺序检查。
绕过后 SDK 缓存的冻结姿态可能被误当作新样本；人体追踪健康需要独立检查。
数值、关节范围和 heartbeat 检查仍保留，live 参考年龄/间隔限制已移除。

- A：开始填新参考缓冲，再按暂停。
- X：退出 producer。
- viewer Space / R：暂停或停止会话，恢复需新 A 边沿。
- viewer G / F：ghost / 跟随相机。

K=10 默认至少需要 260 ms 的测量样本构造 horizon、jitter 和导数窗口；这不是端到端延迟。
输入缺帧时保留上一窗口并继续闭环，没有参考时间到期机制；显式停止、非法数据和
仿真执行时序错误是独立事项。流程细节见 [PICO.md](docs/PICO.md)。

## 独立导出 ONNX

```bash
.venv/bin/python -m deployment.export_policy \
  --checkpoint checkpoints/1026_baseline_lafan/ckpt_020000.pt \
  --output checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --parity-samples 12
```

纯模型导出不需要 motion 或 MJCF，已有输出会拒绝覆盖；已有 ONNX 时不必重复导出。
CSV 回放和录像见 [SIM2SIM.md](docs/SIM2SIM.md)，原生 SDK2 部署见 [NATIVE.md](docs/NATIVE.md)。

## 代码结构

- `common/`：观测/目标协议、机器人常量、bundle 完整性。
- `export/`：策略加载、ONNX 导出和一致性验证。
- `simulation/`：MuJoCo 策略运行、隔离 DDS bridge。
- `streaming/`：CSV/live 协议、Redis 发布和参考消费。
- `teleop/`：Pico SDK/GMR 适配、参考缓冲。
- `safety/`：离线生成未经过真机验证的配置。
- `robot/`：只读 twin、CPU 特征、目标 writer、启动状态机和退出生命周期。
- `native/`：C++ 运行时及测试。
- `config/`：数值配置，不是硬件安全批准。
- `tests/`：Python 单元测试及显式启用的集成测试。
- `docs/`：详细说明、协议及历史验证记录。

根目录 Python 文件仅作为 CLI 入口，导入实现应使用相应子包。
包导入不初始化设备、不自动启动仿真器。CMake 仍使用：

```bash
cmake -S deployment -B .cache/deployment/build
```

## 验证与进一步阅读

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest deployment/tests -q

SUPERMIMIC_ONNX=checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m unittest deployment.tests.test_live_integration -v
```

显式集成测试使用录制姿态，不初始化 Pico；临时 loopback Redis 和输出用完清理。
离线测试不执行真机动作。最近全量测试还存在独立 REVO2 视觉测试的已知失败，
不能把针对性通过说成全仓通过。检查点、录像和真机记录不放进源码目录。

- [参考协议与时间](docs/REFERENCE_STREAM.md)
- [隔离 DDS 仿真](docs/SIMULATION.md)
- [Orin 真机部署与边界](docs/ORIN_TELEOP.md)
- [原生运行时历史验证](docs/VALIDATION.md)
- [第三方依赖](docs/THIRD_PARTY.md)
