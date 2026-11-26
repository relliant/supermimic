# SuperMimic 部署快速开始

本页只列出已经由源码 CLI 核对过的仿真和 G1 真机遥操作启动流程。安装、资产准备和历史验收记录请直接阅读 [部署总览](README.zh-CN.md)、[Pico/GMR](docs/PICO.md)、[sim2sim](docs/SIM2SIM.md) 和 [Orin 真机部署](docs/ORIN_TELEOP.md)。

> **安全边界**
>
> - 默认策略为 `checkpoints/1105_aligned_bones_seed/policy_paper93.onnx`。当前 Python `sim2sim` 和 `teleop_g1` 同时支持 paper93 与 legacy99；支持该输入契约不等于通过真机安全验收。
> - 仿真不连接机器人。真机必须依次完成离线检查、只读 twin、`shadow`、现场确认和有监督的 `teleop`；不要跨过安全门。
> - 真机 `teleop` 一启动就会释放原厂控制权、使能电机并向固定站姿移动，发生在 `s` 和 Pico **A** 之前。
> - 操作员必须准备吊装/支撑、活动空间和硬件急停。不要与其他控制器并行运行；软件停止不会自动恢复原厂控制模式。
> - 除特别标明的 Mac 命令外，所有 Python 命令都从对应机器的 **SuperMimic 仓库根目录**执行。

## 1. 机器与网络拓扑

| 位置 | 仓库/服务 | 地址用途 |
| --- | --- | --- |
| Linux 操作 PC | `/home/sia_luo/Project/supermimic`；Pico producer、XRoboToolkit PC Service | PC Service SDK 本机端口 `127.0.0.1:60061` |
| Mac | 只做 Pico 到 Linux 工作区的 SSH 转发 | 对 Pico 暴露 TCP `63901` |
| G1 Orin | `/home/unitree/lsy/supermimic`；Redis、twin、shadow/teleop | 管理地址 `192.168.103.74`，Redis `6379`，twin `8080` |
| G1 DDS | Orin `eth1` | 当前记录为 domain `0`，每次网络/固件变化后重新确认 |

`127.0.0.1` 永远只表示**命令所在的那台机器**：PC 的 loopback 不是 Orin 的 loopback，Mac 的 loopback 也不是 Linux 工作区。Orin 控制器连接 Orin 的 `127.0.0.1:6379`；远端 PC producer 必须使用 Orin 管理地址，或连接一个明确建立在 PC 本机的 SSH 转发端口。

### 1.1 Pico → Mac → Linux 工作区

XRoboToolkit PC Service 和 Python producer 都运行在 **Linux 操作 PC**。先在 Linux PC 检查服务；只有未运行时才手动启动：

```bash
pgrep -af RoboticsServiceProcess
ss -lntp '( sport = :63901 or sport = :60061 )'
# 仅在服务未运行时：
bash /opt/apps/roboticsservice/runService.sh
```

在 **Mac** 单独保持以下隧道运行；`WORKSPACE_SSH` 是 Linux 工作区，不是机器人：

```bash
printf '请输入 Linux 工作区 SSH 目标（user@host 或 SSH 别名）：'
read -r WORKSPACE_SSH
ssh -N -T \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
  -L 0.0.0.0:63901:127.0.0.1:63901 \
  "$WORKSPACE_SSH"
```

在 Pico XRoboToolkit 中手工填写 **Mac 面向 Pico 的局域网 IP** 和端口 `63901`，再开启并校准身体追踪。SDK 的 `127.0.0.1:60061` 留在 Linux PC，不需要转发到 Mac。USB/ADB 分支和排障见 [部署总览第 0 步](README.zh-CN.md#0-pico-经-mac-转发到工作区全程保持连接)。

### 1.2 PC producer → Orin Redis

先选一种拓扑，不能把两种地址混用。

**方式 A：当前文档记录的直接管理网连接。** Orin Redis 已由操作员配置为可从管理网访问且无认证；PC 使用 `192.168.103.74:6379`，producer 必须显式加 `--allow-remote-redis`。这会暴露 Redis，必须限制在受控网络中。

**方式 B：SSH loopback 转发。** 当 Redis 只监听 Orin loopback，或不希望直接暴露 Redis 时，在 **Linux PC** 单独保持：

```bash
ssh -N -T \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
  -L 16379:127.0.0.1:6379 mondo-g1-6514
```

此时 producer 使用 PC 本机 `127.0.0.1:16379`，SSH 再连接 Orin 的 `127.0.0.1:6379`；不要使用 `--allow-remote-redis`。端口 `16379` 只是示例本地空闲端口。无论采用哪种方式，都不要把客户端地址写成 `0.0.0.0`。

## 2. 本地 MuJoCo + Pico 仿真（不连接机器人）

前提：Linux PC 上已有本地 Redis、手动启动的 PC Service、已连接并校准的 Pico。不要在已占用的 `6379` 上重复启动 Redis或清空共享数据库。

在 **Linux PC，终端 A**：

```bash
cd /home/sia_luo/Project/supermimic
redis-cli -h 127.0.0.1 -p 6379 ping
.venv/bin/python -m deployment.sim2sim \
  --policy checkpoints/1105_aligned_bones_seed/policy_paper93.onnx \
  --stream-mode live --channel supermimic:pico \
  --redis-host 127.0.0.1 --redis-port 6379
```

live 仿真启动时会根据 G1 双脚碰撞球与地面平面一次性修正 root 高度，随后立即运行静止站立参考策略。首条有限策略输出完成物理 tick 后才发布 `STANDING/input_ready=true`；无需也不应输入真机的 `s` 确认。看到该状态后，再启动 **Linux PC，终端 B**：

```bash
cd /home/sia_luo/Project/supermimic
export LD_LIBRARY_PATH="$PWD/XRoboToolkit-PC-Service-Pybind/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
read -r -p '请输入实际身高（米）：' HUMAN_HEIGHT
.venv/bin/python -m deployment.teleop_pico \
  --wbc-root /home/sia_luo/Project/WholeBodyControl-PolicyTraining \
  --human-height "$HUMAN_HEIGHT" --channel supermimic:pico \
  --redis-host 127.0.0.1 --redis-port 6379 --run
```

右手 **A** 只有在 `input_ready=true` 后才开始新会话；首次会话用 profile 的 3 秒 ramp，后续重入用 2 秒 ramp。新会话只重置参考/history/action 等控制状态，不再把 MuJoCo qpos/qvel/time 瞬移到 Pico 首帧。左手 **X** 退出 producer。viewer Space 会同时暂停物理和仿真生命周期时钟、关闭当前会话；恢复后不追赶积压步骤，必须重新按 A。R 停止当前会话，G/F 切换 ghost/跟随相机。A 不是急停；参考不足或停止后的 HOLD 仍使用反馈推理并推进物理。

`--ignore-sdk-timestamps` 只可作为**可选仿真调试**：它会跳过 SDK 采集时间戳检查，使冻结的缓存姿态可能看起来像新样本。默认不要加；真机输入禁止推荐或使用该参数。详细语义见 [Pico/GMR 文档](docs/PICO.md)。

## 3. 真机启动前检查

以下命令在 **Orin SSH 终端**执行，但不会替代现场检查。

```bash
ssh mondo-g1-6514
cd /home/unitree/lsy/supermimic
unset CYCLONEDDS_URI

systemctl is-active redis-server
ss -ltn '( sport = :6379 or sport = :8080 )'
pgrep -af 'deployment.twin|deployment.teleop_g1'
.venv/bin/python -c 'from deployment.streaming.protocol import connect_redis; c = connect_redis(); assert c.ping(); c.close(); print("Board Redis OK")'

MUJOCO_GL=egl .venv/bin/python -m deployment.teleop_g1 \
  --check --check-no-render \
  --policy checkpoints/1105_aligned_bones_seed/policy_paper93.onnx \
  --mjcf data/g1_description/g1_29dof.xml \
  --gains deployment/config/g1_gains.json
```

`--check` 不创建 DDS participant、不连接 Redis、不创建 publisher；只在报告为 `READY` 且逐项无未解释的 `FAIL` 后继续。它不是站稳或安全证明。

确认 DDS 接口和 domain。探测只订阅、不发布：

```bash
cd /home/unitree/lsy/supermimic
unset CYCLONEDDS_URI
.venv/bin/python -m deployment.domain_probe --interface eth1 --domains 0-32
```

当前已记录的值是 `--interface eth1 --domain 0`，但必须以本次探测、递增 tick、零 CRC 失败和现场网络配置为准。twin 与控制器必须使用同一组值。

## 4. 真机 Stage A：shadow + twin（必须先做）

在 **Orin 前台交互终端**启动。脚本默认创建只读 twin，并把控制器日志、metrics、录制和启动哈希写到仓库外的 `../supermimic-runs/shadow-*`：

```bash
cd /home/unitree/lsy/supermimic
python3 deployment/scripts/start_robot.py \
  --mode shadow --interface eth1 --domain 0 \
  --policy checkpoints/1105_aligned_bones_seed/policy_paper93.onnx
```

脚本运行控制器时使用仓库 `.venv/bin/python`，启动前检查 Orin loopback Redis 和 channel owner。若 `8080` 上是已核实的现有 twin，添加 `--reuse-twin`；不需要可视化时可显式用 `--no-twin`。不要在端口占用不明时绕过检查。

启动阶段为 `PREPARING → STAND_HOLD → STANDING`：

1. shadow 不创建电机 writer，所有目标被丢弃；仍需确认 metrics 中 `writer=null` 且 `published=false`。
2. 等到 `STAND_HOLD`，检查实测姿态、速度、支撑和 twin 诊断；然后在**同一控制器终端**输入 `s` + Enter。提前输入会被忽略，Pico A 不能代替 `s`。
3. 等到 `STANDING/input_ready=true` 后再启动 PC producer。该标记和 `s` 都不是平衡/接触稳定性结论。

在 **Linux PC** 先验证 Redis。直接管理网方式：

```bash
cd /home/sia_luo/Project/supermimic
timeout --signal=INT --kill-after=2s 10s .venv/bin/python -c \
  'from deployment.streaming.protocol import connect_redis; c = connect_redis("192.168.103.74", allow_remote=True); assert c.ping(); c.close(); print("PC Redis OK")'
```

然后启动 producer：

```bash
cd /home/sia_luo/Project/supermimic
python3 deployment/scripts/start_pico.py --human-height ACTUAL_HEIGHT_METRES \
  --redis-host 192.168.103.74 --redis-port 6379 --channel supermimic:pico
```

把 `ACTUAL_HEIGHT_METRES` 换成实测值；省略 `--human-height` 会交互询问。若采用第 1.2 节 SSH loopback 转发，则不用脚本（脚本固定加入远端 Redis 授权），改用：

```bash
cd /home/sia_luo/Project/supermimic
export LD_LIBRARY_PATH="$PWD/XRoboToolkit-PC-Service-Pybind/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
.venv/bin/python -m deployment.teleop_pico \
  --wbc-root /home/sia_luo/Project/WholeBodyControl-PolicyTraining \
  --human-height ACTUAL_HEIGHT_METRES --channel supermimic:pico \
  --redis-host 127.0.0.1 --redis-port 16379 --run
```

真机命令中不加 `--ignore-sdk-timestamps`。按 **A** 后确认身体时间戳、参考序号持续前进，蓝色 ghost 左右/朝向正确，策略步与诊断有限，并在 shadow 中演练 A 暂停/HOLD和重新进入。shadow 未通过不得继续。

## 5. 真机 Stage B：有监督 teleop

先用 **X/Ctrl-C** 退出 PC producer，再用 **q + Enter/Ctrl-C** 正常退出 shadow。确认旧进程和 channel owner 已释放；不要盲删 Redis key，也不要让 shadow 与 teleop 并行。

只有在 Stage A 通过、其他控制任务已由其负责人停止、现场支撑和硬件急停就绪后，才在 **Orin 前台交互终端**执行：

```bash
cd /home/unitree/lsy/supermimic
python3 deployment/scripts/start_robot.py \
  --mode teleop --interface eth1 --domain 0 \
  --policy checkpoints/1105_aligned_bones_seed/policy_paper93.onnx
```

这条命令本身就是电机控制授权。它会在 Pico A 和 `s` 之前进入固定站姿准备/保持。到 `STAND_HOLD` 后必须现场检查姿态、速度、载荷和支撑；有异常不要输入 `s`。确认后在同一终端输入 **s + Enter**，观察 standing policy 接管和实际站立，再在 Linux PC 重启第 4 节完全相同的 producer 命令，最后按 **A**；首段只做低动态动作。

脚本默认同时保存 `session.npz`、`session.json`、`controller.log`、`launch.json` 和 twin 记录。可用 `--output-root /已有父目录/runs` 改变输出根目录。

## 6. 安全停止

- Orin 控制器：在其前台终端输入 **q + Enter**，或按一次 Ctrl-C，并等待有界阻尼、writer join 和 metrics 写完。清理期间不要靠反复 Ctrl-C 代替硬件急停。
- PC producer：左手 **X** 或 Ctrl-C。Pico **A** 只是参考暂停/恢复，不是急停；只退出 Pico/producer 不会停止机器人控制器。
- 正常退出脚本只停止自己启动的 twin，不停止复用的 twin 或 Redis。需要停止复用服务时先确认所有者和依赖，禁止广泛 `pkill`、清库或抢占遗留锁。
- 软件退出不恢复原厂控制模式；反馈丢失、网络阻塞和 SDK 写调用阻塞都有单独边界，现场硬件急停始终由操作员掌握。
- 最后再用 Ctrl-C 停止各自的 SSH 隧道。不要先断 Redis/Pico 网络再假定机器人控制器会自动安全退出。

## 7. 只查看最终命令

以下命令不会连接设备、启动服务或创建输出目录，可用于核对脚本展开结果：

```bash
cd /home/unitree/lsy/supermimic
python3 deployment/scripts/start_robot.py \
  --mode shadow --interface eth1 --domain 0 \
  --policy checkpoints/1105_aligned_bones_seed/policy_paper93.onnx --dry-run

cd /home/sia_luo/Project/supermimic
python3 deployment/scripts/start_pico.py \
  --human-height 1.6 --redis-host 192.168.103.74 --dry-run
```

更完整的网络、Redis、HOLD/重入、录制和已知验收边界见 [ORIN_TELEOP.md](docs/ORIN_TELEOP.md)。
