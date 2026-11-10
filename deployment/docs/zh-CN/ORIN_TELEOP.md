# G1 Orin 孪生与真实机器人遥操作

在机器人板载计算机 `$HOME/lsy/supermimic` 上运行两个程序：

| 程序 | 作用 | 是否发布 `rt/lowcmd`？ |
| --- | --- | --- |
| `deployment.twin` | 只读 MuJoCo 孪生，离屏渲染到网页 | 从不 |
| `deployment.teleop_g1` | 实时 Pico 参考 -> ONNX 策略 -> `rt/lowcmd` | 仅在 `--mode teleop` 下 |
| `deployment.domain_probe` | 只读 DDS domain 探测 | 从不 |

两个进程相互独立：各自的 DDS 订阅者、各自独立的 Redis 客户端、无共享内存。孪生在自身进程内目标 15 FPS；独立的控制循环目标周期为 20 ms。两者仍共享板载计算资源，因此同时运行时请验证实际速率与延迟。

目标硬件：G1 EDU 29DoF；Orin NX 16GB（aarch64），L4T R35.3.1，Ubuntu 20.04.6。
网络：机器人局域网 `eth1 192.168.123.164/24`，管理网 `wlan0 192.168.103.74/24`。

## 1. 板载环境

Ubuntu 20.04 自带 Python 3.8，无法安装当前 MuJoCo 或 ONNX Runtime 的 aarch64 wheel，因此安装 Python 3.10 并创建独立的 venv。除 `.onnx` 文件与参考协议外，与操作员 PC 不共享任何内容。

```bash
sudo apt install -y python3.10-dev   # Python.h，cyclonedds C 扩展需要
python3.10 -m venv "$HOME/lsy/supermimic/.venv"
"$HOME/lsy/supermimic/.venv/bin/pip" install --upgrade pip
"$HOME/lsy/supermimic/.venv/bin/pip" install \
  numpy "mujoco>=3.2" onnxruntime torch redis Pillow
```

需要 `torch` 的唯一原因是 `deployment/common/contract.py` 和 `supermimic/rotations.py` 中共享的 99D 观测与目标构建器都是 torch 实现。模型构建器中的 `MjSpec` 要求 MuJoCo 3.2 或更高版本。

### 1.1 DDS 栈：按此顺序三步

PyPI 上的 `cyclonedds==0.10.2` 是一个 **C 扩展**，且不发布 aarch64 wheel。其构建脚本必须找到已编译的 CycloneDDS **C 核心**；否则 `pip` 会立即失败：

```
Could not locate cyclonedds. Try to set CYCLONEDDS_HOME or CMAKE_PREFIX_PATH
```

因此必须先构建 C 核心。**编译好的 C++ `unitree_sdk2` 不能替代 Python 绑定** —— 它们是同一线协议的两种不同接口，而本部署仅使用 Python。C++ 树*确实*能提供的是其内嵌的 CycloneDDS C 核心，而这正是 Python 绑定所需的依赖。先检查现有树已提供什么：

```bash
# 内嵌源码的 C 0.10.x 版本
grep -m1 -A3 "project(" ~/lsy/unitree_sdk2/thirdparty/cyclonedds/CMakeLists.txt
# 可用的安装布局（头文件 + 库 + idlc）？
find ~/lsy/unitree_sdk2 -path '*dds/dds.h' -o -name 'libddsc.so*' -o -name idlc \
  2>/dev/null | head -20
# 之前的 `make install` 是否已系统级安装？
ls /usr/local/include/dds/dds.h /usr/local/lib/libddsc.so 2>/dev/null
ldconfig -p | grep ddsc
```

板上已有的 C++ `unitree_sdk2` 构建通常会在 `/usr/local` 留下一些东西，但**不要仅凭 `dds.h` 就采用它**。本 Python 绑定需要来自同一次一致安装的五项内容，而反复重建 SDK 后 `/usr/local` 不完整很常见：

| 使用方 | 前缀下的路径 |
| --- | --- |
| `_clayer`（传输层） | `include/dds/dds.h`、`lib/libddsc.so` |
| `_idlpy`（可选，见 1.2） | `include/idl/retcode.h`、`lib/libcycloneddsidl.*` |

一次检查整套：

```bash
PREFIX=/usr/local
grep -E "DDS_VERSION_(MAJOR|MINOR|PATCH)" $PREFIX/include/dds/version.h
file -L $PREFIX/lib/libddsc.so             # 必须是 AArch64 ELF
ls -l  $PREFIX/lib/libddsc.so*
ls     $PREFIX/include/idl/retcode.h 2>&1  # _idlpy 需要
ls     $PREFIX/lib/libcycloneddsidl.* 2>&1 # 以及这个，需同时存在
```

混装是前缀损坏的常见原因：一次重建在旧版 SDK 遗留的 `libddsc.so.0` 符号链接旁写入裸 `libddsc.so`，会让一次构建的头文件与另一次构建的库并存。此时 `version.h` 仍可能报告 `0.10.2`，因此请把文件日期与版本都当作证据：

```bash
ls -l --time-style=long-iso $PREFIX/lib/libddsc.so* $PREFIX/include/dds/version.h
```

仅当版本为 `0.10.x` **且**五项路径均来自同一次构建时才使用 `/usr/local`；然后 `export CYCLONEDDS_HOME=/usr/local`。否则在独立前缀中完整构建 `0.10.2` —— 这是确定性路线，且不触碰 C++ SDK 构建：

```bash
cd ~/lsy/unitree_sdk2/thirdparty/cyclonedds
mkdir -p build-python && cd build-python
cmake .. -DCMAKE_INSTALL_PREFIX="$HOME/lsy/deps/cyclonedds" \
         -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF
cmake --build . --target install -j"$(nproc)"
export CYCLONEDDS_HOME="$HOME/lsy/deps/cyclonedds"
```

若该配置步骤抱怨已存在 `CMakeCache.txt`（源码内 SDK 构建），或内嵌版本不是 `0.10.x`，则回退到干净检出并选择与 Python 绑定匹配的分支：

```bash
sudo apt install -y build-essential cmake bison libssl-dev git
mkdir -p "$HOME/lsy/deps" && cd "$HOME/lsy/deps"
git clone https://github.com/eclipse-cyclonedds/cyclonedds -b releases/0.10.x
cd cyclonedds && mkdir -p build install && cd build
cmake .. -DCMAKE_INSTALL_PREFIX="$HOME/lsy/deps/cyclonedds/install" \
         -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF
cmake --build . --target install -j"$(nproc)"
```

保持 `BUILD_IDLC` 为默认值（`ON`）。它负责安装 `include/idl/` 和 `lib/libcycloneddsidl.*`，`bison` 是其唯一的额外构建依赖。不要使用 `-DBUILD_IDLC=OFF`：它会生成 Python 绑定无法完成构建的前缀（见 1.2）。`0.10.2` 检出标签可让 C 核心版本与绑定的要求完全一致。

安装任何东西之前，验证新前缀完整：

```bash
ls "$CYCLONEDDS_HOME/include/dds/dds.h" \
   "$CYCLONEDDS_HOME/include/idl/retcode.h" \
   "$CYCLONEDDS_HOME/lib/libddsc.so" \
   "$CYCLONEDDS_HOME/lib/libcycloneddsidl"*
```

现在针对你选定的前缀构建 Python 绑定：

```bash
export CYCLONEDDS_HOME="$HOME/lsy/deps/cyclonedds"
"$HOME/lsy/supermimic/.venv/bin/pip" install "cyclonedds==0.10.2"
```

### 1.2 `_idlpy` 与 `idl/retcode.h` 构建失败

sdist 会构建两个 C 扩展。`_clayer` 是 DDS 传输，为必需项。`_idlpy` 是实验性的 IDL-to-Python 运行时，`setup.py` 仅在前缀中找到 `lib/libcycloneddsidl*` 或 `bin/cycloneddsidl*` 时才加入它：

```python
idlc_library = first_or_none(libdir.glob('libcycloneddsidl*')) or ...
if cyclone.idlc_library:
    ext_modules += [Library('cyclonedds._idlpy', ...)]
```

该测试只查找**库**，不查找头文件。因此，一个只有 `libcycloneddsidl.so` 而没有 `include/idl/` 的前缀会让构建尝试 `_idlpy`，然后在 `#include "idl/retcode.h"` 处失败 —— 此时 `_clayer` 已编译成功：

```
cc ... -c idlpy/src/context.c
idlpy/src/context.h:17:10: fatal error: idl/retcode.h: No such file or directory
ERROR: Failed building wheel for cyclonedds
```

本部署中没有任何代码导入 `cyclonedds._idlpy`：`unitree_sdk2py` 使用纯 Python 的 `cyclonedds.idl` 数据类定义其 HG 消息类，传输只需 `_clayer`。因此没有 IDL 头文件的前缀也可用，有头文件也可用 —— 唯一损坏的状态是"库存在、头文件缺失"，而这正是混装 `/usr/local` 会产生的情况。请补全前缀（推荐），而不是删除库来绕过构建。

最后是 Unitree Python 绑定。它是纯 Python（IDL 类及其加载的 `crc_aarch64.so` 已在树中），因此不需要编译器，也不需要 `--find-links`；`--no-deps` 可防止它拉取本部署从不导入的 OpenCV。请以**可编辑**方式安装：

```bash
cd "$HOME/lsy/sdk2py"
"$HOME/lsy/supermimic/.venv/bin/pip" install --no-deps -e .
```

`-e` 不是方便选项。`setup.py` 未声明 `package_data`，树中也没有 `MANIFEST.in`，因此普通 `pip install .` 会生成 `unitree_sdk2py-1.0.1-py3-none-any.whl` —— 一个会悄悄丢掉 `unitree_sdk2py/utils/lib/` 的纯 Python wheel。wheel 仍可安装和导入，但 `utils/crc.py` 随后会在 `ctypes.CDLL(.../lib/crc_aarch64.so)` 处失败，并在首次使用时抛出 `FileNotFoundError`。用以下方式验证：

```bash
cd "$HOME/lsy/supermimic"
.venv/bin/python -c "import unitree_sdk2py.utils.crc as c, pathlib; print(pathlib.Path(c.__file__).with_name('lib'))"
ls "$(.venv/bin/python -c "import unitree_sdk2py.utils.crc as c, pathlib; print(pathlib.Path(c.__file__).with_name('lib'))")"
```

该目录必须存在并包含 `crc_aarch64.so`。若不存在，说明安装不是可编辑的；请卸载并用 `-e` 重做。手动把 `utils/lib/` 复制到 `site-packages` 也可用，但会被下一次 pip 运行覆盖。

可编辑安装意味着 `~/lsy/sdk2py` 必须保留原处：venv 只记录指向它的路径。保留该树（加上 1.1 中的 CycloneDDS 前缀），两个运行时依赖才持久；删除任一，导入会以裸 `ModuleNotFoundError` 失败，而不是清晰的"缺少依赖"消息。

若机器人侧的检出版本不可用，可从开发机复制 `deployment/sdk2py` 作为源码树。不要复制 C 核心或 Python 绑定的 x86_64 构建。

`deployment/sdk2py` **不是** `deployment` 包的一部分；在开发机上位于 `.cache/deployment/sdk2py`，因此需要单独复制：

```bash
# 在开发机上
rsync -av ~/Project/supermimic/.cache/deployment/sdk2py/ orin:~/lsy/sdk2py/
```

### 1.3 绑定在运行时如何找到 `libddsc`

`cyclonedds/internal.py` 在 Linux 上按以下顺序尝试加载器，首个成功者生效：

1. wheel 内置库（未使用 —— 这是源码构建），
2. `$CYCLONEDDS_HOME/lib/libddsc.so`，
3. `find_library("ddsc")`，再通过加载器路径找裸 `libddsc.so`，
4. 构建时记录在 `cyclonedds/__library__.py` 中的绝对路径（`library_path`）。

两个值得知道的后果：

- 记录的绝对路径只是**最后**回退，且 `/usr/local/lib` 已在 `ldconfig` 中，因此安装在那里很稳健。移动自定义前缀仍是不好的做法 —— 它会悄悄把绑定推给加载器 3。
- 加载器 2 在回退**之前**运行，且刻意不捕获自身失败：若设置了 `CYCLONEDDS_HOME` 但不含 `lib/libddsc.so`，`import cyclonedds` 会抛错而不是继续回退。不要在环境中留下陈旧值。只在上述 `pip install` 时导出它，并在孪生/控制器环境中 unset（或保持指向构建时使用的同一前缀）。

记录到验收记录中：

```bash
"$HOME/lsy/supermimic/.venv/bin/python" -V
"$HOME/lsy/supermimic/.venv/bin/pip" freeze | sort
gcc --version | head -1; cmake --version | head -1
```

`deployment` 包未安装到 venv —— 它从检出目录使用，因此 `import deployment` 仅在 `$HOME/lsy/supermimic` 为工作目录且第 2 节已复制源码时可用。在此之前导入会合理地失败并报 `ModuleNotFoundError: No module named 'deployment'`。因此 CRC 后端检查属于第 2 节，不在这里。

## 2. 部署代码

在开发机上，处于固定 commit，且**从仓库根目录**：

```bash
cd ~/Project/supermimic
git rev-parse --short HEAD          # 记录到验收记录
rsync -av --delete --relative --exclude='__pycache__' \
  deployment supermimic/rotations.py data/g1_description \
  checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  'mondo-g1-6514:~/lsy/supermimic/'
```

先用 `--dry-run --itemize-changes` 运行同一 rsync 命令，检查任何删除或仅存在于远端的改动后再传输。带引号的目标使用远程用户的主目录，而不是开发机的 `$HOME`。部署未提交的改动时，请记录基线 commit 以及包含必需未跟踪文件的补丁；仅 commit 哈希不能描述部署版本。

这就是全部运行时载荷：`deployment` 包、契约导入的单个训练模块、带网格的 MJCF（26 MB）以及 ONNX 策略（35 MB）。不要复制仓库或逐次实验目录副本；改为在验收记录中记录 commit 哈希。

**`--relative` 是必需的，不是装饰。** 当有多个源参数且目标带尾斜杠时，`rsync` 会把每个参数按其 basename *复制进*目标，并丢弃前导路径分量：

| 源参数 | 不带 `--relative` | 带 `--relative` |
| --- | --- | --- |
| `deployment` | `supermimic/deployment/` | 相同 |
| `supermimic/rotations.py` | `supermimic/rotations.py` | `supermimic/supermimic/rotations.py` |
| `data/g1_description` | `supermimic/g1_description/` | `supermimic/data/g1_description/` |
| `checkpoints/.../ckpt_020000.onnx` | `supermimic/ckpt_020000.onnx` | `supermimic/checkpoints/.../ckpt_020000.onnx` |

第二、三行就是会静默出问题的地方：`deployment/` 看起来正确，因为其 basename 已经匹配，于是复制看似成功，而 `supermimic.rotations` 和默认 MJCF 路径却都缺失。代码中每个默认路径都相对于仓库根 —— `deployment/simulation/sim2sim.py` 和 `deployment/robot/*.py` 将 MJCF 解析为 `parents[2]/data/g1_description/g1_29dof.xml`，`deployment/common/contract.py` 导入 `supermimic.rotations` —— 因此扁平化布局不可用。

`--delete` 只在被传输的目录内修剪（`deployment/`、`data/g1_description/`）。它绝不会触及 `~/lsy/supermimic/.venv` 或 `~/lsy/sdk2py`。

若之前的运行已创建了扁平化的副本，请在修正后的同步前删除它们 —— 否则它们会留在顶层，无用且令人困惑：

```bash
cd "$HOME/lsy/supermimic"
rm -rf g1_description rotations.py ckpt_020000.onnx
```

然后**从部署根目录**验证导入链，因为 `deployment` 从检出目录使用而非安装：

```bash
cd "$HOME/lsy/supermimic"
ls deployment/__init__.py supermimic/rotations.py data/g1_description/g1_29dof.xml
.venv/bin/python -c "import deployment.robot.lowstate as m; print(m.crc_backend())"
```

第一行通常是 `ModuleNotFoundError: No module named 'deployment'` 的解释：要么工作目录不是 `$HOME/lsy/supermimic`，要么上述 `rsync` 尚未运行。从 `~` 或 `build/` 目录运行该导入永远不会成功，也不需要安装该包。

第二行必须打印 `unitree_sdk2py`。`python` 表示未加载 SDK 的编译 CRC 库 —— 它正确但对 500 Hz 写入器来说太慢，控制器在 `--mode teleop` 中会警告。这发生在 `unitree_sdk2py` 缺失，或 `unitree_sdk2py/utils/lib/crc_aarch64.so` 在复制中丢失时（单纯 `rsync` 源码树会保留它）。

### 2.1 预检：触碰机器人之前的一条命令

到这里为止的一切只证明导入可解析。有两件事只在板上稍后才失败：**离屏 GL 后端**（首次渲染）和 **ONNX Runtime/策略**（首次推理）。`--check` 会实际执行两者，且不需要接口、domain 或 Redis，因此在 domain 未知前也安全：

```bash
cd "$HOME/lsy/supermimic"
export MUJOCO_GL=egl
.venv/bin/python -m deployment.twin --check \
  --mjcf data/g1_description/g1_29dof.xml \
  --gains deployment/config/g1_gains.json \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx
```

`--policy` 仅由 `--check` 检查；孪生本身从不加载策略。没有任何失败时退出码为 0。板上一个有代表性的失败：

```
[FAIL] render       RuntimeError: Offscreen rendering is unavailable ... no EGL device
NOT READY (1 failure(s)); 0 warning(s)
```

报告区分三种状态，只有 `FAIL` 阻止上机：

| 状态 | 含义 |
| --- | --- |
| `OK` | 检查已运行并通过 |
| `WARN` | 可用，但有已知限制（渲染跳过、CRC 回退到 Python） |
| `FAIL` | 无法工作；详情原样携带底层错误 |

检查项：平台与 `MUJOCO_GL`、MJCF 及其 `meshes/` STL 数量、策略文件、`numpy`/`torch`/`mujoco`/`PIL`/`onnxruntime`/`redis` 版本、通过 `contract.robot_parameters` 编译 MJCF（必须报告 29 个命名关节）、增益配置档（包括其可选的策略哈希固定）、显示模型构建（`nq`/`nv`/刚体数）、**一次真实离屏渲染**（含黑帧检查和 JPEG 编码）、`cyclonedds` 与 `unitree_sdk2py` 导入，以及 ONNX `H`/`K` 形状加一次实际推理（29 个有限动作值）。

孪生预检使用请求的显示分辨率（默认 960x540），显示模型的离屏帧缓冲会放大以适配。较小的探测可能成功而实时渲染器失败，因此不要仅用 320x240 检查就认证 960x540 部署。推理探测使用合成输入并报告首次调用延迟；它不认证实时参考处理、预热后的延迟、完整 20 ms 控制循环或真实机器人平衡。

它绝不创建 DDS participant、绝不打开 Redis、绝不构造发布者，因此即使机器人上电也是只读的。

`--check-no-render` 只跳过 GL 探测，适用于完全没有 GL 栈的机器（此时孪生还需 `--no-render`）。

若渲染失败，请按此列表逐项排查后再继续：

```bash
# 1. 是否存在 EGL 设备？
ls /dev/nvidia* /usr/lib/aarch64-linux-gnu/libEGL* 2>/dev/null
grep -c "" /proc/driver/nvidia/version 2>/dev/null || echo "no NVIDIA driver file"

# 2. 无头模式总能工作的回退：虚拟 X 服务器
sudo apt install -y xvfb libgl1-mesa-dri
xvfb-run -a -s "-screen 0 1280x720x24" \
  env MUJOCO_GL=glfw .venv/bin/python -m deployment.twin --check \
  --mjcf data/g1_description/g1_29dof.xml

# 3. 最后手段：用 --no-render 运行孪生，保留表格和 JSON
```

## 3. 板上的 Redis

启动另一个实例前，检查现有 Redis 进程、监听和服务归属。Ubuntu 20.04 的系统包是 `redis-server` 和 `redis-tools`；安装它们需要 sudo，并可能启动默认系统服务。未检查用户前不要停止已有的共享实例。

操作员选择了现有的系统服务，而不是第二个 tmux 实例。在 `/etc/redis/redis.conf` 中使用 `bind 0.0.0.0` 和 `protected-mode no`，然后用 sudo 启动 `redis-server.service`。不要在端口 6379 上启动另一个实例。

操作员 PC 可直接访问：

```bash
redis-cli -h 192.168.103.74 -p 6379 ping
```

该端口**没有认证**，且可从管理网访问。生产者需要显式的 `--allow-remote-redis` 标志，因此现有命令不会意外连接到远程 Redis。显式选择的全接口绑定也会在机器人接口上暴露 Redis；这不是认证。客户端命令仍在板载侧连接 loopback，或在 PC 上连接管理地址。

`deployment/streaming/protocol.py` 中的共享客户端显式请求 `protocol=2`。Redis 5 不实现较新 Python 客户端默认可能使用的 RESP3 `HELLO` 握手。仅 `redis-cli ping` 成功不能证明 Python 客户端可用；也请从部署根目录验证：

```bash
.venv/bin/python -c 'from deployment.streaming.protocol import connect_redis; client = connect_redis(); print(client.ping()); client.close()'
```

远程客户端使用 `socket_timeout=None` 和 `socket_connect_timeout=None`；loopback 客户端保留 100 ms 限制。重启 PC 生产者以应用此改动；其命令行不变，板载 Redis/影子无需重启。没有应用层 socket 截止意味着网络丢失可能阻塞生产者、延迟 Pico 按键处理并卡住清理。操作系统级连接错误仍可能发生。控制器心跳独立于 socket 截止；当前实时参考/锁语义见下文。此更新晚于第 15 节的历史版本记录；后续部署记录必须单独固定更新后的源码。

为操作员管理的实例使用命名的 tmux 会话。这些会话不是开机服务：Orin 重启后 Redis 和孪生必须重新检查并启动。不要自动重启遥操作控制器。

## 4. 跨主机时间（无需时钟同步）

生产者和控制器不共享墙钟，也不假定共享。

- **参考年龄诊断。** `LiveReferenceReceiver` 以会话首个数据包为锚：`offset = local_time - packet.sent_at`。它在该时钟域内报告年龄和延迟，但不会因这些值停止、拒绝或关闭会话。实时路径中没有来源年龄、最大样本间隔、有界欠载保持或最大参考延迟限制。
- **控制器心跳。** `LivePublisher.read_status` 只要求控制器的 `updated_at` 在本地单调时间推进时*前进*。绝对值从不比较。

偏移作为 `clock_offset_seconds` 报告在 Redis 状态和孪生页面上。它每会话重新锚定一次，绝不逐包。数据包身份、已关闭会话的重放拒绝、时间戳排序和有限值校验仍然保留；新会话不会仅因时间戳旧而被拒绝。

### 无过期租约的实时所有权

操作员要求移除三秒租约。实时控制器和生产者锁现在使用**不带 EX/PX** 的 `SET ... NX`，且从不续约。所有者身份仍会校验，正常关闭只删除匹配所有者的锁。实时参考数据包也没有 TTL。CSV 模式不变。生产者等待就绪/启动 ACK 时没有经过时间截止；Ctrl-C 或其取消回调可在 Redis 操作之间结束等待。

若进程崩溃，其 owner 键可能保留并阻止后续启动。确认旧进程已消失并检查 owner 值后，只删除被遗弃的 `CHANNEL:controller` 或 `CHANNEL:publisher` 键。不要自动抢占锁或清空数据库。运行中的现有进程保持旧行为，直到用更新后的源码重启。

参考缺失会无限期保持上一个完整窗口，同时反馈推理继续。长间隔数据可从可用缓冲行恢复；不会合成重放缺失行。旧数据不会因年龄被自动拒绝。这些改动不改善时序，也不验证机器人安全。独立的控制器心跳检查/状态 TTL 仍为两秒。孪生的一秒预览进度指示/隐藏仅用于显示，不是控制器参考限制。机器人诊断及准备/重入时长不变。范围化的实时运行时在第 17 节延续期间部署；此前的板载哈希不能描述这个无租约/无参考截止的版本。

## 5. 确定 DDS domain

原厂控制器的 domain 不通过任何 SDK API 暴露。请探测：

```bash
cd "$HOME/lsy/supermimic"
.venv/bin/python -m deployment.domain_probe --interface eth1 --domains 0-32
```

每个候选都在独立子进程中运行，因为 `ChannelFactory` 会缓存其 participant：同一进程中的第二次 `ChannelFactoryInitialize` 会静默保留第一个 domain，使后续每个候选都成为假阳性。命中需要合理的流速率、零 CRC 失败和严格递增的采样 tick。探测器会在采样序列中抑制连续相同的 tick；它不能证明每条接收消息都有唯一 tick。

在机器人上电且原厂控制器运行时被动交叉验证：

```bash
sudo tcpdump -i eth1 -n -c 50 'udp and net 239.255.0.0/24'
```

CycloneDDS 使用多播组 `239.255.0.(domain+1)` 和发现端口 `7400 + 250*domain`。仅单播配置不会出现在这里；请回退到主动探测，或读取厂商控制器自身的配置。

用 30 s 孪生运行确认胜出者（CRC 失败数保持零、`tick` 递增、`mode_machine` 稳定），然后孪生和控制器使用相同值。两个进程都必须 unset `CYCLONEDDS_URI`；否则它们拒绝启动。

## 6. 只读孪生

```bash
cd "$HOME/lsy/supermimic"
export MUJOCO_GL=egl
.venv/bin/python -m deployment.twin \
  --interface eth1 --domain YOUR_VERIFIED_DOMAIN \
  --mjcf data/g1_description/g1_29dof.xml \
  --gains deployment/config/g1_gains.json \
  --show-command --channel supermimic:pico \
  --redis-host 127.0.0.1 --redis-port 6379 \
  --http-host 192.168.103.74 --http-port 8080 --render-fps 15
```

打开 `http://192.168.103.74:8080/`。若 EGL 不可用，孪生会打印精确错误；请在 `xvfb-run -a -s "-screen 0 1280x720x24" env MUJOCO_GL=glfw` 下运行，或使用 `--no-render` 只保留表格和 JSON。

`--visual-hands` 默认 `revo2`，绘制 BrainCo Revo2 手部而不是模压橡胶手。手部是加入手腕刚体的纯视觉几何：孪生从不步进物理，模型质量、自由度和关节不变，因此 `--mjcf` 和 `--gains` 仍使用原厂 `g1_29dof.xml`。若未部署 `data/g1_description/g1_29dof_revo2_hands.xml`，孪生会打印警告并绘制橡胶手；见 [REVO2_HANDS.md](REVO2_HANDS.md)。

页面显示：

- **实心机体**：实测关节角和 IMU 朝向。MuJoCo 只运行 `mj_forward`；从不调用 `mj_step`，`qvel` 和 `qfrc_applied` 保持为零，因此画面无法影响机器人。
- **蓝色幽灵**：最新的缓冲 Pico 位姿（重叠参考块的最后一行），XY 锚定到实测机体，并在可用时按控制器的固定偏航偏移旋转（`reference.yaw_alignment_source`）。这是输入预览，不是控制器的延迟播放游标，也不是策略推理或起始位姿被接受的证据。
- **橙色幽灵**：从 `rt/lowcmd` 读回的目标（订阅，绝不发布）。
- **关节表格**：实测 / 参考 / 指令 / 速度 / 跟踪误差。
- **诊断**：位置超限、预测 PD 力矩比、速度比、电机温度、`motorstate`、相对参考的倾斜、状态年龄、推理时间、丢弃 tick、HOLD 时长、CRC 失败、tick 异常。

预览在控制器/会话内对数据包序列号去重；重读同一 Redis 键不会刷新其进度年龄或消息计数。停止、参考缺失/非法以及一秒内未观察到来源推进都会隐藏蓝色幽灵并清空表格的参考列。`reference.preview_state` 报告 `waiting`、`live`、`stale`、`stopped`、`unavailable` 或 `invalid`；`reference.selection` 为 `newest_buffered_pose`。页面将该年龄标记为**预览进度年龄**，本地测量自上次接受的来源更新。它不是跨主机的绝对采集年龄：新启动的孪生可能短暂显示一条旧的首次数据包。请使用控制器新鲜度诊断来认证实际参考流，而不只是预览。

这些预览修复和 PC 生产者诊断晚于第 15 节的历史板载验收。同步当前源码并重启只读孪生以启用更新后的页面；旧版本产物不覆盖它们。

`rt/lowstate` 无法观测的量会被标注：世界 XY 和高度固定（`--root-height`，默认 0.78 m），IMU 是**躯干** IMU 直接用作策略基座（`torso_as_pelvis`），不是重建的骨盆。

此服务器上**没有控制路由**。未知路径返回 404。

`--no-render` 在无 GL 上下文时保持关节表格和 JSON 可用。`--seconds N` 限定运行时长；`--metrics FILE` 将最终状态写成 JSON。未收到任何 CRC 有效状态的运行以退出码 3 退出并打印 `NO DATA`，而不是把初始化的零当作测量值展示。

## 7. 操作员 PC：Pico 参考生产者

```bash
cd /home/sia_luo/Project/supermimic
export LD_LIBRARY_PATH="$PWD/XRoboToolkit-PC-Service-Pybind/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
.venv/bin/python -m deployment.teleop_pico \
  --wbc-root "$HOME/Project/WholeBodyControl-PolicyTraining" \
  --human-height <measured height in metres> --channel supermimic:pico \
  --redis-host 192.168.103.74 --redis-port 6379 --allow-remote-redis \
  --run
```

SDK 时间戳校验保持开启；面对真实机器人不要使用 `--ignore-sdk-timestamps`。右控制器 **A** 武装/暂停，左 **X** 退出。孪生的幽灵应跟随操作者的动作。

## 8. 控制器：先影子，再遥操作

Python 控制器接受 legacy99 模型以及位于 `checkpoints/1105_aligned_bones_seed/policy_paper93.onnx` 的元数据声明的独立 paper93 模型。先运行纯离线检查（它不创建 DDS participant、Redis 连接或指令发布者）：

```bash
.venv/bin/python -m deployment.teleop_g1 --check --check-no-render \
  --policy checkpoints/1105_aligned_bones_seed/policy_paper93.onnx \
  --mjcf data/g1_description/g1_29dof.xml \
  --gains deployment/config/g1_gains.json
```

然后在考虑影子模式之前，执行 sim2sim 文档中描述的无传输站立诊断。不要默认替换既有的 legacy 模型路径、跳过武装/准备，或把成功的 schema/预检检查解释为硬件安全认证。paper93 产物是独立的，不是 schema-v1 原生部署 bundle。

### 影子（默认，不发布任何内容）

```bash
cd "$HOME/lsy/supermimic"
.venv/bin/python -m deployment.teleop_g1 \
  --mode shadow --interface eth1 --domain YOUR_VERIFIED_DOMAIN \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --mjcf data/g1_description/g1_29dof.xml \
  --gains deployment/config/g1_gains.json \
  --channel supermimic:pico --redis-host 127.0.0.1 \
  --metrics /path/to/run/shadow.json
```

`--mode shadow` 会计算观测、目标、策略动作和用于记录的目标，但 `build_publish_target` 返回 sink 而不是指令邮箱，且不存在 `rt/lowcmd` 发布者。在孪生页面确认 `controller.mode = shadow`。现有的厂商控制器仍可能发布 `rt/lowcmd`，因此指令列不必为空，仅凭 topic 流量无法确定此影子进程是否发布。其指标必须报告 `writer = null` 和 `owner = {"mode": "shadow", "published": false}`。

没有 Pico 时，`PREPARING` 将实测关节插值到**固定**站立目标，随后 `STAND_HOLD` 无限期保持该目标。两个阶段都不执行策略输出（丢弃的启动预热是另一回事）。只有在检查实测关节误差、速度、机体朝向和物理支撑后，才在**控制器终端输入 s 并回车**。在 `STAND_HOLD` 之前发出的确认会被忽略，不排队。默认零混合时，s 重置策略状态并直接交接；配置的正混合值会插入 `POLICY_BLEND`。一个有效策略周期会将 `STANDING/input_ready=true` 并打开 Pico 输入。s 和该阶段都不是稳定性结论。没有终端就没有隐式确认。影子模式下所有目标都被丢弃；真实机器人不会跟随固定斜坡，也不证明平衡。确认前 `policy_steps=0`；之后无输入站立策略步数增加。`--seconds` 即使无输入也会限定控制器时长。对于无人值守的**仅影子**烟雾测试，也请使用外部 SIGINT 时限并验证指标/租约释放。绝不要对实时遥操作使用 kill 超时。先启动控制器再启动生产者。

### 遥操作

```bash
.venv/bin/python -m deployment.teleop_g1 \
  --mode teleop --interface eth1 --domain YOUR_VERIFIED_DOMAIN \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --gains deployment/config/g1_gains.json \
  --channel supermimic:pico --redis-host 127.0.0.1 \
  --record /path/to/run/session.npz --metrics /path/to/run/session.json
```

以 `--mode teleop` 启动**就是**获取控制所有权并使能电机的授权；没有 ARM 或 PLAY 提示。启动序列为：

1. 等待一个 CRC 有效的 `rt/lowstate` 帧（10 s 预算）。规范 SDK2 IMU 成员是 `imu_state`；解码器的旧驼峰别名仅为绑定迁移而存在，提供相同的躯干四元数/陀螺仪语义。在请求所有权或获取 Redis 租约之前，运行十个丢弃的完整站立策略 tick（观测、历史、目标与 ONNX）。这会预热惰性 torch 内核以及 ORT；仅 ONNX 预检不够。预热期间不存在发布者或电机写入器。之后读取实测状态。
2. `MotionSwitcherClient`：`SetTimeout(3.0)`、`Init()`、`CheckMode()`。若有原厂控制器活动，则释放它并重新检查 `CheckMode()`；任一步失败都会报错中止。释放不是事务性的：成功释放后的错误不会自动恢复厂商模式。
3. 创建 `rt/lowcmd` 发布者并启动 500 Hz 写入器，初始保持实测位姿。
4. 在 `preparation_seconds`（默认 3 s）内，每个 20 ms 指令由**最新实测 q** 和固定 `standing_joint_position` 构成：`q_cmd=(1-s)*q_measured+s*q_stand`，线性 `s=clamp(successful_control_time/duration,0,1)`。这刻意不是冻结起点的 smoothstep 轨迹。状态缺失无法推进它，且没有策略输出进入此指令路径。
5. 在 `STAND_HOLD` 保持固定目标，没有基于时间的自动释放。验证实际支撑和实测位姿，然后输入 **s + 回车**。状态包含 `startup.standing_max_joint_error_radians` 和 `startup.measured_max_velocity_radians_per_second`；这些为操作员提供信息。该键确认交接意图；它不宣告站立、接触、平衡或稳定。
6. 重置历史和上一动作，然后运行静止站立参考（0.8 m 根高度、初始实测航向的竖直朝向、固定站立关节、零速度）。默认 `policy_blend_seconds=0` 使 s 在下一个有效周期直接接管策略。配置非零值时会启用可选五次 `POLICY_BLEND`；推理失败或状态缺失会暂停该可选混合。只有策略就绪才进入 `STANDING` 并接受 Pico 输入；两条路径都不能确立物理稳定性。
7. 首个 Pico 会话**不**要求参考关节匹配悬空实测位姿；它会重置策略历史，并在 `preparation_seconds` 内从最后站立目标混合到实时策略输出。后续重入保留配置的关节误差检查并使用 `reentry_seconds`。

这复用了 sim2sim 的默认站立目标，而不是其会话重置：仿真可以将 qpos 重置到参考；真实机器人绝不传送实测状态。站立就绪仅是软件时序/推理就绪。现场操作员必须在 s 确认和 Pico A 之前验证物理支撑、接触和平衡。

操作员仍掌握硬件急停。软件不能替代它。Redis 连接和 channel 租约获取发生在所有权请求之后，因此运行遥操作前请检查二者，并确保其他控制器已由其所有者停止。仅仅启动遥操作就授权向站立移动、固定位姿保持（在 s 确认之前），以及 s 之后的站立策略指令 —— 全部在首次按 Pico A 之前。固定位姿插值减少目标不连续；它不能确立位姿、增益或策略是安全的。

用 `q` 加回车，或 Ctrl-C 停止。写入器最多 `shutdown_seconds` 发送有界阻尼（`kp = 0`、`q = 0`、`kd = min(damping_kd, torque_limit / max(0.01, |dq|))`），仅使用新鲜有限反馈，然后停止发布。退出不会恢复原始厂商控制模式。Pico A 暂停参考；它不是急停，仅退出生产者也不会停止机器人控制器。

有序关闭时，重复 Ctrl-C 会延迟到清理完成。写入器必须完成进行中的发布和有界阻尼，然后在关闭 DDS 发布者**之前**被 join；在此之前状态订阅者保持可用。超时 join 会保留线程句柄并让控制器再次等待，而不是销毁仍在使用的资源。若 SDK 写入永不返回，软件关闭可能无限等待：不要依赖更多 Ctrl-C 作为急停。请使用现场硬件流程。写入器发布/阻尼异常和显式 SDK false 返回会保留在 `writer.error` 中并上报，不会被成功结论掩盖。设置阶段的主路径故障使用相同的依赖顺序清理，录制/保存受 SIGINT 屏蔽。每条保留的控制行在同一周期内通过有界回调与其实测快照、策略输入/动作和最终发布目标一起输出；不会稍后从独立采样的流重新构造。录制仍可能在其配置上限处截断，它是用于诊断的证据，不是稳定性证明。

## 9. 暂停与恢复

按右 **A** 结束生产者的会话。控制器随后进入 **HOLD**，即*保持上一动作*：

- 当前参考窗口冻结；参考游标不前进。
- 50 Hz 策略在该冻结窗口和实测状态上继续运行，500 Hz 写入器继续发布。因此策略仍能看到基座角速度和重力方向，这正是它获得原地踝/髋反馈的原因，而冻结目标的刚性 PD 保持不具备这一点。
- HOLD **没有时间限制**，也没有自动退出。只有操作员再次按 **A**（新会话，见下文）或用 `q`/Ctrl-C 停止程序时才结束。
- 若 DDS 状态流消失，写入器会继续发布最后有效目标，且不从过期反馈合成任何内容。孪生页面显示 `NO DATA` 和状态年龄。不会自动停止。

恢复会创建新会话。控制器首先将新参考的首帧与实测位姿比较：

- 任何关节超过 `maximum_start_position_error` 都会拒绝恢复。机器人保持在上一参考的 HOLD 并继续反馈推理，违规关节和距离会出现在孪生页面的 `rejected_reentry` 和 Redis 状态中。
- 否则目标在 `reentry_seconds` 内从最后发布目标五次混合到实时策略输出。观测历史重置，上一动作从实际执行的目标初始化。

偏航对齐偏移在首个会话计算一次，绝不重算，因此暂停或恢复不会悄悄旋转策略输入。

## 10. 诊断仅用于显示

`deployment/robot/safety.py` 是纯测量模块。它返回一个结构，包含逐关节位置超限、预测 PD 力矩比 `(kp*(q_target - q) - kd*dq) / torque_limit`、速度比、电机温度、`motorstate`、相对参考的倾斜、状态年龄、推理时间和跟踪误差。

其中任何内容都不会改变目标、结束阶段、停止发布或发送阻尼。只有四件事推动状态机：启动、建立参考会话、操作员输入和退出。如何解释异常值是操作员的决定。

## 11. 指令路径

```
action = ONNX(observation_history, goal)
target = default_joint_position + policy_action_scale * action
LowCmd_.motor_cmd[i].q = target
```

`policy_action_scale` 是训练/导出的逐关节缩放。SONIC 风格的硬件 PD 配置档另行提供 `kp`/`kd` 和硬件力矩限位；不得将 SONIC 的动作缩放代入本策略方程。

这是稳态路径。固定位姿准备使用 `(1-s)*measured_q_current + s*standing_target`，每周期使用新鲜实测 q。默认站立交接在本地 s 确认后直接进行；非零 `policy_blend_seconds` 可选使用 `origin + smooth_fraction*(policy_target-origin)`。固定位姿准备/保持期间不运行推理，但在可选策略混合期间继续运行。不添加位置钳制、变化率限制或 `[-1,1]` 裁剪。`motor_cmd[0..28]` 设置 `mode = 1`、`dq = 0`、`tau = 0`，`kp`/`kd` 来自增益，槽位 29..34 保持 `mode = 0`，因此手部电机绝不会被指令。`mode_pr = 0`，`mode_machine` 复制实测值。

对"精确发布所计算内容"的唯一刻意例外：若策略返回非有限动作，该 tick 无法产生有意义的目标，因此被丢弃，继续发布上一目标，并计数丢弃。阶段不变。

## 12. 增益与阈值配置档

`deployment/config/g1_gains.json` 只提供数值：

- `kp`、`kd`、`torque_limit`、`velocity_limit`、`position_lower`、`position_upper` 是硬件 PD/限位值（所选配置档可能使用 SONIC 推导的 PD）。`policy_action_scale` 和 `default_joint_position` 仍是来自 `contract.robot_parameters(mjcf)` 的独立训练/导出策略契约。
- `damping_kd`：仅由操作员停止路径使用。
- 诊断阈值：`maximum_temperature`、`maximum_tilt_error`、`state_timeout_ms`、`inference_timeout_ms`。
- 时序：`preparation_seconds`、`reentry_seconds`、`shutdown_seconds`、`maximum_start_position_error`。
- 固定站立：`standing_joint_position` 默认为训练关节位姿，校验为配置关节范围内的 29 个有限值。可在配置档中为已验证位姿显式设置。`preparation_mode` 默认为实测 q 线性准备。`policy_blend_seconds` 默认零，以便在手动 s 确认后直接接管；正值选择启用混合。
- `imu_frame` 必须为 `torso_as_pelvis`；其他值拒绝启动。
- `policy_sha256` 可选地固定精确 ONNX 文件，启动时校验。

准备和重入时序控制显式过渡混合，而非稳态策略输出。关节向量覆盖接受标量（广播到 29 个关节）或显式 29 值数组。

## 13. 上机阶梯

每一步都记录；失败后不要继续。命令见各步骤引用的章节。

0. **离线就绪**（2.1）。`deployment.twin --check` 必须报告 `READY`，或仅因你自觉接受的已知原因报告 `NOT READY`。若此处的渲染或 ONNX 检查失败，后续任何步骤都无法成功。
1. **环境与 domain。** 记录版本、`crc_backend`、探测输出和 tcpdump 交叉验证。启动孪生；手动移动一条手臂并确认关节和机体跟随、CRC 失败保持零、诊断正常渲染。
2. **参考路径。** 启动生产者。蓝色幽灵应跟随操作者。在数分钟内记录 `clock_offset_seconds`、`reference_delay_seconds` 和帧年龄；偏移必须保持稳定，年龄必须有界。
3. **影子推理。** 观察目标和诊断；确认推理时间在 20 ms 预算内，且此进程没有指令发布者或写入器（厂商 `rt/lowcmd` 流量可能仍存在）。在此演练一次暂停/恢复，检查 HOLD 和重入行为。
4. **遥操作，低动态。** 首段：站立，然后缓慢抬臂或缓慢转腰。包含一次刻意的暂停/恢复。记录 commit、SDK/OS 版本、domain、片段、观察到的诊断和任何异常。将 `.npz` 录制、指标 JSON 和截图保存在板上运行目录下，而不是仓库中。

## 14. 边界

- 孪生和通过的影子运行都不是策略能在真实机器人上保持平衡的证据。只有受监督、有记录、低动态的片段才算数。
- 参考新鲜度检查使用实测时间戳。不要复用仅用于仿真的 `--ignore-sdk-timestamps` 旁路。
- 这里任何内容都不会启动 XRoboToolkit PC Service、更改网络接口或修改原厂控制器配置。
- Redis 没有认证。操作员在 2026-10-29 明确选择了绑定 `0.0.0.0` 且 `protected-mode no` 的系统 Redis。客户端地址仍为板载 `127.0.0.1` 和 PC 上 `192.168.103.74`；`0.0.0.0` 是服务器绑定地址，不是客户端目标。远程客户端需要显式选择。

## 15. 部署检查点：2026-10-28，重启后板载验收通过

**这不是已完成的遥操作验收。** 板上操作最初在一次意外重启以及另一个启用执行器的 `revo2/sonic` 任务出现后暂停。随后恢复并完成了只读孪生和无输入影子验收。本项目的遥操作控制器未启动。不要与另一个机器人控制任务同时启动它，也不要未经其所有者批准停止该任务。

操作员再次为机器人上电后，SSH 访问恢复。运行时与本地树做了校验和比较；只有本文档需要同步。专用 Redis 和只读孪生已在命名 tmux 会话中恢复，重启后的离线/DDS/渲染/无输入影子验收通过。未发起遥操作或运动所有权请求，现有相机服务未受影响。本次检查中未发现 `revo2/sonic` 执行器进程；该观察不保证以后没有其他控制器可以启动。

**剩余操作员关卡：** 在此 agent 执行环境中，PC 直连访问不稳定。原生 `curl` 主页返回 HTTP 200，`redis-cli` 返回 PONG，但 Python TCP 连接返回 `Network is unreachable`，后来的 curl JSON/MJPEG 检查也无法连接。SSH 和板上本地检查继续工作。未应用任何网络改动或旁路。在执行 Pico 或遥操作之前，实际操作员 shell 必须通过下方 Python Redis 检查并完成真实输入影子。不要将板载验收等同于已接受的端到端 Pico 链路。

### 版本与记录

- SSH 目标：`mondo-g1-6514`，用户 `unitree`。
- 运行时：`/home/unitree/lsy/supermimic`；复用了现有 venv/SDK。
- 基线 commit：`7644cae561f236903f0e74e471b298eab5c55a8b`，加上未提交的部署改动。未创建 commit。
- 策略 SHA256：`6e50c20f94829364416a60be423a363886c6e06d9e8ab32582fe402322e9a05e`。
- 板载记录：`/home/unitree/lsy/supermimic-acceptance-20261028`。包括 `assets.sha256`、`pip-freeze.txt`、`environment.txt`、`preflight-full-resolution.log`、`inference.json`、`domain-probe.log`、`twin-rendered-40s.json`、`readonly-acceptance-resumed.log`、`readonly-acceptance.json`、`shadow-no-input.json`、`shadow-no-input.log`、`twin-measured.jpg`，以及诊断/失败尝试日志。
- 恢复验收 JSON、影子指标/日志和 JPEG 的本地副本位于 `.cache/deployment/` 下。在板载记录可访问且完整之前保留这些结果；它们不是重复的运行时源码树。
- 最终版本产物使用 `final-deployment.patch`、`final-runtime-manifest.sha256`、`final-version.json` 和 `base-commit.txt`。单个补丁包含受跟踪的部署修改以及必需的未跟踪预检源码/测试；无关的 `MODEL_ARCHITECTURE.md` 被排除。它通过在临时目录中应用到基线 commit 文件内容并比较每个结果改动文件与工作树来检查。临时重建文件已删除，部署文件已做校验和比较。这些记录取代三个中间 `orin-runtime-*.patch` 文件。
- 本地哈希已对照恢复后的指标复查：MJCF `a9922c0d522d0a3feb23699d32d3e92ce5e831c0bfb917f985cb8a9d21518737`；增益 `f8a55437d66505a2be8bc6ccbd068ee1308aa1ffd593e96a7f0db3a5b777fd9b`。

### 重启前的历史结果

- Python 3.10.20、MuJoCo 3.17.0、ONNX Runtime 1.23.2、CycloneDDS Python 0.10.2、原生 Unitree CRC。全分辨率 EGL 预检：960x540 下 `READY; 0 warning(s)`，增益有效，策略 `H=10`、`K=10`，实际推理输出有限。
- 仅 CPU 推理，合成输入，20 次预热和 200 次样本：中位数 3.848 ms、p95 4.026 ms、最大 4.153 ms；超过 20 ms 的样本为零。这不是完整的实时控制循环或平衡测试。
- 探测 domain 0-32：只有 `eth1` 上的 domain 0 匹配，`mode_machine=5`。被动 tcpdump 交叉验证未完成，因为无抓包权限；未以任何权限或网络设置更改来绕过。
- 渲染 40 秒孪生：接受 11,250 个状态；CRC 失败、非法值、非 PR 帧、tick 倒退/重置或机器模式变化均为零。最终状态年龄约 17.8 ms，渲染率约 13.7 FPS。板上 HTTP 和开发机的 HTTP 主页检查后来都返回 200。MJPEG 端点解码未完成。
- **操作员批准的例外：** 该孪生运行中出现了 520 个重复 tick。另一次 10 秒只读诊断看到 368 对相同 tick，CRC 均不同，无 CRC 失败或倒退 tick。操作员明确接受了本部署软件验收中的重复 tick。这不是每条消息 tick 唯一或已确认固件语义的证据；零倒退/重置和新鲜有效状态要求保持不变。
- Redis 5.0.7 由操作员安装。专用实例只绑定 `127.0.0.1` 和 `192.168.103.74`，禁用持久化。板上 CLI PING 通过；操作员确认 PC 侧直接 PONG。随后 Python 客户端校验在 RESP3 `HELLO` 上失败，暴露出 CLI PING 未覆盖的独立兼容性问题。

### 恢复的只读验收：UTC 07:45 通过

有界验收命令于 2026-10-28 07:45:12 UTC 成功完成。保留的辅助程序和 JSON 记录确立：

- 启动影子前，板上 Python Redis PING 通过。操作员随后在开发机上的 `connect_redis('192.168.103.74', allow_remote=True)` PING 也返回 `True`。先前的 RESP3 失败被这些成功的 Python 客户端检查取代。这是历史 PC 检查，不是当前端到端保证；见上文重启后的连通性限制。
- 板上 HTTP 主页和 `/status.json` 通过。`/stream.mjpg` 的实际帧解码为 960x540，平均亮度 95.61。保存的 JPEG 包含实测机器人，不是黑帧。这不能验证视觉关节对应或当前 PC 侧 MJPEG 连接。
- 在约 30 秒样本期间，孪生接受状态计数增长 19,682；全部 29 个实测关节为有限值。最大采样状态年龄 28.52 ms（阈值 100 ms），最终年龄 3.86 ms，最终渲染率 13.73 FPS。渲染可用，但该样本未达到持续 15 FPS。
- CRC 失败、非法值、非 PR 帧、tick 倒退/重置和机器模式变化保持为零；`mode_machine=5`，原生 Unitree CRC。重复 tick 仍是操作员明确批准的例外，不是零异常结果。
- 影子使用隔离 channel `supermimic:orin-preflight-20261028`，26 个心跳样本且时间戳推进。它保持 `WAITING`，接受 19,664 个状态，记录零会话、零策略步和零控制步。
- SIGINT 产生退出码 0、最终阶段 `STOPPED`、`writer=null`、`owner={"mode":"shadow","published":false}` 并释放控制器租约。拆除期间记录了尾部 SDK `[Reader] take sample error`；它未阻止指标输出、正常退出或租约释放。

这只通过无输入启动/传输/渲染/退出检查。真实 Pico 输入、在线策略时序、HOLD/重入、平衡和电机控制仍未测试。

本次延续期间重新运行了本地针对性回归：预检、孪生、控制器、参考流、lowstate 和 domain 探测测试共 **144 通过，1 跳过**。跳过的原生 CRC 测试需要 `unitree_sdk2py`，本地测试解释器没有；原生 CRC 已在板上单独验证。早先本地 Pico `--check` 找到所需模块规格和 WBC 资源，但未初始化 SDK 或测试真实 Pico 数据。

### 重启后的最终板载检查与保留服务

- `final-preflight.log`：`READY; 0 warning(s)`，完整 960x540 EGL/JPEG、原生 CRC、增益有效、实际 ONNX 推理有限（`H=10`、`K=10`，首次推理 5.23 ms）。这不是持续实时循环基准。
- `final-domain.log`：`eth1`，domain 0，3 秒内接受 2,361 个状态，零 CRC 失败，`mode_machine=5` 稳定。早先完整的 0-32 扫描只找到 domain 0；本次启动重新检查了该候选。
- `final-readonly-acceptance.json`：有界 35 秒样本；孪生接受计数增加 15,686，最大采样年龄 35.23 ms，最终年龄 4.09 ms，29 个有限实测关节，CRC/非法/非 PR/倒退/重置/模式变化计数均为零。在已批准的例外下重复 tick 增加 744。
- 最终孪生渲染率 13.48 FPS，不是持续 15 FPS。板上本机主页、JSON 和 MJPEG 通过；`final-twin-measured.jpg` 解码为 960x540，平均亮度 95.71。仍需人工检查关节对应。
- `final-shadow.json` / `final-shadow.log`：隔离 channel `supermimic:orin-final-20261028`，30 个严格推进的心跳样本，21,569 个接受状态，`WAITING`，零策略/控制步和会话。SIGINT 退出 0，最终 `STOPPED`，`writer=null`，无所有权/发布，控制器租约已释放。未向正式 channel 发送合成参考，其 reference/controller 键在启动时不存在。
- Redis 5.0.7 保留在 `supermimic-redis`，仅绑定 `127.0.0.1` 和 `192.168.103.74:6379`，`save=""`、`appendonly=no`；板上 Python PING 通过。只读孪生保留在 `supermimic-twin`，仅监听 `192.168.103.74:8080`。日志为 `final-redis.log` 和 `final-twin.log`；`final-services.json` 记录精确命令。`final-twin-exit.json` 将在运行中的孪生退出时写入，不会提前。
- `final-environment.json` 和 `final-pip-freeze.txt` 记录当前依赖和原生 DDS 库前缀。未重装任何环境。
- 检查进程引用后，删除了板上 `orin_diagnose_state.py` 和 `orin_accept_readonly.py`，以及本地 `.cache/deployment/orin_accept_readonly.py`。验收日志/JSON/JPEG 保留；NAS 未使用或修改。最终清理和版本记录单独标识已删除的中间补丁。

板载部署/整理范围与剩余手工 PC Python 连通性、实时 Pico、HOLD/重入和低动态电机验收关卡是分开的。服务不是开机服务：再次重启后，请检查并恢复 Redis/孪生，而不是假定它们仍存活。重启后绝不要自动启动遥操作。

## 16. 操作员交接：已验证参数与手动关卡

**当前启动修订版：** 实测 q 线性准备 -> `STAND_HOLD` 等待本地 **s + 回车** -> 直接站立策略接管 -> `STANDING/input_ready`，两种模式相同。配置正策略混合值会插入 `POLICY_BLEND`，但默认值为零。此修订版晚于第 15/17 节的板载测试。`STANDING/input_ready` 和 s 是软件/操作员关卡，不是实测平衡或稳定性确认。首会话悬空位姿匹配已移除；后续重入检查保留。操作员后来要求的改动完全移除了实时过期租约和参考时间限制（第 4 节）。`--max-gap`、`--stale-timeout` 和生产者 `--timeout`，以及板载 `--reference-timeout`、`--hold-timeout`、`--max-reference-delay` 均已移除；不要从早期命令行复制它们。心跳保持独立。Redis socket 仅对显式远程主机保持无超时。长网络等待仍可能卡住生产者；不承诺 50 Hz 输入或机器人稳定性。第 15 节中历史性的无输入零策略步记录只描述旧启动实现。

以下命令使用已验证的 domain 和路径。它们经过 CLI 检查，但**未作为实时 Pico 或遥操作运行执行**。在阶段 B 之前完成操作员 PC 检查和阶段 A。保留的孪生在 `http://192.168.103.74:8080/`；当前板上本机访问通过，而稳定的操作员 PC 访问仍需确认。下方命令不会为你启动 XRoboToolkit PC Service。

### 检查保留的只读服务

在开发机上：

```bash
ssh mondo-g1-6514
```

然后在板上：

```bash
cd /home/unitree/lsy/supermimic
tmux list-sessions
ss -ltnp
tmux capture-pane -pt supermimic-redis -S -100
tmux capture-pane -pt supermimic-twin -S -100
.venv/bin/python -c 'from deployment.streaming.protocol import connect_redis; client = connect_redis(); print(client.ping()); client.close()'
```

这些项目自有的会话在最终板载验收时正在运行；重启后或使用前请重新检查。发送按键前先检查会话。要只停止已识别的项目自有孪生，使用 `tmux send-keys -t supermimic-twin C-c`。只有在所有使用它的生产者、控制器和孪生都已停止且没有其他应用依赖时，才用 `tmux send-keys -t supermimic-redis C-c` 停止专用 Redis。不要使用宽泛的 `pkill`、清空 Redis 或停止其他控制器。

在**实际的 Pico 操作员终端**中，启动任一阶段前验证 Python 客户端连通性，而不仅是 redis-cli：

```bash
cd /home/sia_luo/Project/supermimic
.venv/bin/python -c 'from deployment.streaming.protocol import connect_redis; client = connect_redis("192.168.103.74", allow_remote=True); assert client.ping(); client.close(); print("Python Redis PING OK")'
```

若此项失败或孪生页面无法可靠访问，请停止并解决管理网/终端访问问题。不要仅仅因为 SSH 或板上本机 Redis 可用就启动遥操作。

### 阶段 A：真实 Pico 配影子，无电机指令

首先，在板上前台终端；保持该 shell 打开以明确其输出目录：

```bash
cd /home/unitree/lsy/supermimic
unset CYCLONEDDS_URI
ACCEPTANCE_DIRECTORY=/home/unitree/lsy/supermimic-acceptance-20261028
test -d "$ACCEPTANCE_DIRECTORY" || exit 1
SHADOW_DIRECTORY="$(mktemp -d "$ACCEPTANCE_DIRECTORY/pico-shadow-XXXXXXXX")" || exit 1
printf 'Shadow output: %s\n' "$SHADOW_DIRECTORY"
.venv/bin/python -m deployment.teleop_g1 \
  --mode shadow --interface eth1 --domain 0 \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --mjcf data/g1_description/g1_29dof.xml \
  --gains deployment/config/g1_gains.json \
  --channel supermimic:pico --redis-host 127.0.0.1 --redis-port 6379 \
  --metrics "$SHADOW_DIRECTORY/shadow.json"
```

在影子控制器终端中，等待 `STAND_HOLD`，检查诊断，然后输入 `s` + 回车，在不发布电机的情况下演练策略交接。影子显示 `STANDING` 和 `input_ready=true` 后，在 Pico 跟踪和 XRoboToolkit PC Service 已可用的操作员 PC 上：

```bash
cd /home/sia_luo/Project/supermimic
export LD_LIBRARY_PATH="$PWD/XRoboToolkit-PC-Service-Pybind/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
read -r -p 'Measured human height in metres: ' HUMAN_HEIGHT
.venv/bin/python -m deployment.teleop_pico \
  --wbc-root /home/sia_luo/Project/WholeBodyControl-PolicyTraining \
  --human-height "$HUMAN_HEIGHT" --channel supermimic:pico \
  --redis-host 192.168.103.74 --redis-port 6379 --allow-remote-redis \
  --run
```

按右 A 开始参考会话。继续之前：

- 在孪生上人工检查实测关节/机体对应，确认蓝色幽灵以正确的左右和轴向跟随真实 Pico 动作。
- 观察数分钟的时间戳偏移、来源年龄和参考延迟；它们必须稳定/有界，且无时间戳旁路标志。
- 确认实际策略步推进、诊断保持有限，且孪生运行时推理和完整控制周期时序满足 20 ms 预算。
- 演练 A 暂停进入 HOLD 和 A 恢复/重入；检查任何被拒绝的重入。确认影子指标仍报告无写入器、无发布。

用左 X（或 Ctrl-C）退出 Pico，然后用 `q` + 回车或 Ctrl-C 停止影子。检查其指标和控制器租约释放。切换到遥操作前两者都必须停止。无输入 `WAITING` 验收不满足这些关卡。

### 阶段 B：有记录的受监督低动态遥操作

**只有操作员在阶段 A 通过后**、另一个控制任务已由其所有者停止、且现场支持/清场/硬件急停就绪时，才能运行此阶段。启动此命令立即授权所有权释放和实测位姿保持，在任何 Pico A 按键之前。它不是空闲的武装步骤。

在板上前台终端：

```bash
cd /home/unitree/lsy/supermimic
unset CYCLONEDDS_URI
ACCEPTANCE_DIRECTORY=/home/unitree/lsy/supermimic-acceptance-20261028
test -d "$ACCEPTANCE_DIRECTORY" || exit 1
TELEOP_DIRECTORY="$(mktemp -d "$ACCEPTANCE_DIRECTORY/teleop-XXXXXXXX")" || exit 1
printf 'Teleop output: %s\n' "$TELEOP_DIRECTORY"
.venv/bin/python -m deployment.teleop_g1 \
  --mode teleop --interface eth1 --domain 0 \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --mjcf data/g1_description/g1_29dof.xml \
  --gains deployment/config/g1_gains.json \
  --channel supermimic:pico --redis-host 127.0.0.1 --redis-port 6379 \
  --record "$TELEOP_DIRECTORY/session.npz" \
  --metrics "$TELEOP_DIRECTORY/session.json"
```

然后重启阶段 A 的同一 PC 生产者命令，并仅在现场操作员就绪时按 A。从站立和缓慢抬臂或转腰开始；包含一次刻意的暂停/恢复。将录制、指标、截图、精确版本/补丁和操作员观察保存在输出目录下。

用 `q` + 回车或 Ctrl-C 停止板上控制器；用左 X 退出生产者。**A 是暂停/恢复，不是急停。** DDS 反馈丢失不会自动停止指令写入器，仅停止 Pico 也不会停止控制器。软件退出不会恢复原始厂商控制模式，也不能替代现场硬件急停流程。本计划未执行任何实时遥操作或真实机器人平衡/安全验收。

## 17. 影子延续：2026-10-29，功能通过，时序未接受

此检查点取代此前关于已部署实时运行时待同步的陈述，但**不是**启动遥操作的批准。这些检查中未创建电机写入器或所有权请求。

- 板载适配器现在使用 `robot/features.py` 实现其单机器人 NumPy 观测/历史/当前目标路径。十项一致性测试将随机化特征、端点速度和退化航向与共享 torch 训练契约比较。策略、特征缩放和关节顺序不变。Redis 批处理后续工作之前，本地针对性套件通过 223 个测试；该后续工作也通过了其针对性的控制器/特征测试。
- 所有者校验和状态写入现在共享一次 Redis Lua 操作，保留身份检查和独立的 2 秒状态心跳 TTL。按请求，不存在会过期的实时所有权租约或参考年龄停止。
- `shadow-20261029-standing.json`：1,431 个无输入策略步，零丢弃输出，CRC/非法/倒退/重置/模式变化计数为零，无写入器，软件站立就绪且正常 `--seconds` 退出。中位 tick 19.64 ms，p95 23.51 ms，最大 30.58 ms；651 个 tick 超过 20 ms。样本收集器在退出后出现一次拆除 TTL 断言失败；这些是控制器保存的结果，不是每个收集器断言都通过的声称。
- `shadow-20261029-dynamic.json` 和 `-checkpoints.json`：在隔离的 `supermimic:dynamic-shadow-20261029` 上使用合成参考，带真实 DDS 实测反馈，只读孪生同时运行。检查了首个 TRACKING、四秒无输入间隔但推理持续、显式暂停/HOLD，以及被接受的重入回到 TRACKING。正常退出、零丢弃输出、无写入器/发布，两个所有者锁均释放。这不是 Pico 跟踪或 GMR 资格认证。中位 tick 19.59 ms，p95 24.16 ms，最大 29.67 ms；614 个 tick 超过 20 ms。**20 ms 时序要求未通过。**
- 有界调度比较（`shadow-20261029-scheduling.json`）使用一毫秒的 Python 线程切换间隔。它仍测得 p95 23.05 ms，因此该实验设置未被设为默认。
- 所有文件/结果保留在现有验收目录下。未安装临时诊断脚本。独立的本地 REVO2 手部视觉工作未部署：板上孪生保留其现有视觉实现，仅适配了实时解码器调用，记录在 `shadow-20261029-twin-decoder-update.json`。

保留的只读孪生在 `http://192.168.103.74:8080/`。可使用正式 channel 的影子会话进行实际 Pico/GMR 检查；检查其阶段、`adapter.policy_steps`、`policy_frequency_hz`、参考年龄和诊断。软件 `STANDING` 不意味着悬空影子机器人物理上站立了。实时遥操作前，请解决控制周期超限并完成真实 Pico 跟踪、关节对应和暂停/重入检查。合成成功和约 50 Hz 平均吞吐不是有界延迟的证据。

## 18. 固定位姿启动与关闭修复（2026-10-30 同步）

操作员的 `teleop-Bm1f5pIV` 尝试在旧策略驱动准备路径下，于 Pico 输入前出现了意外运动。它还暴露了重复 Ctrl-C 后阻尼写入器仍在发布时的关闭拆除问题。第 17 节的影子结果描述的是旧启动行为，不是本次修复的验证。不要因为影子功能通过就假定站立稳定性已被证明，从而重复早先的电机测试。

该 2026-10-30 修订版实现了冻结端点准备、手动 s 确认、两秒五次策略交接和有序关闭。第 8 节和第 16 节中当前的实测 q/直接接管默认值取代其准备和交接细节；保留历史记录是为了识别所引用板载运行实际演练了什么。它新增了 `standing_joint_position`、启动诊断/确认状态、join/错误写入器统计，以及嵌套 SIGINT 清理屏蔽。测试覆盖不可变斜坡端点、准备/保持期间不执行策略、确认/交接前无 Pico、推理间隔恢复、发布/阻尼阻塞、重复 SIGINT、启动失败和部分运行时清理。它们仅使用模拟测量/发布者和本地线程，不使用机器人。

修复于 2026-10-30 在没有部署控制器/孪生运行时同步。它包括 `robot/lifecycle.py`、更新后的 `control.py`、`lowcmd.py`、`gains.py`、增益配置档和针对性测试。独立的本地 REVO2 视觉未复制。保留现有 SDK、Redis 配置、相机和先前实验记录。未启动遥操作、电机写入器或所有权请求。

- 本地针对性回归：118 通过。早先完整离线套件 446 通过、3 跳过，另有 1 个已知独立的 REVO2 视觉场景失败；这不声称仓库所有测试都通过。
- 板载离线检查：`smooth-20261030-preflight.log`，READY / 零警告，EGL 960x540/JPEG，原生 CRC 和实际有限 ONNX 推理。
- `smooth-20261030-shadow-check.json`：隔离 channel，112 个状态样本，PREPARING -> STAND_HOLD -> 显式测试 s 输入 -> POLICY_BLEND -> STANDING。这是已被取代的非零混合修订版的历史运行，不是当前实测 q/直接接管路径的证据。确认前策略步为零，之后 583；零丢弃输出，`writer=null`，无发布，正常退出 0，所有者锁释放。测试 s 仅注入影子伪终端，不是遥操作。
- 在没有并发孪生的短运行中，完整 tick 中位数 11.79 ms、p95 18.19 ms、最大 21.48 ms，6 个 tick 超过 20 ms。这不是硬实时或并发负载资格认证，也不是实际 Pico/物理站立验证。
- 精确有效版本记录在源码树之外的 `smooth-20261030-effective.patch` 和 `smooth-20261030-effective-version.json` 中。重建已对照基线 commit 内容检查；包含必需的未跟踪文件。
- 双语启动说明为 `deployment/README.md` 和 `deployment/README.zh-CN.md`。Redis 保留；本次同步未留下测试控制器或孪生在运行。请从快速开始启动前台程序。

在未来的更新中，先由所有者停止旧控制器。真实机器人位姿、增益、支撑和闭环稳定性仍未验证；平滑本身不能确立安全。
