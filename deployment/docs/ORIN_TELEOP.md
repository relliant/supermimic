# G1 Orin twin and real-robot teleoperation

Two programs run on the robot's onboard computer, `$HOME/lsy/supermimic`:

| Program | Role | Publishes `rt/lowcmd`? |
| --- | --- | --- |
| `deployment.twin` | Read-only MuJoCo twin, rendered offscreen to a web page | Never |
| `deployment.teleop_g1` | Live Pico reference -> ONNX policy -> `rt/lowcmd` | Only in `--mode teleop` |
| `deployment.domain_probe` | Read-only DDS domain discovery | Never |

Both processes are independent: separate DDS subscribers, separate Redis clients,
no shared memory. The twin targets 15 FPS in its own process; the separate control
loop targets a 20 ms period. Both still share onboard compute resources, so verify
the actual rates and latency while they run together.

Target hardware: G1 EDU 29DoF; Orin NX 16GB (aarch64), L4T R35.3.1, Ubuntu 20.04.6.
Network: robot LAN `eth1 192.168.123.164/24`, management LAN `wlan0 192.168.103.74/24`.

## 1. Onboard environment

Ubuntu 20.04 ships Python 3.8, which cannot install current MuJoCo or ONNX Runtime
aarch64 wheels, so install Python 3.10 and create an isolated venv. Nothing is
shared with the operator PC except the `.onnx` file and the reference protocol.

```bash
sudo apt install -y python3.10-dev   # Python.h, needed by the cyclonedds C extension
python3.10 -m venv "$HOME/lsy/supermimic/.venv"
"$HOME/lsy/supermimic/.venv/bin/pip" install --upgrade pip
"$HOME/lsy/supermimic/.venv/bin/pip" install \
  numpy "mujoco>=3.2" onnxruntime torch redis Pillow
```

`torch` is required only because the shared 99D observation and goal builders in
`deployment/common/contract.py` and `supermimic/rotations.py` are torch
implementations. MuJoCo 3.2 or newer is required by `MjSpec` in the model builder.

### 1.1 DDS stack: three steps, in this order

`cyclonedds==0.10.2` on PyPI is a **C extension**, and it publishes no aarch64
wheel. Its build script must find an already-compiled CycloneDDS **C core**; if it
does not, `pip` fails immediately with

```
Could not locate cyclonedds. Try to set CYCLONEDDS_HOME or CMAKE_PREFIX_PATH
```

So the C core has to be built first. **A compiled C++ `unitree_sdk2` cannot stand
in for the Python binding** — they are different interfaces to the same wire
protocol, and this deployment is Python-only. What the C++ tree *does* give you is
its vendored CycloneDDS C core, which is exactly the dependency the Python binding
needs. Check what the existing tree already provides:

```bash
# C 0.10.x version of the vendored source
grep -m1 -A3 "project(" ~/lsy/unitree_sdk2/thirdparty/cyclonedds/CMakeLists.txt
# a usable install layout (headers + lib + idlc)?
find ~/lsy/unitree_sdk2 -path '*dds/dds.h' -o -name 'libddsc.so*' -o -name idlc \
  2>/dev/null | head -20
# already installed system-wide by an earlier `make install`?
ls /usr/local/include/dds/dds.h /usr/local/lib/libddsc.so 2>/dev/null
ldconfig -p | grep ddsc
```

An existing C++ `unitree_sdk2` build on the board usually left something in
`/usr/local`, but **do not adopt it on the strength of `dds.h` alone**. This
Python binding needs five things from one consistent install, and a partial
`/usr/local` is common after repeated SDK rebuilds:

| Needed by | Path under the prefix |
| --- | --- |
| `_clayer` (the transport layer) | `include/dds/dds.h`, `lib/libddsc.so` |
| `_idlpy` (optional, see 1.2) | `include/idl/retcode.h`, `lib/libcycloneddsidl.*` |

Check the whole set at once:

```bash
PREFIX=/usr/local
grep -E "DDS_VERSION_(MAJOR|MINOR|PATCH)" $PREFIX/include/dds/version.h
file -L $PREFIX/lib/libddsc.so             # must be an AArch64 ELF
ls -l  $PREFIX/lib/libddsc.so*
ls     $PREFIX/include/idl/retcode.h 2>&1  # _idlpy needs this
ls     $PREFIX/lib/libcycloneddsidl.* 2>&1 # and this, together
```

Mixing installs is the usual cause of a broken prefix: a rebuild that writes a
bare `libddsc.so` next to an older `libddsc.so.0` symlink from a previous SDK
version leaves headers from one build beside libraries from another. `version.h`
can still report `0.10.2` in that state, so treat the file dates as well as the
version as evidence:

```bash
ls -l --time-style=long-iso $PREFIX/lib/libddsc.so* $PREFIX/include/dds/version.h
```

Use `/usr/local` only if the version is `0.10.x` **and** all five paths are
present from the same build; then `export CYCLONEDDS_HOME=/usr/local`. Otherwise
build a complete `0.10.2` into its own prefix — this is the deterministic route
and leaves the C++ SDK build untouched:

```bash
cd ~/lsy/unitree_sdk2/thirdparty/cyclonedds
mkdir -p build-python && cd build-python
cmake .. -DCMAKE_INSTALL_PREFIX="$HOME/lsy/deps/cyclonedds" \
         -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF
cmake --build . --target install -j"$(nproc)"
export CYCLONEDDS_HOME="$HOME/lsy/deps/cyclonedds"
```

If that configure step complains about an existing `CMakeCache.txt` (an in-source
SDK build), or if the vendored version is not `0.10.x`, fall back to a clean
checkout and pick the branch that matches the Python binding:

```bash
sudo apt install -y build-essential cmake bison libssl-dev git
mkdir -p "$HOME/lsy/deps" && cd "$HOME/lsy/deps"
git clone https://github.com/eclipse-cyclonedds/cyclonedds -b releases/0.10.x
cd cyclonedds && mkdir -p build install && cd build
cmake .. -DCMAKE_INSTALL_PREFIX="$HOME/lsy/deps/cyclonedds/install" \
         -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF
cmake --build . --target install -j"$(nproc)"
```

Leave `BUILD_IDLC` at its default (`ON`). It is what installs `include/idl/` and
`lib/libcycloneddsidl.*`, and `bison` is its only extra build dependency. Do not
use `-DBUILD_IDLC=OFF`: it produces a prefix that the Python binding cannot
finish building against (see 1.2). A `0.10.2` checkout tag keeps the C core
version exactly equal to the binding's requirement.

Verify the new prefix is complete before installing anything:

```bash
ls "$CYCLONEDDS_HOME/include/dds/dds.h" \
   "$CYCLONEDDS_HOME/include/idl/retcode.h" \
   "$CYCLONEDDS_HOME/lib/libddsc.so" \
   "$CYCLONEDDS_HOME/lib/libcycloneddsidl"*
```

Now build the Python binding against whichever prefix you settled on:

```bash
export CYCLONEDDS_HOME="$HOME/lsy/deps/cyclonedds"
"$HOME/lsy/supermimic/.venv/bin/pip" install "cyclonedds==0.10.2"
```

### 1.2 `_idlpy` and the `idl/retcode.h` build failure

The sdist builds two C extensions. `_clayer` is the DDS transport and is
mandatory. `_idlpy` is the experimental IDL-to-Python runtime, and `setup.py`
only adds it when it finds `lib/libcycloneddsidl*` or `bin/cycloneddsidl*` in the
prefix:

```python
idlc_library = first_or_none(libdir.glob('libcycloneddsidl*')) or ...
if cyclone.idlc_library:
    ext_modules += [Library('cyclonedds._idlpy', ...)]
```

That test looks for the **library only**, not for the headers. So a prefix with
`libcycloneddsidl.so` but without `include/idl/` makes the build attempt `_idlpy`
and then fail on `#include "idl/retcode.h"`, after `_clayer` already compiled
successfully:

```
cc ... -c idlpy/src/context.c
idlpy/src/context.h:17:10: fatal error: idl/retcode.h: No such file or directory
ERROR: Failed building wheel for cyclonedds
```

Nothing in this deployment imports `cyclonedds._idlpy`: `unitree_sdk2py` defines
its HG message classes with the pure-Python `cyclonedds.idl` dataclasses and
only needs `_clayer` for transport. A prefix without the IDL headers therefore
works, and a prefix with them works too — the only broken state is "library
present, headers missing", which is exactly what a mixed `/usr/local` produces.
Complete the prefix (recommended) rather than deleting the library to dodge the
build.

Finally the Unitree Python binding. It is pure Python (the IDL classes and the
`crc_aarch64.so` it loads are already in the tree), so it needs no compiler and no
`--find-links`; `--no-deps` keeps it from pulling OpenCV, which this deployment
never imports. Install it **editable**:

```bash
cd "$HOME/lsy/sdk2py"
"$HOME/lsy/supermimic/.venv/bin/pip" install --no-deps -e .
```

`-e` is not a convenience. `setup.py` declares no `package_data` and the tree has
no `MANIFEST.in`, so a normal `pip install .` produces
`unitree_sdk2py-1.0.1-py3-none-any.whl` — a pure-Python wheel that silently drops
`unitree_sdk2py/utils/lib/`. The wheel still installs and imports, but
`utils/crc.py` then fails its `ctypes.CDLL(.../lib/crc_aarch64.so)` and raises
`FileNotFoundError` at first use. Verify with:

```bash
cd "$HOME/lsy/supermimic"
.venv/bin/python -c "import unitree_sdk2py.utils.crc as c, pathlib; print(pathlib.Path(c.__file__).with_name('lib'))"
ls "$(.venv/bin/python -c "import unitree_sdk2py.utils.crc as c, pathlib; print(pathlib.Path(c.__file__).with_name('lib'))")"
```

That directory must exist and contain `crc_aarch64.so`. If it does not, the
install is not editable; uninstall and redo it with `-e`. Copying `utils/lib/`
by hand into `site-packages` also works but is overwritten by the next pip run.

An editable install means `~/lsy/sdk2py` must stay in place: the venv only records
a path to it. Keep that tree (plus the CycloneDDS prefix from 1.1) and both
runtime dependencies are durable; delete either and the import fails with a bare
`ModuleNotFoundError` rather than a clear "missing dependency" message.

Copy `deployment/sdk2py` from the development machine as the source tree if the
robot-side checkout is unavailable. Do not copy an x86_64 build of either the C
core or the Python binding.

`deployment/sdk2py` is **not** part of the `deployment` package; on the
development machine it lives at `.cache/deployment/sdk2py`, so it needs its own
copy:

```bash
# on the development machine
rsync -av ~/Project/supermimic/.cache/deployment/sdk2py/ orin:~/lsy/sdk2py/
```

### 1.3 How the binding finds `libddsc` at runtime

`cyclonedds/internal.py` tries loaders in this order on Linux, and the first
success wins:

1. a wheel-bundled library (unused — this is a source build),
2. `$CYCLONEDDS_HOME/lib/libddsc.so`,
3. `find_library("ddsc")`, then a bare `libddsc.so` through the loader path,
4. the absolute path recorded at build time in
   `cyclonedds/__library__.py` (`library_path`).

Two consequences worth knowing:

- The recorded absolute path is only the **last** fallback, and `/usr/local/lib`
  is already in `ldconfig`, so an install there is robust. Moving a custom prefix
  is still bad practice — it silently pushes the binding onto loader 3.
- Loader 2 runs **before** the fallbacks and deliberately does not catch its own
  failure: if `CYCLONEDDS_HOME` is set but does not contain
  `lib/libddsc.so`, `import cyclonedds` raises instead of falling through. Do not
  leave a stale value in the environment. Export it only for the `pip install`
  above, and unset it in the twin/controller environment (or keep it pointed at
  the same prefix that was used to build).

Record into the acceptance note:

```bash
"$HOME/lsy/supermimic/.venv/bin/python" -V
"$HOME/lsy/supermimic/.venv/bin/pip" freeze | sort
gcc --version | head -1; cmake --version | head -1
```

The `deployment` package is not installed into the venv — it is used from the
checkout, so `import deployment` only works with `$HOME/lsy/supermimic` as the
working directory and after section 2 has copied the source. Importing it before
that legitimately fails with `ModuleNotFoundError: No module named 'deployment'`.
The CRC backend check therefore belongs to section 2, not here.

## 2. Deploy the code

From the development machine, at a fixed commit and **from the repository root**:

```bash
cd ~/Project/supermimic
git rev-parse --short HEAD          # record this in the acceptance note
rsync -av --delete --relative --exclude='__pycache__' \
  deployment supermimic/rotations.py data/g1_description \
  checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  'mondo-g1-6514:~/lsy/supermimic/'
```

Run the same rsync command with `--dry-run --itemize-changes` first, and review
any deletion or remote-only changes before transferring. The quoted destination
uses the remote user's home, not the development machine's `$HOME`. When deploying
uncommitted changes, record the base commit plus a patch including required
untracked files; a commit hash alone does not describe the deployed version.

That is the whole runtime payload: the `deployment` package, the single training
module the contract imports, the MJCF with meshes (26 MB), and the ONNX policy
(35 MB). Do not copy the repository or per-experiment directory copies; record
the commit hash in the acceptance note instead.

**`--relative` is mandatory, not cosmetic.** With several source arguments and a
trailing-slash destination, `rsync` copies each argument *into* the destination
under its own basename and discards the leading path components:

| Source argument | Without `--relative` | With `--relative` |
| --- | --- | --- |
| `deployment` | `supermimic/deployment/` | same |
| `supermimic/rotations.py` | `supermimic/rotations.py` | `supermimic/supermimic/rotations.py` |
| `data/g1_description` | `supermimic/g1_description/` | `supermimic/data/g1_description/` |
| `checkpoints/.../ckpt_020000.onnx` | `supermimic/ckpt_020000.onnx` | `supermimic/checkpoints/.../ckpt_020000.onnx` |

The second and third rows are the ones that break silently: `deployment/` looks
correct because its basename already matches, so the copy appears to have worked
while `supermimic.rotations` and the default MJCF path are both missing. Every
default path in the code is repository-root relative —
`deployment/simulation/sim2sim.py` and `deployment/robot/*.py` resolve the MJCF as
`parents[2]/data/g1_description/g1_29dof.xml`, and
`deployment/common/contract.py` imports `supermimic.rotations` — so the flattened
layout is unusable.

`--delete` only prunes inside the directories being transferred (`deployment/`,
`data/g1_description/`). It never reaches `~/lsy/supermimic/.venv` or
`~/lsy/sdk2py`.

If a previous run already created the flattened copies, remove them before the
corrected sync — otherwise they sit at the top level, unused and confusing:

```bash
cd "$HOME/lsy/supermimic"
rm -rf g1_description rotations.py ckpt_020000.onnx
```

Then verify the import chain **from the deployment root**, because `deployment` is
used from the checkout rather than installed:

```bash
cd "$HOME/lsy/supermimic"
ls deployment/__init__.py supermimic/rotations.py data/g1_description/g1_29dof.xml
.venv/bin/python -c "import deployment.robot.lowstate as m; print(m.crc_backend())"
```

The first line is the usual explanation for `ModuleNotFoundError: No module named
'deployment'`: either the working directory is not `$HOME/lsy/supermimic`, or the
`rsync` above has not run yet. Running that import from `~` or from a `build/`
directory never works, and installing the package is unnecessary.

The second line must print `unitree_sdk2py`. `python` means the SDK's compiled CRC
library was not loaded — it is correct but far too slow for the 500 Hz writer, and
the controller warns about it in `--mode teleop`. That happens when
`unitree_sdk2py` is missing or when `unitree_sdk2py/utils/lib/crc_aarch64.so` was
lost during the copy (a plain `rsync` of the source tree keeps it).

### 2.1 Preflight: one command before touching the robot

Everything up to here proves imports resolve. Two things only fail later, on the
board: the **offscreen GL backend** (first render) and **ONNX Runtime / the policy**
(first inference). `--check` exercises both, and needs no interface, no domain and
no Redis, so it is safe before the domain is known:

```bash
cd "$HOME/lsy/supermimic"
export MUJOCO_GL=egl
.venv/bin/python -m deployment.twin --check \
  --mjcf data/g1_description/g1_29dof.xml \
  --gains deployment/config/g1_gains.json \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx
```

`--policy` is only inspected by `--check`; the twin itself never loads a policy.
Exit code is 0 when nothing failed. A representative failure on the board:

```
[FAIL] render       RuntimeError: Offscreen rendering is unavailable ... no EGL device
NOT READY (1 failure(s)); 0 warning(s)
```

The report distinguishes three states, and only `FAIL` blocks bring-up:

| Status | Meaning |
| --- | --- |
| `OK` | The check ran and passed |
| `WARN` | Usable, but with a known limitation (render skipped, CRC fell back to Python) |
| `FAIL` | Will not work; the detail carries the underlying error verbatim |

Checks performed: platform and `MUJOCO_GL`, MJCF plus its `meshes/` STL count, the
policy file, `numpy`/`torch`/`mujoco`/`PIL`/`onnxruntime`/`redis` versions, MJCF
compilation through `contract.robot_parameters` (must report 29 named joints), the
gains profile (including its optional policy hash pin), display model build
(`nq`/`nv`/body count), **one real offscreen render** with a black-frame check and
a JPEG encode, `cyclonedds` plus `unitree_sdk2py` import, and the ONNX `H`/`K`
shape plus one actual inference with 29 finite action values.

The twin preflight uses the requested display resolution (default 960x540), and
the display model's offscreen framebuffer is enlarged to fit it. A smaller probe
can succeed while the live renderer fails, so do not qualify a 960x540 deployment
with only a 320x240 check. The inference probe uses synthetic inputs and reports
first-call latency; it does not qualify live reference processing, warmed-up
latency, the complete 20 ms control loop, or real-robot balance.

It never creates a DDS participant, never opens Redis and never constructs a
publisher, so it is read-only even with the robot powered.

`--check-no-render` skips just the GL probe, for a machine with no GL stack at all
(the twin then needs `--no-render` as well).

If the render fails, work down this list before continuing:

```bash
# 1. Is there an EGL device at all?
ls /dev/nvidia* /usr/lib/aarch64-linux-gnu/libEGL* 2>/dev/null
grep -c "" /proc/driver/nvidia/version 2>/dev/null || echo "no NVIDIA driver file"

# 2. Fallback that always works headless: a virtual X server
sudo apt install -y xvfb libgl1-mesa-dri
xvfb-run -a -s "-screen 0 1280x720x24" \
  env MUJOCO_GL=glfw .venv/bin/python -m deployment.twin --check \
  --mjcf data/g1_description/g1_29dof.xml

# 3. Last resort: run the twin with --no-render and keep the tables and JSON
```

## 3. Redis on the board

Check existing Redis processes, listeners and service ownership before starting
another instance. On Ubuntu 20.04 the system packages are `redis-server` and
`redis-tools`; installing them requires sudo and may start a default system
service. Do not stop an existing shared instance without checking its users.

The operator selected the existing system service, not a second tmux instance.
In `/etc/redis/redis.conf` use `bind 0.0.0.0` and `protected-mode no`, then start
`redis-server.service` with sudo. Do not start another instance on port 6379.

The operator PC reaches it directly:

```bash
redis-cli -h 192.168.103.74 -p 6379 ping
```

This port has **no authentication** and is reachable from the management LAN. The
producer requires the explicit `--allow-remote-redis` flag, so no existing command
reaches a remote Redis by accident. The explicitly selected all-interface binding
also exposes Redis on the robot interface; this is not authentication. Client
commands still connect to loopback onboard or the management address on the PC.

The shared client in `deployment/streaming/protocol.py` explicitly requests
`protocol=2`. Redis 5 does not implement the RESP3 `HELLO` handshake that newer
Python clients may use by default. A successful `redis-cli ping` alone does not
prove the Python client works; verify from the deployment root as well:

```bash
.venv/bin/python -c 'from deployment.streaming.protocol import connect_redis; client = connect_redis(); print(client.ping()); client.close()'
```

Remote clients use `socket_timeout=None` and `socket_connect_timeout=None`;
loopback clients retain the 100 ms limits. Restart the PC producer to apply this
change; its command line is unchanged and the onboard Redis/shadow need no
restart. No application-level socket deadline means network loss can block the
producer, delay Pico button handling and stall cleanup. OS-level connection
errors can still occur. The controller heartbeat is independent of a socket
deadline; current live reference/lock semantics are below.
This update postdates the historical version artifacts in section 15; later
deployment records must pin the updated source separately.

Use a named tmux session for an operator-managed instance. These sessions are
not boot services: after an Orin reboot, Redis and the twin must be checked and
started again. Do not automatically restart the teleoperation controller.

## 4. Cross-host time (no clock synchronisation required)

The producer and the controller do not share a wall clock, and none is assumed.

- **Reference age diagnostics.** `LiveReferenceReceiver` anchors on the first
  packet of a session: `offset = local_time - packet.sent_at`. It reports age
  and delay in that clock domain but does not stop, reject or close a session
  because of their values. There is no source age, maximum sample gap, bounded
  underrun hold or maximum reference delay limit in the live path.
- **Controller heartbeat.** `LivePublisher.read_status` only requires the
  controller's `updated_at` to *advance* while local monotonic time moves. The
  absolute value is never compared.

The offset is reported as `clock_offset_seconds` in the Redis status and on the
twin page. It is re-anchored once per session, never per packet. Packet identity,
closed-session replay rejection, timestamp ordering and finite-value validation
remain; a new session is not rejected solely for an old timestamp.

### Live ownership without expiring leases

The operator requested removal of three-second leases. Live controller and
producer locks are now `SET ... NX` **without EX/PX**, and are never renewed.
Owner identity is still checked, and clean shutdown deletes only the matching
owner's lock. Live reference packets also have no TTL. CSV mode is unchanged.
The producer waits for readiness/start ACK without an elapsed-time deadline;
Ctrl-C or its cancel callback can end that wait between Redis operations.

If a process crashes, its owner key may remain and block a later launch. Confirm
the old process is gone and inspect the owner values before deleting only the
abandoned `CHANNEL:controller` or `CHANNEL:publisher` key. Do not automatically
steal a lock or flush the database. Existing running processes keep old behavior
until restarted with the updated source.

Missing references hold the previous full window indefinitely while feedback
inference continues. Long-gap data can resume at the available buffered rows;
there is no synthetic replay of missing rows. Old data is not automatically
rejected for age. These changes do not improve timing or verify robot safety.
The separate controller heartbeat check/status TTL remains two seconds. Twin's
one-second preview-progress indicator/hiding is display-only, not a controller
reference limit. Robot diagnostics and preparation/reentry durations are unchanged.
The scoped live runtime was deployed during the section 17 continuation; prior
onboard hashes do not describe this no-lease/no-reference-deadline version.

## 5. Determine the DDS domain

The stock controller's domain is not exposed by any SDK API. Probe it:

```bash
cd "$HOME/lsy/supermimic"
.venv/bin/python -m deployment.domain_probe --interface eth1 --domains 0-32
```

Each candidate runs in its own child process, because `ChannelFactory` caches its
participant: a second `ChannelFactoryInitialize` in the same process silently
keeps the first domain and would make every later candidate a false positive. A
hit needs a plausible stream rate, zero CRC failures and strictly increasing
sampled ticks. The probe suppresses consecutive equal ticks in its sampled
sequence; it does not prove that every received message has a unique tick.

Cross-check passively while the robot is powered and the stock controller runs:

```bash
sudo tcpdump -i eth1 -n -c 50 'udp and net 239.255.0.0/24'
```

CycloneDDS uses multicast group `239.255.0.(domain+1)` and discovery port
`7400 + 250*domain`. A unicast-only configuration will not appear here; fall back
to the active probe, or read the vendor controller's own configuration.

Confirm the winner with a 30 s twin run (CRC failure count stays at zero,
`tick` increases, `mode_machine` is stable), then use the same value for the twin
and the controller. `CYCLONEDDS_URI` must be unset in both processes; they refuse
to start otherwise.

## 6. Read-only twin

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

Open `http://192.168.103.74:8080/`. If EGL is unavailable the twin prints a precise
error; run it under `xvfb-run -a -s "-screen 0 1280x720x24" env MUJOCO_GL=glfw`, or
use `--no-render` for tables and JSON only.

`--visual-hands` defaults to `revo2`, which draws the BrainCo Revo2 hands instead of
the molded rubber hands. The hands are visual-only geometry added to the wrist bodies:
the twin never steps physics and the model's mass, DOF and joints do not change, so
`--mjcf` and `--gains` stay on the stock `g1_29dof.xml`. If
`data/g1_description/g1_29dof_revo2_hands.xml` is not deployed, the twin prints a
warning and draws the rubber hands; see [REVO2_HANDS.md](REVO2_HANDS.md).

What the page shows:

- **Solid body**: measured joint angles and IMU orientation. MuJoCo only runs
  `mj_forward`; `mj_step` is never called, `qvel` and `qfrc_applied` stay zero, so
  the picture cannot influence the robot.
- **Blue ghost**: the newest buffered Pico pose (last row of the overlapping
  reference chunk), XY anchored to the measured body and rotated by the
  controller's fixed yaw offset when available (`reference.yaw_alignment_source`).
  This is an input preview, not the controller's delayed playback cursor and not
  evidence of policy inference or acceptance of the start pose.
- **Orange ghost**: the target read back from `rt/lowcmd` (a subscription, never a
  publisher).
- **Joint table**: measured / reference / commanded / velocity / tracking error.
- **Diagnostics**: position exceedance, predicted-PD torque ratio, velocity ratio,
  motor temperature, `motorstate`, reference-relative tilt, state age, inference
  time, discarded ticks, HOLD duration, CRC failures, tick anomalies.

The preview deduplicates packet sequence numbers within a controller/session;
rereading the same Redis key does not refresh its progress age or message count.
Stop, missing/invalid reference and a one-second lack of observed source progress
hide the blue ghost and clear the table's reference column. `reference.preview_state`
reports `waiting`, `live`, `stale`, `stopped`, `unavailable` or `invalid`;
`reference.selection` is `newest_buffered_pose`. The page labels the age as
**preview progress age**, measured locally since the last accepted source update.
It is not an absolute cross-host acquisition age: a first old packet can appear
briefly on a newly started twin. Use controller freshness diagnostics to qualify
the actual reference stream, not the preview alone.

These preview repairs and the PC producer diagnostics postdate the historical
board acceptance in section 15. Sync the current source and restart the read-only
twin to enable the updated page; the old version artifacts do not cover them.

Quantities `rt/lowstate` cannot observe are labelled: world XY and height are
fixed (`--root-height`, default 0.78 m), and the IMU is the **torso** IMU used
directly as the policy base (`torso_as_pelvis`), not a reconstructed pelvis.

There are **no control routes** on this server. Unknown paths return 404.

`--no-render` keeps the joint tables and JSON working when no GL context exists.
`--seconds N` bounds a run; `--metrics FILE` writes the final status as JSON. A run
that receives no CRC-valid state exits with code 3 and prints `NO DATA` instead of
showing initialised zeros as if they were measurements.

## 7. Operator PC: Pico reference producer

```bash
cd /home/sia_luo/Project/supermimic
export LD_LIBRARY_PATH="$PWD/XRoboToolkit-PC-Service-Pybind/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
.venv/bin/python -m deployment.teleop_pico \
  --wbc-root "$HOME/Project/WholeBodyControl-PolicyTraining" \
  --human-height <measured height in metres> --channel supermimic:pico \
  --redis-host 192.168.103.74 --redis-port 6379 --allow-remote-redis \
  --run
```

SDK timestamp validation stays on; do not use `--ignore-sdk-timestamps` against a
real robot. Right controller **A** arms/pauses, left **X** exits. The twin's ghost
should follow the operator's motion.

## 8. Controller: shadow first, then teleoperation

The Python controller accepts legacy99 models and the metadata-declared standalone
paper93 model at `checkpoints/1105_aligned_bones_seed/policy_paper93.onnx`. First
run the pure offline check (it creates no DDS participant, Redis connection, or
command publisher):

```bash
.venv/bin/python -m deployment.teleop_g1 --check --check-no-render \
  --policy checkpoints/1105_aligned_bones_seed/policy_paper93.onnx \
  --mjcf data/g1_description/g1_29dof.xml \
  --gains deployment/config/g1_gains.json
```

Then perform the transport-free standing diagnostic described in the sim2sim
documentation before considering shadow mode. Do not replace the established
legacy model path by default, skip arming/preparation, or interpret successful
schema/preflight checks as hardware safety certification. The paper93 artifact is
standalone and is not a schema-v1 native deployment bundle.

### Shadow (default, publishes nothing)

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

`--mode shadow` computes the observation, the goal, the policy action and the
target for the record, but `build_publish_target` returns a sink instead of the
command mailbox and no `rt/lowcmd` publisher exists. Verify on the twin page that
`controller.mode = shadow`. An existing vendor controller may still publish
`rt/lowcmd`, so the commanded column need not be empty and topic traffic alone
cannot establish whether this shadow process publishes. Its metrics must report
`writer = null` and `owner = {"mode": "shadow", "published": false}`.

Without Pico, `PREPARING` interpolates measured joints to a **fixed** standing
target, then `STAND_HOLD` keeps that target indefinitely. Neither stage executes
policy outputs (discarded startup warmup is separate). Type **s + Enter in the
controller terminal** only after checking measured joint error, velocity, body
orientation and physical support. A confirmation issued before `STAND_HOLD` is
ignored, not queued. With the default zero blend, s resets policy state and
hands over directly; a configured positive blend inserts `POLICY_BLEND`. A valid
policy cycle sets `STANDING/input_ready=true` and opens Pico input. Neither s nor
that phase is a stability verdict. No terminal means no implicit confirmation.
In shadow all targets are discarded;
the real robot does not follow the fixed ramp or prove balance. Before confirmation
`policy_steps=0`; afterward no-input standing policy steps increase. `--seconds` bounds
the controller even with no input. For unattended **shadow-only** smoke checks,
also use an external SIGINT bound and verify metrics/lease release. Never use a
kill timeout for live teleop. Start the controller before the producer.

### Teleoperation

```bash
.venv/bin/python -m deployment.teleop_g1 \
  --mode teleop --interface eth1 --domain YOUR_VERIFIED_DOMAIN \
  --policy checkpoints/1026_baseline_lafan/ckpt_020000.onnx \
  --gains deployment/config/g1_gains.json \
  --channel supermimic:pico --redis-host 127.0.0.1 \
  --record /path/to/run/session.npz --metrics /path/to/run/session.json
```

Starting with `--mode teleop` **is** the authorization to take control ownership
and enable the motors; there is no ARM or PLAY prompt. The startup sequence is:

1. Wait for one CRC-valid `rt/lowstate` frame (10 s budget). The canonical SDK2
   IMU member is `imu_state`; the decoder's legacy camel-case alias exists only
   for binding migration and supplies the same torso quaternion/gyro semantics.
   Run ten discarded full standing-policy ticks (observation, history, goals and
   ONNX), before requesting ownership or acquiring the Redis lease. This warms
   lazy torch kernels as well as ORT; an ONNX-only preflight is insufficient. No
   publisher or motor writer exists during warmup. Read measured state afterward.
2. `MotionSwitcherClient`: `SetTimeout(3.0)`, `Init()`, `CheckMode()`. If a stock
   controller is active it is released and `CheckMode()` is re-checked; a failure
   at either step aborts with an error. Release is not transactional: an error
   after a successful release does not automatically restore the vendor mode.
3. Create the `rt/lowcmd` publisher and start the 500 Hz writer, initially holding
   the measured pose.
4. Over `preparation_seconds` (default 3 s), form each 20 ms command from the
   **newest measured q** and fixed `standing_joint_position`:
   `q_cmd=(1-s)*q_measured+s*q_stand`, with linear
   `s=clamp(successful_control_time/duration,0,1)`. This is deliberately not a
   frozen-origin smoothstep trajectory. Missing state cannot advance it, and no
   policy output enters this command path.
5. Hold the fixed target at `STAND_HOLD`, without a time-based automatic release.
   Verify actual support and measured pose, then type **s + Enter**. The status
   includes `startup.standing_max_joint_error_radians` and
   `startup.measured_max_velocity_radians_per_second`; these inform the operator.
   The key confirms intent to hand over; it does not declare standing, contact,
   balance, or stability.
6. Reset history and previous action, then run the stationary standing reference
   (0.8 m root height, upright orientation at the initial measured heading, fixed
   standing joints, zero velocities). The default `policy_blend_seconds=0` makes
   s a direct policy takeover on the next valid cycle. A nonzero configured value
   enables the optional quintic `POLICY_BLEND`; failed inference or missing state
   pauses that optional blend. Only policy readiness enters `STANDING` and accepts
   Pico input; neither route establishes physical stability.
7. The first Pico session
   does **not** require the reference joints to match the suspended measured pose;
   it resets policy history and blends from the last standing target to the live
   policy output over `preparation_seconds`. Subsequent reentries retain the
   configured joint-error check and use `reentry_seconds`.

This reuses sim2sim's default standing goal, not its session reset: simulation can
reset qpos to a reference; the real robot never teleports measured state. Standing
readiness is software timing/inference readiness only. The onsite operator must
verify physical support, contact and balance before s confirmation and Pico A.

The operator still owns the hardware emergency stop. Software does not replace it.
Redis connection and channel lease acquisition occur after the ownership request,
so check both before running teleop and ensure other controllers have been stopped
by their owners. Merely launching teleop authorizes movement toward standing and
fixed-pose holding before s confirmation, and standing-policy commands after s,
all before the first Pico A press. Fixed-pose interpolation reduces target
discontinuities; it does not establish that the pose, gains or policy are safe.

Stop with `q` then Enter, or Ctrl-C. The writer sends bounded damping
(`kp = 0`, `q = 0`, `kd = min(damping_kd, torque_limit / max(0.01, |dq|))`) for at
most `shutdown_seconds`, using only fresh finite feedback, then stops publishing.
Exit does not restore the original vendor control mode. Pico A pauses the
reference; it is not an emergency stop, and exiting the producer alone does not
stop the robot controller.

During orderly shutdown, repeat Ctrl-C is deferred until cleanup completes.
The writer must finish its in-flight publication and bounded damping, then be
joined **before** DDS publisher close; the state subscriber remains available
until then. A timed-out join retains the thread handle and the controller waits
again, instead of destroying resources still in use. If an SDK write never
returns, software shutdown can wait indefinitely: do not rely on more Ctrl-C
as an emergency stop. Use onsite hardware procedures. Writer publishing/damping
exceptions and explicit SDK false returns are retained in `writer.error` and
reported, not hidden behind a success verdict. Main-path failures during setup
use the same dependency-order cleanup, and recording/save is SIGINT-shielded.
Each retained control row is emitted through a bounded callback in the same cycle
as its measured snapshot, policy inputs/action and final published target; it is
not reconstructed later from independently sampled streams. Recording can still
truncate at its configured bound and is evidence for diagnosis, not stability.

## 9. Pause and resume

Pressing right **A** ends the producer's session. The controller then enters
**HOLD**, which means *hold the previous motion*:

- The current reference window is frozen; the reference cursor does not advance.
- The 50 Hz policy keeps running on that frozen window and the measured state, and
  the 500 Hz writer keeps publishing. The policy therefore still sees the base
  angular velocity and gravity direction, which is what gives it the in-place
  ankle/hip feedback that a frozen-target rigid PD hold would not have.
- HOLD has **no time limit** and no automatic exit. It ends only when the operator
  presses **A** again (a new session, see below) or stops the program with `q` or
  Ctrl-C.
- If the DDS state stream disappears, the writer keeps publishing the last valid
  target and does not synthesise anything from stale feedback. The twin page shows
  `NO DATA` and the state age. Nothing stops automatically.

Resuming creates a new session. The controller first compares the new reference's
first frame with the measured pose:

- Any joint further than `maximum_start_position_error` refuses the resume. The
  robot stays in HOLD on the previous reference with feedback inference, and the offending joints and distances
  appear in `rejected_reentry` on the twin page and in the Redis status.
- Otherwise targets quintic-blend from the last published target toward live
  policy outputs over `reentry_seconds`. Observation history resets and the
  previous action is initialized from the target actually being executed.

The yaw alignment offset is computed once, on the first session, and never
recomputed, so pausing or resuming cannot silently rotate the policy input.

## 10. Diagnostics are display-only

`deployment/robot/safety.py` is a pure measurement module. It returns a structure
with per-joint position exceedance, the predicted PD torque ratio
`(kp*(q_target - q) - kd*dq) / torque_limit`, velocity ratio, motor temperature,
`motorstate`, reference-relative tilt, state age, inference time, and tracking
error.

Nothing in it changes a target, ends a phase, stops publication or sends damping.
Only four things move the state machine: startup, a reference session being
established, an operator input, and exit. Interpreting an excursion is the
operator's decision.

## 11. Command path

```
action = ONNX(observation_history, goal)
target = default_joint_position + policy_action_scale * action
LowCmd_.motor_cmd[i].q = target
```

`policy_action_scale` is the trained/exported per-joint scale. The SONIC-style
hardware PD profile supplies `kp`/`kd` and hardware effort limits separately; it
must not substitute SONIC's action scaling into this policy equation.

This is the steady-state path. Fixed-pose preparation uses
`(1-s)*measured_q_current + s*standing_target`, with fresh measured q each cycle.
The default standing handover is direct after local s confirmation; nonzero
`policy_blend_seconds` optionally uses
`origin + smooth_fraction*(policy_target-origin)`. Inference does not run during
fixed-pose preparation/hold, but continues during an optional policy blend. No
position clamp, slew limit or `[-1,1]` clipping is added.
`motor_cmd[0..28]` get
`mode = 1`, `dq = 0`, `tau = 0`, `kp`/`kd` from the gains, and slots 29..34 stay at
`mode = 0` so hand motors are never commanded. `mode_pr = 0` and `mode_machine`
copies the measured value.

The one deliberate exception to "publish exactly what was computed": if the policy
returns a non-finite action, that tick cannot produce a meaningful target, so it is
discarded, the previous target keeps being published, and the discard is counted.
The phase does not change.

## 12. Gain and threshold profile

`deployment/config/g1_gains.json` supplies only numbers:

- `kp`, `kd`, `torque_limit`, `velocity_limit`, `position_lower`, `position_upper`
  are hardware-PD/limit values (the selected profile may use SONIC-derived PD).
  `policy_action_scale` and `default_joint_position` remain the independent
  trained/exported policy contract from `contract.robot_parameters(mjcf)`.
- `damping_kd`: used only by the operator stop path.
- Diagnostic thresholds: `maximum_temperature`, `maximum_tilt_error`,
  `state_timeout_ms`, `inference_timeout_ms`.
- Timing: `preparation_seconds`, `reentry_seconds`, `shutdown_seconds`,
  `maximum_start_position_error`.
- Fixed standing: `standing_joint_position` defaults to the trained joint pose,
  validated as 29 finite values within the configured joint ranges. It can be
  explicitly set in the profile for a verified pose. `preparation_mode` defaults
  to measured-q linear preparation. `policy_blend_seconds` defaults to zero for
  direct takeover after manual s confirmation; a positive value opts into blend.
- `imu_frame` must be `torso_as_pelvis`; another value refuses to start.
- `policy_sha256` optionally pins the exact ONNX file, verified at startup.

Preparation and reentry timing control the explicit transition blend, not the
steady policy output. Joint-vector overrides accept a scalar (broadcast to 29
joints) or an explicit 29-value array.

## 13. Bring-up ladder

Each step is recorded; do not continue past a failure. Commands are given in the
sections referenced by each step.

0. **Offline readiness** (2.1). `deployment.twin --check` must report `READY`, or
   `NOT READY` only for reasons you have consciously accepted. Nothing below can
   succeed if the render or the ONNX check failed here.
1. **Environment and domain.** Record versions, `crc_backend`, the probe output and
   the tcpdump cross-check. Start the twin; manually move an arm and confirm the
   joints and the body follow, CRC failures stay zero, and the diagnostics render.
2. **Reference path.** Start the producer. The blue ghost should follow the
   operator. Record `clock_offset_seconds`, `reference_delay_seconds` and the frame
   age over several minutes; the offset must stay stable and the age must stay
   bounded.
3. **Shadow inference.** Watch the target and diagnostics; confirm inference time
   is inside the 20 ms budget and that this process has no command publisher or
   writer (vendor `rt/lowcmd` traffic may still exist). Rehearse one pause/resume
   here and check the HOLD and re-entry behaviour.
4. **Teleoperation, low dynamics.** First segment: standing, then a slow arm raise
   or a slow waist turn. Include one deliberate pause/resume. Record the commit,
   SDK/OS versions, domain, segment, observed diagnostics and any anomaly. Keep the
   `.npz` recording, the metrics JSON and a screenshot under the run directory on
   the board, not in the repository.

## 14. Boundaries

- The twin and a passing shadow run are not evidence that the policy can balance
  the real robot. Only supervised, recorded, low-dynamics segments count.
- The reference freshness checks use measured timestamps. Do not reuse the
  simulation-only `--ignore-sdk-timestamps` bypass.
- Nothing here starts the XRoboToolkit PC Service, changes a network interface, or
  modifies the stock controller's configuration.
- Redis has no authentication. The operator explicitly selected system Redis
  bound to `0.0.0.0` with `protected-mode no` on 2026-10-29. Client addresses
  remain `127.0.0.1` onboard and `192.168.103.74` on the PC; `0.0.0.0` is a
  server bind address, not a client destination. Remote clients require opt-in.

## 15. Deployment checkpoint: 2026-10-28, post-reboot onboard acceptance passed

**Not a completed teleoperation acceptance.** Board operations were initially
paused after an unexpected reboot and the appearance of another `revo2/sonic`
task with actuation enabled. Later, read-only twin and no-input shadow acceptance
resumed and passed. This project's teleop controller was not started. Do not
start it concurrently with another robot control task, and do not stop that
other task without its owner's approval.

After the operator powered the robot on again, SSH access returned. The runtime
was checksum-compared with the local tree; only this document needed syncing.
The dedicated Redis and read-only twin were restored in named tmux sessions,
and post-reboot offline/DDS/render/no-input-shadow acceptance passed. No teleop
or motion-ownership request was made, and the existing camera service was left
untouched. No `revo2/sonic` actuation process was found during this inspection;
that observation is not a guarantee that no other controller can start later.

**Remaining operator gate:** direct PC access was inconsistent in this agent
execution environment. Native `curl` homepage returned HTTP 200 and `redis-cli`
returned PONG, but Python TCP connections returned `Network is unreachable`,
and later curl JSON/MJPEG checks also failed to connect. SSH and board-local
checks continued to work. No network changes or bypass were applied. Before
Pico or teleop, the actual operator shell must pass the Python Redis check below
and complete real-input shadow. Do not equate onboard acceptance with an accepted
end-to-end Pico link.

### Version and records

- SSH target: `mondo-g1-6514`, user `unitree`.
- Runtime: `/home/unitree/lsy/supermimic`; existing venv/SDK were reused.
- Base commit: `7644cae561f236903f0e74e471b298eab5c55a8b`, plus uncommitted
  deployment changes. No commit was created.
- Policy SHA256:
  `6e50c20f94829364416a60be423a363886c6e06d9e8ab32582fe402322e9a05e`.
- Onboard records: `/home/unitree/lsy/supermimic-acceptance-20261028`.
  These include `assets.sha256`, `pip-freeze.txt`, `environment.txt`,
  `preflight-full-resolution.log`, `inference.json`, `domain-probe.log`,
  `twin-rendered-40s.json`, `readonly-acceptance-resumed.log`,
  `readonly-acceptance.json`, `shadow-no-input.json`, `shadow-no-input.log`,
  `twin-measured.jpg`, and the diagnostic/failed-attempt logs.
- Local copies of the resumed acceptance JSON, shadow metrics/log and JPEG are
  under `.cache/deployment/`. Keep these results until the onboard record is
  reachable and complete; they are not a duplicate runtime source tree.
- Final version artifacts use `final-deployment.patch`,
  `final-runtime-manifest.sha256`, `final-version.json` and `base-commit.txt`.
  The single patch includes tracked deployment edits and the required untracked
  preflight source/tests; unrelated `MODEL_ARCHITECTURE.md` is excluded. It is
  checked by applying it to base-commit file contents in a temporary directory
  and comparing every resulting changed file with the working tree. Temporary
  reconstruction files are removed, and deployed files are checksum-compared.
  These records supersede the three intermediate `orin-runtime-*.patch` files.
- Local hashes were rechecked against the resumed metrics:
  MJCF `a9922c0d522d0a3feb23699d32d3e92ce5e831c0bfb917f985cb8a9d21518737`;
  gains `f8a55437d66505a2be8bc6ccbd068ee1308aa1ffd593e96a7f0db3a5b777fd9b`.

### Historical results before the reboot

- Python 3.10.20, MuJoCo 3.17.0, ONNX Runtime 1.23.2, CycloneDDS Python 0.10.2,
  native Unitree CRC. Full-resolution EGL preflight: `READY; 0 warning(s)` at
  960x540, valid gains, policy `H=10`, `K=10`, finite actual inference output.
- CPU inference only, synthetic inputs, 20 warmups and 200 samples: median
  3.848 ms, p95 4.026 ms, maximum 4.153 ms; zero samples over 20 ms. This is not
  a complete live control-loop or balance test.
- Probed domains 0-32: only domain 0 on `eth1` matched, `mode_machine=5`.
  Passive tcpdump cross-check was not completed because capture permission was
  unavailable; no privileges or network settings were changed to bypass it.
- Rendered 40-second twin: 11,250 accepted states; zero CRC failures, invalid
  values, non-PR frames, tick regressions/resets or machine-mode changes. Final
  state age about 17.8 ms, render rate about 13.7 FPS. Both board-side HTTP and
  the development machine's HTTP homepage check later returned 200. MJPEG
  endpoint decoding was not completed.
- **Operator-approved exception:** 520 repeated ticks occurred in that twin run.
  A separate 10-second, read-only diagnosis saw 368 equal-tick pairs, all with
  different CRCs, no CRC failures or backward ticks. The operator explicitly
  accepted repeated ticks for this deployment's software acceptance. This is
  not evidence of unique per-message ticks or confirmed firmware semantics;
  zero regression/reset and fresh valid-state requirements remain unchanged.
- Redis 5.0.7 was installed by the operator. The dedicated instance bound only
  `127.0.0.1` and `192.168.103.74`, with persistence disabled. Board-side CLI
  PING passed; the operator confirmed a direct PC-side PONG. Python-client
  validation then failed on RESP3 `HELLO`, revealing a separate compatibility
  issue not covered by CLI PING.

### Resumed read-only acceptance: passed at 07:45 UTC

The bounded acceptance command completed successfully on 2026-10-28 at
07:45:12 UTC. The retained helper and JSON record establish the following:

- Board-side Python Redis PING passed before launching shadow. The operator's
  later development-machine `connect_redis('192.168.103.74', allow_remote=True)`
  PING also returned `True`. The earlier RESP3 failure is superseded by these
  successful Python-client checks. This is a historical PC check, not a current
  end-to-end guarantee; see the post-reboot connectivity limitation above.
- HTTP homepage and `/status.json` passed from the board. An actual frame from
  `/stream.mjpg` decoded to 960x540, mean brightness 95.61. The saved JPEG contains
  the measured robot, not a black frame. This does not verify visual joint
  correspondence or a current PC-side MJPEG connection.
- During the approximately 30-second sample, twin accepted-state count grew by
  19,682; all 29 measured joints were finite. Maximum sampled state age was
  28.52 ms (100 ms threshold), final age 3.86 ms, final render rate 13.73 FPS.
  Rendering works but did not achieve a sustained 15 FPS in this sample.
- CRC failures, invalid values, non-PR frames, tick regressions/resets and
  machine-mode changes stayed zero; `mode_machine=5`, native Unitree CRC.
  Repeated ticks remain the explicit operator-approved exception, not a zero
  anomaly result.
- Shadow used isolated channel `supermimic:orin-preflight-20261028`, with 26
  heartbeat samples and an advancing timestamp. It stayed `WAITING`, accepted
  19,664 states, and recorded zero sessions, policy steps and control steps.
- SIGINT produced exit code 0, final phase `STOPPED`, `writer=null`,
  `owner={"mode":"shadow","published":false}` and a released controller lease.
  The trailing SDK `[Reader] take sample error` was logged during teardown;
  it did not prevent metrics output, normal exit or lease release.

This passes no-input startup/transport/render/exit checks only. Real Pico input,
online policy timing, HOLD/re-entry, balance and motor control remain untested.

Local targeted regressions were rerun during this continuation: **144 passed,
1 skipped** across preflight, twin, controller, reference stream, lowstate and
domain probe tests. The skipped native-CRC test requires `unitree_sdk2py`, absent
from the local test interpreter; native CRC was separately verified onboard.
Earlier local Pico `--check` found required module specs and WBC assets, without
initializing the SDK or testing actual Pico data.

### Final post-reboot board checks and retained services

- `final-preflight.log`: `READY; 0 warning(s)`, full 960x540 EGL/JPEG,
  native CRC, valid gains and finite actual ONNX inference (`H=10`, `K=10`,
  first inference 5.23 ms). This is not a sustained live-cycle benchmark.
- `final-domain.log`: `eth1`, domain 0, 2,361 accepted states over 3 seconds,
  zero CRC failures, stable `mode_machine=5`. The earlier full 0-32 scan found
  only domain 0; this boot rechecked that candidate.
- `final-readonly-acceptance.json`: bounded 35-second sample; twin accepted
  count increased by 15,686, maximum sampled age 35.23 ms, final age 4.09 ms,
  29 finite measured joints, zero CRC/invalid/non-PR/backward/reset/mode-change
  counters. Repeated ticks increased by 744 under the already approved exception.
- Final twin render rate 13.48 FPS, not a sustained 15 FPS. Board-local homepage,
  JSON and MJPEG passed; `final-twin-measured.jpg` decoded to 960x540 with mean
  brightness 95.71. Manual joint correspondence is still required.
- `final-shadow.json` / `final-shadow.log`: isolated channel
  `supermimic:orin-final-20261028`, 30 strictly advancing heartbeat samples,
  21,569 accepted states, `WAITING`, zero policy/control steps and sessions.
  SIGINT exit 0, final `STOPPED`, `writer=null`, no ownership/publication,
  controller lease released. No synthetic reference was sent to the formal
  channel, whose reference/controller keys were absent at startup.
- Redis 5.0.7 is retained in `supermimic-redis`, bound only to `127.0.0.1` and
  `192.168.103.74:6379`, `save=""`, `appendonly=no`; board Python PING passed.
  The read-only twin is retained in `supermimic-twin`, listening only on
  `192.168.103.74:8080`. Logs are `final-redis.log` and `final-twin.log`;
  `final-services.json` records exact commands. `final-twin-exit.json` will be
  written when the running twin exits, not before.
- `final-environment.json` and `final-pip-freeze.txt` record current dependencies
  and the native DDS library prefix. No environment was reinstalled.
- After checking process references, removed onboard `orin_diagnose_state.py`
  and `orin_accept_readonly.py`, and local `.cache/deployment/orin_accept_readonly.py`.
  Acceptance logs/JSON/JPEG remain; NAS was not used or modified. Final cleanup
  and version records identify removed intermediate patches separately.

The board-side deployment/housekeeping scope is separate from the remaining
manual PC Python connectivity, live Pico, HOLD/re-entry and low-dynamics motor
acceptance gates. Services are not boot services: after another reboot, inspect
and restore Redis/twin rather than assuming they survived. Never auto-start
teleop after reboot.

## 16. Operator handover: verified parameters, manual gates

**Current startup revision:** measured-q linear preparation -> `STAND_HOLD`
waiting for local **s + Enter** -> direct standing-policy takeover ->
`STANDING/input_ready`, in both modes. A positive configured policy blend inserts
`POLICY_BLEND`, but the default is zero. This revision postdates the board tests
in sections 15/17. `STANDING/input_ready` and s are software/operator gates, not
measured balance or stability confirmation. First-session suspended-pose matching
is removed; subsequent reentry checking remains. The later operator-requested
change removes live expiring leases and reference time limits entirely (section
4). `--max-gap`, `--stale-timeout` and producer `--timeout`, and onboard
`--reference-timeout`, `--hold-timeout`, `--max-reference-delay` are removed;
do not copy them from earlier command lines. Heartbeat remains independent.
Redis sockets remain unbounded only for explicitly remote hosts. Long network
waits can still stall the producer; no 50 Hz input or robot stability is promised.
Historical no-input zero-policy-step
records in section 15 describe the old startup implementation only.

The following commands use the verified domain and paths. They were checked
against the CLI but **not executed as live Pico or teleop runs**. Complete the
operator PC checks and Stage A before Stage B. The retained twin is at
`http://192.168.103.74:8080/`; current board-local access passed, while stable
operator PC access still needs confirmation. No command below starts the
XRoboToolkit PC Service for you.

### Inspect the retained read-only services

On the development machine:

```bash
ssh mondo-g1-6514
```

Then on the board:

```bash
cd /home/unitree/lsy/supermimic
tmux list-sessions
ss -ltnp
tmux capture-pane -pt supermimic-redis -S -100
tmux capture-pane -pt supermimic-twin -S -100
.venv/bin/python -c 'from deployment.streaming.protocol import connect_redis; client = connect_redis(); print(client.ping()); client.close()'
```

These project-owned sessions were running at final onboard acceptance; recheck
after a reboot or before use. Inspect a session before sending keys. To stop only an identified
project-owned twin, use `tmux send-keys -t supermimic-twin C-c`. Stop the dedicated
Redis with `tmux send-keys -t supermimic-redis C-c` only after all producers,
controllers and twins using it have stopped and no other application depends on
it. Do not use a broad `pkill`, flush Redis, or stop another controller.

In the **actual Pico operator terminal**, verify Python-client connectivity, not
only redis-cli, before starting either stage:

```bash
cd /home/sia_luo/Project/supermimic
.venv/bin/python -c 'from deployment.streaming.protocol import connect_redis; client = connect_redis("192.168.103.74", allow_remote=True); assert client.ping(); client.close(); print("Python Redis PING OK")'
```

If this fails or the twin page cannot be reached reliably, stop here and resolve
the management-network/terminal access issue. Do not launch teleop merely
because SSH or board-local Redis works.

### Stage A: real Pico with shadow, no motor commands

First, on the board in a foreground terminal; keep this shell open so its output
directory remains known:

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

In the shadow controller terminal, wait for `STAND_HOLD`, inspect diagnostics,
then type `s` + Enter to exercise policy handover without publishing motors.
After shadow shows `STANDING` and `input_ready=true`, on the operator PC with Pico tracking and the
XRoboToolkit PC Service already working:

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

Press right A to begin a reference session. Before proceeding:

- Manually check the measured joint/body correspondence on the twin and confirm
  the blue ghost follows real Pico motion with correct left/right and axes.
- Observe timestamp offset, source age and reference delay for several minutes;
  they must stay stable/bounded, with no timestamp-bypass flag.
- Confirm actual policy steps advance, diagnostics remain finite, and inference
  and complete control-cycle timing meet the 20 ms budget while the twin runs.
- Rehearse A pause into HOLD and A resume/re-entry; inspect any refused re-entry.
  Confirm shadow metrics still report no writer and no publication.

Exit Pico with left X (or Ctrl-C), then stop shadow with `q` + Enter or Ctrl-C.
Check its metrics and controller-lease release. Both must be stopped before
changing to teleop. No-input `WAITING` acceptance does not satisfy these gates.

### Stage B: supervised low-dynamics teleop with recording

**Only the operator may run this after Stage A passes**, the other control task
has been stopped by its owner, and onsite support/clearance/hardware emergency
stop are ready. Launching this command immediately authorizes ownership release
and measured-pose holding, before any Pico A press. It is not an idle arm step.

On the board, in a foreground terminal:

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

Then restart the same PC producer command from Stage A and press A only when the
onsite operator is ready. Begin with standing and a slow arm raise or waist turn;
include one deliberate pause/resume. Keep the recording, metrics, a screenshot,
exact version/patch and the operator's observations under the output directory.

Stop the board controller with `q` + Enter or Ctrl-C; exit the producer with left
X. **A is pause/resume, not emergency stop.** Loss of DDS feedback does not
automatically stop the command writer, and stopping Pico alone does not stop the
controller. Software exit does not restore the original vendor control mode and
cannot replace onsite hardware emergency-stop procedures. No live teleop or
real-robot balance/safety acceptance has been performed by this plan.

## 17. Shadow continuation: 2026-10-29, functionality passed; timing not accepted

This checkpoint supersedes earlier pending-sync statements for the deployed live
runtime, but is **not** approval to start teleop. No motor writer or ownership
request was created in these checks.

- The onboard adapter now uses `robot/features.py` for its single-robot NumPy
  observation/history/current-goal path. Ten parity tests compare randomized
  features, endpoint velocities and degenerate headings with the shared torch
  training contract. The policy, feature scales and joint order are unchanged.
  The focused local suite passed 223 tests before the Redis batching follow-up;
  that follow-up also passed its focused controller/feature tests.
- Owner validation and status write now share one Redis Lua operation, retaining
  identity checks and the separate two-second status heartbeat TTL. There are no
  expiring live ownership leases or reference-age stops, as requested.
- `shadow-20261029-standing.json`: 1,431 no-input policy steps, zero discarded
  outputs, zero CRC/invalid/backward/reset/mode-change counters, no writer,
  software standing readiness and normal `--seconds` exit. Median tick 19.64 ms,
  p95 23.51 ms, maximum 30.58 ms; 651 ticks over 20 ms. The sample collector had
  a teardown TTL assertion failure after exit; these are the controller's saved
  results, not a claim that every collector assertion passed.
- `shadow-20261029-dynamic.json` and `-checkpoints.json`: synthetic references on
  isolated `supermimic:dynamic-shadow-20261029`, with real DDS measured feedback
  and the read-only twin running concurrently. First TRACKING, a four-second
  no-input gap with continuing inference, explicit pause/HOLD, and accepted
  REENTRY back to TRACKING were checked. Normal exit, zero discarded outputs,
  no writer/publication, and both owner locks released. This is not Pico tracking
  or GMR qualification. Median tick 19.59 ms, p95 24.16 ms, maximum 29.67 ms;
  614 ticks over 20 ms. **The 20 ms timing requirement did not pass.**
- A bounded scheduling comparison (`shadow-20261029-scheduling.json`) used a
  one-millisecond Python thread-switch interval. It still measured p95 23.05 ms,
  so that experimental setting was not made a default.
- All files/results remain under the existing acceptance directory. No temporary
  diagnostic script was installed. The separate local REVO2 hand-visual work was
  not deployed: the board twin keeps its existing visual implementation with
  only the live decoder call adapted, recorded in
  `shadow-20261029-twin-decoder-update.json`.

The retained read-only twin is at `http://192.168.103.74:8080/`. A formal-channel
shadow session can be used for the actual Pico/GMR checks; inspect its phase,
`adapter.policy_steps`, `policy_frequency_hz`, reference age and diagnostics.
Software `STANDING` does not mean the suspended shadow robot physically stood.
Before live teleop, resolve control-period overruns and complete real Pico
tracking, joint correspondence and pause/reentry checks. Synthetic success and
approximately 50 Hz average throughput are not evidence of bounded latency.

## 18. Fixed-pose startup and shutdown repair (synced 2026-10-30)

The operator's `teleop-Bm1f5pIV` attempt showed unexpected motion before Pico
input, with the former policy-driven preparation path. It also exposed shutdown
teardown while the damping writer was still publishing after repeated Ctrl-C.
Section 17's shadow results describe that older startup behavior, not validation
of this repair. Do not repeat the earlier motor test on the assumption that a
shadow functionality pass proved standing stability.

That 2026-10-30 revision implemented frozen-endpoint preparation, manual s
confirmation, a two-second quintic policy handover and ordered shutdown. The
current measured-q/direct-takeover defaults in sections 8 and 16 supersede its
preparation and handover details; the historical record is retained to identify
what the cited board run actually exercised. It added `standing_joint_position`,
startup diagnostic/confirmation status, joined/error writer statistics, and a
nested SIGINT cleanup shield. Tests exercise immutable
ramp endpoints, no policy execution during preparation/hold, no Pico before
confirmation/handover, inference-gap recovery, blocked publishing/damping,
repeated SIGINT, launch failure and partial-runtime cleanup. They use mocked
measurements/publishers and local threads only, not a robot.

The repair was synced on 2026-10-30 while no deployment controller/twin was
running. It includes `robot/lifecycle.py`, updated `control.py`, `lowcmd.py`,
`gains.py`, the gains profile and focused tests. Independent local REVO2 visuals
were not copied. Existing SDK, Redis configuration, camera and prior experiment
records were preserved. No teleop, motor writer or ownership request was started.

- Local focused regression: 118 passed. The earlier complete offline suite had
  446 passed, 3 skipped and one known independent REVO2 visual-scene failure;
  this is not a claim that all repository tests pass.
- Board offline check: `smooth-20261030-preflight.log`, READY / zero warnings,
  EGL 960x540/JPEG, native CRC and actual finite ONNX inference.
- `smooth-20261030-shadow-check.json`: isolated channel, 112 status samples,
  PREPARING -> STAND_HOLD -> explicit test s input -> POLICY_BLEND -> STANDING.
  This is a historical run of the superseded nonzero-blend revision, not evidence
  for the current measured-q/direct-takeover path.
  Policy steps were zero before confirmation, then 583; zero discarded outputs,
  `writer=null`, no publication, normal exit 0 and owner lock released.
  The test s was injected into a pseudo-terminal for shadow only, not teleop.
- Full tick median 11.79 ms, p95 18.19 ms, maximum 21.48 ms, 6 ticks above 20 ms
  in this short run without the concurrent twin. This is not a hard-real-time
  or concurrent-load qualification, nor actual Pico/physical standing validation.
- Exact effective version is recorded in `smooth-20261030-effective.patch` and
  `smooth-20261030-effective-version.json` outside the source tree. Reconstruction
  is checked against base-commit contents; necessary untracked files are included.
- Bilingual startup instructions are `deployment/README.md` and
  `deployment/README.zh-CN.md`. Redis is retained; no test controller or twin is
  left running by this sync. Start the foreground programs from the Quick Start.

Stop old controllers by their owner before future updates. Real-robot pose,
gains, support and closed-loop stability remain unverified; smoothing does not
by itself establish safety.
