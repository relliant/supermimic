# 部署可视化中的 BrainCo Revo2 手部

独立的 MuJoCo 策略运行器（`deployment.sim2sim`）和只读机器人孪生（`deployment.twin`）可以绘制 BrainCo Revo2 手部，以替代 Unitree 描述文件自带的模压橡胶手。

这**只是显示上的改动**。它存在的目的只是让画面与装配该手部的硬件一致，不触碰训练好的策略，也不改变用于检查策略的仿真物理。

## 什么改变，什么不变

| 项目 | 开启 Revo2 视觉 | 关闭 Revo2 视觉 |
| --- | --- | --- |
| 绘制的手部几何 | Revo2，手指姿态焊接固定 | 原厂模压橡胶手 |
| 模型质量 | 33.341143 kg | 33.341143 kg |
| `nv` / `njnt` / 关节顺序 | 35 / 30，不变 | 35 / 30，不变 |
| 接触、增益、armature | 不变 | 不变 |
| 观测/动作契约 | 99D / 29D，不变 | 相同 |

手部以**纯视觉几何**加入：每个 geom 都是 `contype=conaffinity=0`，密度为零，并挂接在已有的 `left/right_wrist_yaw_link` 刚体下。原厂橡胶手的 geom 被移除，因此只绘制一只手；该刚体保留自身的惯性，所以质量不受影响。

需要了解的后果：

- 手指不能动，其姿态已烘焙进资源（见下文）。
- 手部没有碰撞几何，与被替换的占位物完全一样。
- 这里的内容不被控制器、DDS 桥接或导出的策略 bundle 使用。`--mjcf` 和 `--gains` 仍指向 `data/g1_description/g1_29dof.xml`。
- 手的质量*不会*加入仿真。只有当你确实想要一个手腕处更重的模型（这会改变策略行为）时才应包含它。

## 如何启用

两个工具都接受 `--visual-hands {revo2,none}`；默认值为 `revo2`：

```bash
.venv/bin/python -m deployment.sim2sim --policy <ckpt.onnx> ... --visual-hands none
.venv/bin/python -m deployment.twin --interface eth1 --domain <verified> ... --visual-hands none
```

若资源缺失，工具会打印警告并改绘橡胶手而不是失败，监控页面因此仍能启动。

## 生成资源

合并工具是 `tools/attach_revo2_hands.py`。它需要外部的 `revo2_description` ROS 包（第三方，未内嵌），并写出两个文件：

```bash
.venv/bin/python tools/attach_revo2_hands.py \
  --revo2-dir /path/to/revo2_description \
  --finger-pose open            # 或：grasp
```

| 输出 | 作用 |
| --- | --- |
| `data/g1_description/g1_29dof_revo2.urdf` | 合并后的机器人描述，29 个关节，供检查 |
| `data/g1_description/g1_29dof_revo2_hands.xml` | 部署工具绘制的仅手部 MuJoCo 资源 |
| `data/g1_description/meshes/revo2_{left,right}_hand/*.STL` | 从该包复制的手部网格 |

合并后的 URDF 不被部署运行时使用；它是合并过程（安装变换、焊接角度、质量）的可审计结果。运行时只读取仅手部 MJCF，其中每只手在其法兰位姿处有一个刚体，共 37 个视觉 geom。

`--finger-pose` 选择焊接姿态；单个角度可用 `--set JOINT=RADIANS` 固定，超出 URDF 限位的角度会被拒绝。

### 安装

默认安装复用 G1 手腕法兰（`wrist_yaw_link` 坐标系中的 `*_hand_palm_joint`，`0.0415 ±0.003 0`），并旋转每只手，使其在法兰坐标系下满足：

| Revo2 轴 | 映射到 | 含义 |
| --- | --- | --- |
| +Z | 法兰 +X | 手指沿前臂方向 |
| +X（掌心/屈曲侧） | 向内：左侧 −Y，右侧 +Y | 掌心朝向身体 |
| +Y（拇指侧） | 左侧 −Z，右侧 +Z | 拇指朝上 |

在 URDF 的 roll/pitch/yaw 中，左手为 `(-π/2, 0, -π/2)`，右手为 `(π/2, 0, π/2)` —— 即 `Rx(±90°) · Ry(90°)`，而不是单一的 Y 旋转：正是绕前臂轴的 roll 让掌心向内而不是朝下。工具在启动时断言该矩阵，因此修改欧拉角数值不会在手指仍朝前的情况下手部被悄悄滚转。

这遵循 `robot_data_quality_web` 查看器生成器的约定（`scripts/prepare_robot_assets.py` + `tests/test_robot_assets.py`，后者独立于任何欧拉角计算来断言解剖学矩阵）。在实测真实适配器后，可用 `--mount-rpy`（双手）、`--left-mount-rpy` / `--right-mount-rpy` / `--mount-xyz` 覆盖；覆盖值原样应用，不针对解剖学矩阵做检查。

工具会自检：合并后的 URDF 必须恰好编译出 29 个铰链关节，仅手部资源必须编译出零关节，且只包含无质量、不碰撞的 geom。

## 实际执行的验证

使用 `ckpt_020000.onnx` 在 `walk1_subject1` 上运行 2 s，无头模式，`--no-realtime`：

- 关节 RMSE、根 RMSE 和最小根高度在 `--visual-hands revo2` 与 `--visual-hands none` 下完全相同（`0.1004801524` rad、`0.0164241226` m、`0.7818325102` m），力矩裁剪次数为零。
- 模型质量保持 `33.341143 kg`；`nv`、`njnt`、`nbody`、刚体惯量和刚体坐标系不变，未新增碰撞 geom。
- 全部 37 个手部网格的落点与独立参考实现一致：重放 `robot_data_quality_web` 的 `hand_profiles.json` 安装 + 关节 + 视觉链，并在手腕坐标系比较网格包围盒角点，结果为 `2.0e-9` m。
- 带与不带叠加层的离屏渲染只在手部区域有差异，橡胶手不再可见。

手动复核时，请比较网格*顶点*或包围盒，而不是 `geom_xpos`：MuJoCo 在编译时会把网格 geom 重定位到网格质心，因此即使绘制正确，`geom_pos` 也不是作者写的视觉原点。

这是显示检查，不是硬件资格认证：真实安装适配器和实际手部姿态尚未与机器人比对测量。
