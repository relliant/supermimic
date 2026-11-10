# 部署文档（中文）

本目录包含 [deployment/docs](../) 下全部文档的中文译本。英文原文仍在上层目录，两者内容一一对应。

| 中文文档 | 英文原文 | 内容 |
| --- | --- | --- |
| [NATIVE.md](NATIVE.md) | [NATIVE.md](../NATIVE.md) | G1 EDU 29 自由度板载部署：bundle 导出、原生构建、DDS 闭环、硬件边界 |
| [ORIN_TELEOP.md](ORIN_TELEOP.md) | [ORIN_TELEOP.md](../ORIN_TELEOP.md) | G1 Orin 孪生与真实机器人遥操作：环境、Redis、domain、影子与遥操作流程 |
| [PICO.md](PICO.md) | [PICO.md](../PICO.md) | Pico 带缓冲遥操作（仅本地 MuJoCo） |
| [REFERENCE_STREAM.md](REFERENCE_STREAM.md) | [REFERENCE_STREAM.md](../REFERENCE_STREAM.md) | 独立参考生产者协议（仿真） |
| [REVO2_HANDS.md](REVO2_HANDS.md) | [REVO2_HANDS.md](../REVO2_HANDS.md) | 部署可视化中的 BrainCo Revo2 手部 |
| [SIM2SIM.md](SIM2SIM.md) | [SIM2SIM.md](../SIM2SIM.md) | 独立 MuJoCo 中的 ONNX 策略可视化 |
| [SIMULATION.md](SIMULATION.md) | [SIMULATION.md](../SIMULATION.md) | 隔离的 MuJoCo SDK2 桥接 |
| [THIRD_PARTY.md](THIRD_PARTY.md) | [THIRD_PARTY.md](../THIRD_PARTY.md) | 依赖与参考来源；含 Unitree SDK2 许可证原文（保留英文） |
| [VALIDATION.md](VALIDATION.md) | [VALIDATION.md](../VALIDATION.md) | 部署验证记录 |

## 翻译约定

- 代码、命令行、路径、JSON 字段名与命令行标志保持原文，不做翻译。
- 章节层级、表格结构与英文版逐一对应。
- [THIRD_PARTY.md](THIRD_PARTY.md) 中的 Unitree SDK2 BSD 3-Clause 许可证保留英文原文，中文译文不构成替代。
- 翻译基于 2026-11-05 的工作区版本（含当时未提交的 `ORIN_TELEOP.md`、`SIM2SIM.md` 改动）。若英文原文更新，请以英文版为准并同步更新本目录。
