# 依赖与参考来源

新的部署实现引用但**不内嵌、不修改** `~/Project/GR00T-WholeBodyControl/gear_sonic_deploy`。它的 C++ SDK2 传输层、消息约定和线程设计为本独立适配器提供了参考。SONIC 的模型权重、规划器、token 编码器及其控制器可执行文件均未在此重新分发。

可用的参考目录没有可访问的 Git 元数据，因此不虚构任何 commit。实现期间记录的 SHA256 标识如下：

- `gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/robot_parameters.hpp`：
  `073f8d04f292473851b6f0b923e6af7b2dc0686658eba19a8deab08c839e4fb1`
- `gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp`：
  `0a0c3375fbeac21959a3d1ffd7931177853382f3b60a503f1c6466f2af7a524f`
- `gear_sonic_deploy/thirdparty/unitree_sdk2/include/unitree/idl/hg/LowState_.hpp`：
  `e01be29667100a6f2cd829b3ea8a90f846271b20a0cde96331ceecfb4d46e042`
- `gear_sonic/utils/mujoco_sim/unitree_sdk2py_bridge.py`：
  `9873d67aa6b9dcbe2ceba2c9d0a8810ba0e303fbd3fc3a6bcfde24fb111ab3a3`

SDK2 通过 `SDK2_ROOT` 外部链接。ONNX Runtime、Eigen、OpenSSL、nlohmann-json、CycloneDDS、Python SDK2、MuJoCo、NumPy、PyTorch 和 ONNX 均为需单独获取的依赖。打包二进制文件及相关共享库时，请保留它们的许可证声明。CMake 不会自动下载这些依赖。链接 Unitree SDK2 库的发行版本必须附带下方 SDK2 许可证。LAFAN1 参考动作片段保留其独立的 CC BY-NC-ND 4.0 限制；本仓库的许可证不会对这些数据重新授权。

## Unitree SDK2：BSD 3-Clause 许可证

> 以下为许可证原文，具有法律效力；中文译文不构成替代。

Copyright (c) 2016-2023 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics")
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
