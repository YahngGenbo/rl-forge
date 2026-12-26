# C++ 推理运行时

这是「Python 训练 + C++ 推理部署」路线的部署端：

```text
PyTorch 训练（DQN / PPO / DDPG / TD3 / SAC）──► rl_lab.deploy 导出 ──► policy.rlp / policy.h ──► C++ 零依赖推理
```

当前版本覆盖**确定性 MLP 策略**：输入是一维 `float32` 观测向量，输出动作或 Q 值向量。
CNN、RNN、随机采样策略尚未支持。运行时使用标准 C++17 与动态内存，定位为 PC、ROS 2 节点和 Linux 单板；
无堆、无异常、定点量的 MCU 版本是后续里程碑。

## 目录

```text
cpp/
├── CMakeLists.txt
├── include/rl_deploy/mlp_policy.hpp   # 公开 C++ API
├── src/mlp_policy.cpp                 # 权重加载、校验、前向推理
├── tools/infer_demo.cpp               # 命令行推理工具 rl_deploy_infer
└── tests/test_mlp_policy.cpp          # 无第三方依赖的 C++ 单元测试
```

相关 Python 代码在 `src/rl_lab/deploy/`，示例导出脚本在 `scripts/export_demo_policy.py`。

## 构建与运行

需要 CMake >= 3.16 和支持 C++17 的编译器。当前 conda 环境 `rl-forge` 已安装
`cmake`、`ninja`，本机编译器为 `C:\mingw64\bin\g++.exe`。重建环境时可先执行
`pip install cmake ninja` 安装构建工具。

```powershell
conda activate rl-forge
cd E:\code\rl-forge

cmake -S cpp -B build/cpp -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp
ctest --test-dir build/cpp --output-on-failure
```

Linux / macOS 可以省略 `-G Ninja`，使用默认的 Makefiles 生成器：

```bash
cmake -S cpp -B build/cpp -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp
ctest --test-dir build/cpp --output-on-failure
```

生成物：

- `build/cpp/librl_deploy.a`：静态库（Windows 下为同名 `.a`，可被 MinGW g++ 直接链接）
- `build/cpp/bin/rl_deploy_infer(.exe)`：命令行推理工具
- `build/cpp/bin/rl_deploy_tests(.exe)`：C++ 单元测试

## 快速体验：导出 → 推理

```powershell
# 导出一个随机初始化的 4 -> 16(tanh) -> 2(tanh) 小网络，仅用于验证链路，不是训练好的策略
python scripts/export_demo_policy.py --out-dir build/demo_policy

.\build\cpp\bin\rl_deploy_infer.exe .\build\demo_policy\demo_policy.rlp 0.01 -0.02 0.03 -0.04
```

实测输出：

```text
0.376381844 0.0603021905
```

Linux / macOS 使用 `./build/cpp/bin/rl_deploy_infer`。命令行参数为
`rl_deploy_infer <policy.rlp> <obs_0> ... <obs_N>`，输出一行空格分隔的动作值。

## 从 Python 导出

`LinearLayer` 的权重形状是 `(out_features, in_features)`，与
`torch.nn.Linear.weight` 一致；偏置形状 `(out_features,)`，与 `torch.nn.Linear.bias` 一致，
因此可以直接用 `layer.weight.detach().cpu().numpy()` 构造。

```python
import numpy as np

from rl_lab.deploy import LinearLayer, export_policy, export_policy_header

layers = [
    LinearLayer(
        weight=np.array([[1.0, -2.0], [0.5, 3.0]], dtype=np.float32),
        bias=np.array([0.25, -0.5], dtype=np.float32),
        activation="tanh",
    ),
    LinearLayer(
        weight=np.array([[2.0, -1.0]], dtype=np.float32),
        bias=np.array([0.1], dtype=np.float32),
        activation="identity",
    ),
]

# 可直接由 C++ 命令行工具读取
export_policy("build/policy/tiny.rlp", layers)

# 也可导出 C/C++ 头文件用于无文件系统场景
export_policy_header("build/policy/tiny_policy.h", layers, prefix="tiny_policy")
```

对应的期望输出：观测 `[0.5, -1.5]` → `[3.09763908]`。

约定与注意事项：

- 激活函数仅支持 `"identity"`、`"relu"`、`"tanh"`，区分大小写，每层一个。
- 导出时权重会被转换为 `little-endian float32`；`float64` 输入会损失精度，非有限值（NaN/Inf）会被拒绝。
- 第一层输入维度必须等于观测维度，相邻层必须首尾相接，最多 64 层。
- 校验失败时抛 `ValueError` 或 `TypeError`，不会写出文件。
- **动作缩放**：若训练端策略为 `a = scale * tanh(z) + action_bias`，**不能**把 `scale` 折叠进 `tanh` 之前的权重
  （`tanh(scale * z) ≠ scale * tanh(z)`）。正确做法是在 `tanh` 层之后追加一个对角线性层
  `a = diag(scale) · tanh(z) + action_bias`；`mlp_to_linear_layers(..., output_scale=..., output_bias=...)`
  会自动生成这一层。DDPG、TD3、SAC 的 `export_layers()` 已使用该逻辑。
- **观测归一化**：当前算法与导出器不包含 running mean/std 观测归一化；若自行加入，需在导出前把归一化折叠进第一层权重与偏置（后续可提供自动工具）。
- **DQN**：用 `identity` 输出头导出 Q 网络，C++ 端对返回向量取 `argmax` 即 greedy 动作（辅助函数尚未封装）。
- 当前仅支持全连接 MLP 和确定性推理，不含分布采样、隐状态或卷积层。

### 导出训练好的 checkpoint

`DQN / PPO / DDPG / TD3 / SAC` 的 `best.pt`、`final.pt` 等检查点都可以直接导出：

```powershell
python scripts/export_checkpoint.py `
  --checkpoint benchmarks/runs/dqn_cartpole/seed_0/best.pt `
  --output build/policy/dqn_cartpole.rlp `
  --header build/policy/dqn_cartpole.h `
  --prefix dqn_cartpole
```

- DQN/Double/Dueling：导出贪心 Q 网络，C++ 输出各动作 Q 值，取 `argmax` 即 greedy 动作。Dueling 头会被重写为等价的线性组合层。
- PPO：导出演员网络，离散环境输出 logits（取 `argmax`），连续环境输出高斯均值（不包含边界裁剪）。
- DDPG/TD3/SAC：导出确定性演员，`tanh` 输出后的 `scale`/`bias` 通过追加的对角线性层精确表示，C++ 输出即裁剪到动作边界内的确定性动作。

## `RLP1` 二进制格式

所有整数和浮点数均为小端序（little-endian）。

| 偏移/顺序 | 类型 | 说明 |
|---|---|---|
| 0 | 4 字节 | magic：ASCII `RLP1` |
| 4 | uint32 | version = `1` |
| 8 | uint32 | `input_dim` 观测维度 |
| 12 | uint32 | `output_dim` 最终输出维度 |
| 16 | uint32 | `num_layers` 层数（1..64） |
| 每层 | uint32 × 3 | `in_dim`、`out_dim`、`activation` |
| 每层 | float32 × `out_dim * in_dim` | 权重，行优先 `[out][in]` |
| 每层 | float32 × `out_dim` | 偏置 |

`activation`：`0 = identity`，`1 = relu`，`2 = tanh`。各层数据依次紧密排列，文件末尾不允许有多余字节。
`src/rl_lab/deploy/mlp.py` 的模块文档字符串中有同一份格式说明。

## C++ API

```cpp
#include "rl_deploy/mlp_policy.hpp"

// 从文件加载；格式/IO 错误抛 rl_deploy::PolicyError（继承 std::runtime_error）
rl_deploy::MLPPolicy policy = rl_deploy::MLPPolicy::from_file("build/policy/tiny.rlp");

// 或者从内存加载（例如由 export_policy_header 生成的数组）
// rl_deploy::MLPPolicy policy = rl_deploy::MLPPolicy::from_bytes(data, data_len);

std::vector<float> observation{0.5F, -1.5F};
std::vector<float> output = policy.forward(observation);  // 维度错误抛 std::invalid_argument
std::size_t n = policy.parameter_count();
```

`MLPPolicy` 公开接口：

| 接口 | 说明 |
|---|---|
| `static MLPPolicy from_bytes(const std::uint8_t* data, std::size_t size)` | 从 `RLP1` 字节流加载并完整校验 |
| `static MLPPolicy from_file(const std::string& path)` | 读取 `.rlp` 文件并加载 |
| `forward(const std::vector<float>&)` | 向量输入推理，返回输出向量 |
| `forward(const float*, std::size_t)` | 连续缓冲区输入推理 |
| `input_dim()` / `output_dim()` / `num_layers()` / `parameter_count()` | 模型元信息 |

加载时会校验 magic、版本、维度范围、层级维度衔接、最终输出维度、激活 id、权重有限性、数据截断和尾随字节；
`forward` 是 `const` 且只使用局部临时向量，加载完成后多线程并发推理安全。

## 无文件系统：使用生成的 C 头文件

`export_policy_header` 生成的是标准 C 头文件，内容为一段序列化后的 `unsigned char` 字节数组：

```cpp
#include "demo_policy.h"
#include "rl_deploy/mlp_policy.hpp"

const rl_deploy::MLPPolicy policy =
    rl_deploy::MLPPolicy::from_bytes(demo_policy_data, demo_policy_data_len);
const auto action = policy.forward(std::vector<float>{0.01F, -0.02F, 0.03F, -0.04F});
```

生成数组名默认为 `<prefix>_data`，长度为 `<prefix>_data_len`，头文件保护宏为
`RL_DEPLOY_<PREFIX大写>_DATA_H`。`prefix` 必须是合法 C 标识符。

## 测试

- C++：`ctest --test-dir build/cpp --output-on-failure`，覆盖三层激活、文件加载、内存加载、
  截断/尾随字节/错误 magic/错误版本/未知激活/非有限权重/维度不匹配等。
- Python：`python -m pytest -q`。其中 `tests/test_deploy.py` 覆盖二进制布局、非法层校验、
  头文件字节一致性，以及自动发现已编译的 C++ 可执行文件后进行真实端到端比对（找不到二进制时跳过）。
- CI 的 `cpp` job 会编译 C++、运行 `ctest`，再跑 Python 测试并将 `RL_DEPLOY_INFER` 指向编译产物。

## 后续

- [ ] M1：Python 训练端实现 DQN/PPO/SAC 后，为各算法提供从 checkpoint 到 `LinearLayer` 的导出封装
- [x] 动作缩放导出（DDPG/TD3/SAC `export_layers()` 追加对角线性层）
- [ ] 观测归一化自动折叠工具
- [ ] 无堆/无异常的固定容量 MCU 推理版本（面向 ESP32-S3 / STM32）
- [ ] 量化与实测内存/时延 benchmark
- [ ] ROS 2 节点集成
