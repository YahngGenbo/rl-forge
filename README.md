# rl-forge

**从零实现强化学习算法与可复现实验。**

训练端只基于 PyTorch 与 Gymnasium，不使用 Stable-Baselines3、RLlib、Tianshou 等现成强化学习框架；部署端提供零第三方依赖的 C++17 推理运行时。

[![CI](https://github.com/YahngGenbo/rl-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/YahngGenbo/rl-forge/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)](CHANGELOG.md)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29%2B-2E8B57)](pyproject.toml)
[![C++](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](cpp/CMakeLists.txt)

> [!NOTE]
> **v1.0.0 已发布。** DQN（Double / Dueling）、PPO、DDPG、TD3、SAC 均已从零实现，具备配置驱动的训练/评估 CLI、5 个随机种子 × 5 个算法/环境组合的真实基准结果、中文算法笔记，以及从训练检查点到 C++ 推理的完整部署链路。

## 项目简介

仅个人学习中突发奇想，这个项目希望做到三件事：


- **可复现**：配置驱动、固定随机种子、统一日志、多随机种子评测，让结果可被他人重跑。(自备自用，效果可能较为鸡肋)
- **C++推理**：训练在 Python 完成，策略可导出为 `.rlp` 权重或 C/C++ 头文件，由纯标准库 C++ 推理，面向 PC、ROS 2 与嵌入式部署。

## 基准结果速览

5 个随机种子，每个评估点运行 10 个固定种子的确定性评估回合。完整协议、逐 seed 明细、局限说明与原始 CSV 见 **[实验报告](docs/experiments.md)** 与 [benchmarks/results/](benchmarks/results/)。

| 算法 | 环境 | 每 seed 训练步数 | Best eval return（mean ± std） | Final eval return（mean ± std） |
|---|---|---:|---:|---:|
| **DQN (Double + Dueling)** | CartPole-v1 | 60,000 | **500.0 ± 0.0** | 255.0 ± 200.1 |
| **PPO** | CartPole-v1 | 102,400 | **498.1 ± 2.5** | 391.9 ± 129.3 |
| **DDPG** | Pendulum-v1 | 60,000 | -123.1 ± 8.5 | -127.2 ± 9.3 |
| **TD3** | Pendulum-v1 | 60,000 | -123.2 ± 8.6 | -127.0 ± 9.3 |
| **SAC（自动温度）** | Pendulum-v1 | 40,000 | **-122.0 ± 8.0** | **-122.3 ± 8.2** |

- **Best**：训练中在每个固定评估集上表现最好的检查点（`best.pt`）的评估均值，再对 5 个 seed 求均值与总体标准差。
- **Final**：训练结束时的检查点（`final.pt`）在同一评估协议下的结果。CartPole 上部分 seed 达到满分后继续更新会回落，因此同时披露两种口径，不隐藏训练后期的不稳定性。
- Pendulum-v1 每回合固定 200 步，回报越高（越接近 0）越好；随机策略约 $-1200$。CartPole-v1 满分为 500。

### CartPole-v1 学习曲线

![CartPole-v1 学习曲线：DQN 与 PPO](docs/assets/curves_cartpole_v1.png)

### Pendulum-v1 学习曲线

![Pendulum-v1 学习曲线：DDPG、TD3 与 SAC](docs/assets/curves_pendulum_v1.png)

实线为跨 seed 均值，阴影为 ±1 总体标准差。曲线由 [scripts/plot_curves.py](scripts/plot_curves.py) 从真实训练日志生成。

## 已实现能力

| 模块 | 位置 | 说明 |
|---|---|---|
| **DQN 家族** | [agents/dqn.py](src/rl_lab/agents/dqn.py) | 原始 DQN、Double DQN、Dueling DQN；经验回放、目标网络、Huber 损失；Dueling 头可无损导出为等价 MLP |
| **PPO** | [agents/ppo.py](src/rl_lab/agents/ppo.py) | 离散 Categorical 与连续对角高斯动作头；GAE、裁剪代理目标、价值裁剪、优势标准化、熵奖励、KL 早停与学习率退火 |
| **DDPG** | [agents/ddpg.py](src/rl_lab/agents/ddpg.py) | 确定性演员-评论家、高斯探索噪声、Polyak 软更新、有界动作仿射缩放 |
| **TD3** | [agents/td3.py](src/rl_lab/agents/td3.py) | 双评论家取小、目标策略平滑、延迟演员与目标更新 |
| **SAC** | [agents/sac.py](src/rl_lab/agents/sac.py) | 最大熵目标、重参数化、tanh 压缩与雅可比修正、双评论家、自动熵温度调节 |
| **回放与 Rollout** | [ReplayBuffer](src/rl_lab/buffers/replay_buffer.py) / [RolloutBuffer](src/rl_lab/buffers/rollout_buffer.py) | 预分配环形 off-policy 缓冲；GAE 与时间截断边界价值的 `bootstrap_value` |
| **训练与评估 CLI** | [train.py](src/rl_lab/train.py) / [evaluate.py](src/rl_lab/evaluate.py) | YAML 配置与命令行覆盖、周期评估、`best/latest/final.pt`、CSV/TensorBoard 日志、`summary.json`、确定性评估 |
| **实验工具** | [utils/](src/rl_lab/utils/) | 配置加载/合并/保存、统一随机种子、线性调度、CSV 与可选 TensorBoard 日志 |
| **网络工具** | [networks/](src/rl_lab/networks/) | 可配置 MLP、ReLU/Tanh/Identity 激活、可选正交初始化 |
| **Python 导出器** | [deploy/](src/rl_lab/deploy/) | `LinearLayer` → `RLP1` 二进制 `.rlp` 或内嵌字节数组的 C/C++ 头文件；任意算法检查点一键导出 |
| **C++ 推理运行时** | [cpp/](cpp/) | 零第三方依赖的 C++17 库；`from_file` / `from_bytes` / `forward`，完整格式校验，适用于无文件系统场景 |
| **基准与可视化** | [benchmarks/](benchmarks/)、[scripts/benchmark.py](scripts/benchmark.py)、[scripts/plot_curves.py](scripts/plot_curves.py) | 多 seed 并行调度、聚合 CSV/JSON、学习曲线绘制 |
| **文档** | [docs/](docs/) | 5 篇中文算法原理与实现笔记、实验报告、完整 `RLP1` 与 C++ API 文档 |

## 架构总览

```mermaid
flowchart LR
    subgraph train_side["Python 训练端（已落地）"]
        CFG["YAML 配置"] --> ENV["make_env + wrappers"]
        ENV --> AGENT["Agent<br/>DQN / PPO / DDPG / TD3 / SAC"]
        AGENT --> BUFFER["ReplayBuffer / RolloutBuffer / Logger"]
        AGENT --> CKPT["best.pt / final.pt"]
    end
    subgraph export_side["导出层（已落地）"]
        CKPT --> LAYERS["LinearLayer 列表"]
        LAYERS --> RLP["export_policy<br/>.rlp"]
        LAYERS --> HEADER["export_policy_header<br/>.h"]
    end
    subgraph deploy_side["C++ 推理端（已落地）"]
        LOAD["MLPPolicy<br/>from_file / from_bytes"] --> FORWARD["forward()"]
    end
    RLP --> LOAD
    HEADER --> LOAD
```

## 快速开始

### 1. 准备 conda 环境

```bash
git clone https://github.com/YahngGenbo/rl-forge.git
cd rl-forge

conda create -n rl-forge python=3.12 pip -y
conda activate rl-forge

# 可选但推荐：安装 CPU 版 PyTorch，避免下载 CUDA 依赖
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -e ".[dev,logging,plot]"
```

如果终端尚未初始化 conda，先执行 `conda init` 并重开终端，或改用 `conda run -n rl-forge <命令>`。

| extra | 内容 |
|---|---|
| `dev` | `pytest`、`ruff` |
| `logging` | TensorBoard |
| `plot` | matplotlib（基准曲线与自定义绘图） |
| `mujoco` | Gymnasium MuJoCo 连续控制环境（可选扩展，当前基准只使用经典控制环境） |

### 2. 验证安装

```bash
pytest -q
ruff check src tests scripts
```

当前共有 **154 个 Python 用例**；若尚未构建 C++ 可执行文件，其中 4 个调用 C++ 可执行文件的端到端用例会自动跳过，其余测试不受影响。完整构建方式见「C++ 推理运行时」一节。

### 3. 训练与评估

```bash
# 训练：DQN（Double + Dueling）在 CartPole-v1 上，默认 60,000 步
python -m rl_lab.train --config configs/dqn/cartpole.yaml --seed 0

# 训练：SAC 在 Pendulum-v1 上，指定独立日志目录与单线程
python -m rl_lab.train --config configs/sac/pendulum.yaml --seed 0 --log-dir runs/sac_demo --threads 1

# 评估：加载 best.pt 运行 20 个确定性回合，结果以 JSON 输出
python -m rl_lab.evaluate \
  --config configs/dqn/cartpole.yaml \
  --checkpoint runs/dqn_cartpole/best.pt \
  --episodes 20
```

`train` 常用覆盖参数：`--seed`、`--total-steps`、`--log-dir`、`--device cpu|auto|cuda`、`--eval-interval`、`--eval-episodes`、`--threads`。多个 seed 请使用不同的 `--log-dir`（基准脚本自动管理）。每次训练产生：

```text
runs/<run>/
├── config.json      # 完整解析后的运行配置（含默认值）
├── metrics.csv      # 标量指标：train/* 与 eval/*
├── summary.json     # 最终汇总：best/final、耗时、步数等
├── best.pt          # 评估平均回报最高时保存
├── latest.pt        # 最近一次评估时保存
├── final.pt         # 训练结束时保存
└── tensorboard/     # 仅 train.use_tensorboard=true 时生成
```

内置配置：

| 配置文件 | 算法 | 环境 | 步数 / seed |
|---|---|---|---:|
| [configs/dqn/cartpole.yaml](configs/dqn/cartpole.yaml) | Double + Dueling DQN | CartPole-v1 | 60,000 |
| [configs/ppo/cartpole.yaml](configs/ppo/cartpole.yaml) | PPO（离散） | CartPole-v1 | 102,400 |
| [configs/ddpg/pendulum.yaml](configs/ddpg/pendulum.yaml) | DDPG | Pendulum-v1 | 60,000 |
| [configs/td3/pendulum.yaml](configs/td3/pendulum.yaml) | TD3 | Pendulum-v1 | 60,000 |
| [configs/sac/pendulum.yaml](configs/sac/pendulum.yaml) | SAC（自动温度） | Pendulum-v1 | 40,000 |

### 4. 一键复现基准

```bash
# 25 个训练任务（5 组 × 5 seeds）；已有 summary.json 的任务自动复用，--force 强制重跑
python scripts/benchmark.py --workers 8

# 仅重跑某一组，随后重画曲线
python scripts/benchmark.py --only dqn_cartpole --force --workers 5
python scripts/plot_curves.py
```

每个任务默认单线程，脚本并行调度多个进程。结果写入 [benchmarks/results/](benchmarks/results/)，原始训练产物写入 `benchmarks/runs/`（已忽略），曲线写入 [docs/assets/](docs/assets/)。单组快速试用可用 `--seeds 0,1`。

## 算法笔记与文档

| 文档 | 内容 |
|---|---|
| [docs/algorithms/dqn.md](docs/algorithms/dqn.md) | Q-learning → DQN、Double 去过估计、Dueling 优势分解与等价导出、CartPole 调参记录与陷阱 |
| [docs/algorithms/ppo.md](docs/algorithms/ppo.md) | 策略梯度、裁剪代理目标、价值裁剪、GAE 推导、截断边界的 `bootstrap_value`、离散/连续动作头 |
| [docs/algorithms/ddpg.md](docs/algorithms/ddpg.md) | 确定性策略梯度、目标网络与软更新、探索噪声、动作缩放导出（为什么不能折叠进 tanh 前） |
| [docs/algorithms/td3.md](docs/algorithms/td3.md) | 双 Q 取小、目标策略平滑、延迟更新及与 DDPG 的逐项对照 |
| [docs/algorithms/sac.md](docs/algorithms/sac.md) | 最大熵目标、软 Bellman 方程、重参数化、tanh 对数概率修正、自动温度推导 |
| [docs/experiments.md](docs/experiments.md) | 基准协议、硬件环境、主表、逐 seed 明细、结果解读与局限 |
| [cpp/README.md](cpp/README.md) | `RLP1` 二进制格式、C++ API、头文件嵌入、检查点导出、构建与验证 |
| [CHANGELOG.md](CHANGELOG.md) | `v1.0.0` 变更记录与已知限制 |

## Python 训练 → C++ 部署

Python 训练与评估且从任意算法检查点到 C++ 推理的链路：

```text
best.pt / final.pt ──► export_checkpoint.py ──► .rlp / .h ──► MLPPolicy::forward()
```

### 1. 构建 C++ 运行时

需要 CMake ≥ 3.16 和支持 C++17 的编译器；当前 conda 环境已安装 `cmake`、`ninja`（重建环境时执行 `pip install cmake ninja`）。Windows 下已验证 MinGW g++ 16.1 + Ninja，Linux 下已验证 GCC 11.4。

```powershell
# Windows（MinGW + Ninja）；Linux / macOS 可省略 -G Ninja
cmake -S cpp -B build/cpp -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp
ctest --test-dir build/cpp --output-on-failure
```

### 2. 导出一个检查点

```powershell
# 先运行一次基准或训练，生成 benchmarks/runs/... 或 runs/... 下的检查点
python scripts/export_checkpoint.py `
  --checkpoint benchmarks/runs/dqn_cartpole/seed_0/best.pt `
  --output build/policy/dqn_cartpole.rlp `
  --header build/policy/dqn_cartpole.h `
  --prefix dqn_cartpole

# 推理：输入 4 维 CartPole 观测，输出 2 个动作的 Q 值，取 argmax 得 greedy 动作
.\build\cpp\bin\rl_deploy_infer.exe .\build\policy\dqn_cartpole.rlp 0.01 -0.02 0.03 -0.04
```

Linux / macOS 对应 `./build/cpp/bin/rl_deploy_infer`。导出结果：

| 训练算法 | 导出内容 | C++ 输出含义 |
|---|---|---|
| DQN / Double / Dueling | 贪心 Q 网络（Dueling 头重写为等价线性组合层） | 各动作 Q 值，`argmax` 即 greedy 动作 |
| PPO（离散） | 演员网络 | 各动作 logits，`argmax` 即贪心动作 |
| PPO（连续） | 演员均值头 | 高斯均值，未包含边界裁剪 |
| DDPG / TD3 / SAC | 确定性演员 + 追加的对角缩放层 | 已映射到动作边界内的确定性动作 |

> **关于 tanh 与动作缩放**：`a = scale · tanh(z) + bias` 不能把 `scale` 折叠进 `tanh` 之前的权重（`tanh(scale·z) ≠ scale·tanh(z)`）。导出器在 `tanh` 层之后**追加一个对角线性层**，因此 DDPG/TD3/SAC 的 C++ 输出与 PyTorch 确定性输出严格等价；`tests/test_deploy.py` 对多动作非对称范围也做了端到端验证。

### 3. 直接用 Python 导出 / 加载推理

```python
import numpy as np

from rl_lab.agents import SAC
from rl_lab.deploy import LinearLayer, export_policy, export_policy_header

# 方式 A：从训练检查点导出（自动识别算法，只需给出输出路径）
# from rl_lab.deploy import export_checkpoint
# info = export_checkpoint("runs/sac_demo/best.pt", "build/policy/sac.rlp",
#                          header_path="build/policy/sac_policy.h", prefix="sac_policy")

# 方式 B：手动构造 MLP 权重（与 torch.nn.Linear 布局相同，权重形状 [out, in]）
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
export_policy("build/policy/tiny.rlp", layers)
export_policy_header("build/policy/tiny_policy.h", layers, prefix="tiny_policy")
```

C++ 端只需要标准库：

```cpp
#include "rl_deploy/mlp_policy.hpp"

rl_deploy::MLPPolicy policy = rl_deploy::MLPPolicy::from_file("build/policy/tiny.rlp");
std::vector<float> output = policy.forward(std::vector<float>{0.5F, -1.5F});
// output[0] ≈ 3.09763908

// 或者无文件系统：先 #include "tiny_policy.h"
// auto policy = rl_deploy::MLPPolicy::from_bytes(tiny_policy_data, tiny_policy_data_len);
```

运行时边界：仅支持一维 `float32` 观测的确定性 MLP（`identity` / `relu` / `tanh`），不含 CNN、RNN、随机采样策略；使用标准 C++17 动态内存与异常，面向 PC / ROS 2 / Linux 单板。无堆、无异常的固定容量 MCU 版本（ESP32-S3 / STM32）与量化、时延基准属于后续版本。完整格式、API 与校验规则见 [cpp/README.md](cpp/README.md)。

## 项目结构

```text
rl-forge/
├── .github/workflows/ci.yml          # CI：Python 测试/Lint + C++ 构建/测试/端到端
├── benchmarks/
│   ├── suite.yaml                    # 5 组实验 × 5 seeds 的基准清单
│   ├── results/                      # 真实聚合结果：summary.csv/json、每 seed 与曲线 CSV
│   └── runs/                         # 训练日志与检查点（运行后生成，已忽略）
├── CHANGELOG.md
├── configs/
│   ├── dqn/cartpole.yaml
│   ├── ppo/cartpole.yaml
│   ├── ddpg/pendulum.yaml
│   ├── td3/pendulum.yaml
│   └── sac/pendulum.yaml
├── cpp/
│   ├── CMakeLists.txt
│   ├── README.md                     # C++ 运行时文档与 RLP1 格式
│   ├── include/rl_deploy/mlp_policy.hpp
│   ├── src/mlp_policy.cpp
│   ├── tools/infer_demo.cpp          # 命令行推理工具 rl_deploy_infer
│   └── tests/test_mlp_policy.cpp
├── docs/
│   ├── algorithms/                   # dqn / ppo / ddpg / td3 / sac 中文笔记
│   ├── experiments.md                # 实验协议、结果、逐 seed 明细与局限
│   └── assets/                       # 学习曲线图
├── scripts/
│   ├── benchmark.py                  # 多 seed 基准调度与聚合
│   ├── plot_curves.py                # 曲线绘制
│   ├── export_demo_policy.py         # 导出随机小网络（仅链路验证）
│   └── export_checkpoint.py          # 任意算法检查点 → .rlp / .h
├── src/rl_lab/
│   ├── agents/                       # DQN / PPO / DDPG / TD3 / SAC 与注册表
│   ├── buffers/                      # ReplayBuffer / RolloutBuffer
│   ├── deploy/                       # RLP1 序列化、PyTorch MLP 导出、检查点导出
│   ├── envs/                         # make_env、配置驱动环境构建与 wrappers
│   ├── networks/                     # MLP 与初始化工具
│   ├── utils/                        # config / logger / schedules / seed
│   ├── train.py                      # python -m rl_lab.train
│   └── evaluate.py                   # python -m rl_lab.evaluate
├── tests/                            # pytest：12 个测试文件，154 个用例
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## 设计约定

- **接口与环路解耦**：所有算法实现同一套 `Agent` 协议（`act / update / save / load`），训练与评估只依赖该协议；DQN、DDPG、TD3、SAC 的 `update(batch)` 消费回放批次，PPO 的 `update(rollout)` 消费带 GAE 的完整 rollout。
- **正确区分终止与截断**：`ReplayBuffer` 与 `RolloutBuffer` 均分开保存 `terminated` 与 `truncated`。off-policy bootstrap 只用 `1 - terminated`；on-policy GAE 在时间截断处使用保存的边界状态价值 `bootstrap_value`，不会错误地接到下一个 episode 的状态价值上。
- **可复现性优先**：`seed_everything` 覆盖 `random`、NumPy、PyTorch；`make_env(..., seed=...)` 在首次 `reset()` 时播种并同时播种动作空间；算法内部探索噪声使用独立于全局状态的 `Generator`；每次运行保存完整解析后的 `config.json`。PyTorch `deterministic=True` 为进程级开关，部分无确定性内核的算子可能报错。
- **可移植的部署格式**：`RLP1` 使用显式小端序 float32 与前向全连接层描述，行优先 `[out][in]`；动作仿射缩放通过追加对角线性层表达，保证非线性激活后的等价性；加载时先校验再分配，推理不依赖 Python。
- **只报告真实结果**：基准数字全部来自 `benchmarks/results/`，可由 `scripts/benchmark.py` 重跑；同时报告 best 与 final，并如实说明 CartPole 的训练后期回落、PPO 连续控制未进入主表等局限。

## Roadmap

v1.0.0 里程碑已全部完成：

- [x] **M0**：工程骨架、Agent 接口、ReplayBuffer、环境封装、实验工具、单元测试、CI
- [x] **D0**：C++17 推理运行时、`RLP1` 导出、C 头文件导出、命令行工具、Python ↔ C++ 端到端测试
- [x] **M1**：DQN / Double DQN / Dueling DQN，训练与评估入口，检查点 → `LinearLayer` 导出
- [x] **M2**：PPO（GAE、clip 目标、价值裁剪、离散与连续动作头、学习率退火）
- [x] **M3**：DDPG → TD3 → SAC（含自动熵温度调节）
- [x] **M4**：5 seeds 基准、真实结果 CSV/JSON、对比曲线与实验报告
- [x] **M5**：5 篇算法笔记、部署与实验文档、`v1.0.0` 版本

后续可选方向：

- PPO 连续控制的稳定化与 Pendulum/MuJoCo 调参
- N-step 回报、优先经验回放（PER）、C51 / Rainbow、离线 RL
- 向量化环境加速；MuJoCo 环境上的连续控制基准扩展
- 无堆、无异常的固定容量 MCU 推理版本；INT8 量化、内存/时延实测
- ROS 2 节点集成与 `rl-mecanum-sim2real` 实机部署

## 开发与测试

```bash
ruff format --check src tests scripts
ruff check src tests scripts
pytest -q
ctest --test-dir build/cpp --output-on-failure
```

| 检查 | 本地验证结果 |
|---|---|
| Python `pytest -q` | **154 passed**（含真实调用 C++ 可执行文件的端到端比对与检查点导出验证） |
| C++ `ctest` | `rl_deploy_tests` 通过（三种激活、内存/文件加载、截断与损坏格式拒绝） |
| Lint / 格式 | `ruff check` 与 `ruff format --check` 通过 |
| 编译器 | Windows MinGW g++ 16.1、WSL Linux g++ 11.4 均构建通过 |
| 基准实验 | 25 个训练任务全部完成并产出真实结果与曲线（[docs/experiments.md](docs/experiments.md)） |

CI 配置位于 [.github/workflows/ci.yml](.github/workflows/ci.yml)，包含 `test`（Python 3.10 / 3.12 矩阵，ruff + pytest）与 `cpp`（Ubuntu 上 CMake 构建、`ctest`、Python 端到端测试）两个任务。

## 贡献与致谢

项目仅个人学习，可能持续演进，欢迎通过 Issue 或 PR 讨论算法实现、实验协议与部署细节。算法思想来自各论文原作者及开源社区的公开工作，本仓库实现均为学习与教学目的独立编写；错误与疏漏欢迎指正。



## License

[MIT](LICENSE) © 2026 YahngGenbo
