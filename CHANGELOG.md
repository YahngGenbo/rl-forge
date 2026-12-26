# Changelog

## v1.0.0 — 2026-12-26

第一个完整版本：从零实现的训练算法、可复现基准与 C++ 推理部署链路全部打通。

### Added

- **算法**：DQN（可选 Double / Dueling）、PPO（离散 Categorical 与连续对角高斯）、DDPG、TD3、SAC（自动熵温度调节）。
- **训练基础设施**：`RolloutBuffer`（GAE、截断边界的 `bootstrap_value`）、网络构建工具（MLP、正交初始化）、统一 `make_agent` / `load_agent` 注册表。
- **命令行**：`python -m rl_lab.train`（配置 + 命令行覆盖、周期评估、best/latest/final 检查点、CSV/TensorBoard 日志、summary JSON）、`python -m rl_lab.evaluate`。
- **配置**：`configs/dqn/cartpole.yaml`、`configs/ppo/cartpole.yaml`、`configs/ddpg/pendulum.yaml`、`configs/td3/pendulum.yaml`、`configs/sac/pendulum.yaml`。
- **C++ 部署**：所有算法的 `export_layers()`，`scripts/export_checkpoint.py`，DDPG/TD3/SAC 动作缩放通过对角线性层精确追加；Dueling DQN 可导出为等价 MLP。
- **基准**：`benchmarks/suite.yaml`、`scripts/benchmark.py`、`scripts/plot_curves.py`，5 个随机种子 × 5 个算法/环境组合的真实结果与曲线（[docs/experiments.md](docs/experiments.md)）。
- **文档**：中文算法笔记（DQN、PPO、DDPG、TD3、SAC）与完整 `RLP1` 部署说明。

### Tests

- 154 个 Python 测试：算法更新/保存加载/导出等价性、GAE 手工数值、训练与评估 CLI 冒烟、Python → C++ 端到端比对。
- C++ 单元测试：三种激活、文件/内存加载、损坏格式拒绝。

### Known limitations

- CartPole 上 DQN 与 PPO 存在达到高分后继续更新导致回落的 seed；报告同时给出 best 与 final checkpoint 结果。
- PPO 连续动作头已实现并测试，但 Pendulum 上尚未调出稳定结果，因此未进入主基准表。
- C++ 运行时当前面向确定性 MLP 推理，使用动态内存与异常；无堆/无异常的 MCU 版本、量化与 ROS 2 集成留待后续版本。
