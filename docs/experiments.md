# 实验报告：v1.0.0 基准结果

本报告中的全部数字均来自本仓库 [benchmarks/suite.yaml](../benchmarks/suite.yaml) 的实际运行结果，原始数据位于 [benchmarks/results/](../benchmarks/results/)：

- [summary.csv](../benchmarks/results/summary.csv)：按算法/环境聚合的主表；
- `*_seeds.csv`：每个随机种子的 best/final 评估回报与运行时间；
- `*_curve.csv`：各评估步跨 seed 的均值与标准差；
- `benchmarks/runs/<run>/seed_<seed>/`（运行后生成，已被 `.gitignore` 忽略）：完整训练日志、配置快照与检查点。

## 1. 实验设置

### 1.1 环境与硬件

| 项目 | 值 |
|---|---|
| CPU | Intel Core i5-14600KF（14 物理核 / 20 逻辑线程，仅使用 CPU） |
| 内存 | 31.8 GB |
| 操作系统 | Windows 11 专业版（10.0.26300） |
| Python | 3.12.16（conda 环境 `rl-forge`） |
| PyTorch | 2.16.0+cpu |
| Gymnasium | 1.4.0 |
| NumPy | 2.5.5 |

### 1.2 协议

- **随机种子**：每个算法/环境组合独立训练 `[0, 1, 2, 3, 4]` 共 5 个 seed。
- **线程**：每个训练进程单线程（`torch.set_num_threads(1)`，`OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1`）；基准脚本以 8 个 worker 并行执行 25 个训练任务。表中的时间包含 8 路并行时的资源竞争，只适合作为量级参考，不是严格的速度对比。
- **训练配置**：每个组合使用 [configs/](../configs/) 中的固定配置，未针对每个 seed 单独调参。各算法总环境步数不同（见下表），因此这是“各自在合理预算内能否学起来”的展示，而不是等步数、等算力的严格算法排名。
- **评估策略**：确定性评估。DQN 取 greedy 动作（`argmax Q`），PPO 离散取 `argmax logits`，DDPG/TD3 取无探索噪声的演员输出，SAC 取高斯均值经 `tanh` 调整后的动作。训练中的探索噪声与随机采样不参与评估。
- **评估回合**：每个评估点运行 10 个固定种子的完整回合（对训练 seed $s$，评估回合重置种子为 $s+10000+i,\ i=0,\dots,9$）。报告值为这 10 个回合的平均回报；`eval/std_return` 是同一评估点内 10 个回合回报的总体标准差（`ddof=0`）。
- **评估间隔**：DQN、DDPG、TD3、SAC 每 5000 环境步评估一次；PPO 每 10240 环境步评估一次。训练结束时若最后一步未评估，会补一次最终评估。
- **best 口径**：训练过程中每次评估若平均回报严格高于之前最好值，就保存 `best.pt`；`best_eval_return` 是该 seed 的所有评估点中最大的平均回报。表中 `best` 的 mean±std 是这 5 个 seed 的 `best_eval_return` 的均值与总体标准差。
- **final 口径**：`final.pt` 是训练结束时的策略；`final_eval_return` 是最后一次评估（即 `total_steps` 处）的平均回报。`final` 的 mean±std 是 5 个 seed 的 `final_eval_return` 的均值与总体标准差。
- **环境包装**：基准中 `reward_scale=1.0`、`clip_reward=null`、`frame_stack=null`，即直接使用 Gymnasium 原始奖励与观测，不改变任务分数尺度。

### 1.3 训练预算

| Run | 环境 | 算法 | `total_steps` / seed | 评估点数 | 平均耗时 / seed |
|---|---|---|---:|---:|---:|
| `dqn_cartpole` | CartPole-v1 | Double DQN + Dueling | 60,000 | 12 | 约 107 s |
| `ppo_cartpole` | CartPole-v1 | PPO（离散） | 102,400 | 10 | 约 69 s |
| `ddpg_pendulum` | Pendulum-v1 | DDPG | 60,000 | 12 | 约 205 s |
| `td3_pendulum` | Pendulum-v1 | TD3 | 60,000 | 12 | 约 205 s |
| `sac_pendulum` | Pendulum-v1 | SAC（自动温度） | 40,000 | 8 | 约 196 s |

CartPole-v1 的最高回合回报为 500（500 步上限）；Pendulum-v1 每回合固定 200 步，回报越高（越接近 0）越好，原始奖励下随机策略约 $-1200$，优秀策略约 $-110$ 到 $-150$。

## 2. 主结果

| 算法 | 环境 | Seeds | Best eval return（mean ± std） | Final eval return（mean ± std） | 结果文件 |
|---|---|---:|---:|---:|---|
| **DQN (Double + Dueling)** | CartPole-v1 | 5 | **500.0 ± 0.0** | 255.0 ± 200.1 | [dqn_cartpole_seeds.csv](../benchmarks/results/dqn_cartpole_seeds.csv) |
| **PPO** | CartPole-v1 | 5 | **498.1 ± 2.5** | 391.9 ± 129.3 | [ppo_cartpole_seeds.csv](../benchmarks/results/ppo_cartpole_seeds.csv) |
| **DDPG** | Pendulum-v1 | 5 | -123.1 ± 8.5 | -127.2 ± 9.3 | [ddpg_pendulum_seeds.csv](../benchmarks/results/ddpg_pendulum_seeds.csv) |
| **TD3** | Pendulum-v1 | 5 | -123.2 ± 8.6 | -127.0 ± 9.3 | [td3_pendulum_seeds.csv](../benchmarks/results/td3_pendulum_seeds.csv) |
| **SAC (auto entropy)** | Pendulum-v1 | 5 | **-122.0 ± 8.0** | **-122.3 ± 8.2** | [sac_pendulum_seeds.csv](../benchmarks/results/sac_pendulum_seeds.csv) |

> 数值来自 `benchmarks/results/summary.csv`，保留一位小数；正负号与原始 CSV 一致。

### CartPole-v1 学习曲线

![CartPole-v1 学习曲线](assets/curves_cartpole_v1.png)

### Pendulum-v1 学习曲线

![Pendulum-v1 学习曲线](assets/curves_pendulum_v1.png)

曲线由 [scripts/plot_curves.py](../scripts/plot_curves.py) 根据 `*_curve.csv` 生成：实线为 5 个 seed 评估均值的平均，阴影为跨 seed 的 ±1 总体标准差。阴影宽度反映 seed 间的稳定性差异，而非单个评估内 10 个回合的方差。

## 3. 逐 seed 明细

### 3.1 DQN (Double + Dueling) — CartPole-v1

| Seed | Best eval return | Best @ step | Final eval return |
|---:|---:|---:|---:|
| 0 | 500.0 | 35,000 | 500.0 |
| 1 | 500.0 | 45,000 | 85.8 |
| 2 | 500.0 | 60,000 | 500.0 |
| 3 | 500.0 | 55,000 | 88.8 |
| 4 | 500.0 | 50,000 | 100.2 |

### 3.2 PPO — CartPole-v1

| Seed | Best eval return | Best @ step | Final eval return |
|---:|---:|---:|---:|
| 0 | 500.0 | 20,480 | 500.0 |
| 1 | 500.0 | 20,480 | 500.0 |
| 2 | 500.0 | 40,960 | 466.5 |
| 3 | 496.3 | 71,680 | 325.0 |
| 4 | 494.1 | 10,240 | 167.9 |

### 3.3 DDPG — Pendulum-v1

| Seed | Best eval return | Best @ step | Final eval return |
|---:|---:|---:|---:|
| 0 | -109.9 | 20,000 | -112.9 |
| 1 | -133.7 | 45,000 | -136.1 |
| 2 | -125.2 | 25,000 | -128.8 |
| 3 | -129.4 | 20,000 | -137.3 |
| 4 | -117.4 | 20,000 | -120.6 |

### 3.4 TD3 — Pendulum-v1

| Seed | Best eval return | Best @ step | Final eval return |
|---:|---:|---:|---:|
| 0 | -110.2 | 45,000 | -110.4 |
| 1 | -133.5 | 55,000 | -136.4 |
| 2 | -122.4 | 25,000 | -131.5 |
| 3 | -131.4 | 45,000 | -132.9 |
| 4 | -118.4 | 40,000 | -123.8 |

### 3.5 SAC（自动温度）— Pendulum-v1

| Seed | Best eval return | Best @ step | Final eval return |
|---:|---:|---:|---:|
| 0 | -109.2 | 40,000 | -109.2 |
| 1 | -131.1 | 30,000 | -132.2 |
| 2 | -119.8 | 30,000 | -120.2 |
| 3 | -129.9 | 40,000 | -129.9 |
| 4 | -120.1 | 40,000 | -120.1 |

## 4. 结果解读与局限

1. **算法确实学到了有效策略**：5 个 seed 的 DQN 都曾达到 CartPole 满分 500；PPO 平均 best 达到 498.1（单 seed 最低 494.1）；三种连续控制算法在 Pendulum 上都把回报从随机水平的约 $-1130$ 降到约 $-110$ 到 $-137$，且没有出现发散或 NaN 训练崩溃。
2. **CartPole 的 best 与 final 差异明显**：DQN 有 3/5 个 seed、PPO 有 3/5 个 seed 在达到高分后继续更新时出现回落。这是持续同策略训练中的策略遗忘/平台波动，不是评估代码错误。训练器保存 `best.pt` 并在表中同时披露 final，避免只展示最好 checkpoint 而隐藏稳定性问题。
3. **Pendulum 上 SAC 表现最好**：在更少的环境步（40k vs 60k）下，SAC 的 best/final 均值都优于 DDPG 与 TD3，且 final 与 best 的差距仅约 0.3 分，说明自动熵温度调节让收敛更平稳。DDPG 与 TD3 在该配置下表现接近；TD3 的改进主要体现在通常更稳定的学习过程，而本任务的 5-seed 统计中差距较小，不能据此断言 TD3 显著优于 DDPG。
4. **跨环境分数不可直接比较**：CartPole 满分 500 与 Pendulum 的负回报位于不同量纲；本报告只做同一环境内的横向比较。
5. **best checkpoint 的乐观偏差**：`best.pt` 是在同一个固定评估集上按平均回报挑选的，报告 best 指标时存在轻微的验证集选择偏差；final 指标无此选择，但受训练末期波动影响。两种口径同时报告是刻意为之。
6. **不是大规模超参数搜索**：每个算法使用一套经过少量手动试验的固定配置，5 个 seed 的结果方差中等。更换随机种子、环境版本或硬件可能得到不同数值。
7. **PPO 连续动作头未进入主表**：其实现与单元测试、训练冒烟测试均已完成，但在 Pendulum 上对奖励缩放、初始 `log_std` 和学习率很敏感，本次未调出与专门连续控制算法相当的稳定结果，因此没有把不成熟的结果放入主表。后续工作可在 `configs/ppo/` 中增加实验性配置并进一步调参。

## 5. 复现方式

在已按根 [README](../README.md) 配置好的 conda 环境中，从仓库根目录执行：

```powershell
# 运行全部 25 个任务，并行 worker 数按机器核数调整
python scripts/benchmark.py --workers 8

# 重新运行某组实验（--force 忽略已有 summary.json）
python scripts/benchmark.py --only dqn_cartpole --seeds 0,1,2,3,4 --force --workers 5

# 仅针对已有结果重画曲线
python scripts/plot_curves.py
```

输出：

- 每个训练任务的完整日志与检查点：`benchmarks/runs/<run>/seed_<seed>/`，包含 `metrics.csv`、`config.json`、`summary.json`、`best.pt`、`latest.pt`、`final.pt`；
- 聚合结果：`benchmarks/results/summary.{csv,json}`、`<run>_seeds.csv`、`<run>_curve.csv`；
- 曲线图：`docs/assets/curves_cartpole_v1.png`、`docs/assets/curves_pendulum_v1.png`。

单独复现某个实验：

```powershell
python -m rl_lab.train --config configs/sac/pendulum.yaml --seed 0 --log-dir runs/sac_pendulum_seed0
python -m rl_lab.evaluate --config configs/sac/pendulum.yaml --checkpoint runs/sac_pendulum_seed0/best.pt --episodes 10
```

由于训练涉及并行 CPU 线程和不同版本 BLAS，逐位完全复现不保证；同一环境与种子下学习曲线应在合理数值误差内一致。
