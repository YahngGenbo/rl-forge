# DQN、Double DQN 与 Dueling DQN

对应实现：[dqn.py](../../src/rl_lab/agents/dqn.py)，配置示例：[configs/dqn/cartpole.yaml](../../configs/dqn/cartpole.yaml)。

## 1. 从 Q-learning 到 DQN

在马尔可夫决策过程 $(S, A, P, r, \gamma)$ 中，策略 $\pi$ 的动作价值定义为折扣回报的条件期望：

$$
Q^\pi(s, a) = \mathbb{E}_\pi\left[\sum_{t=0}^{\infty}\gamma^t r_t \mid s_0=s, a_0=a\right].
$$

最优动作价值函数 $Q^*(s,a)=\max_\pi Q^\pi(s,a)$ 满足 Bellman 最优方程：

$$
Q^*(s,a) = \mathbb{E}_{s'\sim P(\cdot\mid s,a)}\left[r(s,a) + \gamma \max_{a'} Q^*(s',a')\right].
$$

表格型 Q-learning 直接用采样到的单步转移做随机逼近：

$$
y = r + \gamma (1-d)\max_{a'} Q_{\bar\theta}(s',a'), \qquad
\theta \leftarrow \theta - \eta \nabla_\theta \left(Q_\theta(s,a)-y\right)^2.
$$

其中 $d\in\{0,1\}$ 是**真正终止**标记。DQN 把它扩展到高维状态：用神经网络 $Q_\theta$ 参数化动作价值，并用两个技巧稳定训练。

1. **经验回放（experience replay）**：把转移 $(s,a,r,s',d)$ 存入 [ReplayBuffer](../../src/rl_lab/buffers/replay_buffer.py)，每次从缓冲区均匀采样一个批次，打破相邻样本之间的时间相关性。
2. **目标网络（target network）**：维护参数为 $\bar\theta$ 的副本，周期性复制 $\theta$，使回归目标在一段时间内保持稳定，避免“自己追自己”导致的发散。

本项目以 Huber 损失（`torch.nn.functional.smooth_l1_loss`）代替纯平方误差：小误差时等价于 MSE，大误差时梯度有界，对大 TD 误差更稳健：

$$
\mathcal{L}(\theta) = \mathbb{E}_{(s,a,r,s',d)\sim \mathcal{D}} \left[ \operatorname{Huber}\left(Q_\theta(s,a) - y\right) \right].
$$

## 2. Double DQN：缓解最大化偏差

TD 目标中的 $\max_{a'} Q_{\bar\theta}(s',a')$ 会系统性地高估动作价值：即使所有动作价值估计都无偏且带独立噪声，最大值的期望也大于最大值的期望真值。

Double DQN 把**动作选择**与**动作评估**解耦：

$$
a^\star = \arg\max_{a'} Q_\theta(s', a'), \qquad
y^{\text{Double}} = r + \gamma(1-d)\, Q_{\bar\theta}(s', a^\star).
$$

在线网络选动作，目标网络评估该动作。它不增加网络或计算量，只改变目标的计算方式。实现中由 `DQN.__init__(..., double=True)` 开启，代码位于 `DQN.update` 的目标计算部分。

当 `double=False` 时退化为原始 DQN 的 $\max_{a'}Q_{\bar\theta}(s',a')$。

## 3. Dueling DQN：拆分状态价值与动作优势

定义优势函数：

$$
A^\pi(s,a) = Q^\pi(s,a) - V^\pi(s), \qquad V^\pi(s)=\mathbb{E}_{a\sim\pi}[Q^\pi(s,a)].
$$

Dueling 网络让共享主干 $f_\theta(s)$ 分叉成两个头：

- 状态价值头：$V_\theta(s)\in\mathbb{R}$；
- 优势头：$A_\theta(s,\cdot)\in\mathbb{R}^{|A|}$。

为消除 $Q = V + A$ 中的不可辨识性（给 $V$ 加常数、给每个 $A$ 减同一常数不改变 $Q$），使用均值中心化聚合：

$$
Q_\theta(s,a) = V_\theta(s) + A_\theta(s,a) - \frac{1}{|A|}\sum_{a'} A_\theta(s,a').
$$

优势是相对量，只需学“哪个动作比平均水平好多少”。在状态价值决定成败、不同动作差异较小的任务中，这种归纳偏置通常能加速学习。本项目由 `DQN.__init__(..., dueling=True)` 开启，实现为 `_DuelingQNetwork`。

### 导出时的等价变换

导出的 C++ 格式只支持普通全连接层，因此 `DQN.export_layers` 把两个头与均值中心化重写成两层线性变换：

1. 将主干输出 $f$ 同时映射为拼接向量 $[V; A]\in\mathbb{R}^{1+|A|}$，权重为两个头权重的纵向拼接；
2. 追加一个固定的线性层，把 $[V; A]$ 映射为 $Q$：第 $a$ 个输出的权重为“$V$ 的系数 1、$A_a$ 的系数 $1-1/|A|$、其余 $A_b$ 的系数 $-1/|A|$”。

这样无需修改推理格式，导出的 MLP 与 PyTorch 对前景网络输出在数值上等价，`tests/test_agents.py` 对四种开关组合都做了逐元素比对，`tests/test_deploy.py` 还验证了导出后经 C++ 运行时的输出与 PyTorch 一致。

## 4. 与代码的映射

| 数学对象 | 代码位置 |
|---|---|
| 在线 Q 网络 $Q_\theta$ / 目标网络 $Q_{\bar\theta}$ | `DQN.q_network`、`DQN.target_network` |
| 回放缓冲区 $\mathcal{D}$ | 训练循环中的 `ReplayBuffer`，由 `DQN.update(batch)` 消费 |
| $\varepsilon$-贪心行为策略 | `DQN.act(observation, deterministic=False)` 与 `exploration_rate` |
| Bellman 目标、Huber 损失、反向传播 | `DQN.update` |
| 目标网络同步 | `DQN._gradient_steps % target_update_interval == 0` |
| Dueling 聚合 | `_DuelingQNetwork.forward` |
| 导出为 C++ 可读的 MLP | `DQN.export_layers` |

### 探索调度

行为策略以概率 $\varepsilon$ 随机选动作，否则选择 $\arg\max_a Q_\theta(s,a)$：

$$
\varepsilon(k) = \varepsilon_{\text{start}} + (\varepsilon_{\text{end}}-\varepsilon_{\text{start}})
\cdot\min\left(\frac{k}{T_{\varepsilon}}, 1\right),
$$

其中 $k$ 是**随机 `act` 调用次数**（每次环境交互一次），$T_\varepsilon$ 为 `epsilon_decay_steps`。`deterministic=True` 不消耗探索随机数、不推进计数器，只返回贪心动作，供评估与部署使用。

目标网络每 `target_update_interval` 次**梯度更新**硬同步一次；注意它统计的是 `update()` 调用次数，不是环境步数。当 `train_frequency > 1` 时两者不同。

## 5. CartPole 配置与调参记录

最终配置（`configs/dqn/cartpole.yaml`）为：

| 参数 | 值 | 说明 |
|---|---|---|
| `hidden_sizes` | `[128, 128]` | ReLU MLP |
| `double` / `dueling` | `true` / `true` | 使用完整 DQN 家族改进 |
| `orthogonal_init` | `false` | 使用 PyTorch 默认 Kaiming 均匀初始化 |
| `learning_rate` | `1e-3` | Adam |
| `batch_size` | `64` | 每次梯度更新采样数 |
| `buffer_capacity` | `50000` | 环形回放池 |
| `learning_starts` | `1000` | 前 1000 环境步只收集不更新 |
| `train_frequency` | `1` | 每环境步一次梯度更新 |
| `target_update_interval` | `200` | 每 200 次梯度更新同步目标网络 |
| `epsilon_start → end` | `1.0 → 0.05` | 线性衰减 |
| `epsilon_decay_steps` | `20000` | 约 2 万个环境步完成探索衰减 |
| `max_grad_norm` | `10.0` | 梯度范数裁剪 |
| `total_steps` | `60000` | 每 seed 环境交互步数 |

调参时的实际观察（均可用训练命令复现）：

- 把正交初始化换到 DQN 后，隐藏层 `orthogonal_` 使用 `sqrt(2)` 增益，在 CartPole 上多次试验出现早期回报上升后崩溃或长期停在约 100 分；改为 PyTorch 默认初始化后成功升至 500。因此 `orthogonal_init` 保留为可选项，最终配置关闭。
- 更新过于频繁（每步更新、目标网络每 500 步同步）配合过快探索衰减（1 万步内降到 0.05）时，学习曲线不稳定；适当提高学习率到 `1e-3`、缩小 batch 到 64、把目标同步间隔缩到 200 梯度步后，5 个随机种子都曾达到满分 500。
- CartPole 的 DQN 训练存在“达到满分后因继续更新而短暂回落”的现象。因此训练时会按固定评估集保存 `best.pt`，并在 [实验报告](../experiments.md) 中同时给出 best 与 final 两种口径，不挑选单次幸运结果冒充稳定收敛。

## 6. 常见实现陷阱

- 用 `terminated or truncated` 计算 bootstrap mask：时间上限截断并不代表真实终止，错误地把截断当终止会让价值估计产生偏差。本项目回放池分别存储两种掩码，DQN 只使用 `terminated`。
- 目标网络或回放池保存了带梯度的张量：目标计算必须 `torch.no_grad()`；回放池使用预分配 NumPy 数组，避免保存计算图导致显存泄漏。
- Double DQN 写成“在线网络选动作、在线网络评估”或“目标网络选动作、目标网络评估”：前者失去解耦意义，后者退化回原始 DQN。正确形式是**在线选、目标评估**。
- 把 $\varepsilon$ 衰减按 episode 计数却按 step 使用；本项目明确以随机 `act` 调用次数即环境步数为准。
- Dueling 聚合写成 `V + A` 而不减均值：$Q$ 的表示不唯一，训练会变得不稳定。均值中心化或最大值中心化至少要选一种。

## 7. 延伸阅读

- Mnih et al., *Playing Atari with Deep Reinforcement Learning* (2013), arXiv:1312.5602.
- Mnih et al., *Human-level control through deep reinforcement learning*, Nature (2015).
- van Hasselt, Guez & Silver, *Deep Reinforcement Learning with Double Q-learning* (2015), arXiv:1509.06461.
- Wang et al., *Dueling Network Architectures for Deep Reinforcement Learning* (2016), arXiv:1511.06581.
