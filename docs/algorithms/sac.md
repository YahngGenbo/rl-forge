# SAC：软演员-评论家

对应实现：[sac.py](../../src/rl_lab/agents/sac.py)，配置示例：[configs/sac/pendulum.yaml](../../configs/sac/pendulum.yaml)。

## 1. 最大熵强化学习

标准 RL 目标是最大化期望回报。SAC（Soft Actor-Critic，Haarnoja 等）在目标中加入策略熵 $\mathcal{H}(\pi_\theta(\cdot\mid s))$，鼓励策略在保持高回报的同时尽可能随机：

$$
J(\pi) = \mathbb{E}_\pi\left[\sum_{t=0}^{\infty}\gamma^t\left(r_t + \alpha\,\mathcal{H}(\pi(\cdot\mid s_t))\right)\right].
$$

温度系数 $\alpha>0$ 控制“回报 vs 探索”的权衡：$\alpha\to 0$ 退化为普通最大回报目标；$\alpha$ 越大策略熵越高。熵正则让策略在多个近似最优动作间保持多模态，提高探索和鲁棒性，也使价值函数更平滑。

## 2. 软价值函数与软 Bellman 方程

定义软 Q 函数与软状态价值：

$$
Q^\pi(s,a) = \mathbb{E}_\pi\left[\sum_{t=0}^\infty \gamma^t r_t + \alpha\sum_{t=1}^\infty \gamma^t \mathcal{H}(\pi(\cdot\mid s_t))\right],
$$

$$
V^\pi(s) = \mathbb{E}_{a\sim\pi(\cdot\mid s)}\left[Q^\pi(s,a) - \alpha\log\pi(a\mid s)\right].
$$

SAC 使用双评论家 $Q_{\phi_1},Q_{\phi_2}$ 及其目标网络，目标值：

$$
y_t = r_t + \gamma(1-d_t)\left(\min_{i} Q_{\phi_i^-}(s_{t+1},a_{t+1}) - \alpha\log\pi_\theta(a_{t+1}\mid s_{t+1})\right),
\qquad a_{t+1}\sim\pi_\theta(\cdot\mid s_{t+1}).
$$

评论家损失与 TD3 同样使用两个 MSE 之和：

$$
\mathcal{L}(\phi_1,\phi_2)=\sum_{i=1}^{2}\mathbb{E}\left[(Q_{\phi_i}(s_t,a_t)-y_t)^2\right].
$$

目标评论家不做梯度回传，每一步按 Polyak 系数 $\tau$ 软更新。

## 3. 重参数化演员与 tanh 压缩

为了让演员损失可微，使用重参数化技巧。演员为每个动作维度输出高斯分布的均值与对数标准差：

$$
z = \mu_\theta(s) + \sigma_\theta(s)\odot\epsilon,\qquad \epsilon\sim\mathcal{N}(0,I),
$$

其中 log-std 被裁剪到 `[log_std_min, log_std_max]`（默认 `[-20, 2]`）以保证数值稳定。然后通过 $\tanh$ 压缩到 $[-1,1]$ 并映射到动作范围：

$$
u = \tanh(z),\qquad
a = \text{scale}\odot u + \text{bias}.
$$

### 对数概率的变量变换

若 $u=\tanh(z)$ 且 $z$ 的密度为 $p_Z(z)$，则 $u$ 的密度为

$$
p_U(u) = p_Z(z)\left|\frac{dz}{du}\right|
= p_Z(z)\left(1-\tanh^2(z)\right)^{-1}.
$$

取对数并对动作维度求和，再加上缩放 $a=\text{scale}\cdot u+\text{bias}$ 的常数雅可比项 $-\sum_j\log\text{scale}_j$：

$$
\log\pi_\theta(a\mid s)
= \sum_{j=1}^{m}\left[
\log\mathcal{N}\left(z_j;\mu_j,\sigma_j^2\right)
-\log\left(1-\tanh^2(z_j)+\varepsilon\right)
-\log\text{scale}_j
\right],
$$

其中 $\varepsilon=10^{-6}$ 防止 $\tanh(z)=\pm1$ 时对数发散。**若省略 $-\log(1-\tanh^2)$，熵估计和温度调节都会有偏；若省略 $-\log\text{scale}$，则只是在熵单位上换了一个常数**，为保证数学一致性本实现把两项都显式包含。

### 演员损失

固定评论家，重参数化采样 $a=\pi_\theta(s)$ 最大化软 Q：

$$
\mathcal{L}_\pi(\theta) = \mathbb{E}_{s\sim\mathcal{D},\,a\sim\pi_\theta(\cdot\mid s)}
\left[\alpha\log\pi_\theta(a\mid s) - \min_{i\in\{1,2\}}Q_{\phi_i}(s,a)\right].
$$

代码中 `_sample(observations)` 对当前观测重新采样可微动作，`q_pi = min(Q1, Q2)`，`actor_loss = (alpha * log_prob - q_pi).mean()`。

## 4. 自动温度调节

固定 $\alpha$ 对任务和奖励尺度敏感。SAC 将温度作为可学习变量，自动调整以使策略熵接近目标熵 $\bar{\mathcal{H}}$：

$$
\mathcal{L}(\alpha) = \mathbb{E}\left[-\alpha\left(\log\pi_\theta(a\mid s) + \bar{\mathcal{H}}\right)\right].
$$

实际优化 $\log\alpha$（参数 `log_alpha`），数值更稳定；$\alpha$ 在演员损失中作为常数系数（`.detach()`），仅通过专属优化器 `alpha_optimizer` 更新。目标熵取启发式

$$
\bar{\mathcal{H}} = -m - \sum_{j=1}^{m}\log\text{scale}_j,
$$

其中 $m$ 为动作维度。$-m$ 是归一化 $\tanh$ 空间的目标熵；由于实际动作的对数概率包含 $-\sum\log\text{scale}$，等价地减去它可使默认设置与归一化空间目标保持一致。用户也可在配置中显式传入 `target_entropy`。

实现中 `alpha_loss = -(log_alpha * (log_prob.detach() + target_entropy)).mean()`。每一步记录 `_current_alpha()`，Pendulum 实验中 $\alpha$ 大致从 0.2 自适应下降到 0.02 附近，表明策略逐步收敛、所需探索温度降低。

## 5. 网络结构与动作范围

- 演员：`Linear(obs,128) → ReLU → Linear(128,128) → ReLU → Linear(128, 2*m)`，前 $m$ 维为均值、后 $m$ 维为 log-std；训练时重参数化采样，确定性评估只取均值经 `tanh` 并缩放。
- 两个评论家：结构同 TD3，输入 `concat(obs, action)`，两层 128 单元 ReLU，输出标量。
- 两个目标评论家：从对应评论家初始化，`requires_grad=False`，每步 `tau=0.005` 软更新。
- 优化器：演员、评论家、温度分别使用独立 Adam，学习率默认均 `3e-4`。
- 动作边界必须有限且范围非零：这是 `tanh` 缩放与熵单位定义的前提。

## 6. 与代码的映射

| 数学对象 | 代码位置 |
|---|---|
| 高斯演员（均值与 log-std 头） | `SAC.actor`，`_actor_outputs` |
| 重参数化 + tanh 压缩 + 对数概率修正 | `SAC._sample` |
| 双评论家与目标网络 | `SAC.critic_1/2`、`critic_target_1/2` |
| 软 Q 目标 | `SAC.update` 中的 `soft_next_q = next_q - alpha * next_log_prob` |
| 演员损失 | `SAC.update` 中的 `actor_loss` |
| 自动温度 | `SAC.log_alpha`、`alpha_optimizer` |
| 确定性评估 | `SAC.act(..., deterministic=True)` |
| C++ 导出 | `SAC.export_layers()` |

### 导出说明

确定性策略只依赖高斯的均值部分：$a=\text{scale}\odot\tanh(\mu(s))+\text{bias}$。`SAC.export_layers` 对演员网络最后一层切出前 $m$ 行作为均值头，将输出激活设为 `tanh`，再由 `mlp_to_linear_layers` **追加**一个对角 `scale` 线性层与 `bias`。由于 `tanh` 在追加层之前，这个变换与 PyTorch 确定性输出严格等价；`tests/test_deploy.py` 验证了含非对称多动作缩放的 SAC 检查点导出后 C++ 推理结果与 Python 一致。

## 7. Pendulum 配置

| 参数 | 值 |
|---|---|
| `hidden_sizes` | `[128, 128]` |
| `actor_lr` / `critic_lr` / `alpha_lr` | `3e-4` / `3e-4` / `3e-4` |
| `gamma` / `tau` | `0.99` / `0.005` |
| `batch_size` | `128` |
| `buffer_capacity` / `learning_starts` | `100000` / `1000` |
| `train_frequency` | `1` |
| `alpha`（初始值） | `0.2` |
| `automatic_entropy_tuning` | `true` |
| `target_entropy` | `null`（使用上面推导的默认值） |
| `log_std_min` / `log_std_max` | `-20.0` / `2.0` |
| `total_steps` | `40000` |

在该配置下，SAC 在 Pendulum 上约 2 万步即从随机策略下降到约 $-110$ 到 $-130$ 的回合回报；5 个 seed 的 best 均值为 $-122.0$、final 均值为 $-122.3$，是三种连续控制算法中唯一 final 与 best 几乎无差距的，完整统计见 [实验报告](../experiments.md)。

## 8. 常见实现陷阱

- 计算 `log_prob` 时漏掉 tanh 的 $-\log(1-\tanh^2(z))$ 修正：价值目标中的熵项会严重偏差，温度调节会过热或过冷。
- 在对数概率中把 `tanh` 换成采样后的 `action` 做修正：修正必须基于 `tanh(z)`，而不是进一步缩放后的动作。
- 目标 Q 使用了在线评论家或对目标评论家回传梯度：目标必须 `torch.no_grad()` 且使用目标网络。
- 演员损失对 alpha 也求梯度并与温度优化器混在一起：本实现 detach alpha，只通过 `alpha_optimizer` 更新 `log_alpha`，避免双重更新。
- `log_std` 不做裁剪：数值溢出会让 `exp(log_std)` 变成 inf 或 0，导致 log-prob 与梯度 NaN。
- 动作范围下界等于上界（无自由度）的维度会让 `log(scale)` 无定义；构造器中显式拒绝。
- 重参数化时直接使用 `torch.tanh(mean)` 评估：训练采样必须用带噪声的 `z = mean + std * eps`，只有确定性推理才用均值。

## 9. 延伸阅读

- Haarnoja et al., *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor* (2018), arXiv:1801.01290.
- Haarnoja et al., *Soft Actor-Critic Algorithms and Applications* (2019), arXiv:1812.05905.
- Fujimoto et al., *Addressing Function Approximation Error in Actor-Critic Methods* (2018), arXiv:1802.09477.
