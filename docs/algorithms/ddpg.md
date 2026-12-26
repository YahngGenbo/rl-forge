# DDPG：深度确定性策略梯度

对应实现：[ddpg.py](../../src/rl_lab/agents/ddpg.py)，配置示例：[configs/ddpg/pendulum.yaml](../../configs/ddpg/pendulum.yaml)。

## 1. 动机：连续动作不能直接取 argmax

DQN 类方法在离散动作空间里通过 $\max_{a'}Q(s',a')$ 构造目标。连续动作空间中这个最大化通常没有解析解，逐步数值优化代价又很高。DDPG（Deep Deterministic Policy Gradient）把确定性策略梯度与 DQN 的稳定技巧结合，用一个确定性演员直接输出动作：

$$
a = \mu_\theta(s) \in \mathbb{R}^{m}.
$$

演员与评论家都是可微网络，评论家 $Q_\phi(s,a)$ 输入状态与动作，输出标量价值。

## 2. 确定性策略梯度

若策略 $\mu_\theta$ 是确定性的，目标是最大化

$$
J(\theta) = \mathbb{E}_{s\sim \mu_\theta}\left[Q^\mu(s,\mu_\theta(s))\right].
$$

Silver 等人的确定性策略梯度定理给出：

$$
\nabla_\theta J(\theta) = \mathbb{E}_{s\sim \mathcal{D}}\left[
\nabla_a Q_\phi(s,a)\big|_{a=\mu_\theta(s)} \nabla_\theta \mu_\theta(s)
\right].
$$

实现上不需要显式求两个雅可比矩阵：把 $\mu_\theta(s)$ 的输出直接送入评论家 $Q_\phi(s,\mu_\theta(s))$，对 $\theta$ 做反向传播即可，且更新演员时**不更新评论家参数**（只计算图经过评论家）。对应 `DDPG.update` 中的 `actor_loss = -self.critic(cat(obs, actor_action(obs))).mean()`。

## 3. 稳定训练的四件套

### 3.1 经验回放

与 DQN 一样，转移存入 `ReplayBuffer`，训练时随机采样，降低样本相关性。

### 3.2 目标网络与软更新

维护演员目标网络 $\mu_{\theta^-}$ 与评论家目标网络 $Q_{\phi^-}$，目标值由目标网络计算：

$$
y_t = r_t + \gamma(1-d_t)\, Q_{\phi^-}\left(s_{t+1},\mu_{\theta^-}(s_{t+1})\right).
$$

但参数不周期性硬拷贝，而是每一步做 Polyak 滑动平均：

$$
\theta^- \leftarrow \tau\theta + (1-\tau)\theta^-, \qquad
\phi^- \leftarrow \tau\phi + (1-\tau)\phi^-,
$$

其中 $\tau\ll 1$（默认 `0.005`）。目标变化平滑，降低“追移动目标”的不稳定性。实现位于 [\_continuous.py](../../src/rl_lab/agents/_continuous.py) 的 `soft_update`。

### 3.3 评论家回归

$$
\mathcal{L}(\phi) = \mathbb{E}_{(s,a,r,s',d)\sim\mathcal{D}}\left[
(Q_\phi(s,a) - y)^2
\right].
$$

本项目使用普通 MSE，先更新评论家，再固定评论家计算演员损失并更新演员。

### 3.4 探索噪声

确定性策略本身没有随机性，训练时在动作上叠加高斯噪声：

$$
a_t = \operatorname{clip}\left(\mu_\theta(s_t) + \xi_t,\; a_{\text{low}}, a_{\text{high}}\right), \qquad
\xi_t\sim\mathcal{N}(0,\sigma^2 I).
$$

评估（`deterministic=True`）不加噪声并同样裁剪到动作范围。`act` 使用独立的 NumPy `Generator`，其种子来自智能体的 `seed`，因此训练行为可复现。

## 4. 动作范围与网络结构

连续动作空间假设为有限边界的 1-D Box $[a_{\text{low}},a_{\text{high}}]$。令

$$
\text{scale} = \frac{a_{\text{high}}-a_{\text{low}}}{2},\qquad
\text{bias} = \frac{a_{\text{high}}+a_{\text{low}}}{2},
$$

演员网络最后一层使用 $\tanh$ 输出原始值 $\tilde a\in[-1,1]^m$，再仿射映射：

$$
\mu_\theta(s) = \text{scale}\odot\tanh(\tilde a(s)) + \text{bias}.
$$

因此任意有界连续动作范围都能被演员自然覆盖，无需额外裁剪（`act` 的 clip 只是数值安全网）。

网络结构：

- 演员：`Linear(obs,128) → ReLU → Linear(128,128) → ReLU → Linear(128, action_dim) → Tanh`，再做上述缩放；
- 评论家：输入 `concat(observation, action)`，`Linear(obs+act,128) → ReLU → Linear(128,128) → ReLU → Linear(128,1)`；
- 优化器：演员与评论家分别使用 Adam（默认学习率均 `1e-3`），梯度范数裁剪 `0.5`（可设为 `null` 关闭）。

## 5. 与代码的映射

| 数学对象 | 代码位置 |
|---|---|
| 演员 $\mu_\theta$ | `DDPG.actor`，由 `build_actor` 构建 |
| 演员目标 $\mu_{\theta^-}$ | `DDPG.actor_target` |
| 评论家 $Q_\phi$ | `DDPG.critic`，由 `build_critic` 构建 |
| 评论家目标 $Q_{\phi^-}$ | `DDPG.critic_target` |
| 高斯探索噪声 | `DDPG.act(..., deterministic=False)` |
| 评论家损失与演员损失 | `DDPG.update` |
| 软更新 | `soft_update(..., tau)` |
| 确定性策略导出 | `DDPG.export_layers()` |

### 导出到 C++：缩放层不是折叠到权重

一个容易犯的数学错误是把 `scale` 乘进最后一层 $\tanh$ 前的权重。对非线性激活，

$$
\tanh(\operatorname{diag}(\text{scale}) z) \ne \operatorname{diag}(\text{scale})\tanh(z),
$$

所以不能在 $\tanh$ 之前折叠动作缩放。正确做法是在 `tanh` 层之后追加一个对角线性层：

$$
a = \operatorname{diag}(\text{scale})\cdot\tanh(z) + \text{bias}.
$$

`mlp_to_linear_layers` 对带 `output_scale`/`output_bias` 的演员自动追加这一层，使导出的 `RLP1` 策略与 PyTorch 的确定性输出严格等价。该结论同样适用于 TD3 与 SAC 的演员导出。

## 6. Pendulum 配置

| 参数 | 值 |
|---|---|
| `hidden_sizes` | `[128, 128]` |
| `actor_lr` / `critic_lr` | `1e-3` / `1e-3` |
| `gamma` / `tau` | `0.99` / `0.005` |
| `batch_size` | `128` |
| `buffer_capacity` | `100000` |
| `learning_starts` | `1000` |
| `train_frequency` | `1` |
| `exploration_noise` | `0.1` |
| `max_grad_norm` | `0.5` |
| `total_steps` | `60000` |

Pendulum 的原始回合回报范围约为 $[-1600,0]$ 附近（随机策略约 $-1200$，优秀策略接近 $-110$ 到 $-150$，具体取决于评估回合与实现细节）。在 5 个随机种子上，DDPG 从接近随机策略的约 $-1130$ 学习到 best 均值 $-123.1$、final 均值 $-127.2$；详细数值与最终结果见 [实验报告](../experiments.md)。

## 7. 常见实现陷阱

- 更新演员时把评论家参数也更新了：演员损失只应对 `actor.parameters()` 调用优化器；评论家参数在演员反向传播中会累积梯度，下一次评论家更新前需要清空。
- 忘记对目标网络做 `requires_grad_(False)` 或 `torch.no_grad()`，浪费显存且可能引入二阶图。
- 探索噪声加在目标网络计算中：行为探索噪声只应出现在与环境交互的 `act` 中；目标策略应使用干净的目标网络输出。
- 忘记把动作裁剪到环境范围，导致环境行为异常或动作越界。本项目在 `act` 与目标平滑后都裁剪。
- 输出缩放折叠进 $\tanh$ 前的权重：见上文，非线性情况下不成立。
- 有界 Box 动作空间直接输出未缩放的 `tanh`：会导致学习初期的动作范围与环境奖励尺度不匹配。本实现显式做 `scale` 与 `bias` 变换。

## 8. 延伸阅读

- Silver et al., *Deterministic Policy Gradient Algorithms*, ICML (2014).
- Lillicrap et al., *Continuous Control with Deep Reinforcement Learning* (2015), arXiv:1509.02971.
- Mnih et al., *Asynchronous Methods for Deep Reinforcement Learning* (2016), arXiv:1602.01783（A3C 中的经验回放与目标网络讨论可作背景）。
