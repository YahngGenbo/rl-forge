# PPO：近端策略优化

对应实现：[ppo.py](../../src/rl_lab/agents/ppo.py)、[rollout_buffer.py](../../src/rl_lab/buffers/rollout_buffer.py)，配置示例：[configs/ppo/cartpole.yaml](../../configs/ppo/cartpole.yaml)。

## 1. 策略梯度与重要性采样

设策略 $\pi_\theta(a\mid s)$ 的参数为 $\theta$，目标是最大化折扣期望回报：

$$
J(\theta) = \mathbb{E}_{\tau\sim\pi_\theta}\left[\sum_t \gamma^t r_t\right].
$$

策略梯度定理给出：

$$
\nabla_\theta J(\theta) = \mathbb{E}_{s_t,a_t\sim\pi_\theta}\left[\nabla_\theta \log\pi_\theta(a_t\mid s_t)\, \hat A_t\right],
$$

其中 $\hat A_t$ 是优势估计。on-policy 方法每次更新后数据分布就过期了。为了让同一批 rollout 能被多次利用，PPO 用重要性采样比率把旧策略 $\pi_{\theta_{\text{old}}}$ 的样本重新加权到新策略：

$$
r_t(\theta) = \frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\text{old}}}(a_t\mid s_t)}
= \exp\left(\log\pi_\theta(a_t\mid s_t) - \log\pi_{\theta_{\text{old}}}(a_t\mid s_t)\right).
$$

## 2. 裁剪代理目标

未加约束的重要性比率在多次更新后可能方差爆炸。PPO 的裁剪代理目标为：

$$
L^{\text{CLIP}}(\theta) =
\mathbb{E}_t\left[\min\left(r_t(\theta)\hat A_t,\;
\operatorname{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat A_t\right)\right].
$$

直观理解：

- 当 $\hat A_t>0$（动作比平均好）时，目标鼓励提高其概率，但比率最多到 $1+\epsilon$ 后不再提供继续增大的梯度；
- 当 $\hat A_t<0$（动作比平均差）时，目标鼓励降低其概率，但比率低于 $1-\epsilon$ 后不再继续鼓励；
- 取二者的 `min` 使目标始终是未裁剪目标的悲观下界，防止一次更新把策略推得过远。

实现中由 `PPO.update` 的 `surrogate_1`、`surrogate_2` 与 `torch.max(-surrogate)` 完成（代码对负优势取负号后等价于最小化 $-L^{\text{CLIP}}$）。

### 价值函数损失

评论家 $V_\phi(s)$ 回归 GAE 回报 $\hat R_t = \hat A_t + V_\phi(s_t)$。默认开启价值裁剪（`clip_value_loss=True`）：

$$
V^{\text{clip}}_t = V_{\phi_{\text{old}}}(s_t) + \operatorname{clip}\left(V_\phi(s_t)-V_{\phi_{\text{old}}}(s_t), -\epsilon, +\epsilon\right),
$$

$$
L^{VF}(\phi) = \frac{1}{2}\,\mathbb{E}_t\left[\max\left((V_\phi(s_t)-\hat R_t)^2,\; (V^{\text{clip}}_t-\hat R_t)^2\right)\right].
$$

### 总损失

$$
L(\theta,\phi) = -L^{\text{CLIP}}(\theta) + c_v L^{VF}(\phi) - c_e\,\mathbb{E}_t[\mathcal{H}(\pi_\theta(\cdot\mid s_t))].
$$

对应 `PPO.update` 中的 `loss = policy_loss + value_coef * value_loss - entropy_coef * entropy`。

## 3. 广义优势估计（GAE）

时序差分误差：

$$
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t).
$$

GAE($\gamma,\lambda$) 是指数加权的多步 TD 误差：

$$
\hat A_t^{\text{GAE}(\gamma,\lambda)} = \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}
\quad\Longleftrightarrow\quad
\hat A_t = \delta_t + \gamma\lambda\, c_t \hat A_{t+1},
$$

其中 $c_t$ 表示“下一步仍在同一 episode”。取 $\lambda=0$ 得到一步 TD 的偏差低、方差高估计；取 $\lambda=1$ 得到 Monte Carlo 回报的高方差、低偏差估计；$0<\lambda<1$ 在两者之间权衡。回报目标为 $\hat R_t = \hat A_t + V(s_t)$。

本项目在 [RolloutBuffer](../../src/rl_lab/buffers/rollout_buffer.py) 中存储 rollout，并通过 `compute_gae(last_value, gamma, gae_lambda)` 反向计算优势与回报。`PPO.update` 默认对整个批次的优势做标准化（`normalize_advantage=True`），降低不同回报尺度下的梯度方差。

### 截断处理：一个容易做错的细节

$\delta_t$ 需要 $V(s_{t+1})$。当第 $t$ 步因时间上限被截断（`truncated=True`）时，$s_{t+1}$ 是截断边界状态，而下一步的新 episode 观测与之不同。如果直接拿 rollout 中下一条转移的 $V$ 作为下一价值，就会把下一个 episode 的状态价值错误地接到当前轨迹上。

因此 `RolloutBuffer.add` 额外保存 `bootstrap_value`：训练循环在环境因时间上限截断时，**在 reset 之前**用当前评论家计算边界观测的价值并写入缓冲区。`compute_gae` 对三类结束情形分别处理：

| 情形 | $\delta_t$ 中的下一价值 | 是否把 $\hat A_{t+1}$ 续到 $\hat A_t$ |
|---|---|---|
| 真正终止 `terminated=True` | 0 | 否 |
| 时间截断 `truncated=True` | 该步保存的 `bootstrap_value` | 否（下一步属于新 episode） |
| 普通步 | 下一条存储的 $V$ 或 rollout 末尾的 `last_value` | 是 |

`tests/test_rollout_buffer.py` 用人工计算的数值验证了这三种情况。对于 CartPole 的 500 步上限、Pendulum 的 200 步上限，这项处理避免了跨 episode 的优势泄漏。

## 4. 动作分布

### 离散动作（Discrete）

演员输出 logits，策略为 $\operatorname{Categorical}(\text{logits})$。训练时从类别分布采样，记录 `log_prob`；确定性评估取 `argmax`。导出时演员网络直接输出各动作 logits，C++ 端取 argmax 即贪心动作。

### 连续动作（1-D Box）

演员输出高斯均值 $\mu_\theta(s)$，探索噪声的标准差由与状态无关的可学习参数 `log_std` 给出：

$$
\pi_\theta(a\mid s) = \mathcal{N}\left(a; \mu_\theta(s), \operatorname{diag}(\exp^2(\text{log\_std}))\right).
$$

连续分支的采样动作会先裁剪到动作空间边界再执行，`log_prob` 按实际执行的裁剪后动作计算；确定性评估返回裁剪后的均值。连续 PPO 由 `tests/test_agents.py` 与训练冒烟测试覆盖，但 Pendulum 上对超参数、奖励尺度与训练步数都很敏感，本次发布的基准主表只包含离散 CartPole 的 PPO，避免把未调稳的连续结果混入主表。

## 5. 与代码的映射

| 组件 | 代码位置 |
|---|---|
| 演员（logits 或均值头） | `PPO.actor` |
| 评论家 $V_\phi$ | `PPO.critic` |
| 连续策略 `log_std` | `PPO.log_std`（`nn.Parameter`） |
| 采样、log-prob 与价值 | `PPO.act_with_details`，供 rollout 收集 |
| GAE 与回报 | `RolloutBuffer.compute_gae` |
| 裁剪策略损失、价值裁剪、熵奖励 | `PPO.update` |
| KL 近似与裁剪比例监控 | `approx_kl = E[(r-1)-\log r]`，`clip_fraction = E[|r-1|>\epsilon]` |
| 学习率线性退火 | `PPO.set_progress(fraction)`，由训练循环在每次更新前调用 |
| 目标网络 | PPO 不需要目标网络（on-policy） |

## 6. CartPole 配置与调参记录

最终配置（`configs/ppo/cartpole.yaml`）：

| 参数 | 值 |
|---|---|
| `hidden_sizes` / 激活 | `[64, 64]` / `tanh` |
| `orthogonal_init` | `false`（PyTorch 默认初始化） |
| `learning_rate` | `5e-4`，按进度线性退火到 0 |
| `gamma` / `gae_lambda` | `0.99` / `0.95` |
| `clip_coef` | `0.2` |
| `clip_value_loss` | `true` |
| `value_coef` / `entropy_coef` | `0.5` / `0.01` |
| `max_grad_norm` | `0.5` |
| `n_steps` | `1024`（每次 rollout 的环境步数） |
| `n_epochs` / `minibatch_size` | `10` / `64` |
| `normalize_advantage` | `true` |
| `anneal_lr` | `true` |
| `total_steps` | `102400`（100 次 rollout 更新） |

调参时观察到：

- 正交初始化 + 演员输出增益 `0.01` 时，离散 CartPole 前期策略过于接近均匀，学习偏慢；改为 PyTorch 默认初始化后学习明显更快。
- 关闭学习率退火时，策略在达到 500 分后仍会因后续较大步长更新而回落；开启线性退火到 0 后，5 个 seed 的 best 评估均值达到 498.1（最低 494.1）。但仍有部分 seed 在退火中后期从高位回落（final 均值 391.9），因此评估同时报告 best 与 final，并按固定验证集选择 `best.pt`。

## 7. 常见实现陷阱

- 比率写成 `exp(new_log_prob.detach() - old_log_prob)`：detach 放错位置会切断策略梯度；正确做法是对 `new_log_prob - old_log_prob` 求 exp。
- 每个 minibatch 只做一次反向传播却按 epoch 循环错误地复用旧 log-prob：旧 log-prob 必须在整个 update 期间保持不变，只在新一轮 rollout 收集时重算。
- 优势不归一化或对每个 minibatch 单独归一化：推荐对整个 rollout 的原始优势统一标准化后再切分 minibatch。
- 价值损失忘记乘 0.5 或忘记价值裁剪；两者需与论文/参考实现公式保持一致并记录在配置中。
- 忽略 `terminated` 与 `truncated` 区别，在时间上限处错误 bootstrap；本仓库通过 `bootstrap_value` 专门处理。
- 学习率退火与探索噪声退火不同：PPO 通常不退火探索，而是通过策略熵自然降低探索程度；`log_std` 会随梯度更新自动调整。

## 8. 延伸阅读

- Schulman et al., *Trust Region Policy Optimization* (2015), arXiv:1502.05477.
- Schulman et al., *Proximal Policy Optimization Algorithms* (2017), arXiv:1707.06347.
- Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation* (2015), arXiv:1506.02438.
