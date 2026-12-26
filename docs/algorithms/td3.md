# TD3：双延迟深度确定性策略梯度

对应实现：[td3.py](../../src/rl_lab/agents/td3.py)，配置示例：[configs/td3/pendulum.yaml](../../configs/td3/pendulum.yaml)。建议先阅读 [DDPG 笔记](ddpg.md)。

## 1. DDPG 的问题

TD3（Twin Delayed DDPG，Fujimoto 等，2018）指出 DDPG 在连续控制中经常失败的原因主要来自函数逼近误差：

1. **Q 值过估计**：评论家误差在演员最大化 $Q$ 时被系统性放大，导致策略利用评论家高估的区域，随后评论家再把这个错误当作目标，形成反馈环。
2. **目标方差大**：确定性目标对评论家误差高度敏感，演员更新频率与评论家相同进一步加剧不稳定。
3. **策略更新过密**：评论家尚未收敛时演员就快速更新，容易进入错误的梯度方向。

TD3 用三个针对性修改解决这些问题，本项目在 `TD3` 中逐项实现。

## 2. 三个改进

### 2.1 截断双 Q 学习（Clipped Double-Q Learning）

同时训练两个独立的评论家 $Q_{\phi_1}, Q_{\phi_2}$，目标值取较小者：

$$
y_t = r_t + \gamma(1-d_t)\min_{i\in\{1,2\}} Q_{\phi_i^-}\left(s_{t+1},\tilde a_{t+1}\right).
$$

两个评论家的误差方向不完全相同，取最小值类似“乐观-保守”的下界估计，缓解过估计。评论家损失为两个 MSE 之和：

$$
\mathcal{L}(\phi_1,\phi_2) = \sum_{i=1}^{2}\mathbb{E}\left[(Q_{\phi_i}(s_t,a_t)-y_t)^2\right].
$$

演员只使用第一个评论家 $Q_{\phi_1}$：

$$
\nabla_\theta J(\theta) = \mathbb{E}_s\left[\nabla_\theta Q_{\phi_1}(s,\mu_\theta(s))\right].
$$

### 2.2 目标策略平滑（Target Policy Smoothing）

TD3 注意到确定性目标策略对评论家的小误差非常敏感：在动作维度上，评论家误差的局部尖峰会使目标值极不稳定。于是在目标动作上加入截断高斯噪声：

$$
\tilde a_{t+1} = \operatorname{clip}\left(
\mu_{\theta^-}(s_{t+1}) + \operatorname{clip}(\xi, -c, c),\;
-1, +1
\right) \cdot \text{scale} + \text{bias},
\qquad
\xi\sim\mathcal{N}(0,\sigma^2 I),
$$

其中 $\sigma$ 为 `policy_noise`（默认 `0.2`），$c$ 为 `noise_clip`（默认 `0.5`）。这相当于在目标策略周围平滑价值函数：相似动作应有相似价值，使演员不容易利用评论家误差的尖峰。

> 注意：这里的噪声加在**归一化动作空间** $[-1,1]$ 再映射到环境范围；与环境交互时的探索噪声则直接加在缩放后的环境动作上。

### 2.3 延迟策略更新（Delayed Policy Updates）

评论家每一步都更新，但演员、演员目标网络、两个评论家目标网络每 `policy_delay` 步才更新一次（默认 `2`）。评论家先变得更准确，演员再根据更可靠的价值梯度移动，目标网络也不会过早漂移。参数仍使用与 DDPG 相同的 Polyak 软更新。

## 3. 实现细节

`TD3.update(batch)` 的单步流程：

1. 用目标演员与目标评论家计算带平滑噪声的下一动作和双 Q 目标；
2. 计算两个当前评论家的预测与 MSE 之和，反向传播并更新 $\phi_1,\phi_2$；
3. `self._gradient_steps += 1`；
4. 若 `_gradient_steps % policy_delay == 0`：
   - 计算 $-\frac{1}{N}\sum Q_{\phi_1}(s_i,\mu_\theta(s_i))$，更新演员；
   - 对演员目标、两个评论家目标执行 `soft_update`。

返回的指标中，`critic_loss` 与 `q_mean` 每次更新都有，`actor_loss` 仅在执行了延迟更新的步骤出现；训练循环会按出现次数分别平均，因此日志里的 `train/actor_loss` 不会被非更新步骤的 0 稀释。

网络结构与 DDPG 一致：演员与每个评论家均为两层 128 单元的 ReLU MLP；动作范围通过 `scale`/`bias` 仿射映射自 $[-1,1]$。

## 4. 与 DDPG 的对照

| 维度 | DDPG | TD3 |
|---|---|---|
| 评论家数量 | 1 | 2（取较小值作为目标） |
| 目标动作噪声 | 无 | 截断高斯平滑（`policy_noise`、`noise_clip`） |
| 演员/目标更新频率 | 每次评论家更新 | 每 `policy_delay=2` 次评论家更新 |
| 目标网络更新 | Polyak 软更新 | 同样的 Polyak 软更新 |
| 探索噪声 | 高斯噪声（`exploration_noise`） | 高斯噪声（`exploration_noise`） |
| 导出 | 演员 + 缩放对角层 | 演员 + 缩放对角层 |

## 5. 与代码的映射

| 数学对象 | 代码位置 |
|---|---|
| 演员 $\mu_\theta$ / 目标演员 | `TD3.actor`、`TD3.actor_target` |
| 双评论家及目标 | `TD3.critic_1`、`critic_2`、`critic_target_1`、`critic_target_2` |
| 目标动作平滑 | `TD3.update` 中的 `raw_next_actions + noise`、`torch.clamp(..., -1, 1)` |
| 截断双 Q 目标 | `torch.minimum(next_q_1, next_q_2)` |
| 延迟更新与软更新 | `if self._gradient_steps % self.policy_delay == 0:` |
| 导出 | `TD3.export_layers()` |

## 6. Pendulum 配置

| 参数 | 值 |
|---|---|
| `hidden_sizes` | `[128, 128]` |
| `actor_lr` / `critic_lr` | `1e-3` / `1e-3` |
| `gamma` / `tau` | `0.99` / `0.005` |
| `batch_size` | `128` |
| `buffer_capacity` / `learning_starts` | `100000` / `1000` |
| `train_frequency` | `1` |
| `exploration_noise` | `0.1` |
| `policy_noise` / `noise_clip` | `0.2` / `0.5` |
| `policy_delay` | `2` |
| `max_grad_norm` | `0.5` |
| `total_steps` | `60000` |

在该配置下，TD3 在 Pendulum 上从约 $-1100$ 的随机水平学习到 best 均值 $-123.2$、final 均值 $-127.0$；多个随机种子的详细统计见 [实验报告](../experiments.md)。`tests/test_agents.py` 专门验证了默认 `policy_delay=2` 时第一次更新不更新演员/目标，第二次才更新。

## 7. 常见实现陷阱

- 目标平滑噪声只加在演员输出上、却忘记在 $\tanh$ 后（归一化前）裁剪或忘记在缩放后再裁剪到环境边界，导致目标动作越界。
- 演员更新误用两个评论家的均值或较大者；论文标准做法是用 $Q_{\phi_1}$。
- 延迟更新计数器统计的是环境步而不是梯度步；本项目统计 `update()` 次数。
- 第一次更新就执行 actor loss 并用 0 占位写日志，会拉低 `train/actor_loss` 均值；应在未更新时从指标字典中省略。
- 把 `tau` 设得过大（接近 1）等价于几乎硬更新，会削弱 TD3 的稳定性；`policy_noise` 与 `noise_clip` 的比例也需匹配动作范围。

## 8. 延伸阅读

- Fujimoto, van Hoof & Meger, *Addressing Function Approximation Error in Actor-Critic Methods* (2018), arXiv:1802.09477.
- Lillicrap et al., *Continuous Control with Deep Reinforcement Learning* (2015), arXiv:1509.02971.
