# 第四章 优化算法



神经网络可以看成一个带参数的函数。给定输入 $x$，模型会经过前向传播得到预测结果，再通过损失函数衡量预测和真实标签之间的差距。训练的目标，就是不断调整模型参数，让损失越来越小。

如果用 $\theta$ 表示模型里的所有可学习参数，用 $L(\theta)$ 表示当前参数下的损失，那么训练神经网络本质上就是在解一个优化问题：

$$
\min_\theta L(\theta)
$$

## 1. 梯度下降
只有一个参数 $\theta$，损失函数是 $L(\theta)$。

如果我们站在当前参数位置 $\theta_t$，梯度

$$
\frac{dL}{d\theta}
$$

表示损失函数在这个位置的变化方向。

如果梯度是正的，说明当 $\theta$ 增大时，损失会增大。为了让损失变小，我们应该让 $\theta$ 往小的方向走。而如果梯度是负的，说明当 $\theta$ 增大时，损失会减小。为了让损失变小，我们应该让 $\theta$ 往大的方向走。

所以不管梯度是正还是负，想让损失下降，一个自然的选择就是沿着梯度的反方向更新参数：

$$
\theta_{t+1} = \theta_t - \eta \frac{dL}{d\theta}
$$

这里的 $\eta$ 是**学习率（learning rate）**，用来控制每一步走多远。

如果参数不止一个，而是一整个向量，那么更新规则可以写成：

$$
\theta_{t+1} = \theta_t - \eta \nabla_\theta L(\theta_t)
$$

这就是最基本的**梯度下降（Gradient Descent）**。

## 2. 随机梯度下降

既然每次用完整训练集太贵，一个自然的问题就是：

> **能不能每次只看一部分数据，也大致知道参数该往哪里走？**

这就是随机梯度下降的核心思想。

最极端的做法是每次只随机抽取一个样本 $(x_i, y_i)$，用这个样本的损失梯度近似整个训练集的梯度：

$$
\nabla_\theta L(\theta) \approx \nabla_\theta \ell_i(\theta)
$$

于是参数更新变成：

$$
\theta_{t+1} = \theta_t - \eta \nabla_\theta \ell_i(\theta_t)
$$

这就是最原始意义上的**随机梯度下降（Stochastic Gradient Descent）**。

## 3. Mini-batch SGD：深度学习里的默认训练方式

在现代深度学习中，我们通常说的 SGD，很多时候指的是 **Mini-batch SGD**。也就是说，每次不是使用一个样本，也不是使用整个训练集，而是随机抽取一小批样本：

$$
\mathcal{B} = \{(x_i, y_i)\}_{i \in B}
$$

然后计算这个 mini-batch 上的平均损失：

$$
L_{\mathcal{B}}(\theta) = \frac{1}{|\mathcal{B}|} \sum_{i \in B} \ell_i(\theta)
$$

再用它的梯度来更新参数：

$$
\theta_{t+1} = \theta_t - \eta \nabla_\theta L_{\mathcal{B}}(\theta_t)
$$

Mini-batch SGD 介于完整 batch gradient descent 和单样本 SGD 之间。如果 batch size 很大，梯度估计更稳定，但每一步计算成本更高，而且更新次数变少；如果 batch size 很小，每一步计算更便宜，更新更频繁，但梯度噪声更大，训练可能更抖。因此，mini-batch 实际上是在计算效率和梯度估计质量之间做折中。

从实现角度看，PyTorch 中常见的训练循环其实就是 mini-batch SGD 的形式

通常做法是在每个 epoch 开始时打乱训练数据，然后按顺序切成一个个 mini-batch。这样可以避免模型总是看到固定顺序的数据。

如果数据不打乱，mini-batch 之间可能带有很强的偏差。比如一个分类数据集里，前一部分全是猫，后一部分全是狗。如果不打乱数据，模型在前几步只看到猫，后几步只看到狗，梯度方向就会非常不稳定。打乱数据的目的，是让每个 mini-batch 尽量像整个训练集的一个小型随机样本。这样 mini-batch 梯度虽然仍然有噪声，但它至少不会长期偏向某一类数据。

这也是为什么在 PyTorch 的 DataLoader 中，训练集通常会设置 `shuffle=True` 的原因。

```
dataloader = utils.DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
)
```

而验证集和测试集通常不需要 `shuffle=True`。因为验证和测试阶段不更新参数，只需要稳定地评估模型性能，数据顺序并不影响最终平均指标。

## 4. SGD 中的 Weight Decay

在训练神经网络时，我们通常希望模型不仅能在训练集上表现好，还能在未见过的数据上泛化得好。为了提高泛化能力，我们经常会使用一些正则化手段，来约束模型的复杂度。

一个常见做法是在损失函数里额外加入一个惩罚项，让模型倾向于使用更小的权重：

$$
L_{\text{reg}}(\theta) = L(\theta) + \frac{\lambda}{2}\|\theta\|_2^2
$$

这里的 $\lambda$ 是正则化强度，控制我们有多希望参数变小。$\|\theta\|_2^2$ 表示参数平方和。这个项越大，说明参数整体越大；加入它之后，优化器不仅要降低原来的训练损失，也要避免参数无限变大。

这通常被称为 **L2 regularization**。而在 SGD 里，它也经常被叫做 **weight decay**。

这个名字来自它对参数更新的影响。因为：

$$
\nabla_\theta \frac{\lambda}{2}\|\theta\|_2^2 = \lambda \theta
$$

所以加入 L2 正则项之后，梯度变成：

$$
g_t + \lambda \theta_t
$$

于是 SGD 的更新规则变成：

$$
\theta_{t+1} = \theta_t - \eta (g_t + \lambda \theta_t)
$$

把它展开一下：

$$
\theta_{t+1} = (1 - \eta \lambda)\theta_t - \eta g_t
$$

这一步很重要。除了正常的梯度更新 $-\eta g_t$ 之外，参数本身还会被乘上一个小于 1 的系数 $(1 - \eta\lambda)$。也就是说，每一步更新都会让权重稍微向 0 衰减一点，所以它被称为 weight decay。

直观来说，普通 SGD 只问：

> **为了降低当前 batch 的损失，参数应该怎么动？**

而带 weight decay 的 SGD 还会额外问：

> **在降低损失的同时，能不能让参数别变得太大？**

所以 weight decay 可以看成一种约束模型复杂度的手段。它不会直接减少模型参数个数，而是让模型更倾向于使用较小的权重。

不过需要注意，通常我们不会对所有参数都使用 weight decay。比如 Linear 的 bias、LayerNorm 的 scale 和 shift 参数常常不做 weight decay，因为这些参数不是普通线性层或卷积层的权重，对它们衰减不一定有帮助。实际项目中，经常会通过参数组给不同参数设置不同的 `weight_decay`。

## 5. momentum 

SGD 的更新规则非常简单：

$$
\theta_{t+1} = \theta_t - \eta g_t
$$

其中，$g_t$ 是当前 mini-batch 上的梯度。

这个公式的直觉很清楚：当前梯度指向损失上升最快的方向，所以我们沿着负梯度方向走一步。但是，SGD 有一个明显的问题：

> **每一步都只相信当前 mini-batch 的梯度。**

如果当前 mini-batch 的梯度方向比较准确，更新就比较顺；如果当前 mini-batch 带有噪声，更新方向就会抖动。深度学习中的损失曲面通常又很复杂，有些方向很陡，有些方向很平。SGD 在陡峭方向上可能来回震荡，在平缓方向上又前进得很慢。

Momentum 的核心想法很简单：

> **当前更新方向不只由当前梯度决定，也由过去的更新方向决定。Momentum 会把过去的梯度方向累积起来，用一个更平滑、更有惯性的方向更新参数。**

在普通 SGD 中，每一步的更新方向是 $-g_t$。Momentum 会额外维护一个变量 $v_t$，它可以理解成参数更新的“速度”或者“动量”。每一步，我们先更新这个动量：

$$
v_t = \beta v_{t-1} + g_t
$$

然后用这个动量更新参数：

$$
\theta_{t+1} = \theta_t - \eta v_t
$$

这里的 $\beta$ 通常叫做 momentum coefficient，常见取值是 0.9。

这个公式的直觉是：

- $g_t$ 是当前梯度；
- $v_{t-1}$ 是过去梯度方向的累计；
- $\beta$ 控制过去方向保留多少。

如果连续很多步的梯度方向相似，那么这些梯度会不断累积，$v_t$ 会变大，参数在这个方向上前进得更快；如果某个方向的梯度一会儿为正、一会儿为负，那么这些梯度会相互抵消，$v_t$ 在这个方向上不会积累太多，震荡就会减弱。



Momentum 是 SGD 的一个重要改进。它没有改变沿着梯度下降的基本方向，但改变了每一步使用的方向：不再只看当前梯度，而是把过去的梯度方向也纳入考虑。

它的主要作用可以概括为：

1. **减少震荡**：如果某个方向的梯度来回变化，momentum 会让正负方向相互抵消，从而减弱震荡。
2. **加速一致方向**：如果很多步的梯度方向都相似，momentum 会不断积累这个方向，让参数更新更快。
3. **引入优化器状态**：由于 momentum 需要维护速度变量，因此 optimizer 不再是无状态的更新规则。

但是，momentum 仍然有一个重要限制：

> **所有参数仍然共享同一个全局学习率。**

也就是说，momentum 可以平滑方向、积累方向，但它并不会自动判断某个参数应该用大一点的学习率，另一个参数应该用小一点的学习率。但是，在复杂模型中，不同参数的梯度尺度可能差别很大。有些参数频繁收到大梯度，有些参数梯度长期很小。如果所有参数都使用同一个学习率，训练可能仍然不够灵活。

## 6. Nesterov Momentum：先往前看一眼

Momentum 的想法是让参数带着惯性往前走。但这也带来一个问题：如果惯性太强，参数可能冲过头。等参数真的冲过头了，才发现前方的损失曲面变陡了，才开始减速，这时可能已经浪费了几步。那么，有没有办法提前感知到前方的变化，从而调整速度呢？

这就是 **Nesterov Momentum** ([Sutskever et al. 2013](https://datawhalechina.github.io/deep-learning-notes/zh/ch4-optimization-algorithms/ch4.2-momentum-nesterov.html#ref-Ilya2013Momentum))。它的核心思想是：

> **既然我们大概率会沿着惯性方向往前走，那不如先在“往前看一步”的位置估计梯度。**

也就是说，普通 momentum 问的是，我现在站在 𝜃𝑡，这里的梯度是什么？而 Nesterov momentum 问的是，按照当前惯性，我马上会走到前面某个位置。那前面那个位置的梯度是什么？

一种常见写法是：

$$
\begin{align}
\tilde{\theta}_t &= \theta_t - \eta \beta v_{t-1} \\
g_t &= \nabla_\theta L(\tilde{\theta}_t) \\
v_t &= \beta v_{t-1} + g_t \\
\theta_{t+1} &= \theta_t - \eta v_t
\end{align}
$$

这里的 $\tilde{\theta}_t$ 就是一个 lookahead 的位置。我们先根据上一轮的动量方向，估计参数接下来可能到达的位置；然后在这个位置计算梯度 $g_t$，再用它更新动量和参数。

不过，需要注意的是，深度学习框架中的 Nesterov momentum 通常不会真的先把参数移动到 $\tilde{\theta}_t$，再重新做一次 forward 和 backward。这是因为在 PyTorch 的训练流程里，梯度是在调用 `loss.backward()` 时算好的，而 `optimizer.step()` 发生在反向传播之后。也就是说，当优化器开始更新参数时，`p.grad` 已经存在了，它通常就是在当前参数 $\theta_t$ 上计算出来的梯度。

因此，PyTorch 采用的是一种更适合框架实现的 Nesterov 形式。它先像普通 momentum 一样更新动量：

$$
v_t = \beta v_{t-1} + g_t
$$

然后不直接使用 $v_t$ 更新参数，而是使用下面这个修正后的方向：

$$
\beta v_t + g_t
$$

这就相当于，在当前梯度的基础上，额外加上一个 $\beta v_t$ 的修正项，这个修正项可以看作是对下一步惯性方向的提前修正。因为 $v_t$ 是累积到当前步的动量，所以 $\beta v_t$ 可以理解为下一步将要更新的惯性方向。

这样，参数更新就可以写成：

$$
\theta_{t+1} = \theta_t - \eta (\beta v_t + g_t)
$$

和普通 momentum 对比一下：

$$
\theta_{t+1} = \theta_t - \eta v_t
$$

这就是它 lookahead 的实现方式。

对应到代码，普通 momentum 通常写成：

```python
v.mul_(self.momentum).add_(p.grad)
p.sub_(self.lr * v)
```

而 PyTorch 风格的 Nesterov momentum 可以写成：

```python
v.mul_(self.momentum).add_(p.grad)
p.sub_(self.lr * (self.momentum * v + p.grad))
```

所以，显式 lookahead 版本强调先移动到 $\tilde{\theta}_t$，再在那里算梯度。而 PyTorch 风格的实现是在已有梯度的基础上，构造一个 Nesterov 修正后的更新方向。它更适合常规的训练流程。

## 7. Adagrad：自适应学习率

Adagrad ([Duchi et al. 2011](https://datawhalechina.github.io/deep-learning-notes/zh/ch4-optimization-algorithms/ch4.3-adagrad.html#ref-Duchi2011Adagrad)) 要解决的正是这个问题。它的想法非常直接：

> **不要让所有参数共享同一个学习率，而是根据每个参数过去的梯度大小，为每个参数自动调整有效学习率。**

Adagrad 的全称是 **Adaptive Gradient Algorithm** [@Duchi2011Adagrad]。它的核心是为每个参数维护一个历史梯度平方和。

假设第 $t$ 步的梯度是：

$$
g_t = \nabla_\theta L_t(\theta_t)
$$

Adagrad 会维护一个和参数形状相同的变量 $s_t$：

$$
s_t = s_{t-1} + g_t^2
$$

这里的平方是逐元素平方。如果 $\theta$ 是一个向量，那么 $g_t^2$ 也是逐元素平方。

然后 Adagrad 用 $s_t$ 来缩放当前梯度：

$$
\theta_{t+1} = \theta_t - \eta \frac{g_t}{\sqrt{s_t}+\epsilon}
$$

其中，$\epsilon$ 是一个很小的常数，用来避免分母为 0。

>  Adagrad 也有一个明显的问题：$s_t$ 只会越来越大，所以**有效学习率只会越来越小**

## 8. Adagrad 和 SGD 与 Momentum 的关系

到这里，我们可以把 SGD、momentum 和 Adagrad 放在一起比较。

SGD 的问题是每一步只看当前梯度，所有参数共享同一个学习率。



Momentum 改进的是第一部分。它不再只看当前梯度，而是累计过去梯度方向，让更新更有惯性：

$$
v_t = \beta v_{t-1} + g_t
$$

Adagrad 改进的是第二部分。它仍然使用当前梯度方向，但会根据每个参数过去的梯度大小调整有效学习率：

$$
\begin{align}
s_t &= s_{t-1} + g_t^2 \\
\theta_{t+1} &= \theta_t - \eta \frac{g_t}{\sqrt{s_t}+\epsilon}
\end{align}
$$

所以可以这样理解：

- Momentum 关注的是**方向的平滑和加速**；
- Adagrad 关注的是**不同参数的步长缩放**。

## 9. RMSprop



RMSprop [@tieleman2012RMSprop] 的核心就是把 Adagrad 的历史平方梯度累计和，改成平方梯度的指数滑动平均。

它维护：

$$
v_t = \rho v_{t-1} + (1 - \rho) g_t^2
$$

然后用 $v_t$ 缩放梯度：

$$
\theta_{t+1} = \theta_t - \eta \frac{g_t}{\sqrt{v_t} + \epsilon}
$$

从形式上看，RMSprop 和 Adagrad 非常像：

$$
\text{Adagrad:} \quad s_t = s_{t-1} + g_t^2
$$

$$
\text{RMSprop:} \quad v_t = \rho v_{t-1} + (1 - \rho) g_t^2
$$

其中，$v_t$ 可以理解成当前参数最近一段时间的梯度平方平均。如果某个参数最近梯度经常很大，那么 $v_t$ 会变大，分母变大，有效学习率变小。这样可以防止这个参数更新过猛。如果某个参数最近梯度一直很小，那么 $v_t$ 会变小，分母变小，有效学习率变大。这样可以避免这个参数更新太慢。注意这里强调的是**最近**。

这和 Adagrad 的区别很重要。

- Adagrad 问的是：这个参数从训练开始以来一共积累了多少平方梯度？
- RMSprop 问的是：这个参数最近一段时间的梯度尺度大概是多少？

因此，RMSprop 更适合非平稳的训练过程。

> RMSprop 的核心改进是把完整历史累计换成指数滑动平均。这样旧梯度的影响会逐渐衰减，优化器可以根据最近一段时间的梯度尺度调整每个参数的有效学习率。

## 10. Adadelta 

Adadelta [@zeiler2012Adadelta] 就是沿着这个方向提出的。它和 RMSprop 一样，也维护平方梯度的指数滑动平均：

$$
E[g^2]_t = \rho E[g^2]_{t-1} + (1 - \rho)g_t^2
$$

但 Adadelta 还额外维护参数更新量平方的指数滑动平均：

$$
E[\Delta \theta^2]_t = \rho E[\Delta \theta^2]_{t-1} + (1 - \rho)(\Delta \theta_t)^2
$$

它的更新方向写成：

$$
\Delta \theta_t = -\frac{\sqrt{E[\Delta \theta^2]_{t-1} + \epsilon}}{\sqrt{E[g^2]_t + \epsilon}} g_t
$$

然后：

$$
\theta_{t+1} = \theta_t + \Delta \theta_t
$$

这看起来比 RMSprop 复杂一些，但直觉并不难。

RMSprop 用 $\sqrt{v_t}$ 估计最近梯度的尺度，然后用它缩放梯度。Adadelta 在这个基础上又问：过去参数更新量本身大概是什么尺度？如果过去更新量很大，这一步可以相对大一些；如果过去更新量很小，这一步也应该相对谨慎。

所以 Adadelta 的更新比例中有两个部分：

$$
\frac{\mathrm{RMS}[\Delta \theta]_{t-1}}{\mathrm{RMS}[g]_t}
$$

其中，分母来自最近梯度的尺度，分子来自最近更新量的尺度。

> Adadelta 进一步引入历史更新量平方的滑动平均，用过去更新量的尺度来校准当前更新量，试图减少对手动学习率的依赖。

## 11. RMSprop 和 Adadelta 的关系

现在我们可以把 Adagrad、RMSprop 和 Adadelta 放在一起看。

Adagrad 的核心是：

$$
s_t = s_{t-1} + g_t^2
$$

RMSprop 的核心是：

$$
v_t = \rho v_{t-1} + (1 - \rho) g_t^2
$$

Adadelta 的核心是：

$$
E[g^2]_t = \rho E[g^2]_{t-1} + (1 - \rho)g_t^2
$$

并且额外维护：

$$
E[\Delta \theta^2]_t = \rho E[\Delta \theta^2]_{t-1} + (1 - \rho)(\Delta \theta_t)^2
$$

因此，可以这样理解三者的关系：

- Adagrad：用完整历史平方梯度累计量调整每个参数的有效学习率；
- RMSprop：把 Adagrad 的完整历史累计改成滑动平均，避免有效学习率持续衰减；
- Adadelta：在 RMSprop 的基础上进一步引入历史更新量的尺度，减少对全局学习率的依赖。

## 12. Adam：Momentum 与 RMSprop 的结合

Adam 把这两个想法放在一起。它同时维护两个状态：

$$
\begin{align}
m_t &= \beta_1 m_{t-1} + (1 - \beta_1) g_t \\
v_t &= \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
\end{align}
$$

其中：

- $m_t$ 是梯度的一阶矩估计，可以理解为 momentum；
- $v_t$ 是梯度平方的二阶矩估计，可以理解为 RMSProp；
- $\beta_1$ 控制一阶动量的记忆长度；
- $\beta_2$ 控制二阶矩估计的记忆长度。

如果暂时忽略后面要讲的 bias correction，Adam 的更新可以粗略写成：

$$
\theta_{t+1} = \theta_t - \eta \frac{m_t}{\sqrt{v_t} + \epsilon}
$$

这就是 Adam 最核心的更新规则：

$$
\text{Adam} \approx \frac{\text{Momentum}}{\text{RMSProp scaling}}
$$

也就是说，分子决定更新方向，分母决定每个参数的缩放。

**1.一阶矩：平滑梯度方向**

Adam 的第一个状态是 $m_t$：

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t
$$

这个式子和 momentum 很像。它不是直接使用当前梯度 $g_t$，而是把当前梯度和过去的动量混合起来。如果 $\beta_1$ 很大，说明过去的方向占比更大，更新方向更平滑；如果 $\beta_1$ 较小，说明当前梯度影响更大，更新方向更灵敏。

Adam 里常用的默认值是：

$$
\beta_1 = 0.9
$$

这意味着当前梯度只占 0.1，过去动量占 0.9。换句话说，Adam 不会因为某一个 mini-batch 的梯度突然变化，就立刻大幅改变更新方向。

从直觉上看，$m_t$ 在回答这个问题：

> **最近一段时间，梯度大致指向哪里？**

SGD 每一步只关注当前 batch 的梯度是什么，Adam 的一阶矩则关注过去一段时间的平均方向是什么。这就是 Adam 从 momentum 继承来的部分。

**2.二阶矩：估计每个参数的梯度尺度**

Adam 的第二个状态是 $v_t$：
$$
v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
$$

这里的平方是逐元素平方。也就是说，每个参数都有自己的 $v_t$。

如果某个参数的梯度长期较大，那么它对应的 $v_t$ 会变大。更新时分母变大，这个参数的有效步长就会变小；如果某个参数的梯度长期较小，那么它对应的 $v_t$ 会较小。更新时分母较小，这个参数仍然可以有相对较大的有效步长。

Adam 里常用的默认值是：

$$
\beta_2 = 0.999
$$

这个值通常比 $\beta_1$ 更接近 1，说明二阶矩估计的记忆更长。原因也比较直观：梯度方向可能需要更快适应当前 batch，但梯度尺度通常希望估计得更稳定。

**3.Bias Correction**

为什么需要偏差修正？

因为 $m_t$ 和 $v_t$ 一开始通常初始化为 0：

$$
m_0 = 0, \quad v_0 = 0
$$

这会导致训练初期的滑动平均偏向 0。

以 $m_t$ 为例。第一步时：

$$
m_1 = \beta_1 m_0 + (1 - \beta_1) g_1 = (1 - \beta_1) g_1
$$

如果 $\beta_1 = 0.9$，那么：

$$
m_1 = 0.1 g_1
$$

也就是说，虽然我们只有一个梯度 $g_1$，但由于初始值 $m_0 = 0$，滑动平均被拉小了。

第二步时：

$$
m_2 = \beta_1 m_1 + (1 - \beta_1) g_2
$$

把 $m_1$ 展开：

$$
m_2 = \beta_1(1 - \beta_1)g_1 + (1 - \beta_1)g_2
$$

如果前两步梯度都差不多，也就是说 $g_1 \approx g_2 \approx g$，那么：

$$
m_2 \approx (1 - \beta_1)(\beta_1 + 1)g = (1 - \beta_1^2)g
$$

所以 $m_2$ 仍然比真实平均方向小了一个系数 $1 - \beta_1^2$。

更一般地，在训练初期，$m_t$ 会大约小一个系数：

$$
1 - \beta_1^t
$$

因此 Adam 会使用修正后的一阶矩：

$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^t}
$$

同理，$v_t$ 也会因为 $v_0 = 0$ 在训练初期偏小，所以 Adam 也会修正二阶矩：

$$
\hat{v}_t = \frac{v_t}{1 - \beta_2^t}
$$

这就是 bias correction。

完整的 Adam 可以写成：

$$
\begin{align}
g_t &= \nabla_\theta L_{\mathcal{B}_t}(\theta_t) \\
m_t &= \beta_1 m_{t-1} + (1 - \beta_1) g_t \\
v_t &= \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 \\
\hat{m}_t &= \frac{m_t}{1 - \beta_1^t} \\
\hat{v}_t &= \frac{v_t}{1 - \beta_2^t} \\
\theta_{t+1} &= \theta_t - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
\end{align}
$$

## 13. AdamW：解耦权重衰减

在普通 SGD 中，把 L2 正则加到 loss 里，和在参数更新时做 weight decay 是等价的。因为 SGD 只是简单地沿着梯度方向更新参数，$\lambda\theta$ 会直接表现为对参数的统一衰减。

但是在 Adam 中，如果把 L2 正则项混进梯度，正则项也会进入一阶矩和二阶矩估计，并被 Adam 的自适应缩放机制重新加权。这会让 weight decay 不再是一个独立、统一的参数衰减操作。

AdamW 的核心思想是解耦 weight decay。Adam 的一阶矩和二阶矩只由原始梯度更新，而 weight decay 直接作用在参数上。这样，学习率主要控制梯度更新，weight decay 主要控制参数衰减，两者的含义更加清晰。

AdamW 中的 W 来自 weight decay。它的关键想法非常直接：

> **Weight decay 不要混进梯度里，而是直接作用在参数上。**

也就是说，AdamW 不把 $\lambda\theta$ 加到梯度 $g_t$ 上。Adam 的一阶矩和二阶矩仍然只根据原始梯度 $g_t$ 来更新：

$$
\begin{align}
m_t &= \beta_1 m_{t-1} + (1 - \beta_1) g_t \\
v_t &= \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
\end{align}
$$

经过 bias correction 之后，Adam 的梯度更新方向仍然是：

$$
\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$

但是在真正更新参数时，AdamW 会额外加入一个独立的 weight decay 项：

$$
\theta_t = \theta_{t-1} -
\eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} -
\eta\lambda\theta_{t-1}
$$

也可以写成：

$$
\theta_t = (1 - \eta\lambda)\theta_{t-1} -
\eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$

## 14. Adam 和 AdamW 的区别

现在，我们可以把 Adam 加 L2 正则和 AdamW 放在一起比较。

普通 Adam 如果使用 L2 正则，相当于先修改梯度：

$$
g_t^{\mathrm{reg}} = g_t + \lambda\theta_{t-1}
$$

然后用这个修改后的梯度更新 Adam 的状态：

$$
m_t \leftarrow \operatorname{EMA}(g_t^{\mathrm{reg}}),
\quad v_t \leftarrow \operatorname{EMA}((g_t^{\mathrm{reg}})^2)
$$

因此，正则项会进入 Adam 的一阶矩和二阶矩。

AdamW 不修改梯度：

$$
g_t^{\text{adam}} = g_t
$$

它的状态只由原始梯度决定：

$$
m_t \leftarrow \operatorname{EMA}(g_t),
\quad v_t \leftarrow \operatorname{EMA}(g_t^2)
$$

然后 weight decay 直接作用在参数上：

$$
\theta_t \leftarrow (1 - \eta\lambda)\theta_{t-1} -
\eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$

所以，它们两者的区别就是：

> **这个惩罚是先混进梯度，再被 Adam 自适应缩放，还是直接对参数做统一衰减。**

这也是为什么 AdamW 的名字里要单独加一个 W。它强调的是 weight decay 的处理方式。

## 15. Muon：矩阵参数的正交化更新

SGD 直接沿着当前 mini-batch 梯度更新参数；momentum 进一步记住过去的更新方向，让参数更新具有惯性；Adagrad、RMSprop 和 Adam 则开始关心不同参数的梯度尺度，为每个参数调整有效学习率；AdamW 又把 weight decay 从 Adam 的自适应梯度更新中解耦出来。

这些优化器有一个共同特点：它们主要把参数看成很多独立的标量。无论是一阶矩 $m_t$，还是二阶矩 $v_t$，通常都是逐元素维护的。但是，在神经网络里有大量二维权重矩阵，而矩阵参数本身带有行、列、奇异值等结构。Muon 正是从这个角度出发，尝试直接处理矩阵更新方向。

Muon 的全称是 **MomentUm Orthogonalized by Newton-Schulz**。从名字就能看出它的两个核心组成部分：

1. 先像 momentum 一样维护一个动量方向；
2. 再对这个矩阵更新方向做正交化处理。
回忆一下 momentum 的形式。

对于普通参数 $\theta$，momentum 会维护一个速度（动量）项：

$$
B_t = \beta B_{t-1} + g_t
$$

然后用这个速度（动量）项更新参数：

$$
\theta_t = \theta_{t-1} - \eta B_t
$$

如果参数是矩阵 $W$，梯度也是一个矩阵：

$$
G_t = \nabla_W L(W_t)
$$

我们同样可以维护一个矩阵形式的 momentum buffer：

$$
B_t = \mu B_{t-1} + G_t
$$

如果直接使用 momentum，那么更新就是：

$$
W_t = W_{t-1} - \eta B_t
$$

Muon 的第一步和这里一样，先得到一个带有惯性的矩阵更新方向 $B_t$。但 Muon 不会直接把 $B_t$ 用来更新参数，而是会先对 $B_t$ 做一个额外处理：

$$
O_t = \operatorname{Orthogonalize}(B_t)
$$

最后用正交化后的矩阵 $O_t$ 更新参数：

$$
W_t = W_{t-1} - \eta O_t
$$

因此，可以把 Muon 的核心写成：

$$
\text{Muon} = \text{Momentum} + \text{Orthogonalization}
$$



Muon 的核心可以概括为两步：先像 momentum 一样维护矩阵形式的动量 buffer，再对这个 buffer 做正交化处理，最后用正交化后的矩阵更新参数。同时，为了避免每一步都做昂贵的 SVD，Muon 使用 Newton-Schulz 迭代近似正交化。这使它能够在 GPU 上用矩阵乘法高效实现。

不过，Muon 主要适合二维 hidden layer 权重矩阵。其他任何不是二维的参数仍然需要用 AdamW 或其他标准优化器处理。因此，Muon 不是一个替换所有优化器的选择，而是一个利用矩阵结构设计优化器的现代方向。



## 16. Muon 和 AdamW 的区别

现在我们可以把 Muon 和 AdamW 放在一起对比。

AdamW 的核心状态是每个参数元素的一阶矩和二阶矩：

$$
M_t, \quad V_t
$$

它的更新大致是：

$$
\Delta W_t = - \eta \frac{\hat{M}_t}{\sqrt{\hat{V}_t} + \epsilon}
$$

Muon 的核心状态是矩阵形式的 momentum buffer：

$$
B_t
$$

它的更新大致是：

$$
\Delta W_t = - \eta \operatorname{Orthogonalize}(B_t)
$$

所以二者的关注点不同。AdamW 关注的是：每个参数元素应该根据历史梯度尺度缩放多少？Muon 关注的是：整个矩阵更新方向能不能被正交化成一个更均衡的方向？

从实现上看，AdamW 需要为每个参数维护一阶矩和二阶矩，因此通常有两份和参数同形状的 optimizer state。Muon 主要维护 momentum buffer，再额外花费矩阵乘法进行正交化。也就是说，Muon 不是没有代价，而是把优化器设计的重点从逐元素二阶矩转向了矩阵级正交化。

## 17. 优化器Map

|      优化器       |                  核心思想                   |             额外状态开销             |                         适合场景                          |     是否建议作为主线默认选择      |
| :---------------: | :-----------------------------------------: | :----------------------------------: | :-------------------------------------------------------: | :-------------------------------: |
|        SGD        |          直接沿负梯度方向更新参数           |                  无                  |             理解优化算法的起点，简单 baseline             | 教学必须讲，实践中需配合 momentum |
|  SGD + momentum   |  对梯度方向做指数滑动平均，让更新具有惯性   |            约 1 倍参数量             |         CNN、经典视觉模型、希望状态开销较低的训练         |      常见，尤其在视觉任务中       |
| Nesterov momentum |   在惯性方向上提前看一步，再计算修正方向    |            约 1 倍参数量             |          Momentum 的改进版，部分视觉 recipe 会用          |        可选，不是必须默认         |
|      Adagrad      |   累计历史平方梯度，为每个参数缩放学习率    |            约 1 倍参数量             |           稀疏特征、在线学习、推荐系统早期场景            |          特定场景有价值           |
|      RMSprop      | 用平方梯度的滑动平均替代 Adagrad 的完整累计 |            约 1 倍参数量             |           RNN、强化学习、Adam 之前的自适应优化            |       现在较少作为默认首选        |
|     Adadelta      |   RMSprop 思路上进一步使用历史更新量尺度    |            约 2 倍参数量             |            历史意义较强；少调学习率的早期尝试             |          不建议优先尝试           |
|       Adam        |         一阶动量 + 二阶矩自适应缩放         |            约 2 倍参数量             |           通用深度学习训练；很多旧代码默认选择            |   常见，但现代训练常优先 AdamW    |
|       AdamW       |          Adam + 解耦 weight decay           |            约 2 倍参数量             |              Transformer、ViT、LLM、微调任务              |         现代默认起点之一          |
|      Adamax       |             Adam 的无穷范数版本             |            约 2 倍参数量             |             Adam 原论文中的变体；少数实验对比             |             了解即可              |
|       NAdam       |          Adam + Nesterov Momentum           |            约 2 倍参数量             |              想尝试 Adam 的 Nesterov 变体时               |             了解即可              |
|       RAdam       |  修正 Adam 早期自适应学习率方差过大的问题   |            约 2 倍参数量             |             不想或不能精细调 warmup 时可尝试              |       可作为 Adam 变体了解        |
|    SparseAdam     |        Adam 的 sparse gradient 版本         |       只对稀疏更新部分维护状态       |              Sparse embedding、稀疏梯度参数               |           特定场景工具            |
|     Adafactor     |      对二阶矩做行列分解，降低状态显存       |      小于 1 倍或接近子线性状态       |           大 Transformer、大矩阵参数、显存紧张            |         大模型场景可考虑          |
|       LBFGS       |        拟牛顿方法，近似利用二阶信息         |             多组历史向量             |           小模型、全 batch、风格迁移、精细拟合            |             特殊用途              |
|       Rprop       |       只使用梯度符号调整每个参数步长        |            约 1 倍参数量             |                 早期全 batch 神经网络训练                 |  现代 mini-batch 深度学习中少用   |
|       ASGD        |            对 SGD 参数轨迹做平均            |                 较低                 |            传统随机优化、凸优化或部分浅层模型             |         深度学习主线较弱          |
|       Muon        |    对矩阵参数的 momentum update 做正交化    | 约 1 倍参数量，加 Newton-Schulz 计算 | Hidden-layer 2D 权重矩阵，尤其 Transformer / MLP 矩阵参数 |      新方向，适合实验性使用       |

这张表可以先记住一个大方向：

- 不知道从哪里开始：AdamW；
- 训练经典 CNN baseline：SGD + momentum 或 AdamW；
- 遇到稀疏特征：Adagrad / SparseAdam；
- 大模型显存压力大：Adafactor；
- 小规模全 batch 精细优化：LBFGS；
- 想尝试现代矩阵优化方向：Muon + AdamW 混合。