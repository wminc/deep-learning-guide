# 第三章 多层感知机

神经网络是一个**可学习的函数**。给定输入 $x$，模型通过一系列计算得到输出 $\hat{y}$；给定真实标签 $y$，我们再用损失函数衡量预测和标签之间的差距。训练模型的过程，本质上就是不断调整参数，让这个损失变小。

## 1. 线性模型

$$
Z = XW + b
$$

![1798005467095](md_images/1798005467095.png)

如果只是把多个线性层堆在一起，那么整个模型仍然等价于一个线性层：

$$
Z = XW' + b'
$$
这就是为什么神经网络不能只靠线性层堆起来。我们需要在层与层之间加入一个非线性函数，让模型不再只是一个大的纯线性变换。这个非线性函数就是**激活函数（activation function）**。



## 2. 隐藏层和激活函数

$$
\begin{align}
H &= XW_1 + b_1 \\
A &= \phi(H) \\
Z &= AW_2 + b_2
\end{align}
$$

这里的 $H$ 是隐藏层的 pre-activation，也就是激活函数之前的值；$A$ 是隐藏层经过激活函数之后的表示。$\phi$ 是一个非线性函数，比如 sin、cos 等（虽然我们后面不用它们，但它们也确实算激活函数）。

这时模型就不再等价于一个线性层了。因为 $\phi$ 会对中间表示做非线性变换，使得模型可以组合出更复杂的函数。

## 3. MLP

 MLP 的基本形式：

$$
\begin{align}
H &= XW_1 + b_1 \\
A &= \phi(H) \\
Z &= AW_2 + b_2
\end{align}
$$

其中，$Z$ 是模型最后一层的输出。对于 MNIST 分类任务，每张图片属于 10 个类别之一，所以最后一层通常输出 10 个数字：

$$
Z \in \mathbb{R}^{B \times 10}
$$

这里 $B$ 是 batch size。对于第 $i$ 个样本，$Z_i$ 中的 10 个数字分别表示模型对 10 个类别的打分。

![1798006132293](md_images/1798006132293.png)

最简单的 MLP：

$$
X
\rightarrow
\operatorname{Linear}_1
\rightarrow
H_1
\rightarrow
\operatorname{ReLU}
\rightarrow
H_2
\rightarrow
\operatorname{Linear}_2
\rightarrow
Z
$$
其中，$\operatorname{Linear}_1$ 表示第一个线性层，$\operatorname{ReLU}$ 是激活函数，$\operatorname{Linear}_2$ 是第二个线性层，$H_1, H_2$ 是隐藏层的 pre-activation 和 post-activation 表示，$Z$ 是输出的 logits。

它也可以写成一个函数：

$$
f(X) = \operatorname{ReLU}(XW_1 + b_1)W_2 + b_2
$$

这里有两点需要注意。

第一，MLP 中的每一层通常都是对最后一个维度做线性变换。对于 MNIST，我们把每张图片展平成 784 维向量，所以第一层把 784 维映射到隐藏维度 $H$。

第二，我们现在的输出 $Z$ 是 logits，还不是概率。因此，我们需要一个工具，来把这个 logits 转成概率，并且计算损失。这个工具就是 softmax 和 cross entropy。后面我们会专门讲它们的前向传播和反向传播。

所以，MLP 的分类流程可以概括为：

$$
\text{image}
\rightarrow
\text{flatten}
\rightarrow
\text{hidden representation}
\rightarrow
\text{logits}
\rightarrow
\text{loss}
$$

## 4. 激活函数作用



假设线性层输出一个标量 $h$。如果不加激活函数，那么下一层接收到的仍然是这个线性输出：
$$
a = h
$$

如果加入激活函数，就变成：

$$
a = \phi(h)
$$

激活函数的作用可以从两个角度理解。

第一，在前向传播中，激活函数会改变隐藏层表示。比如 ReLU 会把负数变成 0，把正数保留下来：

$$
\operatorname{ReLU}(h) = \max(0, h)
$$

这使得隐藏层不再只是输入的线性变换，而是经过了一个非线性筛选。如果没有这样的非线性，多个线性层叠在一起仍然等价于一个线性层。

第二，在反向传播中，激活函数会控制梯度如何继续向前一层传播。标量情况下，若：

$$
a = \phi(h)
$$

且上游梯度是 $\frac{\partial L}{\partial a}$，那么根据链式法则：

$$
\frac{\partial L}{\partial h} =
\frac{\partial L}{\partial a}
\frac{\partial a}{\partial h} =
\frac{\partial L}{\partial a}\phi'(h)
$$

对于 MLP 中更常见的矩阵形式，设：

$$
H \in \mathbb{R}^{B \times D}, \quad A = \phi(H)
$$

这里 $B$ 是 batch size，$D$ 是隐藏层维度。激活函数逐元素作用，因此：

$$
A_{b,d} = \phi(H_{b,d})
$$

如果把 $H$ 和 $A$ 展平成向量，那么第 $(b,d)$ 个输出只依赖第 $(b,d)$ 个输入，不依赖其他位置：

$$
\frac{\partial A_{b,d}}{\partial H_{b',d'}} = 0,
\quad (b,d) \ne (b',d')
$$

因此，$A$ 对 $H$ 的雅可比矩阵是对角矩阵，对角线上的元素是对应位置的局部导数：

$$
\frac{\partial A_{b,d}}{\partial H_{b,d}} = \phi'(H_{b,d})
$$

所以反向传播中的 VJP 可以简化成逐元素乘法：

$$
\frac{\partial L}{\partial H} = \frac{\partial L}{\partial A} \odot \phi'(H)
$$

其中，$\odot$ 表示逐元素相乘。

这也是后面三个激活函数的共同结构：先求标量函数的导数，再利用“逐元素作用 $\Rightarrow$ 对角雅可比矩阵”，把 backward 写成上游梯度和局部导数的逐元素乘法。

## 5. Sigmoid 激活函数

Sigmoid 是早期神经网络中非常常见的激活函数：

$$
\sigma(x) = \frac{1}{1 + e^{-x}}
$$

它会把任意实数压缩到 $(0, 1)$ 之间。输入越大，输出越接近 1；输入越小，输出越接近 0。

## 6. Tanh 激活函数

Tanh 也是一个 S 形激活函数：

$$
\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}
$$

它会把输入压缩到 $(-1, 1)$ 之间。

## 7. ReLU 激活函数

ReLU (Rectified Linear Unit) [@agarap2026ReLU] 是目前最常用的激活函数之一。它的定义非常简单：

$$
\operatorname{ReLU}(x) = \max(0, x)
$$

也就是说：

$$
\operatorname{ReLU}(x) =
\begin{cases}
x, & x > 0 \\
0, & x \le 0
\end{cases}
$$

## 8. 激活函数通常不改变张量形状

> **Sigmoid、Tanh、ReLU 这类逐元素激活函数之所以反向传播可以写成逐元素乘法，是因为它们的雅可比矩阵是对角矩阵。而“形状是否保持不变”只是表面现象，不是判断 backward 是否能逐元素相乘的根本原因。**

## 9. Logits：分类模型的原始输出

分类模型最后一层通常不直接输出概率，而是输出一组实数分数。这组分数通常叫做 **logits**。

假设一个 batch 中有 $B$ 个样本，每个样本有 $C$ 个类别，那么 logits 可以写成：

$$
Z =
\begin{bmatrix}
z_{1,1} & z_{1,2} & \cdots & z_{1,C} \\
z_{2,1} & z_{2,2} & \cdots & z_{2,C} \\
\vdots & \vdots & \ddots & \vdots \\
z_{B,1} & z_{B,2} & \cdots & z_{B,C}
\end{bmatrix}
\in \mathbb{R}^{B \times C}
$$

对于 MNIST，$C=10$。例如，一个样本的 logits 可能是：

```{python}
logits = np.array([[1.2, -0.3, 2.1, 0.7]])
```

## 10.Softmax：把 logits 转成概率分布

对于一个样本的 logits：

$$
z = [z_1, z_2, \dots, z_C]
$$

Softmax 定义为：

$$
\hat{y}_j = \frac{\exp(z_j)}{\sum_{k=1}^{C}\exp(z_k)}
$$

其中，$\hat{y}_j$ 表示模型预测这个样本属于第 $j$ 类的概率。

因为指数函数总是正数，所以：

$$
\hat{y}_j > 0
$$

同时，所有类别的概率之和为：

$$
\sum_{j=1}^{C}\hat{y}_j = \sum_{j=1}^{C} \frac{\exp(z_j)}{\sum_{k=1}^{C}\exp(z_k)} = 1
$$

所以 softmax 会把一组任意实数变成一个合法的概率分布。

## 11. Cross Entropy：让正确类别的概率尽可能大

对于单个样本，假设真实类别是 $y$，模型预测概率为：

$$
\hat{y} = [\hat{y}_1, \hat{y}_2, \dots, \hat{y}_C]
$$

分类任务中最常用的损失函数是 cross entropy。对于单标签分类任务（每个样本只有一个正确类别），cross entropy 定义为：

$$
L = -\log \hat{y}_{y}
$$

其中，$\hat{y}$ 是 softmax 之后的概率向量，$y$ 是真实类别的编号，$\hat{y}_{y}$ 表示模型分给真实类别的概率。如果正确类别的概率越大，损失越小；如果正确类别的概率越小，损失越大。因此，在这种情况下，cross entropy 本质上是在惩罚模型对正确类别不够自信的情况。

对于单标签二分类任务，cross entropy 也可以写成：

$$
L = -[y\log \hat{y} + (1-y)\log(1-\hat{y})]
$$

相信大家对这个式子一定不陌生，它是 logistic regression 中的损失函数。对于多分类任务，cross entropy 就是上面那个更简单的版本。它们两者是等价的，只不过多分类版本的写法更简洁。

对于一个 batch，通常对所有样本的损失取平均：

$$
L = -\frac{1}{B}\sum_{i=1}^{B}\log \hat{y}_{i,y_i}
$$

其中，$y_i$ 是第 $i$ 个样本的真实类别。

## 12. softmax 和 cross entropy反向传播

softmax 和 cross entropy 合在一起后，反向传播公式非常简单：

$$
\frac{\partial L}{\partial Z} = \frac{1}{B}(\hat{Y} - Y)
$$

## 13. PyTorch 的 CrossEntropyLoss 接收 logits

在 PyTorch 中，分类任务通常写成：

```
loss_fn = nn.CrossEntropyLoss()
loss = loss_fn(logits, targets)
```

注意，这里的 `logits` 是模型的原始输出，而不是 softmax 之后的概率。

这是因为 `CrossEntropyLoss` 内部已经包含了 softmax 和 cross entropy 的组合。更准确地说，它会以数值稳定的方式计算 log softmax 和 negative log likelihood loss。

因此，在 PyTorch 中通常不要写成：

```
probs = torch.softmax(logits, dim=1)
loss = loss_fn(probs, targets)  # not recommended
```

这样不仅语义不对，还可能带来数值稳定性问题。

## 14. 线性层的前向传播

假设一个 batch 中有 $B$ 个样本，每个样本的输入维度是 $D_{\text{in}}$。那么输入可以写成：

$$
X \in \mathbb{R}^{B \times D_{\text{in}}}
$$

线性层有两个可学习参数，权重 $W$ 和偏置 $b$：

$$
\begin{align}
W &\in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}} \\
b &\in \mathbb{R}^{D_{\text{out}}}
\end{align}
$$

前向传播为：

$$
Y = XW + b
$$

输出的形状是：

$$
Y \in \mathbb{R}^{B \times D_{\text{out}}}
$$

## 15. 线性层的反向传播

训练神经网络时，前向传播得到损失 $L$，反向传播则需要计算损失对每个参数的梯度。

对于线性层：

$$
Y = XW + b
$$

反向传播时，我们会从后一层得到上游梯度：

$$
G = \frac{\partial L}{\partial Y}
$$

它的形状和 $Y$ 一样：

$$
G \in \mathbb{R}^{B \times D_{\text{out}}}
$$

线性层需要根据这个上游梯度计算三件事：

1. 损失对输入的梯度：$\frac{\partial L}{\partial X}$，用于继续传给前一层；
2. 损失对权重的梯度：$\frac{\partial L}{\partial W}$，用于更新 $W$；
3. 损失对偏置的梯度：$\frac{\partial L}{\partial b}$，用于更新 $b$。

也就是说，线性层的 backward 会输入 $G$，输出 $\frac{\partial L}{\partial X}$，同时保存 $\frac{\partial L}{\partial W}$ 和 $\frac{\partial L}{\partial b}$。

对于线性层：

$$
Y = XW + b
$$

假设上游梯度为：

$$
G = \frac{\partial L}{\partial Y}
$$

那么反向传播为：

$$
\begin{align}
\frac{\partial L}{\partial X} &= G W^\top \\
\frac{\partial L}{\partial W} &= X^\top G \\
\frac{\partial L}{\partial b} &= \sum_{i=1}^{B} G_i
\end{align}
$$
