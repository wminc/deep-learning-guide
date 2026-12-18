# 第 2 章 PyTorch

## 1. requires_grad

```python
x = torch.arange(1.0, 5.0, requires_grad=True)
y = torch.arange(5.0, 9.0, requires_grad=True)
```

这里的 `requires_grad=True` 可以理解成一种声明：这些变量需要被追责。之后，只要某个结果是由它们参与计算得到的，它就会自动带上可导属性，并在背后记录我是谁算出来的，依赖了谁。

现在做两步普通的前向计算：先算点积，再取正弦。

```python
q = x.dot(y)
z = q.sin()
print('z.requires_grad:', z.requires_grad)
```

```text
z.requires_grad: True
```

```python
print('z.grad_fn:', z.grad_fn.name())
print('q.grad_fn:', q.grad_fn.name())
print('x.grad_fn:', x.grad_fn)
print('y.grad_fn:', y.grad_fn)
```

```text
z.grad_fn: SinBackward0
q.grad_fn: DotBackward0
x.grad_fn: None
y.grad_fn: None
```

**可求导不等于已经有梯度。** 在你调用反向传播之前，梯度并不会凭空出现。

```python
print('x.grad:', x.grad)
print('y.grad:', y.grad)
```

```text
x.grad: None
y.grad: None
```

> 前向传播负责计算数值，同时记录依赖关系；梯度要等到反向传播时才会真正出现。

## 2. backward()

进行了前向传播输出 `z`，后，就可以直接调用：

```python
z.backward()
```

这行代码的意思是：从 `z` 出发，沿着前向传播时记录的计算图反向回溯，把梯度传回所有需要梯度的叶子节点。此时 `.grad` 不再是 `None`，梯度已经被写回到了 `x`、`y` 这两个叶子节点上。

```python
print('x.grad:', x.grad)
print('y.grad:', y.grad)
```

```text
x.grad: tensor([3.1666, 3.7999, 4.4332, 5.0666])
y.grad: tensor([0.6333, 1.2666, 1.9000, 2.5333])
```

从直觉上我们可以这样理解 `backward()` 的过程：

1. 从输出 `z` 出发，找到它的 `grad_fn`，知道它是由 `sin` 得到的；
2. 根据 `sin` 的求导规则，调用 SinBackward0，把这个梯度传回 `q`；
3. 继续往回走，找到 `q` 的 `grad_fn`，知道它是由 `dot` 得到的；
4. 根据 `dot` 的求导规则，调用 DotBackward0，把这些梯度传回 `x` 和 `y`。

**非标量为什么不能直接 backward()**

```python
x = torch.arange(1.0, 5.0, requires_grad=True)
y = torch.arange(5.0, 9.0, requires_grad=True)
Z = x.outer(y)

try:
    Z.backward()
except RuntimeError as err:
    print('RuntimeError:', err)
```

```text
RuntimeError: grad can be implicitly created only for scalar outputs
```

这个错误看起来有点奇怪：明明 `Z` 也是由 `x` 和 `y` 算出来的，为什么不能反向传播？原因是：**非标量输出的反向传播需要先指定一个上游梯度方向。**

```python
x = torch.arange(1.0, 5.0, requires_grad=True)
y = torch.arange(5.0, 9.0, requires_grad=True)

Z = x.outer(y)
Z.backward(gradient=torch.ones_like(Z))

print('x.grad:', x.grad)
print('y.grad:', y.grad)
```

```text
x.grad: tensor([26., 26., 26., 26.])
y.grad: tensor([10., 10., 10., 10.])
```

这等价于先把 `Z` 的所有元素求和，然后对这个标量调用 `backward()`：

```python
x = torch.arange(1.0, 5.0, requires_grad=True)
y = torch.arange(5.0, 9.0, requires_grad=True)

Z = x.outer(y)
loss = Z.sum()
loss.backward()

print('x.grad:', x.grad)
print('y.grad:', y.grad)
```

```text
x.grad: tensor([26., 26., 26., 26.])
y.grad: tensor([10., 10., 10., 10.])
```

所以，可以用一句话记住这个规则：

> 标量输出默认从 1 开始反传；非标量输出需要我们自己给出从输出端传回来的梯度。

> **说明**：前向传播时，PyTorch 会一边计算结果，一边动态记录计算图；调用 `backward()` 时，它会从输出沿着计算图反向传播，把梯度累积到需要梯度的叶子张量的 `.grad` 中。

> **说明**：对于标量输出，`backward()` 可以默认从 1 开始反传；对于非标量输出，我们需要显式提供上游梯度，或者先把输出规约成一个标量。在常规训练中，我们通常使用 `loss.backward()` 计算参数梯度；如果需要直接得到梯度张量，或者继续构造高阶导数，则可以使用 `torch.autograd.grad`，并在需要时设置 `create_graph=True`。

## 3. torch.autograd.grad

```python
x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(4.0, requires_grad=True)
z = x.mul(y).sin()

dzdx, dzdy = torch.autograd.grad(z, (x, y), create_graph=True)
print('dz/dx:', dzdx)
print('dz/dy:', dzdy)

(d2zdx2,) = torch.autograd.grad(dzdx, x, retain_graph=True)
(d2zdy2,) = torch.autograd.grad(dzdy, y)
print('d2z/dx2:', d2zdx2)
print('d2z/dy2:', d2zdy2)
```

```text
dz/dx: tensor(-0.5820, grad_fn=<MulBackward0>)
dz/dy: tensor(-0.2910, grad_fn=<MulBackward0>)
d2z/dx2: tensor(-15.8297)
d2z/dy2: tensor(-3.9574)
```

`create_graph=True`。如果没有它，`dz/dx` 和 `dz/dy` 会被当成纯数值结果，不再保留它是怎么得到的，那我们就没法再对它求导。`dz/dx` 和 `dz/dy` 的输出都包含了一个 `grad_fn`，说明他们允许自身被求导。

PyTorch 在调用一次 `backward()` 后默认会释放计算图来节省内存，这就导致我们无法在同一个图里连续求导。如果我们确实需要在**同一次前向计算得到的图上**反复做反向传播，可以通过设置 `retain_graph=True` 来保留图。

## 4. VJP：向量-雅可比积

反向模式自动微分计算的是 **VJP (vector-Jacobian product)**：

$$
v^\top J \in \mathbb{R}^n
$$

这里的 $v$ 可以理解为从输出端传回来的上游梯度。

如果我们有一个标量损失：

$$
L = \mathcal{L}(f(x))
$$

那么反向传播本质上就是把：

$$
\frac{\partial L}{\partial f}
$$

作为上游梯度传回来，最终得到：

$$
\frac{\partial L}{\partial x} =
\frac{\partial L}{\partial f}
\frac{\partial f}{\partial x}
$$

也就是一个 VJP。

## 5. JVP：雅可比-向量积

正向模式自动微分计算的是 **JVP (Jacobian-vector product)**：

$$
Ju \in \mathbb{R}^m
$$

这里的 $u$ 是输入方向

那么，什么时候用 JVP，什么时候用 VJP 呢？一般来说：

- 反向模式（VJP）适合输出维度小、输入维度大的情况，比如神经网络训练；
- 正向模式（JVP）适合输入维度小、输出维度大的情况，比如科学计算。

所以，我们会看到一个很经典的判断：如果输出是标量或低维向量，而且输入维度很大，那么反向模式（VJP）更合适；如果输入维度相对较小，输出维度很大，那么正向模式（JVP）可能更合适。

## 6. 反向传播中的几个常见问题

### 6.1 重复调用 backward()

默认情况下，PyTorch 在一次反向传播结束后，会释放计算图中用于反向传播的中间结果。所以，如果我们对同一个输出连续调用两次 `backward()`，就会出错。

```python
z = x.dot(y).sin()
z.backward()

try:
    z.backward()
except RuntimeError as err:
    print('RuntimeError:', err)
```

```text
RuntimeError: Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed). Saved intermediate values of the graph are freed when you call .backward() or autograd.grad(). Specify retain_graph=True if you need to backward through the graph a second time or if you need to access saved tensors after calling backward.
```

如果确实要在同一张图上反向传播多次，可以使用 `retain_graph=True`。

```python
z = x.dot(y).sin()
z.backward(retain_graph=True)
z.backward()  # This works because we retained the graph
```

### 6.2 梯度会累积

还有一个更容易被忽略的现象：`.grad` 里的梯度默认是累积的，而不是覆盖的。

```python
x.grad = None  # Clear the gradient before starting
print('Before backward:', x.grad)

z1 = x.dot(y)
z1.backward()
print('After first backward:', x.grad)

z2 = x.dot(y)
z2.backward()
print('After second backward:', x.grad)
```

```text
Before backward: None
After first backward: tensor([5., 6., 7., 8.])
After second backward: tensor([10., 12., 14., 16.])
```

第二次的梯度会加到第一次的结果上。这就是为什么训练循环里通常要先写 `zero_grad()`，把之前的梯度清零，否则当前 batch 的梯度会和前一个 batch 的梯度混在一起，导致优化器更新出问题。

### 6.3 中间节点默认不保存梯度信息

只有叶子节点会存储梯度信息。中间节点的梯度不会被存储，因为如果每个中间变量都存梯度，显存会直接爆炸。而且训练真正需要的是参数梯度，而不是所有中间量的梯度。因此尝试访问它们的 `.grad` 属性会返回 `None`，并引发 `UserWarning`。

```python
q = x.dot(y)
z = q.sin()
z.backward()

with warnings.catch_warnings(record=True) as warns:
    print('q.grad:', q.grad)
    for warn in warns:
        print('UserWarning:', warn.message)
```

```text
q.grad: None
UserWarning: The .grad attribute of a Tensor that is not a leaf Tensor is being accessed. Its .grad attribute won't be populated during autograd.backward(). If you indeed want the .grad field to be populated for a non-leaf Tensor, use .retain_grad() on the non-leaf Tensor. If you access the non-leaf Tensor by mistake, make sure you access the leaf Tensor instead. See github.com/pytorch/pytorch/pull/30531 for more information. (Triggered internally at /__w/pytorch/pytorch/build/aten/src/ATen/core/TensorBody.h:488.)
```

如果我们确实需要查看中间节点的梯度，可以调用 `retain_grad()`：

```python
q = x.dot(y)
q.retain_grad()

z = q.sin()
z.backward()

print('q.grad:', q.grad)
```

```text
q.grad: tensor(0.6333)
```

这在调试或者理解反向传播时很有用，但在普通训练中通常没有必要，因为保存所有中间梯度会增加显存开销。

### 6.4 原地操作可能破坏反向传播

PyTorch 中很多带下划线的操作是原地操作，比如 `add_()`、`relu_()`。它们会直接修改张量本身，而不是创建新张量。这有时可以节省内存，但也可能破坏反向传播需要的中间信息。

```python
z = x.dot(y)

try:
    x.relu_()
except RuntimeError as err:
    print('RuntimeError:', err)
```

```text
RuntimeError: a leaf Variable that requires grad is being used in an in-place operation.
```

这里的报错是因为我们试图对需要梯度的叶子张量做原地修改。因此，在反向传播过程中，我们应该尽量避免使用原地操作，或者确保它们不会修改反向传播需要的中间变量。

```python
z = x.dot(y)
x = x.relu()
z.backward()
```

## 7. no_grad()

`torch.no_grad()` 的思路很直接：在 `with` 代码块里，正常执行计算，但不要让 Autograd 记录计算图。

```python
with torch.no_grad():
    y_pred = model(x)

print('y_pred.requires_grad:', y_pred.requires_grad)
print('y_pred.grad_fn:', y_pred.grad_fn)
```

```text
y_pred.requires_grad: False
y_pred.grad_fn: None
```

不过，`no_grad()` 有一个很容易误解的地方：它不会修改张量本身的 `requires_grad` 属性。

```python
x = torch.randn(10, 6, requires_grad=True)

with torch.no_grad():
    print('x.requires_grad:', x.requires_grad)
    z = x.sin()
    print('z.requires_grad:', z.requires_grad)
```

```text
x.requires_grad: True
z.requires_grad: False
```

所以，`no_grad()` 最适合表达的是：

> 这段代码现在不需要梯度，但它仍然处在普通 PyTorch 张量系统里，以后需要的话还可以重新参与自动微分

## 8. enable_grad()

既然梯度记录可以关闭，那自然也可以重新打开。

一个常见场景是：外层代码整体处在 `no_grad()` 里，但里面有一小段计算临时需要梯度。比如，我们在调试推理代码时想看某个中间量对输入的梯度。这时候就可以用 `torch.enable_grad()`：

```python
x = torch.randn(4, requires_grad=True)

with torch.no_grad():
    a = x.sin()
    print('a.requires_grad:', a.requires_grad)

    with torch.enable_grad():
        b = x.cos()
        print('b.requires_grad:', b.requires_grad)

    c = x.tan()
    print('c.requires_grad:', c.requires_grad)
```

```text
a.requires_grad: False
b.requires_grad: True
c.requires_grad: False
```

我们来分析一下这段代码：

- `a` 在外层 `no_grad()` 中计算，所以不记录；
- `b` 在内层 `enable_grad()` 中计算，所以重新记录；
- `c` 离开内层之后，又回到外层 `no_grad()`，所以不记录。

## 9. set_grad_enabled()

有时候，我们不想手写两个分支：训练时记录梯度，验证时不记录梯度。这时可以用更通用的 `torch.set_grad_enabled()`。它接受一个布尔值参数，直接设置当前的梯度模式：

```python
is_training = False
x = torch.randn(10, 6)

with torch.set_grad_enabled(is_training):
    y_pred = model(x)

print('y_pred.requires_grad:', y_pred.requires_grad)
```

```text
y_pred.requires_grad: False
```

当 `is_training=True` 时，它相当于 `enable_grad()`；当 `is_training=False` 时，它相当于 `no_grad()`。

所以，如果一段代码同时服务训练和验证，可以写成：

```python
def run_one_epoch(model: Module, dataloader: DataLoader, training: bool):
    model.train(training)

    with torch.set_grad_enabled(training):
        for X, y in dataloader:
            y_pred = model(X)
            loss = loss_fn(y_pred, y)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
```

这时候，梯度记录不再写死，而是由 `training` 这个状态统一控制。

## 10. inference_mode()

这就是 `inference_mode()` 的设计动机[1](https://datawhalechina.github.io/deep-learning-notes/zh/ch2-pytorch-introduction/ch2.2-autograd-contexts.html#fn1)：

这段代码不仅现在不需要梯度，而且它产生的结果也不准备再加入自动微分系统。

所以它通常比 `no_grad()` 更快、更省内存，但限制也更强。

先看普通 `no_grad()`：

```python
with torch.no_grad():
    x = torch.randn(4)

x.requires_grad_()
y = x.dot(x)
y.backward()

print('x.grad:', x.grad)
```

```text
x.grad: tensor([ 1.0943, -0.0181, -1.1879,  0.2096])
```

虽然 `x` 是在 `no_grad()` 里创建的，但离开上下文后，我们仍然可以给它设置 `requires_grad=True`，让它重新加入自动微分系统。这样，后续的计算也会被追踪，`backward()` 也能正常工作。

但 `inference_mode()` 不一样。在 `inference_mode()` 中创建的张量是**推理张量（inference tensor）**。它们从一开始就被标记为不参与 Autograd，因此 PyTorch 不会为它们维护任何和梯度相关的内部状态。这也就意味着，之后不能再通过设置 `requires_grad=True` 把它们改回普通可导张量。

```python
with torch.inference_mode():
    x = torch.randn(4)

try:
    x.requires_grad_()
except RuntimeError as err:
    print('RuntimeError:', err)
```

```text
RuntimeError: Setting requires_grad=True on inference tensor outside InferenceMode is not allowed.
```

因此，`inference_mode()` 不是临时不记，而更像是告诉 PyTorch：

> 这段计算就是纯推理，不要再为反向传播保留任何可能性。

> **说明**：现在我们可以把这几种模式放在一起看。
>
> 默认模式下，PyTorch 会尽量记录计算图。只要计算依赖了需要梯度的张量，结果就会被追踪。这是训练时的默认选择。
>
> `no_grad()` 模式适合验证、评估、特征提取等场景。我们只是不想在这段代码里记录梯度，但仍然希望张量之后可以回到普通的 PyTorch 自动微分流程中。
>
> `inference_mode()` 适合更明确的纯推理场景。比如模型部署、批量生成预测结果，或者一整段代码都确定不会参与反向传播。它给 PyTorch 的承诺更强，所以 PyTorch 也能做更激进的优化。

## 11. Dataset

在 PyTorch 里，一个最基本的 map-style dataset 只需要回答两个问题：

1. 数据集中一共有多少个样本？
2. 给定一个下标，如何取出对应样本？

也就是实现 `__len__()` 和 `__getitem__()`。

我们先写一个最小版本：

```python
class SimpleTensorDataset(utils.Dataset):
    """Simple dataset that wraps training data and targets."""

    def __init__(self, X: Tensor, y: Tensor):
        if X.size(0) != y.size(0):
            raise AssertionError('X and y must have the same length.')
        self.X = X
        self.y = y

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        X = self.X[idx]
        y = self.y[idx]
        return X, y
```

现在我们可以把张量包装成一个 dataset：

```python
X = torch.randn(1000, 10)
y = torch.randn(1000, 1)

dataset = SimpleTensorDataset(X, y)
x0, y0 = dataset[0]

print('Dataset length:', len(dataset))
print('First input shape:', x0.shape)
print('First target shape:', y0.shape)
```

```text
Dataset length: 1000
First input shape: torch.Size([10])
First target shape: torch.Size([1])
```

这样，训练代码就不用再关心数据内部怎么存储，只需要知道可以通过下标取样本。

## 12. DataLoader

Dataset 本身只知道如何取单个样本。DataLoader 则进一步负责把这些样本组织成训练循环需要的 mini-batch。

最简单的用法如下：

```python
dataloader = utils.DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
)

X, y = next(iter(dataloader))
print('Input batch shape:', X.shape)
print('Target batch shape:', y.shape)
```

```text
Input batch shape: torch.Size([32, 10])
Target batch shape: torch.Size([32, 1])
```

这里 DataLoader 做了几件事：

1. 从 Dataset 中取出若干个样本（由 `batch_size` 指定）；
2. 把这些样本拼成一个 batch；
3. 如果 `shuffle=True`，每个 epoch 会打乱样本顺序；
4. 返回可以直接用于模型训练的张量。

## 13. collate_fn

DataLoader 会把多个样本拼成一个 batch。这个“拼”的过程，就是由 `collate_fn` 控制的。

默认情况下，PyTorch 会使用默认的 collate 逻辑。比如每个样本都是 `(x, y)`，其中 `x` 的形状是 `(10,)`，`y` 的形状是 `(1,)`，那么 32 个样本会被自动堆叠成：

```text
x: (32, 10)
y: (32, 1)
```

这就是我们在前面看到的行为。

但是，如果每个样本的形状不一样，默认拼接就会失败。

我们就需要自定义 `collate_fn`。

`collate_fn` 接收的是一个 list，里面是这次 batch 里的若干个样本。它的任务是把这些样本整理成模型可以接收的 batch。例如，我们可以把变长序列填充到当前 batch 中的最大长度：

```python
def pad_collate_fn(batch: list[Tensor]) -> tuple[Tensor, Tensor]:
    """Pad variable-length sequences in a batch to the same length."""
    lengths = torch.tensor([len(x) for x in batch])
    max_len = lengths.max().item()

    padded = torch.zeros(len(batch), max_len, dtype=torch.long)
    for i, x in enumerate(batch):
        padded[i, : len(x)] = x

    return padded, lengths
```

然后再传给 DataLoader：

```python
dataloader = utils.DataLoader(
    dataset,
    batch_size=2,
    collate_fn=pad_collate_fn,
)

for tokens, lengths in dataloader:
    print('tokens:', tokens, sep='\n')
    print('lengths:', lengths, end='\n\n')
```

```text
tokens:
tensor([[1, 2, 3],
        [4, 5, 0]])
lengths: tensor([3, 2])
```

```text
tokens:
tensor([[ 6,  7,  8,  9],
        [10,  0,  0,  0]])
lengths: tensor([4, 1])
```

这样，PyTorch 就会用我们定义的 `pad_collate_fn` 来把每个 batch 组织成一个张量和一个长度向量。

在实际任务中，`collate_fn` 很常用。比如：

- 文本任务中对变长句子做 padding；
- 目标检测中，每张图的目标框数量不同，不能简单 stack；
- 多模态任务中，把图像、文本、mask、metadata 组织成字典；
- 对一个 batch 内的数据做额外整理。

## 14. num_workers

`num_workers` 的作用，就是让 DataLoader 启动多个子进程来提前加载数据：

```python
dataloader = utils.DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0,
)
```

当 `num_workers=0` 时，所有数据加载都发生在主进程里。这是最简单、最容易调试、也最不容易出奇怪问题的设置；当 `num_workers>0` 时，PyTorch 会启动多个 worker 进程。它们负责提前从 dataset 里取样本、执行 `collate_fn`，并把准备好的 batch 放到队列里。主进程训练时，就可以从队列中取已经准备好的 batch：

```text
worker 0 -> 准备 batch
worker 1 -> 准备 batch
worker 2 -> 准备 batch
main process -> 训练模型
```

这样做的好处是，数据加载和模型计算可以重叠。理想情况下，当 GPU 正在训练当前 batch 时，CPU workers 已经在准备后面的 batch。

但是，`num_workers` 并不是越大越好。它有几个副作用。

首先，更多 worker 意味着更多进程和更多内存开销。每个 worker 都会持有 dataset 的一个副本，至少会复制 dataset 中的 Python 对象。如果 dataset 在 `__init__()` 里保存了一个很大的 Python list，开启多个 worker 可能会明显增加内存占用。

其次，多进程会让调试更困难。`__getitem__()` 里的错误不一定会直接在主进程里显示清楚，可能只会看到类似“DataLoader worker exited unexpectedly”的错误。遇到这种情况，就应该先把 `num_workers` 改成 0，让错误在主进程里暴露出来。

最后，不同操作系统启动 worker 的方式不同，这会影响代码写法和性能。

在 Windows 上使用 `num_workers>0` 时，通常需要把训练入口放在：

```python
if __name__ == '__main__':
    main()
```

否则子进程重新导入脚本时，可能会重复执行顶层代码，导致递归创建进程、卡住或者报错。

所以，一个比较稳妥的经验是：先用 `num_workers=0` 确认代码正确；再逐步尝试 `num_workers=2, 4, 8`；观察 GPU 利用率、CPU 占用和内存占用；不要盲目把 `num_workers` 开得很大。

需要注意的是，`num_workers` 本质上是在用更多 CPU 进程换取更快的数据供应。如果瓶颈在数据读取和预处理，它会很有用；如果数据本来就在内存里、预处理很轻，开很多 worker 反而可能更慢。

## 15. persistent_workers

当 `num_workers>0` 时，DataLoader 会启动多个 worker 进程。默认情况下，一个 epoch 迭代结束后，这些 worker 进程会被关闭；下一个 epoch 开始时，再重新创建 worker。

如果 dataset 初始化很轻，这个过程可能没什么感觉。但如果 worker 启动成本很高，比如要重新导入很多模块、初始化数据读取状态、建立文件句柄或者准备缓存，那么每个 epoch 都重启 worker 就会浪费时间。

`persistent_workers=True` 的作用，就是让 worker 在一个 epoch 结束后不要关闭，而是保留下来，等下一个 epoch 继续使用：

```python
dataloader = utils.DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    num_workers=2,
    persistent_workers=True,
)
```

> **警告**：`persistent_workers=True` 只有在 `num_workers>0` 时才有意义。如果 `num_workers=0`，根本没有子进程可以保持。

- `num_workers` 控制要不要开子进程；
- `persistent_workers` 控制这些子进程要不要跨 epoch 保留下来。

如果训练有很多 epoch，并且 `num_workers>0`，可以尝试打开 `persistent_workers=True`。如果只是调试、小数据实验，或者内存比较紧张，保持默认值也完全可以。

## 16. pin_memory

当我们用 GPU 训练时，每个 batch 通常先由 CPU 准备好，然后再拷贝到 GPU：

```python
X = X.to(device)
y = y.to(device)
```

这里会发生一次 host-to-device 拷贝，也就是从 CPU 内存到 GPU 显存的拷贝。`pin_memory=True` 的作用，是让 DataLoader 把返回的张量放到 pinned memory，也叫 page-locked memory 或锁页内存中。普通 CPU 内存可能会被操作系统换页管理，而 pinned memory 则不会被换出，因此 GPU 可以更高效地从这块内存中拷贝数据。

用法也很简单：

```python
dataloader = utils.DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    pin_memory=device.type == 'cuda',
)
```

注意，`pin_memory` 通常针对 CUDA。因此，如果使用 CUDA 训练，通常可以设置：

```python
pin_memory = True
```

然后在把数据搬到 GPU 时配合 `non_blocking=True`：

```python
X = X.to('cuda', non_blocking=True)
y = y.to('cuda', non_blocking=True)
```

这里的 `non_blocking=True` 表示如果条件允许，CPU 到 GPU 的拷贝可以异步进行，从而和一部分计算重叠。

- CUDA 训练：可以优先尝试 `pin_memory=True`；
- CPU 训练：通常没必要；
- 不确定是否有帮助：用实际训练吞吐量测试。

`pin_memory` 不是模型正确性的开关，而是数据传输效率的开关。它解决的问题不是能不能训练，而是 CPU 准备好的 batch 能不能更快送到 GPU。

## 17. IterableDataset

并不是所有数据都适合用下标访问。例如，有些数据来自一个持续产生样本的数据流：

- 从日志系统中不断读取新数据；
- 从远程服务或数据库中流式读取样本；
- 从一个超大文件中顺序扫描数据；
- 生成式任务中动态产生训练样本。

这时候我们不一定知道总长度，也不一定能随机访问第 i 个样本。我们能做的只是不断向前迭代：

```text
sample_1 -> sample_2 -> sample_3 -> ...
```

这种数据更适合写成 `IterableDataset`。

IterableDataset 不实现 `__getitem__()`，而是实现 `__iter__()`：

```python
class SimpleCountingDataset(utils.IterableDataset):
    """Simple iterable dataset that counts from 0 to end-1."""

    def __init__(self, end: int):
        self.end = end

    def __iter__(self) -> Iterator[Tensor]:
        for i in range(self.end):
            yield torch.tensor(i)
```

我们可以直接用 DataLoader 读取它：

```python
dataset = SimpleCountingDataset(end=10)
dataloader = utils.DataLoader(dataset, batch_size=4)

for i, batch in enumerate(dataloader, start=1):
    print(f'Batch {i}: {batch}')
```

```text
Batch 1: tensor([0, 1, 2, 3])
Batch 2: tensor([4, 5, 6, 7])
Batch 3: tensor([8, 9])
```

## 18. DataLoader 训练模板

```python
device = torch.accelerator.current_accelerator(check_available=True)
if device is None:
    device = torch.device('cpu')

dataset = utils.TensorDataset(X, y)
dataloader = utils.DataLoader(
    dataset,
    batch_size=64,
    shuffle=True,
    num_workers=2,
    pin_memory=device.type == 'cuda',
    persistent_workers=True,
)
```

然后训练循环里：

```python
for X, y in dataloader:
    X = X.to(device, non_blocking=True)
    y = y.to(device, non_blocking=True)

    y_pred = model(X)
    loss = loss_fn(y_pred, y)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

当然，DataLoader 的参数不应该记成固定模板，而应该根据瓶颈来调整：

- 代码还没跑通：先 `num_workers=0`；
- 数据读取慢、GPU 等数据：增加 `num_workers`；
- CUDA 训练且 CPU->GPU 拷贝明显：尝试 `pin_memory=True`；
- Epoch 很多且 worker 启动慢：尝试 `persistent_workers=True`；
- 样本无法默认拼接：写 `collate_fn`。

## 19. nn.Module

nn.Module 的核心管理能力：

- `parameters()` 找到可学习参数；
- `buffers()` 找到非参数状态；
- `modules()` 找到子模块结构；
- `state_dict()` 导出可保存的模型状态；
- `train() / eval()` 切换模块行为。

**nn.Module 和 nn.functional**

```python
class SimpleMLP(nn.Module):
    """Minimal multi-layer perceptron with one hidden layer."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        return x
```

这里的 `self.fc1` 和 `self.fc2` 有可学习参数，所以适合写成 nn.Module；而 `relu` 没有需要保存的参数，直接用 `F.relu` 就很自然。

当然，也可以写成：

```python
self.relu = nn.ReLU()
```

这同样正确。区别主要在于：如果一个操作没有状态，用 functional 写法会更轻；如果你希望它出现在模块结构里，或者它本身有训练/评估行为，那么用 nn.Module 更清晰。

## 20. 训练流程模板

```python
import random

import dnnlpy
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.accelerator as accl
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as utils
import torchvision.datasets as datasets
import torchvision.transforms.v2 as v2
from torch import Tensor
from torch.types import Device
from torchmetrics import Metric
from torchmetrics.classification import MulticlassAccuracy

print('PyTorch version:', torch.__version__)

def set_seed(
    seed: int | None = None,
    *,
    deterministic: bool = False,
    benchmark: bool = False,
    warn_only: bool = True,
) -> torch.Generator:
    """分别设置了 Python、NumPy 和 PyTorch 的随机种子"""
    random.seed(seed)
    np.random.seed(seed)

    if seed is not None:
        torch_rng = torch.manual_seed(seed)
    else:
        torch_rng = torch.default_generator

    torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = benchmark

    return torch_rng

def get_default_device() -> torch.device:
    device = accl.current_accelerator(check_available=True)
    return device if device is not None else torch.device("cpu")

def train_one_epoch(
    model: nn.Module,
    dataloader: utils.DataLoader[tuple[Tensor, Tensor]],
    loss_fn: nn.Module,
    optimizer: optim.Optimizer,
    metric: Metric,
    device: torch.device
) -> tuple[float, float]:
    model.train()
    metric.reset()

    total_loss = 0.0

    for X, y in dataloader:
        X = X.to(device)
        y = y.to(device)

        logits = model(X)
        loss = loss_fn(logits, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        metric.update(logits.detach(), y)

    avg_loss = total_loss / len(dataloader)
    avg_metric = metric.compute().item()
    return avg_loss, avg_metric

def evaluate(
    model: nn.Module,
    dataloader: utils.DataLoader[tuple[Tensor, Tensor]],
    loss_fn: nn.Module,
    metric: Metric,
    device: torch.device
) -> tuple[float, float]:
    model.eval()
    metric.reset()

    total_loss = 0.0

    with torch.inference_mode():
        for X, y in dataloader:
            X = X.to(device)
            y = y.to(device)

            logits = model(X)
            loss = loss_fn(logits, y)

            total_loss += loss.item()
            metric.update(logits, y)

    avg_loss = total_loss / len(dataloader)
    avg_metric = metric.compute().item()
    return avg_loss, avg_metric

def train_and_evaluate(
    model: nn.Module,
    train_dl: utils.DataLoader[tuple[Tensor, Tensor]],
    val_dl: utils.DataLoader[tuple[Tensor, Tensor]],
    loss_fn: nn.Module,
    optimizer: optim.Optimizer,
    train_metric: Metric,
    val_metric: Metric,
    metric_name: str,
    num_epochs: int,
    device: Device = None,
) -> None:
    if device is None:
        device = dnnlpy.get_default_device()
    else:
        device = torch.device(device)

    model.to(device)
    train_metric.to(device)
    val_metric.to(device)

    for epoch in range(1, num_epochs+1):
        loss, score = train_one_epoch(
            model=model,
            dataloader=train_dl,
            loss_fn=loss_fn,
            optimizer=optimizer,
            metric=train_metric,
            device=device
        )
        val_loss, val_score = evaluate(
            model=model,
            dataloader=val_dl,
            loss_fn=loss_fn,
            metric=val_metric,
            device=device
        )

        w = len(str(num_epochs))
        print(
            f'Epoch [{epoch:{w}d}/{num_epochs:{w}d}] '
            f'| loss: {loss:.4f} '
            f'| {metric_name}: {score:.4f} '
            f'| val_loss: {val_loss:.4f} '
            f'| val_{metric_name}: {val_score:.4f}'
        )

torch_rng = set_seed(42)
device = get_default_device()

root = dnnlpy.get_data_root()
transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
ds_rng = torch.Generator().manual_seed(42)

train_ds = datasets.MNIST(root, train=True, transform=transform, download=True)
train_ds, val_ds = utils.random_split(train_ds, [50000, 10000], generator=ds_rng)

train_dl = utils.DataLoader(train_ds, batch_size=64, shuffle=True)
val_dl = utils.DataLoader(val_ds, batch_size=128, shuffle=False)

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28*28, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

train_metric = MulticlassAccuracy(num_classes=10)
val_metric = MulticlassAccuracy(num_classes=10)
train_and_evaluate(
    model=model,
    train_dl=train_dl,
    val_dl=val_dl,
    loss_fn=loss_fn,
    optimizer=optimizer,
    train_metric=train_metric,
    val_metric=val_metric,
    metric_name="acc",
    num_epochs=5,
    device=device
)
```

## 21. 训练中断继续训练流程模板

```python
import random

import dnnlpy
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.accelerator as accl
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as utils
import torchvision.datasets as datasets
import torchvision.transforms.v2 as v2
from torch import Tensor
from torch.types import Device
from torchmetrics import Metric
from torchmetrics.classification import MulticlassAccuracy

print('PyTorch version:', torch.__version__)


class MLP(nn.Module):
    def __init__(self, num_classes: int=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28* 28, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


def save_checkpoint(
    path: str | os.PathLike[str],
    epoch: int,
    model: nn.Module,
    optimizer: optim.Optimizer,
    history: list[dict[str, float]]
) -> None:
    checkpoint = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "history": history
    }
    torch.save(checkpoint, path)


def load_checkpoint(
    path: str | os.PathLike[str],
    model: nn.Module,
    optimizer: optim.Optimizer,
    device: Device = None,
) -> tuple[int, list[dict[str, float]]]:
    """Load a checkpoint and restore the model and optimizer states."""
    if device is None:
        device = dnnlpy.get_default_device()
    else:
        device = torch.device(device)

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    epoch = checkpoint["epoch"]
    history = checkpoint["history"]
    return epoch, history

def train_one_epoch(
    model: nn.Module,
    dataloader: utils.DataLoader[tuple[Tensor, Tensor]],
    loss_fn: nn.Module,
    optimizer: optim.Optimizer,
    metric: Metric,
    device: torch.device
) -> tuple[float, float]:
    model.train()
    metric.reset()

    total_loss = 0.0

    for X, y in dataloader:
        X = X.to(device)
        y = y.to(device)

        logits = model(X)
        loss = loss_fn(logits, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        metric.update(logits.detach(), y)

    avg_loss = total_loss / len(dataloader)
    avg_metric = metric.compute().item()
    return avg_loss, avg_metric

def evaluate(
    model: nn.Module,
    dataloader: utils.DataLoader[tuple[Tensor, Tensor]],
    loss_fn: nn.Module,
    metric: Metric,
    device: torch.device
) -> tuple[float, float]:
    model.eval()
    metric.reset()

    total_loss = 0.0

    with torch.inference_mode():
        for X, y in dataloader:
            X = X.to(device)
            y = y.to(device)

            logits = model(X)
            loss = loss_fn(logits, y)

            total_loss += loss.item()
            metric.update(logits, y)

    avg_loss = total_loss / len(dataloader)
    avg_metric = metric.compute().item()
    return avg_loss, avg_metric

def train_and_evaluate(
    model: nn.Module,
    train_dl: utils.DataLoader[tuple[Tensor, Tensor]],
    val_dl: utils.DataLoader[tuple[Tensor, Tensor]],
    loss_fn: nn.Module,
    optimizer: optim.Optimizer,
    train_metric: Metric,
    val_metric: Metric,
    metric_name: str,
    num_epochs: int,
    device: Device = None,
) -> None:
    if device is None:
        device = dnnlpy.get_default_device()
    else:
        device = torch.device(device)

    model.to(device)
    train_metric.to(device)
    val_metric.to(device)

    for epoch in range(1, num_epochs+1):
        loss, score = train_one_epoch(
            model=model,
            dataloader=train_dl,
            loss_fn=loss_fn,
            optimizer=optimizer,
            metric=train_metric,
            device=device
        )
        val_loss, val_score = evaluate(
            model=model,
            dataloader=val_dl,
            loss_fn=loss_fn,
            metric=val_metric,
            device=device
        )

        w = len(str(num_epochs))
        print(
            f'Epoch [{epoch:{w}d}/{num_epochs:{w}d}] '
            f'| loss: {loss:.4f} '
            f'| {metric_name}: {score:.4f} '
            f'| val_loss: {val_loss:.4f} '
            f'| val_{metric_name}: {val_score:.4f}'
        )


```

### 21.1 训练中断

```python
dnnlpy.set_seed(42)
device = dnnlpy.get_default_device()
print('Using device:', device)

root = dnnlpy.get_data_root()
transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
ds_rng = torch.Generator().manual_seed(42)

train_ds = datasets.MNIST(root, train=True, transform=transform, download=True)
train_ds, val_ds = utils.random_split(train_ds, [50000, 10000], generator=ds_rng)
test_ds = datasets.MNIST(root, train=False, transform=transform, download=True)

train_dl = utils.DataLoader(train_ds, batch_size=64, shuffle=True)
val_dl = utils.DataLoader(val_ds, batch_size=128, shuffle=False)
test_dl = utils.DataLoader(test_ds, batch_size=128, shuffle=False)

checkpoint_path = 'mnist-mlp-checkpoint.pt'
device = dnnlpy.get_default_device()

model = MLP(num_classes=10).to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
metric = MulticlassAccuracy(num_classes=10).to(device)
val_metric = MulticlassAccuracy(num_classes=10).to(device)

history = []

num_epochs = 5
crash_after_epoch = 3

for epoch in range(1, num_epochs + 1):
    loss, acc = train_one_epoch(
        model=model,
        dataloader=train_dl,
        loss_fn=loss_fn,
        optimizer=optimizer,
        metric=metric,
        device=device,
    )
    val_loss, val_acc = evaluate(
        model=model,
        dataloader=val_dl,
        loss_fn=loss_fn,
        metric=metric,
        device=device,
    )

    record = {
        'epoch': epoch,
        'loss': loss,
        'acc': acc,
        'val_loss': val_loss,
        'val_acc': val_acc,
    }
    history.append(record)

    n = len(str(num_epochs))
    print(
        f'Epoch [{epoch:0{n}d}/{num_epochs:0{n}d}] '
        f'| loss: {loss:.4f} '
        f'| acc: {acc:.4f} '
        f'| val_loss: {val_loss:.4f} '
        f'| val_acc: {val_acc:.4f}'
    )

    save_checkpoint(
        checkpoint_path,
        epoch=epoch,
        model=model,
        optimizer=optimizer,
        history=history,
    )

    if epoch == crash_after_epoch:
        try:
            signal.raise_signal(signal.SIGINT)
        except KeyboardInterrupt:
            print('ERROR - Kernel died while waiting for execute reply.')
            break
```

### 21.2 继续训练

```python
dnnlpy.set_seed(42)
device = dnnlpy.get_default_device()
print('Using device:', device)

root = dnnlpy.get_data_root()
transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
ds_rng = torch.Generator().manual_seed(42)

train_ds = datasets.MNIST(root, train=True, transform=transform, download=True)
train_ds, val_ds = utils.random_split(train_ds, [50000, 10000], generator=ds_rng)
test_ds = datasets.MNIST(root, train=False, transform=transform, download=True)

train_dl = utils.DataLoader(train_ds, batch_size=64, shuffle=True)
val_dl = utils.DataLoader(val_ds, batch_size=128, shuffle=False)
test_dl = utils.DataLoader(test_ds, batch_size=128, shuffle=False)

checkpoint_path = 'mnist-mlp-checkpoint.pt'
device = dnnlpy.get_default_device()

model = MLP(num_classes=10).to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
metric = MulticlassAccuracy(num_classes=10).to(device)
val_metric = MulticlassAccuracy(num_classes=10).to(device)

num_epochs = 5

last_epoch, history = load_checkpoint(
    checkpoint_path,
    model=model,
    optimizer=optimizer,
    device=device,
)

print('Last finished epoch:', last_epoch)
print('Number of history records:', len(history))

for epoch in range(last_epoch + 1, num_epochs + 1):
    train_loss, train_acc = train_one_epoch(
        model=model,
        dataloader=train_dl,
        loss_fn=loss_fn,
        optimizer=optimizer,
        metric=metric,
        device=device,
    )
    val_loss, val_acc = evaluate(
        model=model,
        dataloader=val_dl,
        loss_fn=loss_fn,
        metric=val_metric,
        device=device,
    )

    record = {
        'epoch': epoch,
        'train_loss': train_loss,
        'train_acc': train_acc,
        'val_loss': val_loss,
        'val_acc': val_acc,
    }
    history.append(record)

    n = len(str(num_epochs))
    print(
        f'Epoch [{epoch:0{n}d}/{num_epochs:0{n}d}] '
        f'| loss: {train_loss:.4f} '
        f'| acc: {train_acc:.4f} '
        f'| val_loss: {val_loss:.4f} '
        f'| val_acc: {val_acc:.4f}'
    )

    save_checkpoint(
        checkpoint_path,
        epoch=epoch,
        model=model,
        optimizer=optimizer,
        history=history,
    )
```

继续训练时，因为设置了`ds_rng = torch.Generator().manual_seed(42)` 可以保证 `train_ds`, `val_ds` 和中断前是一致的，但是 `train_dl = utils.DataLoader(train_ds, batch_size=64, shuffle=True)`, load 训练集时设置了`shuffle=True`, 不能保证load之后的mini-batch和中断前一致, 但是每个epoch都要训练全量数据，不影响最终结果

### 21.3 评估

```python
test_metric = MulticlassAccuracy(num_classes=10).to(device)
test_loss, test_acc = evaluate(
    model=model,
    dataloader=test_dl,
    loss_fn=loss_fn,
    metric=test_metric,
    device=device,
)
model_name = model.__class__.__name__
print(f'[{model_name}] | test_loss: {test_loss:.4f} | test_acc: {test_acc:.4f}')
```
