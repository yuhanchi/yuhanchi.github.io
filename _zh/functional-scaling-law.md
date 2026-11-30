---
title: "从二次型 Hessian 到 Functional Scaling Law"
date: "2026-11-29"
slug: "functional-scaling-law"
description: "从极小点处的泰勒展开出发，用前若干个特征方向刻画有限模型，推导确定性的幂律，再用高斯线性回归算出 SGD 的噪声如何随训练注入和消退。"
category: "tech"
tags: ["AI", "scaling-laws", "optimization"]
math: true
published: true
---

一个泰勒展开，能把我们带到 scaling law 的哪一步？极小点附近，损失可以近似成二次型，梯度下降也就能沿每个方向单独求解。再假设有限模型只能学习前几个方向，我们就能算出训练时间和模型大小的幂律。我想沿着这条路一直算到卡住为止。卡住的地方恰好会告诉我们，研究 SGD 还需要什么。

### 符号表

GD 指梯度下降，SGD 指随机梯度下降，SDE 指随机微分方程。

| 符号 | 含义 |
| --- | --- |
| $$L,\theta,\theta^\star,x$$ | 总体损失、参数向量、最优参数以及偏差 $$x=\theta-\theta^\star$$。在线性回归中，$$\theta^\star$$ 是完整的目标参数。 |
| $$H,u_i,\lambda_i,z_i$$ | 二次型的 Hessian、单位特征向量、按降序排列的正特征值，以及偏差坐标 $$z_i=u_i^\top x$$。下标 $$i$$ 表示方向。 |
| $$M,a_i,\delta_M,e_M,E_M,\bar E$$ | 可训练方向数、第 $$i$$ 个方向的初始损失、截断损失、可训练方向上剩余的确定性损失、总超额损失，以及 SGD 下总超额损失的期望（第 $$k$$ 步记作 $$\bar E_k$$）。回归例子使用平方误差的一半。下标 $$\infty$$ 表示保留全部方向。 |
| $$k,\eta_k,B_k,t_k,t,\gamma$$ | 更新步编号、步长、每批新样本数、第 $$k$$ 步更新前的累计步长、对应的连续时间，以及在这个时间坐标下的有效学习率 $$\gamma=\eta/B$$。 |
| $$s,\beta,C$$ | 正的时间标度指数、谱衰减指数（$$\beta>1$$）和计算预算（以特征计算次数为单位，忽略常数）。$$\asymp$$ 表示上下相差至多常数倍。 |
| $$\phi,y,\hat y,\epsilon,\sigma^2,g,\xi,q_{i,k},v_{i,k}$$ | 特征向量、标签、预测值、标签噪声及其方差、单样本梯度、批梯度噪声、该噪声在方向 $$i$$ 上的均方，以及第 $$k$$ 步的 $$z_i$$ 二阶矩。连续时间的二阶矩记为 $$v_i(t)$$。 |
| $$j,D_i,b_i,S_i$$ | 求和中使用的另一个方向或步数下标、离散二阶矩在内禀时间下的差商、回归残差中与第 $$i$$ 个特征独立的部分，以及连续二阶矩方程中的噪声注入项。 |
| $$r,u,K_M$$ | 注入噪声的时刻、注入后经过的时间，以及 $$M$$ 个方向合在一起的遗忘核。 |
| $$w,p,c$$ | 积分中的连续特征编号、换元后的特征编号，以及幂律估计中的正常数。 |
| $$b,f,\mathcal T_M,\gamma_{\max},D$$ | 确定性损失加上标签方差、随时间变化的输入、作用在该输入上的噪声积分、有效学习率上界，以及训练使用的新样本总数。$$\ast$$ 表示时间卷积。 |

## 1. 从泰勒展开得到二次型

在光滑损失的极小点，一阶项为零。记 $$H=\nabla^2L(\theta^\star)$$，泰勒展开给出

$$
L(\theta^\star+x)-L(\theta^\star)
=\tfrac12 x^\top Hx+o(\lVert x\rVert^2).
$$

这个展开说明了为什么先研究二次型。下面固定 Hessian，把这个二次型当作确切的研究对象。

## 2. 沿每个方向求解下降过程

二次型的梯度是 $$Hx$$。把 GD 的更新投影到 $$u_i$$ 上，再用特征向量关系 $$Hu_i=\lambda_i u_i$$，得到

$$
\begin{aligned}
u_i^\top(x_{k+1}-x_k)&=-\eta_k u_i^\top Hx_k,\\
z_{i,k+1}-z_{i,k}&=-\eta_k\lambda_i z_{i,k}.
\end{aligned}
$$

第二行可以看成一个欧拉步。取 $$t_0=0$$ 和 $$t_{k+1}-t_k=\eta_k$$，两边除以这一小段时间，再把差商换成导数，就得到梯度流

$$
\frac{dz_i}{dt}=-\lambda_i z_i,\qquad
z_i(t)=z_i(0)e^{-\lambda_i t}.
$$

于是这个方向对损失的贡献是 $$a_i e^{-2\lambda_i t}$$，其中 $$a_i=\lambda_i z_i(0)^2/2$$。曲率越大，学得越快。一个平坦的方向需要大约 $$1/\lambda_i$$ 的时间才会明显变化。

## 3. 用有限个方向刻画模型容量

设不同大小的模型共用一组排好序的特征方向，也共用一个起点。大小为 $$M$$ 的模型只允许调整前 $$M$$ 个坐标，其余坐标停在初始值。前一部分的损失随训练而下降，后一部分一直留在原处。于是

$$
E_M(t)=e_M(t)+\delta_M,\qquad
e_M(t)=\sum_{i\le M}a_i e^{-2\lambda_i t},\qquad
\delta_M=\sum_{i>M}a_i.
$$

## 4. 推出模型大小和训练时间的幂律

假设曲率和初始损失分别按下面的幂律分布：

$$
\lambda_i\asymp i^{-\beta},\qquad
a_i\asymp i^{-1-s\beta}.
$$

先算模型大小。把截掉的尾和与积分比较，得到

$$
\delta_M \asymp \int_M^\infty w^{-1-s\beta}\,dw
=\frac{1}{s\beta}M^{-s\beta},
$$

其中 $$w$$ 是连续化后的特征编号。再看时间，先令模型保留全部方向。分界大约在 $$i\asymp t^{1/\beta}$$，这时 $$\lambda_i t$$ 恰好是常数量级。这个编号之后的方向还没怎么动。它们剩下的损失，就是刚才算过的尾和，把截断位置换成 $$t^{1/\beta}$$，量级就是 $$t^{-s}$$。

为了确认前面那些方向加起来也不会改变幂律，把整个和式与积分比较。取一个正常数 $$c$$，在 $$t$$ 较大时做变量替换：

$$
\begin{aligned}
\int_0^\infty w^{-1-s\beta}e^{-ctw^{-\beta}}\,dw
&= t^{-s}\int_0^\infty p^{-1-s\beta}e^{-cp^{-\beta}}\,dp,\\
p&=w/t^{1/\beta}.
\end{aligned}
$$

用特征值上下界分别选取 $$c$$，就能夹住原来的和式。对每个 $$c$$，被积函数先增后减，因此和式与积分之差至多是峰值的常数倍。峰值的量级为 $$t^{-s-1/\beta}$$，比积分低一阶。换元后的积分是有限的正常数，因为靠近零时指数项控制住了被积函数，走向无穷时幂律项可积。所以整个和式的量级是 $$t^{-s}$$。

于是 $$e_\infty(t)\asymp (1+t)^{-s}$$。有限模型的总损失至少等于截断损失，也至少等于无限模型的损失，同时至多等于两者之和。因此

$$
E_M(t)\asymp M^{-s\beta}+(1+t)^{-s}.
$$

两项大约在 $$t\asymp M^\beta$$ 时相当，也就是学到最后一个保留方向所需的时间。固定 $$M$$ 后继续训练，$$e_M(t)$$ 最终按指数衰减，只剩截断损失。如果步长固定，每步成本与 $$M$$ 成正比，那么 $$C\asymp Mt$$。平衡两项得到 $$M\asymp C^{1/(1+\beta)}$$，此时无噪声模型的损失量级为 $$C^{-s\beta/(1+\beta)}$$。

## 5. 从 GD 到 SGD，还缺哪个方差？

总体损失还是原来的二次型。第 $$k$$ 步把批梯度写成总体梯度加上波动 $$\xi_k$$。给定当前参数 $$x_k$$，这项波动的均值为零。沿特征方向，更新是

$$
z_{i,k+1}=(1-\eta_k\lambda_i)z_{i,k}-\eta_k\xi_{i,k}.
$$

损失里出现的是坐标平方，所以先平方再取期望。交叉项含有 $$\mathbb E[z_{i,k}\xi_{i,k}]$$。给定 $$x_k$$ 时，$$z_{i,k}$$ 是已知的，而噪声的条件均值为零，所以交叉项消失。剩下两项给出

$$
\begin{aligned}
v_{i,k+1}&=(1-\eta_k\lambda_i)^2v_{i,k}+\eta_k^2q_{i,k},\\
v_{i,k}&=\mathbb E[z_{i,k}^2],\qquad q_{i,k}=\mathbb E[\xi_{i,k}^2].
\end{aligned}
$$

递推的第一项已经知道了，第二项只差当前的梯度噪声方差。光看 Hessian 算不出这个量。举一个没有标签噪声的一维例子，单样本梯度为 $$g=\phi^2 x$$。无论 $$\phi$$ 等概率取 $$\pm1$$ 还是服从标准正态分布，平均梯度都是 $$x$$。前者的梯度方差是零，后者却是 $$2x^2$$。

## 6. 用高斯线性回归算出缺的方差

平方损失下的线性回归刚好合适。取相互独立的零均值高斯特征，第 $$i$$ 个特征的方差是 $$\lambda_i$$。标签由完整的线性模型加上独立的零均值噪声生成，标签噪声的方差为 $$\sigma^2$$。学习器从零初始化，只训练前 $$M$$ 个系数，每一步独立抽取一批新样本。下面用 $$\phi_M$$ 和 $$x_M$$ 表示保留的坐标，用 $$\epsilon_M$$ 表示标签噪声和被截掉的特征合成的残差。

$$
y=\phi^\top\theta^\star+\epsilon,\qquad
\hat y-y=\phi_M^\top x_M-\epsilon_M.
$$

$$
\epsilon_M=\epsilon+\sum_{i>M}\theta_i^\star\phi_i,\qquad
\mathbb E[\epsilon_M^2]=\sigma^2+
 \sum_{i>M}\lambda_i(\theta_i^\star)^2=\sigma^2+2\delta_M.
$$

被截掉的特征与保留的特征独立。固定当前参数 $$x$$，对一个新样本的残差平方取期望：

$$
\begin{aligned}
L(\theta)&=\tfrac12\mathbb E[(\phi_M^\top x_M-\epsilon_M)^2\mid x]\\
&=\tfrac12\sum_{i\le M}\lambda_i z_i^2+\delta_M+\tfrac12\sigma^2.
\end{aligned}
$$

平均损失正好就是前面一直在研究的二次型，加上两个常数。现在我们还知道了抽到不同样本时，梯度会怎么变。沿第 $$i$$ 个方向，单样本梯度为 $$g_i=(\phi_M^\top x_M-\epsilon_M)\phi_i$$。把预测残差按是否含有第 $$i$$ 个特征拆开：

$$
g_i=z_i\phi_i^2+b_i\phi_i,\qquad
b_i=\sum_{\substack{j\le M\\j\ne i}}z_j\phi_j-\epsilon_M.
$$

给定当前参数，$$b_i$$ 的均值是零，并且与 $$\phi_i$$ 独立。因此两项的协方差为零，梯度的均值是 $$\lambda_i z_i$$。高斯四阶矩给出 $$\operatorname{Var}(\phi_i^2)=3\lambda_i^2-\lambda_i^2=2\lambda_i^2$$。另一项的方差是 $$\lambda_i\mathbb E[b_i^2\mid x]$$。把两项相加：

$$
\begin{aligned}
\operatorname{Var}(g_i\mid x)
&=2\lambda_i^2z_i^2
 +\lambda_i\left(\sum_{\substack{j\le M\\j\ne i}}\lambda_j z_j^2
                 +2\delta_M+\sigma^2\right)\\
&=2\lambda_i L(\theta)+\lambda_i^2 z_i^2,
\end{aligned}
$$

对一批独立样本取平均，方差除以批大小。再对迭代历史取期望，得到

$$
q_{i,k}
=\frac{1}{B_k}
\left[\lambda_i(2\bar E_k+\sigma^2)+\lambda_i^2 v_{i,k}\right],
\qquad
\bar E_k=\delta_M+\tfrac12\sum_{i\le M}\lambda_i v_{i,k}.
$$

式子里的 $$2\bar E_k$$ 也解释了为什么标签完全准确时，SGD 仍然可以有噪声。只要预测还有误差，抽到不同样本就可能得到不同的梯度。现在递推式闭合了，右边每一项都能用当前的二阶矩和模型参数算出来。

## 7. 把递推写成一阶线性 ODE

把刚算出的方差代回精确递推，两边减去 $$v_{i,k}$$，再按 $$t_{k+1}-t_k=\eta_k$$ 除以这一步走过的时间。对正步长，差商为

$$
\begin{aligned}
D_i&=\frac{v_{i,k+1}-v_{i,k}}{\eta_k}\\
&=-2\lambda_i v_{i,k}+\eta_k\lambda_i^2v_{i,k}\\
&\quad+\frac{\eta_k}{B_k}\bigl[
\lambda_i(2\bar E_k+\sigma^2)+\lambda_i^2v_{i,k}\bigr].
\end{aligned}
$$

右边第一行来自把 GD 的乘子平方展开。第二行来自批梯度方差。一步注入的噪声带有 $$\eta_k^2/B_k$$，除以这一步的时间后，剩下 $$\eta_k/B_k$$。这就是有效学习率。在扩散模型里，用连续梯度流描述漂移，用批梯度方差描述噪声，二阶矩满足

$$
\frac{dv_i}{dt}
=-2\lambda_i v_i
+\gamma(t)\lambda_i\bigl(2\bar E(t)+\sigma^2\bigr)
+\gamma(t)\lambda_i^2v_i.
$$

这里 $$\bar E(t)=\delta_M+\tfrac12\sum_{i\le M}\lambda_i v_i(t)$$。这个 ODE 保留了完整的高斯梯度方差，用连续漂移来代替离散 GD。从原递推直接算差商，还会多出确定性漂移的有限步长修正 $$\eta_k\lambda_i^2v_{i,k}$$。

## 8. 解出每个方向，再把损失加起来

把 ODE 右侧的两个噪声项合记为 $$S_i(t)$$。方程就是 $$v_i'(t)+2\lambda_i v_i(t)=S_i(t)$$。乘上积分因子 $$e^{2\lambda_i t}$$ 后，左边变成一个乘积的导数。从零积分到 $$t$$，再除以这个指数项：

$$
\begin{aligned}
\frac{d}{dt}\bigl(e^{2\lambda_i t}v_i(t)\bigr)
&=e^{2\lambda_i t}S_i(t),\\
v_i(t)&=v_i(0)e^{-2\lambda_i t}
+\int_0^t e^{-2\lambda_i(t-r)}S_i(r)\,dr.
\end{aligned}
$$

初始误差和 GD 一样按指数衰减。至于时刻 $$r$$ 注入的噪声，它只有从 $$r$$ 到 $$t$$ 这段时间可以消退，所以要乘上 $$e^{-2\lambda_i(t-r)}$$。把每个方向乘上 $$\lambda_i/2$$ 转回损失，再求和并加回截断误差，就得到高斯扩散模型内的精确等式：

$$
\begin{aligned}
\bar E(t)
&=\delta_M+e_M(t)\\
&\quad+\tfrac12\int_0^t\sum_{i\le M}
  \lambda_i e^{-2\lambda_i(t-r)} S_i(r)\,dr .
\end{aligned}
$$

接下来只需要判断注入项的大小。因为 $$0\le\lambda_i v_i(r)\le 2\bar E(r)$$，把这两个界代进 $$S_i(r)$$，得到

$$
\begin{aligned}
\gamma(r)\lambda_i(2\bar E(r)+\sigma^2)
&\le S_i(r)\\
&\le\gamma(r)\lambda_i(4\bar E(r)+\sigma^2).
\end{aligned}
$$

忽略常数倍后，所有方向的注入项都有共同因子 $$\gamma(r)[\bar E(r)+\sigma^2]$$。把它从求和中提出来：

$$
\begin{aligned}
\bar E(t)&\asymp \delta_M+e_M(t)\\
&\quad+\int_0^t K_M(t-r)\gamma(r)
       [\bar E(r)+\sigma^2]\,dr,\\
K_M(u)&=\sum_{i\le M}\lambda_i^2e^{-2\lambda_i u}.
\end{aligned}
$$

第一个 $$\lambda_i$$ 来自注入的梯度噪声，第二个来自把参数误差的平方换算成损失。再乘上指数衰减，就是这个方向对遗忘核的贡献。积分只涉及过去的时刻，这就是一个 Volterra 型的积分关系。

## 9. 从遗忘核读出 Functional Scaling Law

遗忘核也是一组指数的叠加。第 4 节的权重是 $$i^{-1-s\beta}$$，时间把求和的分界放在 $$t^{1/\beta}$$。这里的权重是 $$\lambda_i^2\asymp i^{-2\beta}$$，分界在 $$u^{1/\beta}$$。用同一个积分算法就得到

$$
K_\infty(u)\asymp (1+u)^{-(2\beta-1)/\beta}
=(1+u)^{-(2-1/\beta)}.
$$

有限核的上界就是无限核。要看下界，当 $$1\le u\le M^\beta$$ 时，只取编号在 $$u^{1/\beta}/2$$ 到 $$u^{1/\beta}$$ 附近的方向。它们的指数因子仍是常数量级，这些方向的权重加起来就已经达到上面的幂律量级。超过有限模型的时间尺度后，核最终转为指数衰减。

### 为什么第一轮噪声就给出了量级

第 8 节的积分里还有我们想求的 $$\bar E$$。先用确定性轨迹作起点，记 $$b(t)=\delta_M+e_M(t)+\sigma^2$$。把标签方差加到比较式两边，高斯模型的上下界可以写成

$$
b+\mathcal T_M(\bar E+\sigma^2)
\le \bar E+\sigma^2
\le b+2\mathcal T_M(\bar E+\sigma^2),
$$

其中 $$(\mathcal T_M f)(t)=\int_0^t K_M(t-r)\gamma(r)f(r)\,dr$$，输入 $$f$$ 是一个随时间变化的量。式中的系数来自对 $$S_i$$ 的两个界和损失里的二分之一。下界已经给出 $$\bar E(t)\ge\delta_M+e_M(t)+(\mathcal T_M b)(t)$$。要得到上界，还得看第一轮噪声抬高损失后，再把这部分损失送回积分会怎样。

先算无限模型的核一共能保留多少噪声：

$$
\int_0^\infty K_\infty(u)\,du
=\tfrac12\sum_{i\ge1}\lambda_i<\infty .
$$

逐项积分，每个指数项剩下一半的特征值。因为 $$\beta>1$$，这些特征值加起来是有限的。只要最大的有效学习率 $$\gamma_{\max}=\sup_t\gamma(t)$$ 足够小，每做一次积分，输入的最大值就会缩小。因此可以把上界展开成收敛的级数，每一项对应一轮噪声。接下来还需要逐时刻比较这些项，才能知道幂律有没有变化。

把使用无限核的同一个积分记作 $$\mathcal T_\infty$$。做两次积分时，先用 $$\gamma_{\max}$$ 控制中间时刻的有效学习率。对一份总共传播了 $$u$$ 时间的噪声，两段衰减相乘再积分：

$$
\begin{aligned}
(K_\infty*K_\infty)(u)
&=\int_0^u K_\infty(u-r)K_\infty(r)\,dr\\
&\le 2K_\infty(u/2)\int_0^\infty K_\infty(r)\,dr
\asymp K_\infty(u).
\end{aligned}
$$

把积分在 $$u/2$$ 处切开。在每一半，两个时间间隔里总有一个至少为 $$u/2$$。核随时间递减，就可以把对应的因子用 $$K_\infty(u/2)$$ 控制住。又因为核按幂律变小，把时间减半只改变常数倍。这样，两轮噪声至多是第一轮的常数倍再乘以 $$\gamma_{\max}$$。学习率足够小时，每多一轮就按固定比例缩小。由 $$K_M\le K_\infty$$，上界因此可以用 $$\delta_M+e_M+\mathcal T_\infty b$$ 的常数倍来控制。

### 把幂律代进积分

现在下界用的是有限核，上界用的是无限核。时间间隔在 $$M^\beta$$ 量级以内时，两个核同阶。更早注入的噪声还剩多少？即使用无限核来估计，也只有

$$
\int_{M^\beta}^\infty K_\infty(u)\,du
\asymp M^{1-\beta}.
$$

学习率和输入 $$b$$ 都有界，因此上界中较长时间间隔的贡献至多是这个量级。在困难区间 $$s\le 1-1/\beta$$，它至多和模型本身的截断误差 $$M^{-s\beta}$$ 一样大，而下界里已经有了这项。这就是这个区间里可以在整个积分中使用无限核的原因。

最后，用第 4 节的 $$\delta_M+e_M(t)\asymp M^{-s\beta}+(1+t)^{-s}$$，同时代入积分外的时刻 $$t$$ 和积分里的注入时刻 $$r$$。积分里多出的常数项 $$M^{-s\beta}$$ 经积分后，至多再产生一个同阶的量，因为核的总质量有限。合起来便得到

$$
\begin{aligned}
\bar E(t)&\asymp M^{-s\beta}+(1+t)^{-s}\\
&\quad+\int_0^t
\frac{\gamma(r)[(1+r)^{-s}+\sigma^2]}
     {(1+t-r)^{2-1/\beta}}\,dr .
\end{aligned}
$$

这就是论文定理 4.2 在保留前若干个特征方向、且处在困难区间时的形式。这里用高斯特征把方差逐项算出来。论文在更一般的四阶矩条件下，为内禀时间 SDE 得到了相应的界。总体损失还要加上不可约的标签损失 $$\sigma^2/2$$。 [Li 等，*Functional Scaling Laws in Kernel Regression*](https://arxiv.org/html/2509.19189v4#S4.SS1)

## 10. 学习率调度在积分里起什么作用

先看有效学习率 $$\gamma$$ 恒定、标签噪声方差为正常数的情况。只看标签噪声这一项，它对积分的贡献是

$$
\gamma\sigma^2\int_0^t (1+u)^{-(2-1/\beta)}\,du .
$$

随着时间增加，积分趋于一个正常数。于是标签噪声会留下量级为 $$\gamma\sigma^2$$ 的损失平台。若总共用掉 $$D$$ 个新样本，恒定有效学习率给出 $$t=\gamma D$$。当模型足够大、随机项以标签噪声为主时，可以平衡两项：

$$
(\gamma D)^{-s}\asymp \gamma\sigma^2
\quad\Longrightarrow\quad
\gamma\asymp D^{-s/(1+s)} .
$$

这里把正的 $$\sigma^2$$ 视为固定。学习率大一些，内禀时间就走得更远，但训练快结束时仍在注入更多噪声。让学习率下降，可以减弱后期的注入，让早先的噪声继续消退。这就是为什么要保留整个积分。累计步长告诉我们梯度流走了多远，有效学习率的历史告诉我们还有多少噪声留下来。
