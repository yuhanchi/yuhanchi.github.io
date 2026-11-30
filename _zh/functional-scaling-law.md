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
| $$j,m,T_m$$ | 此前的更新步编号、正整数阶数，以及步长的 $$m$$ 次幂之和（见文末）。 |
| $$r,u,K_M$$ | 注入噪声的时刻、注入后经过的时间，以及 $$M$$ 个方向合在一起的遗忘核。 |

## 从泰勒展开到幂律

在光滑损失的极小点，一阶项为零。记 $$H=\nabla^2L(\theta^\star)$$，泰勒展开给出

$$
L(\theta^\star+x)-L(\theta^\star)
=\tfrac12 x^\top Hx+o(\lVert x\rVert^2).
$$

接下来把这个二次型当作研究对象。沿第 $$i$$ 个特征方向，GD 每一步把坐标 $$z_i$$ 乘上 $$1-\eta_k\lambda_i$$。把累计步长当作时间，梯度流满足

$$
\frac{dz_i}{dt}=-\lambda_i z_i,\qquad
z_i(t)=z_i(0)e^{-\lambda_i t}.
$$

于是这个方向对损失的贡献是 $$a_i e^{-2\lambda_i t}$$，其中 $$a_i=\lambda_i z_i(0)^2/2$$。曲率越大，学得越快。一个平坦的方向需要大约 $$1/\lambda_i$$ 的时间才会明显变化。

怎么把模型大小放进来？设想所有模型共用一组排好序的特征。大小为 $$M$$ 的模型只能调整前 $$M$$ 个坐标，其余坐标保持初始值。这是对一族模型加的假设。于是

$$
E_M(t)=e_M(t)+\delta_M,\qquad
e_M(t)=\sum_{i\le M}a_i e^{-2\lambda_i t},\qquad
\delta_M=\sum_{i>M}a_i.
$$

接着假设曲率和初始损失都按幂律分布：

$$
\lambda_i\asymp i^{-\beta},\qquad
a_i\asymp i^{-1-s\beta}.
$$

对尾部求和就得到 $$\delta_M\asymp M^{-s\beta}$$。要看时间的影响，只需要问训练到现在，哪些方向已经来得及变化。分界大约在 $$\lambda_i t\approx 1$$，也就是 $$i\asymp t^{1/\beta}$$。分界之后的方向还没怎么动，所以无限模型中剩余的损失至少有 $$t^{-s}$$ 这么多。分界之前的方向也至多贡献同一量级。把和式与积分比较，再把方向编号按 $$t^{1/\beta}$$ 缩放，权重和积分测度合起来给出 $$t^{-s}$$，指数衰减则让缩放后的小编号端可积。

于是 $$e_\infty(t)\asymp (1+t)^{-s}$$。有限模型的总损失至少等于截断损失，也至少等于无限模型的损失，同时至多等于两者之和。因此

$$
E_M(t)\asymp M^{-s\beta}+(1+t)^{-s}.
$$

两项大约在 $$t\asymp M^\beta$$ 时相当，也就是学到最后一个保留方向所需的时间。固定 $$M$$ 后继续训练，$$e_M(t)$$ 最终按指数衰减，只剩截断损失。如果步长固定，每步成本与 $$M$$ 成正比，那么 $$C\asymp Mt$$。平衡两项得到 $$M\asymp C^{1/(1+\beta)}$$，此时无噪声模型的损失量级为 $$C^{-s\beta/(1+\beta)}$$。

## 从 GD 到 SGD，只差一个方差

把批梯度写成平均梯度加上噪声 $$\xi$$。沿第 $$i$$ 个方向写出更新，再平方取期望：

$$
\begin{aligned}
z_{i,k+1}&=(1-\eta_k\lambda_i)z_{i,k}-\eta_k\xi_{i,k},\\
v_{i,k+1}&=(1-\eta_k\lambda_i)^2v_{i,k}+\eta_k^2q_{i,k},\\
v_{i,k}&=\mathbb E[z_{i,k}^2],\qquad q_{i,k}=\mathbb E[\xi_{i,k}^2].
\end{aligned}
$$

给定当前参数，批梯度是无偏的，所以平方后的交叉项为零。递推的第一项已经知道了，第二项只差当前的梯度噪声方差。光看 Hessian 算不出这个量。举一个没有标签噪声的一维例子，单样本梯度为 $$g=\phi^2 x$$。无论 $$\phi$$ 等概率取 $$\pm1$$ 还是服从标准正态分布，平均梯度都是 $$x$$。前者的梯度方差是零，后者却是 $$2x^2$$。

## 找一个能算出噪声的二次型

平方损失下的线性回归刚好合适。取相互独立的零均值高斯特征，第 $$i$$ 个特征的方差是 $$\lambda_i$$。标签由完整的线性模型加上独立的零均值噪声生成，标签噪声的方差为 $$\sigma^2$$。学习器从零初始化，只训练前 $$M$$ 个系数，每一步独立抽取一批新样本。下面用 $$\phi_M$$ 和 $$x_M$$ 表示保留的坐标，用 $$\epsilon_M$$ 表示标签噪声和被截掉的特征合成的残差。

$$
y=\phi^\top\theta^\star+\epsilon,\qquad
\hat y-y=\phi_M^\top x_M-\epsilon_M,\qquad
\mathbb E[\epsilon_M^2]=\sigma^2+2\delta_M.
$$

被截掉的特征与保留的特征独立。所以对 $$\tfrac12(\hat y-y)^2$$ 取期望，就得到之前的二次型，再加上截断损失 $$\delta_M$$ 和不可约的标签损失 $$\sigma^2/2$$。沿第 $$i$$ 个方向，单样本梯度为 $$g_i=(\phi_M^\top x_M-\epsilon_M)\phi_i$$，其均值为 $$\lambda_i z_i$$。算方差时要用到四阶矩。利用 $$\mathbb E[\phi_i^4]=3\lambda_i^2$$ 以及各坐标的独立性，得到

$$
q_{i,k}
=\frac{1}{B_k}
\left[\lambda_i(2\bar E_k+\sigma^2)+\lambda_i^2 v_{i,k}\right],
\qquad
\bar E_k=\delta_M+\tfrac12\sum_{i\le M}\lambda_i v_{i,k}.
$$

对独立样本取平均，方差就除以 $$B_k$$。式子里的 $$2\bar E_k$$ 也解释了为什么标签完全准确时，SGD 仍然可以有噪声。只要预测还有误差，抽到不同样本就可能得到不同的梯度。现在递推式闭合了，右边每一项都能用当前的二阶矩和模型参数算出来。

## 从递推到遗忘核

每次更新在梯度流的时钟上走过 $$\eta_k$$，所以 $$t_k=\sum_{j<k}\eta_j$$，其中 $$j$$ 遍历此前的更新步。一步注入的噪声在二阶矩里的量级由 $$\eta_k^2/B_k$$ 决定。换成单位时间的注入速率，就要除以这一步走过的时间 $$\eta_k$$，得到 $$\eta_k/B_k$$。在连续扩散模型下，二阶矩满足

$$
\frac{dv_i}{dt}
=-2\lambda_i v_i
+\gamma(t)\lambda_i\bigl(2\bar E(t)+\sigma^2\bigr)
+\gamma(t)\lambda_i^2v_i.
$$

这里 $$\bar E(t)=\delta_M+\tfrac12\sum_{i\le M}\lambda_i v_i(t)$$。这个 ODE 保留了完整的高斯梯度方差，用连续漂移来代替离散 GD。从原递推直接算差商，还会多出确定性漂移的有限步长修正 $$\eta_k\lambda_i^2v_{i,k}$$。

这是一阶线性方程。第一项让已有误差衰减，其余两项通过梯度噪声注入新的误差。用积分因子求解，时刻 $$r$$ 注入第 $$i$$ 个方向的误差，到时刻 $$t$$ 会乘上 $$e^{-2\lambda_i(t-r)}$$。又因为 $$0\le\lambda_i v_i(t)\le 2\bar E(t)$$，完整的注入项夹在 $$\gamma(t)\lambda_i(2\bar E(t)+\sigma^2)$$ 和 $$\gamma(t)\lambda_i(4\bar E(t)+\sigma^2)$$ 之间。把解乘上 $$\lambda_i/2$$，再对可训练方向求和，就得到

$$
\begin{aligned}
\bar E(t)&\asymp \delta_M+e_M(t)\\
&\quad+\int_0^t K_M(t-r)\gamma(r)
       [\bar E(r)+\sigma^2]\,dr,\\
K_M(u)&=\sum_{i\le M}\lambda_i^2e^{-2\lambda_i u}.
\end{aligned}
$$

第一个 $$\lambda_i$$ 来自注入的梯度噪声，第二个来自把参数误差的平方换算成损失。再乘上指数衰减，就是这个方向对遗忘核的贡献。积分只涉及过去的时刻，这就是一个 Volterra 型的积分关系。

## Functional Scaling Law

前面算信号的和式又出现了，这回每个方向的权重是 $$\lambda_i^2\asymp i^{-2\beta}$$。把编号按 $$u^{1/\beta}$$ 缩放，得到 $$K_\infty(u)\asymp (1+u)^{-(2-1/\beta)}$$。有限模型的核在时间达到 $$M^\beta$$ 这一量级之前也遵循这个幂律，之后最终转为指数衰减。

积分里还有一层反馈：过去的噪声增加了 $$\bar E(r)$$，这些误差又会产生新的噪声。[Li 等人在 *Functional Scaling Laws in Kernel Regression*](https://arxiv.org/html/2509.19189v4#S4.SS1) 中用核的界和足够小的有效学习率控制了反复反馈的贡献。在论文的谱、四阶矩和模型规模条件下，定理 4.2 给出了保留前若干特征方向的内禀时间 SDE 在困难区间 $$0<s\le 1-1/\beta$$ 内的全时段标度：

$$
\begin{aligned}
\bar E(t)&\asymp M^{-s\beta}+(1+t)^{-s}\\
&\quad+\int_0^t
\frac{\gamma(r)[(1+r)^{-s}+\sigma^2]}
     {(1+t-r)^{2-1/\beta}}\,dr .
\end{aligned}
$$

定理允许比高斯例子更一般的特征分布。这里用无限谱的幂律估计总损失。有限模型的信号和核离开幂律区间之后，这个估计仍成立，靠的是定理的条件。

于是学习率调度有了两种作用。累计步长决定梯度流的时钟走了多远，有效学习率决定沿途什么时候注入多少噪声。对固定二次型做 GD，同一组步长换个顺序，最后的结果一样，因为每个方向上的乘子可以交换。对 SGD，较早注入的噪声有更多时间消退，而调换步长也会改变噪声注入时的预测误差。积分记录的正是这段历史。

## 补充：离散 GD 的步长幂和

做完 $$k$$ 步 GD，沿第 $$i$$ 个方向的精确乘子是 $$\prod_{j<k}(1-\eta_j\lambda_i)$$。当 $$0\le\eta_j\lambda_i<1$$ 时，对这个乘积取对数并展开：

$$
\begin{aligned}
\log\!\left(\prod_{j<k}(1-\eta_j\lambda_i)\right)
&=-\sum_{m\ge1}\frac{\lambda_i^m}{m}T_m,\\
T_m&=\sum_{j<k}\eta_j^m.
\end{aligned}
$$

这里 $$T_1=t_k$$ 就是累计步长，其余幂和描述有限步长带来的修正。两套步长的 $$T_1$$ 相同，GD 的终点也可能不同。只调换同一组步长的顺序，各阶幂和都相同。若步长有界，训练后期满足 $$\lambda_i t_k\approx 1$$ 的慢方向上，$$\eta_j\lambda_i$$ 会很小。因此第一项已经给出了这些方向上的主要衰减。
