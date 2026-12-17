---
title: "从二次型 Hessian 到 Functional Scaling Law"
date: "2026-11-29"
slug: "from-hessian-to-functional-scaling-law"
description: "从极小点处的泰勒展开出发，用前若干个特征方向刻画有限模型，推导确定性的幂律；再选用高斯线性回归，把 SGD 的二阶矩递推变成一个线性 ODE，算出噪声如何随训练注入和消退，并读出 Functional Scaling Law 的形式。"
category: "tech"
tags: ["AI", "scaling-laws", "optimization"]
math: true
published: true
preview_image: "/assets/img/posts/from-hessian-to-functional-scaling-law/functional-scaling-overview.png"
preview_alt: "Functional Scaling Law 上方的三幅小图：(1) Hessian 特征值按幂律衰减，前 M 个方向被训练，其余停在初值；(2) 各方向的指数衰减叠加成幂律学习曲线；(3) 常数与衰减学习率下的期望损失，高出无噪声 GD 的部分标为残留噪声。每幅图与下方公式中对应的项同色。"
---

从最基础的损失函数分析出发，一步一步往下推，能把我们带到 scaling law 的哪一步？我们要做哪些基本假设才能推下去？我们又会在哪里卡住？卡住又说明了什么？

先说整条路线。泰勒展开告诉我们，极小点附近的损失是一个二次型，于是 GD 可以沿 Hessian 的每个特征方向单独求解。模型容量有限，最简单的刻画是：模型只能学有限个特征方向，不妨就是前 $$M$$ 个。再假设谱按幂律衰减，就能一路推出训练时间和模型大小的幂律。

从 GD 换成 SGD 时，我们要算的是损失的期望，还缺梯度噪声的方差：不知道它，二阶矩的递推就无法闭合。于是我们挑一个足够简单、又和 Hessian 二次型分析完全吻合的模型（高斯线性回归），让这个方差可以算出来。递推随之闭合，再用线性 ODE 作连续近似，解出来就是一个带“遗忘核”的积分。最后留下两个更难的数学问题，它们的答案就是论文里最核心的那个式子。

*本文还有一份配套的[英文幻灯片（HTML）]({{ '/files/from-hessian-to-functional-scaling-law-slides-en/' | relative_url }})，沿同样的推导路径展开。*

<figure class="figure-wide">
  <a href="{{ '/assets/img/posts/from-hessian-to-functional-scaling-law/functional-scaling-overview.svg' | relative_url }}" title="打开矢量图"><img src="{{ '/assets/img/posts/from-hessian-to-functional-scaling-law/functional-scaling-overview.png' | relative_url }}" alt="Functional Scaling Law 上方的三幅小图：(1) Hessian 特征值按幂律衰减，前 M 个方向被训练，其余停在初值；(2) 各方向的指数衰减叠加成幂律学习曲线；(3) 常数与衰减学习率下的期望损失，高出无噪声 GD 的部分标为残留噪声。每幅图与下方公式中对应的项同色。" width="2160" height="1116" loading="lazy"></a>
  <figcaption><strong>图 1.</strong> 用一张图概括本文的路线。(1) 有限模型只学 Hessian 的前 \(M\) 个方向，没被训练的尾部留下容量下限 \(M^{-s\beta}\)（第 3–4 节）。(2) 每个方向指数衰减，幂律谱让它们的和变成幂律 \((1+t)^{-s}\)（第 4 节）。(3) 在 SGD 下，时刻 \(r\) 注入的噪声经遗忘核逐渐消退，所以 \(t\) 时刻的损失取决于整个学习率调度 \(\gamma(\cdot)\)：末段衰减 \(\gamma\) 能去掉常数学习率一直保留的噪声（第 5–10 节）。式 (50) 的每一项与对应小图同色。曲线是示意图，取 \(\beta=2\)、\(s=1/2\)；第 3 幅图是对式 (50) 后两项的数值计算。</figcaption>
</figure>

### 符号表

GD 指梯度下降，SGD 指随机梯度下降，ODE 指常微分方程。这张表只是备查；正文里每个符号会在用到时再解释。

| 符号 | 含义 |
| --- | --- |
| $$L,\theta,\theta^\star,x,\dot x$$ | 总体损失、参数向量、最优参数，偏差 $$x=\theta-\theta^\star$$，以及其时间导数 $$\dot x=dx/dt$$。 |
| $$H,Q,\Lambda,u_i,\lambda_i,z_i$$ | Hessian 及其特征分解 $$H=Q\Lambda Q^\top$$。$$Q$$ 的第 $$i$$ 列是单位特征向量 $$u_i$$，特征值 $$\lambda_i>0$$ 按降序排列，偏差坐标 $$z_i=u_i^\top x$$。 |
| $$k,\eta_k,\eta_{\max},T_m,t$$ | 更新步编号、步长、最大步长、步长的 $$m$$ 次幂和 $$T_m=\sum_{j<k}\eta_j^m$$，以及内禀时间 $$t=T_1$$。 |
| $$M,a_i,\delta_M,e_M,E_M$$ | 可训练的方向数、第 $$i$$ 个方向的初始损失、截断损失、可训练方向上剩余的损失，以及总超额损失 $$E_M=e_M+\delta_M$$。下标 $$\infty$$ 表示保留全部方向。 |
| $$\beta,s,C,w$$ | 谱衰减指数（$$\beta>1$$）、正的时间标度指数、计算量，以及用来代替方向编号的连续变量。$$\asymp$$ 表示上下相差至多常数倍。 |
| $$\xi_k,q_{i,k},v_{i,k},\bar E$$ | 批梯度噪声、它在方向 $$i$$ 上的均方、$$z_{i,k}$$ 的二阶矩，以及 SGD 下超额损失的期望。连续时间下记作 $$v_i(t)$$ 和 $$\bar E(t)$$。 |
| $$\phi,y,\hat y,\epsilon,\sigma^2,\epsilon_M,b_i$$ | 特征向量、标签、预测值、标签噪声及其方差、标签噪声与被截掉的特征合成的残差，以及残差中与第 $$i$$ 个特征独立的部分。 |
| $$\phi_M,x_M,\bar g_k,B_k,\gamma$$ | 保留的特征、保留的偏差坐标、第 $$k$$ 步的批平均梯度、批大小，以及有效学习率 $$\gamma=\eta/B$$。 |
| $$S_i,r,u,K_M$$ | 二阶矩 ODE 的噪声注入项、噪声注入的时刻、注入后经过的时间，以及遗忘核。 |
| $$\gamma_{\max},D,\mathcal T,\mathcal T_M,b,c,\Gamma$$ | 有效学习率的上界、训练用到的新样本总数、分别以幂律核 $$K$$ 和 $$K_M$$ 为核的积分算子、确定性损失加标签噪声方差、幂律估计里的正常数与 Gamma 函数。 |
| $$N,\rho,q,C_K$$ | 噪声造成的损失 $$N=\bar E-E_M$$、余项的压缩常数、相邻两轮噪声之比，以及 $$K$$ 的自卷积常数（第 9 节）。不要与第 4 节的积分变量 $$\rho,q$$ 或噪声均方 $$q_{i,k}$$ 混淆。 |
| $$L_k,T_k,L_0,A_j,B_j,a_j$$ | 第 $$k$$ 步后的拟合损失、第 $$k$$ 步后的内禀时间，以及离散化公式里的常数（第 10 节）。 |

## 1. 从泰勒展开得到二次型

在光滑损失的局部极小点 $$\theta^\star$$，梯度为零，泰勒展开的一阶项消失。记 $$x=\theta-\theta^\star$$ 为当前参数离极小点的偏差，$$H=\nabla^2L(\theta^\star)$$ 为极小点处的 Hessian，有

$$
L(\theta^\star+x)-L(\theta^\star)
=\tfrac12 x^\top Hx+o(\lVert x\rVert^2).
\tag{1}
$$

这就是我们先研究二次型的理由：近似到二阶，损失就是式 (1) 右边这一项。下面固定 Hessian，把这个二次型本身当作研究对象。Hessian 在极小点半正定；我们只讨论正特征值方向，零特征值方向不贡献二次型损失。这一步只提供局部动机，并不说明真实网络在整个训练过程中都有固定的 Hessian。

## 2. 沿每个方向求解下降过程

二次型 $$\tfrac12x^\top Hx$$ 的梯度是 $$Hx$$。下面用 $$\dot x(t)=dx(t)/dt$$ 表示偏差对“时间” $$t$$ 的导数（这个时间到底是什么，下一小节再说）。梯度流就是

$$
\dot x(t)=\frac{dx(t)}{dt}=-Hx(t).
\tag{2}
$$

$$H$$ 是对称矩阵，可以正交对角化：$$H=Q\Lambda Q^\top$$，其中 $$Q^\top Q=I$$，$$\Lambda=\operatorname{diag}(\lambda_1,\lambda_2,\ldots)$$。$$Q$$ 的每一列是一个特征向量，我们换到特征坐标 $$z=Q^\top x$$，也就是把 $$x$$ 分解到每个特征方向上。对式 (2) 两边左乘 $$Q^\top$$：

$$
\frac{dz}{dt}=-Q^\top Q\Lambda Q^\top x=-\Lambda z .
\tag{3}
$$

$$\Lambda$$ 是对角矩阵，所以各个方向从此互不干扰，每个方向都只是一个一维线性 ODE。这里 $$z_i=u_i^\top x$$ 是第 $$i$$ 个方向上的偏差，$$\lambda_i$$ 是这个方向的曲率：

$$
\frac{dz_i}{dt}=-\lambda_i z_i,\qquad
z_i(t)=z_i(0)e^{-\lambda_i t}.
\tag{4}
$$

损失在特征坐标下也拆成各方向之和，$$\tfrac12x^\top Hx=\tfrac12\sum_i\lambda_i z_i^2$$。于是第 $$i$$ 个方向对损失的贡献是

$$
\tfrac12\lambda_i z_i(t)^2=a_i e^{-2\lambda_i t},\qquad
a_i=\tfrac12\lambda_i z_i(0)^2 .
\tag{5}
$$

这里 $$a_i$$ 就是第 $$i$$ 个方向一开始（$$t=0$$）贡献的损失，之后它按 $$e^{-2\lambda_i t}$$ 衰减。曲率越大，学得越快；一个平坦的方向大约需要 $$1/\lambda_i$$ 的时间才会明显变化。

### 连续时间 $$t$$ 是什么？

真实的 GD 是离散的，第 $$k$$ 步的步长记作 $$\eta_k$$（可以随 $$k$$ 变化）。把更新 $$x_{k+1}=x_k-\eta_kHx_k$$ 投影到 $$u_i$$ 上，用 $$Hu_i=\lambda_iu_i$$，得到

$$
z_{i,k+1}=(1-\eta_k\lambda_i)z_{i,k},\qquad
z_{i,k}=z_{i,0}\prod_{j=0}^{k-1}(1-\eta_j\lambda_i).
\tag{6}
$$

这里是乘积，而不是指数。为了和连续情形比较，假设 $$0\le\eta_k\le\eta_{\max}$$ 且 $$\eta_{\max}\lambda_1<1$$（保证每个因子都在 $$(0,1]$$ 内）。把乘积写成对数之和的指数，再用 $$\log(1-y)=-y-\tfrac{y^2}{2}-\tfrac{y^3}{3}-\cdots$$ 逐项展开：

$$
\begin{aligned}
z_{i,k}
&=z_{i,0}\exp\Bigl(\sum_{j=0}^{k-1}\log(1-\eta_j\lambda_i)\Bigr)\\
&=z_{i,0}\exp\Bigl(-\lambda_iT_1-\frac{\lambda_i^2}{2}T_2-\frac{\lambda_i^3}{3}T_3-\cdots\Bigr),\\
T_m&=\sum_{j=0}^{k-1}\eta_j^m .
\end{aligned}
\tag{7}
$$

连续梯度流（式 (4)）只保留第一项，所以上一节的 $$t$$ 就是累计步长 $$T_1=\sum_j\eta_j$$，称为内禀时间。$$T_2,T_3,\ldots$$ 不是新的时间变量，而是有限步长带来的逐阶修正。只看 $$T_1$$ 确实会丢掉信息。比如取 $$\lambda_i=1$$，步长序列 $$0.1,0.1,0.1,0.1$$ 和 $$0.01,0.01,0.19,0.19$$ 的 $$T_1$$ 都是 $$0.4$$，但

$$
0.9^4=0.6561,\qquad 0.99^2\times0.81^2=0.64304361 .
\tag{8}
$$

两者的差别来自 $$T_2=0.04$$ 与 $$T_2=0.0724$$，以及更高阶的项。

那为什么后面可以只用 $$T_1$$？比较式 (7) 中第 $$m$$ 项和第一项。因为 $$T_m\le\eta_{\max}^{m-1}T_1$$，

$$
\frac{\lambda_i^mT_m/m}{\lambda_iT_1}\le\frac{(\lambda_i\eta_{\max})^{m-1}}{m}.
\tag{9}
$$

下一节会看到，训练后期剩下的损失主要来自 $$\lambda_i\asymp 1/T_1$$ 附近的慢方向。在这些方向上，式 (9) 的比值至多是 $$(\eta_{\max}/T_1)^{m-1}/m$$，随训练趋于零。至于曲率大的快方向，由 $$1-y\le e^{-y}$$ 可知离散 GD 的乘积总不大于 $$e^{-\lambda_iT_1}$$，它们只会比梯度流学得更快，早已不贡献损失。所以忽略高阶项，并不是因为我们先验地假定学习率足够小，而是因为决定长期行为的方向，曲率本身就越来越小。

## 3. 用有限个方向刻画模型容量

前面的 Hessian 到底是多少维？参数有多少维，它就有多少维。可是如果我们想研究模型大小 $$M$$ 的影响，又该怎样刻画“模型大小”？

不难想象，$$M$$ 应该控制这个矩阵的某种“大小”。模型容量有限，最直接的刻画就是：它只能学习有限个特征方向。这里选最简单的版本：它能学习前 $$M$$ 个，也就是曲率最大、最容易学的那些方向。这是一个嵌套的特征截断假设，不是从参数个数推出的结论。

具体地，设不同大小的模型共用一组排好序的特征方向，也共用一个起点。大小为 $$M$$ 的模型只能调整前 $$M$$ 个坐标，其余坐标停在初始值。在特征坐标中，它真正训练的是 Hessian 左上角的 $$M\times M$$ 块，即 $$\operatorname{diag}(\lambda_1,\ldots,\lambda_M)$$。前 $$M$$ 个方向的损失按第 2 节下降，后面的方向一直留在原处：

$$
E_M(t)=e_M(t)+\delta_M,\qquad
e_M(t)=\sum_{i\le M}a_i e^{-2\lambda_i t},\qquad
\delta_M=\sum_{i>M}a_i.
\tag{10}
$$

$$E_M$$ 是总的超额损失，也就是比最优参数处多出来的损失。它分成两块：$$e_M(t)$$ 是容量为 $$M$$ 的模型在时刻 $$t$$ 仍然没有学掉的部分，会随训练指数衰减；$$\delta_M$$ 则是容量限制带来的误差，因为第 $$M$$ 个之后的方向我们根本没训练，它们的初始损失 $$a_i$$ 原封不动地留了下来。

## 4. 推出模型大小和训练时间的幂律

为了讨论随 $$M$$ 增长的规律，我们把这些有限模型放进同一个可数的特征序列中，并进一步假设曲率和初始损失都按幂律衰减：

$$
\lambda_i\asymp i^{-\beta},\qquad
a_i\asymp i^{-1-s\beta}.
\tag{11}
$$

这里 $$\beta>1$$、$$s>0$$。谱描述各方向学得有多快，$$a_i$$ 描述初始误差分布在哪些方向。两条幂律都是额外假设，不能只由泰勒展开得到。

为什么 $$a_i$$ 的指数要写成 $$-1-s\beta$$？总初始损失 $$\sum_ia_i$$ 必须收敛，而 $$\sum_i i^{-\alpha}$$ 收敛要求 $$\alpha>1$$，所以指数一定是“$$-1-$$ 某个正数”。把这个正数写成 $$s\beta$$，只是为了让后面算出来的时间衰减指数刚好是 $$-s$$，免得公式里到处是 $$s/\beta$$。无穷维下我们只要求加权误差 $$\sum_i\lambda_i z_i(0)^2$$ 有限，未必要求参数序列本身平方可和。

### 训练时间：第 2 节的和式

先让模型保留全部方向，计算 $$e_\infty(t)=\sum_i a_ie^{-2\lambda_i t}$$。设 $$\lambda_i=c\,i^{-\beta}$$（$$c>0$$ 是常数），并用一个连续变量 $$w$$ 代替离散的方向编号 $$i$$，把和式换成积分：

$$
e_\infty(t)\asymp\int_1^\infty w^{-1-s\beta}e^{-2ctw^{-\beta}}\,dw .
\tag{12}
$$

这里 $$w$$ 的角色，就是原来求和号里的下标 $$i$$。

先凭直觉看指数项 $$e^{-2ctw^{-\beta}}$$，它像一个开关：

- 当 $$tw^{-\beta}\gg1$$，即 $$w\ll t^{1/\beta}$$（曲率大的快方向），指数项接近 $$0$$，这些方向已经学完了。
- 当 $$tw^{-\beta}\ll1$$，即 $$w\gg t^{1/\beta}$$（曲率小的慢方向），指数项接近 $$1$$，这些方向基本没动。

分界点因此在 $$w\asymp t^{1/\beta}$$。只积分没学完的尾巴，就能猜出量级：

$$
\int_{t^{1/\beta}}^\infty w^{-1-s\beta}\,dw
=\Bigl[\frac{w^{-s\beta}}{-s\beta}\Bigr]_{t^{1/\beta}}^{\infty}
=\frac{t^{-s}}{s\beta}.
\tag{13}
$$

要确认分界点之前的方向加起来也不改变量级，需要老老实实做换元。目标是把指数里的 $$t$$ 消掉：令 $$w=t^{1/\beta}p$$。三个部分分别变成

- 微分：$$dw=t^{1/\beta}\,dp$$；
- 幂函数项：$$w^{-1-s\beta}=t^{-1/\beta-s}\,p^{-1-s\beta}$$；
- 指数项：$$tw^{-\beta}=t\cdot t^{-1}p^{-\beta}=p^{-\beta}$$。

把前两项的 $$t$$ 乘起来，$$t^{-1/\beta-s}\cdot t^{1/\beta}=t^{-s}$$，所以 $$t$$ 全部被提到了积分号外面：

$$
e_\infty(t)\asymp t^{-s}\int_{t^{-1/\beta}}^\infty p^{-1-s\beta}e^{-2cp^{-\beta}}\,dp .
\tag{14}
$$

当 $$t\to\infty$$ 时，下限 $$t^{-1/\beta}$$ 趋于零。再令 $$q=p^{-\beta}$$（即 $$p=q^{-1/\beta}$$，$$dp=-\tfrac1\beta q^{-1/\beta-1}dq$$；$$p$$ 从 $$0$$ 到 $$\infty$$ 对应 $$q$$ 从 $$\infty$$ 到 $$0$$，交换上下限刚好抵消负号）：

$$
\begin{aligned}
\int_0^\infty p^{-1-s\beta}e^{-2cp^{-\beta}}\,dp
&=\frac1\beta\int_0^\infty (q^{-1/\beta})^{-1-s\beta}e^{-2cq}\,q^{-1/\beta-1}\,dq\\
&=\frac1\beta\int_0^\infty q^{s-1}e^{-2cq}\,dq .
\end{aligned}
\tag{15}
$$

第二个等号里，$$q$$ 的指数是 $$(1/\beta+s)+(-1/\beta-1)=s-1$$。最后令 $$\rho=2cq$$，凑出 Gamma 函数 $$\Gamma(s)=\int_0^\infty \rho^{s-1}e^{-\rho}d\rho$$：

$$
\frac1\beta\int_0^\infty q^{s-1}e^{-2cq}\,dq
=\frac{\Gamma(s)}{\beta(2c)^s}<\infty .
\tag{16}
$$

这是一个与 $$t$$ 无关的有限正常数，所以大时间下严格有 $$e_\infty(t)\asymp t^{-s}$$。再考虑 $$t$$ 较小时损失有界，就写成 $$e_\infty(t)\asymp(1+t)^{-s}$$。（严格地说，还要控制和式与积分之差。被积函数先增后减，差值至多是峰值的常数倍，峰值量级为 $$t^{-s-1/\beta}$$，比主项低一阶。）

### 模型大小：第 3 节的截断

此时 $$M$$ 就是一个截断，截掉的尾和同样直接积出来：

$$
\delta_M=\sum_{i>M}a_i\asymp\int_M^\infty w^{-1-s\beta}\,dw=\frac{M^{-s\beta}}{s\beta}.
\tag{17}
$$

### 合起来

先凭直觉想一想。容量 $$M$$ 越大，被截掉的部分越少，截断损失 $$\delta_M$$ 就越趋向于 $$0$$。同时，有限模型只在前 $$M$$ 个方向上计入还没学掉的损失，比在全部方向上计入要少，所以 $$e_M(t)\le e_\infty(t)$$（每一项都非负）。

另一方面，把无限模型的和式拆成两段：$$e_\infty(t)=\sum_{i\le M}a_ie^{-2\lambda_it}+\sum_{i>M}a_ie^{-2\lambda_it}$$。第二段对应的方向，有限模型根本不学，损失不随时间改变；而无限模型虽然在学，但因为 $$e^{-2\lambda_it}\le1$$，它们的损失至多也只是初始值，也就是第二段不超过 $$\sum_{i>M}a_i=\delta_M$$。所以 $$e_\infty(t)\le e_M(t)+\delta_M=E_M(t)$$。同时显然有 $$\delta_M\le E_M$$，因为 $$\delta_M$$ 本来就是组成 $$E_M$$ 的一部分。合并起来：

$$
\max(\delta_M,e_\infty)\le E_M\le\delta_M+e_\infty,\qquad
E_M(t)\asymp M^{-s\beta}+(1+t)^{-s}.
\tag{18}
$$

（第二个式子成立，是因为 $$\max$$ 与和至多差两倍。）两项大约在 $$t\asymp M^\beta$$ 时相当，这正是学到最后一个保留方向所需的时间。固定 $$M$$ 继续训练，$$e_M(t)$$ 最终按指数衰减，只剩截断损失。

如果步长固定，每步的成本与 $$M$$ 成正比，那么计算量 $$C\asymp Mt$$，也就是 $$t\asymp C/M$$。在给定 $$C$$ 下平衡式 (18) 的两项：

$$
M^{-s\beta}\asymp\Bigl(\frac CM\Bigr)^{-s}
\;\Longrightarrow\;
M\asymp C^{1/(1+\beta)},\quad
t\asymp C^{\beta/(1+\beta)},\quad
E\asymp C^{-s\beta/(1+\beta)} .
\tag{19}
$$

这就是这个无噪声模型里的计算最优 scaling law。

## 5. 从 GD 到 SGD：缺的是噪声的方差

之前的推导都只能算 GD，没有考虑随机噪声。SGD 每步用一批样本估计梯度。记第 $$k$$ 步的批平均梯度为 $$\bar g_k$$，把它拆成“总体梯度加上波动”：

$$
\bar g_k=Hx_k+\xi_k,\qquad
\mathbb E[\xi_k\mid\theta_k]=0 .
\tag{20}
$$

$$\xi_k$$ 是这一步抽样带来的噪声，条件无偏的意思是：给定当前参数 $$\theta_k$$，平均来看抽样不会往任何方向偏。更新 $$x_{k+1}=x_k-\eta_k\bar g_k$$ 投影到第 $$i$$ 个特征方向（记 $$\xi_{i,k}=u_i^\top\xi_k$$），就是第 2 节式 (6) 多出一个噪声项：

$$
z_{i,k+1}=(1-\eta_k\lambda_i)z_{i,k}-\eta_k\xi_{i,k}.
\tag{21}
$$

损失里出现的是坐标的平方，$$E=\tfrac12\sum\lambda_iz_i^2+\cdots$$，而 $$z_{i,k}$$ 现在是随机变量，所以要追踪的是它的二阶矩 $$v_{i,k}=\mathbb E[z_{i,k}^2]$$。先对式 (21) 两边平方：

$$
z_{i,k+1}^2=(1-\eta_k\lambda_i)^2z_{i,k}^2
-2\eta_k(1-\eta_k\lambda_i)z_{i,k}\xi_{i,k}
+\eta_k^2\xi_{i,k}^2 .
\tag{22}
$$

再取期望。中间的交叉项会消失：先固定 $$\theta_k$$，此时 $$z_{i,k}$$ 是确定的，可以提到内层期望之外，而 $$\mathbb E[\xi_{i,k}\mid\theta_k]=0$$，所以 $$\mathbb E[z_{i,k}\xi_{i,k}]=\mathbb E\bigl[z_{i,k}\,\mathbb E[\xi_{i,k}\mid\theta_k]\bigr]=0$$。记 $$q_{i,k}=\mathbb E[\xi_{i,k}^2]$$ 为噪声在这个方向上的均方，得到

$$
v_{i,k+1}=(1-\eta_k\lambda_i)^2v_{i,k}+\eta_k^2q_{i,k}.
\tag{23}
$$

式 (23) 的含义很直观：旧的二阶矩按 GD 的乘子 $$(1-\eta_k\lambda_i)^2$$ 衰减，同时每一步又被注入了 $$\eta_k^2q_{i,k}$$ 这么多噪声。

现在问题来了：我们还无法从现有的假设推出 $$q_{i,k}$$ 是什么。Hessian 只给出平均梯度，不给出梯度的方差。举一个没有标签噪声的一维例子，单样本梯度为 $$g=\phi^2x$$（这里 $$\phi$$ 是随机抽到的特征）：

| 特征 $$\phi$$ 的分布 | $$\mathbb E[\phi^2]$$（Hessian） | 平均梯度 | $$\mathbb E[\phi^4]$$ | 梯度方差 $$\operatorname{Var}(g)$$ |
| --- | --- | --- | --- | --- |
| 等概率取 $$\pm1$$ | $$1$$ | $$x$$ | $$1$$ | $$0$$ |
| 标准正态分布 | $$1$$ | $$x$$ | $$3$$ | $$2x^2$$ |

两种分布有一样的 Hessian 和一样的平均梯度，梯度方差却完全不同：方差牵涉梯度的平方，也就是特征的四阶矩，而 Hessian 只含二阶矩。

如果 $$q_{i,k}$$ 是常数，式 (23) 当然很容易解。但真实训练中的梯度噪声依赖于当前参数，会随训练不断变化。我们希望找到一种结构，使得

$$
q_{i,k}=f_i(v_{1,k},v_{2,k},\ldots,v_{M,k}),
\tag{24}
$$

也就是噪声只依赖于二阶矩本身，这样式 (23) 就变成一个封闭的系统。所以我们必须主动引入一个精心挑选的结构，让它带来新的信息。它最好满足三点：平均损失本身就是二次型，和前面的 Hessian 分析完全吻合；梯度噪声可以显式算出，而且只依赖于二阶矩；算起来足够简单。

## 6. 用高斯线性回归算出缺的方差

平方损失下的线性回归刚好合适。模型设定如下：

- 特征 $$\phi=(\phi_1,\phi_2,\ldots)$$ 的各个分量相互独立，且 $$\phi_i\sim\mathcal N(0,\lambda_i)$$。于是特征协方差 $$\mathbb E[\phi\phi^\top]=\operatorname{diag}(\lambda_1,\lambda_2,\ldots)$$ 恰好就是对角的 Hessian。
- 标签由完整的线性模型加上独立的零均值噪声生成：$$y=\phi^\top\theta^\star+\epsilon$$，噪声方差 $$\mathbb E[\epsilon^2]=\sigma^2$$。
- 学习器从零初始化，所以 $$z_i(0)=-\theta_i^\star$$。它只训练前 $$M$$ 个系数，每一步独立抽取一批新样本。

用 $$\phi_M,x_M$$ 表示保留的特征和偏差坐标（前 $$M$$ 个分量）。被截掉的方向上参数恒为零，它们造成的预测误差可以和标签噪声合并成一个残差 $$\epsilon_M$$：

$$
\hat y-y=\phi_M^\top\theta_M-\phi^\top\theta^\star-\epsilon=\phi_M^\top x_M-\epsilon_M,
\qquad
\epsilon_M=\epsilon+\sum_{i>M}\theta_i^\star\phi_i .
\tag{25}
$$

这里 $$\hat y$$ 是模型预测。所有分量独立且均值为零，所以 $$\epsilon_M$$ 的方差可以直接写出（回忆 $$a_i=\tfrac12\lambda_i(\theta_i^\star)^2$$，所以 $$\sum_{i>M}\lambda_i(\theta_i^\star)^2=2\delta_M$$）：

$$
\mathbb E[\epsilon_M^2]=\sigma^2+\sum_{i>M}\lambda_i(\theta_i^\star)^2=\sigma^2+2\delta_M.
\tag{26}
$$

实际的一遍式 SGD 算法是：

1. 固定特征谱、完整目标、标签噪声分布、保留方向数 $$M$$、步长和批大小。前 $$M$$ 个系数从零初始化，其余系数始终固定为零。
2. 第 $$k$$ 步独立抽取 $$B_k$$ 个新的特征—标签对。
3. 对这些样本的半平方误差求梯度，只保留前 $$M$$ 个坐标，再取批平均 $$\bar g_k$$；更新 $$\theta_{M,k+1}=\theta_{M,k}-\eta_k\bar g_k$$。
4. 重复抽取新样本并更新。以总体损失减去 $$\sigma^2/2$$ 作为超额损失，再对训练随机性取期望，得到 $$\bar E_k$$。GD 则在第 3 步直接使用总体梯度。

### 平均损失：仍然是那个二次型

被截掉的特征与保留的特征独立。固定当前参数 $$x$$，对一个新样本的残差平方取期望：

$$
\begin{aligned}
L(\theta)&=\tfrac12\mathbb E\bigl[(\phi_M^\top x_M-\epsilon_M)^2\mid x\bigr]\\
&=\tfrac12\sum_{i\le M}\lambda_i z_i^2+\delta_M+\tfrac12\sigma^2.
\end{aligned}
\tag{27}
$$

平均损失正好是前面一直在研究的二次型 $$\tfrac12\sum\lambda_iz_i^2$$，再加上两个常数 $$\delta_M$$ 与 $$\sigma^2/2$$，而且没有泰勒余项。所以式 (27) 减去不可约的 $$\sigma^2/2$$，就是第 3 节的超额损失 $$E_M$$：高斯线性回归和前面的 Hessian 分析完全吻合。

### 梯度噪声的方差

但现在我们还知道了抽到不同样本时梯度会怎么变。沿第 $$i$$ 个方向，单样本梯度是预测误差乘以特征：$$g_i=(\phi_M^\top x_M-\epsilon_M)\phi_i$$。直接对它平方求期望会很乱，更干净的做法是把残差里含有 $$\phi_i$$ 的那一项单独拎出来：

$$
g_i=z_i\phi_i^2+b_i\phi_i,\qquad
b_i=\sum_{\substack{j\le M\\j\ne i}}z_j\phi_j-\epsilon_M .
\tag{28}
$$

$$b_i$$ 是残差中与 $$\phi_i$$ 无关的那一部分。给定当前参数，它的均值是零，并且与 $$\phi_i$$ 独立。这有两个后果。第一，$$\mathbb E[g_i\mid x]=z_i\mathbb E[\phi_i^2]=\lambda_iz_i$$，正是二次型的梯度，所以我们没有改变平均行为。第二，在方差里，两项的协方差是 $$z_i\,\mathbb E[\phi_i^3]\,\mathbb E[b_i]=0$$，所以方差就是两项的方差相加：

- 第一项：高斯四阶矩 $$\mathbb E[\phi_i^4]=3\lambda_i^2$$ 给出 $$\operatorname{Var}(\phi_i^2)=3\lambda_i^2-\lambda_i^2=2\lambda_i^2$$，所以贡献 $$2\lambda_i^2z_i^2$$。
- 第二项：$$\mathbb E[\phi_i^2b_i^2]=\mathbb E[\phi_i^2]\,\mathbb E[b_i^2\mid x]=\lambda_i\bigl(\sum_{j\le M,\,j\ne i}\lambda_jz_j^2+2\delta_M+\sigma^2\bigr)$$。

把 $$2\lambda_i^2z_i^2$$ 拆成 $$\lambda_i^2z_i^2+\lambda_i(\lambda_iz_i^2)$$，后一半正好补上求和号里缺的 $$j=i$$ 那一项：

$$
\begin{aligned}
\operatorname{Var}(g_i\mid x)
&=2\lambda_i^2z_i^2
 +\lambda_i\Bigl(\sum_{\substack{j\le M\\j\ne i}}\lambda_j z_j^2+2\delta_M+\sigma^2\Bigr)\\
&=\lambda_i\Bigl(\sum_{j\le M}\lambda_j z_j^2+2\delta_M+\sigma^2\Bigr)+\lambda_i^2z_i^2\\
&=2\lambda_i L(\theta)+\lambda_i^2 z_i^2 .
\end{aligned}
\tag{29}
$$

最后一步用了式 (27)：括号里恰好是 $$2L(\theta)$$。

对 $$B_k$$ 个独立样本取平均，方差除以批大小。再对迭代历史取期望，并把总损失写成超额损失加标签噪声，$$2\mathbb E[L(\theta_k)]=2\bar E_k+\sigma^2$$，就得到噪声的均方：

$$
q_{i,k}
=\frac{1}{B_k}
\Bigl[\lambda_i(2\bar E_k+\sigma^2)+\lambda_i^2 v_{i,k}\Bigr],
\qquad
\bar E_k=\delta_M+\tfrac12\sum_{i\le M}\lambda_i v_{i,k}.
\tag{30}
$$

式 (30) 里的 $$2\bar E_k$$ 也解释了为什么标签完全准确（$$\sigma^2=0$$）时，SGD 仍然有噪声：只要预测还有误差，抽到不同样本就会得到不同的梯度。更重要的是，$$q_{i,k}$$ 现在只依赖于二阶矩 $$v_{j,k}$$，而且是线性依赖。式 (24) 想要的结构有了，递推闭合了。

## 7. 把递推写成一阶线性 ODE

把式 (30) 代回式 (23)，展开 $$(1-\eta_k\lambda_i)^2$$，两边减去 $$v_{i,k}$$，再除以这一步走过的内禀时间 $$\eta_k$$：

$$
\begin{aligned}
\frac{v_{i,k+1}-v_{i,k}}{\eta_k}
&=-2\lambda_i v_{i,k}+\eta_k\lambda_i^2v_{i,k}\\
&\quad+\frac{\eta_k}{B_k}\Bigl[\lambda_i(2\bar E_k+\sigma^2)+\lambda_i^2v_{i,k}\Bigr].
\end{aligned}
\tag{31}
$$

右边前两项来自 GD 的乘子，最后一项来自梯度噪声。一步注入的噪声带有 $$\eta_k^2/B_k$$，除以时间增量 $$\eta_k$$ 后剩下 $$\eta_k/B_k$$，所以我们记有效学习率 $$\gamma=\eta/B$$：学习率越大、批越小，注入的噪声越多。

接下来用一个连续模型描述它：把左边的差分商换成导数，使用梯度流的漂移，同时保留刚算出的完整噪声方差。也就是说，去掉有限步长的漂移修正 $$\eta_k\lambda_i^2v_{i,k}$$，得到

$$
\frac{dv_i}{dt}
=-2\lambda_i v_i
+\gamma(t)\lambda_i\bigl(2\bar E(t)+\sigma^2\bigr)
+\gamma(t)\lambda_i^2v_i,
\qquad
\bar E(t)=\delta_M+\tfrac12\sum_{j\le M}\lambda_j v_j(t).
\tag{32}
$$

这里 $$v_i(t)$$ 和 $$\bar E(t)$$ 是式 (30) 里 $$v_{i,k}$$ 与 $$\bar E_k$$ 的连续版本。因为 $$\bar E$$ 是常数 $$\delta_M$$ 加上 $$v_j$$ 的线性组合，式 (32) 是一个关于 $$(v_1,\ldots,v_M)$$ 的一阶线性 ODE 组（有标签噪声或截断残差时带外源项）。和 GD 不同的是：GD 里各个方向彼此解耦，现在所有方向通过总损失 $$\bar E$$ 耦合在一起，因为任何一个方向上没学掉的误差，都会通过残差变成其他所有方向的梯度噪声。

这里需要区分模型与极限：固定批大小时，$$\eta\to0$$ 也会使 $$\gamma\to0$$，严格极限只剩确定性梯度流。式 (32) 是保留有限噪声强度的连续近似，并非离散 SGD 的精确等式。第 2 节关于慢方向的论证解释了确定性幂律，却不足以控制持续注入到快方向的噪声；若要用这个 ODE 近似具体的离散训练，还需核对步长与谱顶部的尺度，例如 $$\eta_{\max}\lambda_1\ll1$$。下面的积分解则是这个 ODE 的精确解。

## 8. 解出每个方向，再把损失加起来

把式 (32) 右边的两个噪声项合记为 $$S_i(t)$$，它是方向 $$i$$ 在时刻 $$t$$ 被注入的噪声强度：

$$
S_i(t)=\gamma(t)\lambda_i\bigl(2\bar E(t)+\sigma^2\bigr)+\gamma(t)\lambda_i^2v_i(t).
\tag{33}
$$

于是式 (32) 就是 $$\dot v_i+2\lambda_iv_i=S_i(t)$$。这是标准的一阶线性 ODE，用积分因子法：两边乘上 $$e^{2\lambda_it}$$，左边正好是乘积的导数：

$$
\frac{d}{dt}\bigl(e^{2\lambda_i t}v_i(t)\bigr)=e^{2\lambda_i t}S_i(t).
\tag{34}
$$

两边从 $$0$$ 积分到 $$t$$（积分变量记为 $$r$$，代表历史中噪声被注入的时刻）：

$$
e^{2\lambda_i t}v_i(t)-v_i(0)=\int_0^te^{2\lambda_i r}S_i(r)\,dr .
\tag{35}
$$

移项并两边同除以 $$e^{2\lambda_i t}$$：

$$
v_i(t)=v_i(0)e^{-2\lambda_i t}+\int_0^te^{-2\lambda_i(t-r)}S_i(r)\,dr .
\tag{36}
$$

物理含义非常清晰。第一项是初始误差，和 GD 一样按指数衰减。第二项是历史噪声的残留：在时刻 $$r$$ 注入方向 $$i$$ 的一份噪声 $$S_i(r)\,dr$$，从 $$r$$ 演化到 $$t$$，只经历了 $$t-r$$ 的内禀时间，所以按 $$e^{-2\lambda_i(t-r)}$$ 衰减。

### 汇总成总超额损失

给每个方向的 $$v_i(t)$$ 乘上 $$\tfrac12\lambda_i$$ 转回损失，对 $$i=1,\ldots,M$$ 求和，再加上截断损失 $$\delta_M$$：

$$
\bar E(t)=\delta_M+\sum_{i\le M}\tfrac12\lambda_i v_i(0)e^{-2\lambda_i t}
+\tfrac12\int_0^t\sum_{i\le M}\lambda_i e^{-2\lambda_i(t-r)}S_i(r)\,dr .
\tag{37}
$$

因为初始化是确定性的（零初始化），$$v_i(0)=z_i(0)^2$$，所以 $$\tfrac12\lambda_iv_i(0)=a_i$$。式 (37) 的前两项加起来，正好就是第 3 节确定性 GD 的超额损失 $$E_M(t)=\delta_M+\sum_{i\le M}a_ie^{-2\lambda_it}$$（式 (10)）：

$$
\boxed{\;\bar E(t)=E_M(t)+\tfrac12\int_0^t\sum_{i\le M}\lambda_i e^{-2\lambda_i(t-r)}S_i(r)\,dr\;}
\tag{38}
$$

这在式 (32) 的连续二阶矩模型中是一个精确等式。

### 小结

走到这里，我们得到了一个很干净的结构：SGD 的期望超额损失，等于确定性 GD 的损失 $$E_M(t)$$，再加上一项“噪声积分”。积分里，每个时刻 $$r$$ 注入的噪声 $$S_i(r)$$ 都按 $$e^{-2\lambda_i(t-r)}$$ 衰减，再对所有方向求和。这就是整篇文章前半段铺垫的全部目的：噪声如何注入，又如何被遗忘。

## 9. 剩下两个更难的问题，以及答案

可是式 (38) 还不能直接当作 scaling law 使用，因为它有两个问题：

1. **自反馈：未知量 $$\bar E$$ 同时出现在等式左边和右边的积分里。** 注入项 $$S_i$$（式 (33)）含有 $$\bar E$$ 和 $$v_i$$：噪声抬高了损失，抬高的损失又在后面产生更多噪声。
2. **核依赖 $$M$$。** 把 $$S_i$$ 的主要部分代进去后，积分里剩下的核是一个有限求和 $$\sum_{i\le M}\lambda_i^2e^{-2\lambda_iu}$$，我们希望把它换成简洁的幂律形式。

这两点的数学比较难，要用到不等式夹逼和积分方程的级数展开。下面基本是借助 AI 完成的，下面只讲思路和结论，完整的证明见 Li 等人的定理 4.2。

**第一步：把自反馈变成一个积分不等式。** 记 $$N=\bar E-E_M$$ 为噪声造成的那部分损失，由式 (38)，它就是噪声积分。每个方向的损失不超过总超额损失，$$0\le\lambda_iv_i\le2\bar E$$，代进式 (33)，$$S_i$$ 就被夹在 $$\gamma\lambda_i(2\bar E+\sigma^2)$$ 和 $$\gamma\lambda_i(4\bar E+\sigma^2)$$ 之间。两侧都是 $$\lambda_i$$ 乘以一个与方向无关的因子，所以可以把对 $$i$$ 的求和单独拿出来，定义遗忘核（$$u$$ 是噪声注入之后经过的时间）：

$$
K_M(u)=\sum_{i\le M}\lambda_i^2e^{-2\lambda_i u}.
\tag{39}
$$

核里的第一个 $$\lambda_i$$ 来自注入这个方向的梯度噪声，第二个来自把参数误差的平方换算成损失，指数因子则是这份噪声过了时间 $$u$$ 还剩下的比例。下界用 $$2\bar E+\sigma^2\ge E_M+\sigma^2$$，上界用 $$4\bar E+\sigma^2\le4(\bar E+\sigma^2)$$，式 (38) 变成

$$
\tfrac12\int_0^tK_M(t-r)\,\gamma(r)\bigl[E_M(r)+\sigma^2\bigr]dr
\;\le\;N(t)\;\le\;
2\int_0^tK_M(t-r)\,\gamma(r)\bigl[\bar E(r)+\sigma^2\bigr]dr .
\tag{40}
$$

上界只涉及过去的时刻，而且含有 $$\bar E=E_M+N$$ 自己，这是一个 Volterra 型的积分不等式。核的总质量有限：

$$
\int_0^\infty K_M(u)\,du=\sum_{i\le M}\lambda_i^2\cdot\frac1{2\lambda_i}=\tfrac12\sum_{i\le M}\lambda_i<\infty ,
\tag{41}
$$

最后一步（对 $$M\to\infty$$ 仍成立）用到 $$\beta>1$$，即 Hessian 的迹有限。解这个不等式之前，先把核化简。

**第二步：把有限核换成幂律。** 遗忘核也是一组指数的叠加，可以照搬第 4 节的积分。那里的权重是 $$a_i\asymp i^{-1-s\beta}$$，这里是 $$\lambda_i^2\asymp i^{-2\beta}$$，相当于把 $$s$$ 换成 $$2-1/\beta$$。于是无限维的核是

$$
K_\infty(u)\asymp K(u):=(1+u)^{-(2-1/\beta)} .
\tag{42}
$$

有限核不超过无限核；在 $$u\lesssim M^\beta$$ 内两者同阶，之后有限核转为指数衰减。时间间隔超过 $$M^\beta$$ 的那部分尾巴，无限核只贡献 $$\int_{M^\beta}^\infty K_\infty\asymp M^{1-\beta}$$。在“困难区间” $$s\le1-1/\beta$$ 内，这个量不超过截断损失 $$M^{-s\beta}$$，被它吸收，所以可以在整个积分里直接用 $$K$$。

**第三步：迭代求解这个不等式。** 记 $$b=E_M+\sigma^2$$ 为确定性损失加标签噪声方差，定义积分算子

$$
(\mathcal T f)(t)=\int_0^tK(t-r)\,\gamma(r)\,f(r)\,dr .
\tag{43}
$$

因为 $$K_M\le K_\infty\le c\,K$$（$$c$$ 是常数），式 (40) 的上界就是 $$N\le2c\,\mathcal T(b+N)$$。因子 $$2c$$ 只是把学习率放缩了常数倍，为了公式简洁，把它并进 $$\gamma$$，写成 $$N\le\mathcal T(b+N)$$。$$\mathcal T$$ 的两条简单性质撑起了整个论证：它是线性的；它保序（逐点 $$f\le g$$ 推出 $$\mathcal Tf\le\mathcal Tg$$，因为 $$K\ge0$$、$$\gamma\ge0$$）。一个更直观的看法，是从“还没有噪声”的初猜 $$N^{(0)}=0$$ 出发，反复更新 $$N^{(m+1)}=\mathcal T(b+N^{(m)})$$。第一次更新得到直接注入的噪声 $$\mathcal Tb$$；第二次加入这份噪声抬高损失后新产生的噪声 $$\mathcal T^2b$$；之后每更新一次，就多展开一轮反馈。为了先讲清直觉，这里把上界方程暂时当成等式；下面的不等式会说明这一步为什么不影响量级。把更新式代回自身 $$n$$ 次，得到

$$
N\le\mathcal Tb+\mathcal TN
\le\mathcal Tb+\mathcal T^2b+\mathcal T^2N
\le\cdots\le
\underbrace{\sum_{k=1}^n\mathcal T^kb}_{\text{逐轮噪声}}+\underbrace{\mathcal T^nN}_{\text{余项}} .
\tag{44}
$$

第一项 $$\mathcal Tb$$ 是确定性损失直接注入的噪声；第二项 $$\mathcal T^2b$$ 则是反馈：这份噪声抬高了损失，后面又注入更多噪声。关键是，后面这些轮次不会改变 scaling law 的量级。两个常数分别控制它们：$$\rho$$ 让尚未展开的余项趋于零，$$q$$ 把每一轮反馈都压到第一轮的常数倍。记 $$\gamma_{\max}=\sup_r\gamma(r)$$。

*余项，由 $$\rho$$ 控制。* 固定一个时间范围 $$T$$，记 $$\lVert f\rVert_\infty$$ 为 $$\lvert f\rvert$$ 在 $$[0,T]$$ 上的最大值。$$\mathcal Tf$$ 在 $$t\le T$$ 处只用到 $$f$$ 在 $$[0,t]$$ 上的值，所以迭代时这个范数前后一致。把 $$\gamma$$ 和 $$f$$ 按最大值提出来：

$$
\lvert(\mathcal Tf)(t)\rvert\le\gamma_{\max}\lVert f\rVert_\infty\int_0^tK(u)\,du
\le\rho\,\lVert f\rVert_\infty,
\qquad
\rho:=\gamma_{\max}\lVert K\rVert_1=\gamma_{\max}\frac{\beta}{\beta-1}.
\tag{45}
$$

式 (41) 的有限质量就是在这里用上的。ODE 的解在闭区间 $$[0,T]$$ 上连续，所以 $$\lVert N\rVert_\infty<\infty$$；只要 $$\rho<1$$，就有 $$\lVert\mathcal T^nN\rVert_\infty\le\rho^n\lVert N\rVert_\infty\to0$$。

*每一轮，由 $$q$$ 控制。* 式 (45) 只说明每一轮的最大值缩小 $$\rho$$ 倍，可我们要的是逐点的结论：$$\mathcal T^2b$$ 随 $$t$$ 的形状应当和 $$\mathcal Tb$$ 一样。把 $$\mathcal T^2b$$ 写成二重积分。所有项都非负，可以交换积分次序；把里层的 $$\gamma(r)$$ 放大成 $$\gamma_{\max}$$，里层积分就成了核与自身的卷积：

$$
\begin{aligned}
(\mathcal T^2b)(t)
&=\int_0^t\gamma(r')b(r')\Bigl[\int_{r'}^tK(t-r)\gamma(r)K(r-r')\,dr\Bigr]dr'\\
&\le\gamma_{\max}\int_0^t(K*K)(t-r')\,\gamma(r')\,b(r')\,dr',
\qquad
(K*K)(u)=\int_0^uK(u-v)K(v)\,dv .
\end{aligned}
\tag{46}
$$

接下来比较 $$K*K$$ 和 $$K$$。把卷积在 $$u/2$$ 处对半分。在 $$[0,u/2]$$ 上 $$u-v\ge u/2$$，$$K$$ 递减，所以 $$K(u-v)\le K(u/2)$$，剩下的 $$\int K(v)\,dv\le\lVert K\rVert_1$$；$$[u/2,u]$$ 那一半对称。最后 $$K(u/2)=(1+u/2)^{-(2-1/\beta)}\le2^{2-1/\beta}K(u)$$。合起来：

$$
(K*K)(u)\le2K(u/2)\lVert K\rVert_1\le C_K\,K(u),
\qquad
C_K:=2^{3-1/\beta}\lVert K\rVert_1 .
\tag{47}
$$

把式 (47) 代进式 (46)，得到 $$\mathcal T^2b\le q\,\mathcal Tb$$，其中 $$q:=\gamma_{\max}C_K$$。再用归纳法：若 $$\mathcal T^kb\le q^{k-1}\mathcal Tb$$，两边同时作用保序的 $$\mathcal T$$，得到 $$\mathcal T^{k+1}b\le q^{k-1}\mathcal T^2b\le q^k\mathcal Tb$$。所以

$$
\mathcal T^kb\le q^{k-1}\,\mathcal Tb\qquad(k\ge1).
\tag{48}
$$

式 (47) 是幂律真正起作用的地方。单个指数做不到这一点：$$K(u/2)/K(u)=e^{\lambda u}$$ 无界，$$e^{-\lambda u}$$ 与自身卷积得到 $$u\,e^{-\lambda u}$$，不是 $$e^{-\lambda u}$$ 的常数倍。这就是为什么迭代时用幂律上界 $$K$$，而不直接用 $$K_M$$。对幂律核来说，“噪声激起的噪声”按和噪声本身相同的形状被遗忘，只是多乘了一个 $$q$$。

*合起来。* 注意 $$q=2^{3-1/\beta}\rho\ge\rho$$。若 $$\gamma_{\max}\le1/(2C_K)$$，则 $$\rho\le q\le\tfrac12$$。在式 (44) 中令 $$n\to\infty$$：余项消失，逐轮噪声构成几何级数；而式 (40) 的下界本身就是一轮噪声：

$$
\tfrac12\mathcal T_Mb\;\le\;N\;\le\;\sum_{k=1}^\infty q^{k-1}\,\mathcal Tb=\frac{\mathcal Tb}{1-q}\le2\,\mathcal Tb .
\tag{49}
$$

这里 $$\mathcal T_M$$ 是把核换成 $$K_M$$ 的同一个算子；由第二步，$$\mathcal T_Mb$$ 和 $$\mathcal Tb$$ 只差常数倍，外加一部分被截断损失吸收的量。所以 $$N\asymp\mathcal Tb$$，即 $$\bar E\asymp E_M+\mathcal T(E_M+\sigma^2)$$：只算第一轮噪声就已经给出了正确的量级。这个界与时间范围 $$T$$ 无关，所以对所有 $$t$$ 成立。自反馈的问题就这样被化解了，代价是学习率足够小的条件 $$\gamma_{\max}\le1/(2C_K)$$。

**结论。** 把第 4 节的 $$E_M(r)\asymp M^{-s\beta}+(1+r)^{-s}$$ 代进 $$b$$。其中的常数部分由式 (45) 给出 $$\mathcal T(M^{-s\beta})\le\rho M^{-s\beta}$$，并入截断项。剩下的就是论文定理 4.2 在保留前若干个特征方向、且处在困难区间时的形式：

$$
\boxed{\;
\bar E(t)\asymp M^{-s\beta}+(1+t)^{-s}
+\int_0^t
\frac{\gamma(r)\bigl[(1+r)^{-s}+\sigma^2\bigr]}
     {(1+t-r)^{2-1/\beta}}\,dr\;}
\tag{50}
$$

这就是 Functional Scaling Law。把它拆开看：

- $$M^{-s\beta}$$：模型大小带来的截断损失，来自式 (17)；
- $$(1+t)^{-s}$$：确定性训练时间的幂律，来自式 (18)，其中 $$t$$ 是累计步长，即内禀时间；
- 积分项：SGD 的噪声。时刻 $$r$$ 注入的量正比于有效学习率 $$\gamma(r)$$ 乘以当时的损失 $$(1+r)^{-s}$$（再加上标签噪声 $$\sigma^2$$），然后按遗忘核 $$(1+t-r)^{-(2-1/\beta)}$$ 衰减到时刻 $$t$$。

这里用高斯特征把方差逐项算了出来；论文在更一般的四阶矩条件下，为内禀时间 SDE 得到了相应的界。总体损失还要加上不可约的标签损失 $$\sigma^2/2$$。（[Li 等，*Functional Scaling Laws in Kernel Regression*](https://arxiv.org/abs/2509.19189)）

它之所以叫 functional，是因为损失不再只是 $$(M,t)$$ 的函数，而是依赖于整条学习率调度 $$\gamma(\cdot)$$ 的泛函：同样的累计步长 $$t$$，不同的 $$\gamma(r)$$ 形状，会给出不同的损失。

## 10. 学习率调度在积分里起什么作用

### 信号与噪声：两只钟

式 (50) 通过两个量来看训练。信号项只看内禀时间 $$t=\sum_k\eta_k$$：梯度流走了多远。噪声项看有效学习率 $$\gamma=\eta/B$$：每走一单位内禀时间注入多少噪声。学习率大，第一只钟走得快，第二只钟也跟着变大。

### 最优学习率

先看有效学习率 $$\gamma$$ 恒定、标签噪声方差 $$\sigma^2>0$$ 的情况。只看标签噪声这一项，它对式 (50) 积分的贡献是

$$
\gamma\sigma^2\int_0^t (1+u)^{-(2-1/\beta)}\,du
\;\xrightarrow{t\to\infty}\;
\gamma\sigma^2\,\frac{\beta}{\beta-1}.
\tag{51}
$$

于是标签噪声会留下量级为 $$\gamma\sigma^2$$ 的损失平台。若总共用掉 $$D$$ 个新样本，每步用 $$B$$ 个样本、走 $$\eta=\gamma B$$ 的内禀时间，所以 $$t=\gamma D$$。当模型足够大、随机项以标签噪声为主时，平衡确定性项和平台：

$$
(\gamma D)^{-s}\asymp \gamma\sigma^2
\quad\Longrightarrow\quad
\gamma\asymp D^{-s/(1+s)},\qquad
\bar E\asymp D^{-s/(1+s)} .
\tag{52}
$$

这里把正的 $$\sigma^2$$ 视为固定。低于最优值，信号来不及学完；高于最优值，噪声平台升高。数据越多，最优的有效学习率越小，因为训练足够长之后，瓶颈从没学完的信号变成了噪声平台。

### 批大小

批大小只通过 $$\gamma=\eta/B$$ 进入式 (50)。固定样本总数 $$D$$ 时，信号的钟是 $$t=\gamma D$$，噪声强度是 $$\gamma$$，所以按样本数计的整条损失曲线只依赖 $$(\gamma,D)$$，不单独依赖 $$B$$。$$B$$ 翻倍，每步的噪声减半；同时把 $$\eta$$ 翻倍，$$\gamma$$ 不变，信号的钟和噪声项也都不变，而步数只要一半。这就是线性缩放规则 $$\eta\propto B$$ 在这个模型里的样子，式 (52) 也相应变成 $$\eta_{\rm opt}\asymp B\,D^{-s/(1+s)}$$。

这种不变性的适用范围，取决于连续模型的适用范围。第 7 节去掉了有限步长的漂移修正，要求 $$\eta_{\max}\lambda_1\ll1$$；第 2 节去掉了 $$T_2,T_3,\ldots$$。随 $$B$$ 一起放大 $$\eta=\gamma B$$，迟早会破坏这些条件，所以这条规则在很大一段批大小范围内成立，但不能无限推下去。

### 让学习率下降

学习率大一些，内禀时间就走得更远，但训练快结束时仍在注入更多噪声。让学习率下降，可以减弱后期的注入，让早先的噪声继续消退。这就是为什么要保留整个积分：累计步长告诉我们梯度流走了多远，有效学习率的历史告诉我们还有多少噪声留了下来。WSD（预热—稳定—衰减）调度轮流利用这两只钟：稳定段用高学习率推进 $$t$$，衰减段让积累的噪声在结束前消退。

### 离散化：预测整条损失曲线

用到真实训练上时，Li 等保留式 (50) 的结构，给每一项配上可拟合的常数。固定 $$M$$ 和 $$B$$，并把噪声强度近似为常数，第 $$k$$ 步的损失是

$$
L_k=L_0+\frac{A_1}{(B_1+T_k)^{a_1}}+A_2\sum_{i=1}^{k}\frac{\eta_i^{2}}{(B_2+T_k-T_i)^{a_2}},
\qquad T_k=\sum_{i\le k}\eta_i .
\tag{53}
$$

$$L_0$$ 汇总了底座（标签损失与截断损失）；第二项是没学完的信号，$$a_1$$ 扮演 $$s$$ 的角色；求和项是按步切开的噪声积分。$$\eta_i^2$$ 和 $$T_k-T_i$$ 都直接来自式 (23) 的递推：第 $$i$$ 步注入 $$\eta_i^2q$$，之后每一步乘上 $$(1-\eta_j\lambda)^2\approx e^{-2\lambda\eta_j}$$，累计衰减 $$e^{-2\lambda(T_k-T_i)}$$；对方向求和就得到核，$$a_2$$ 扮演 $$2-1/\beta$$ 的角色，$$1/B$$ 并进了 $$A_2$$。所以离散化只是把第 7 节的连续近似还原回去。输入只有学习率日志 $$\{\eta_i\}$$：换一条调度，同一组七个常数就给出一条新曲线。

Li 等只用一条 8-1-1 调度的训练曲线拟合这些常数（先恒定，在训练进度 80% 和 90% 处各除以 $$\sqrt{10}$$）。两次下降把底座和噪声平台分开，单靠恒定段做不到这一点。然后冻结常数，只输入余弦和 WSD 的调度来预测：

<figure>
  <img src="{{ '/assets/img/posts/from-hessian-to-functional-scaling-law/fsl-fig2a.png' | relative_url }}" alt="400M 与 1B LLaMA 在 20B tokens 上训练的语言模型损失随训练步数变化的两幅图，分别采用 8-1-1、余弦和 WSD 调度。浅色是实测损失，深色是只拟合 8-1-1 曲线后的 FSL 预测。预测贴合实测的余弦与 WSD 曲线，包括 WSD 开始衰减时的急剧下降。" width="1314" height="690" loading="lazy">
  <figcaption><strong>图 2.</strong> 拟合 8-1-1，外推余弦与 WSD。浅色为实测损失，深色为拟合后的式 (53)，常数只来自 8-1-1 那条曲线。图取自 <a href="https://arxiv.org/abs/2509.19189">Li 等</a>图 2a。</figcaption>
</figure>

预测曲线贴合了两条没见过的调度，包括 WSD 开始衰减时的拐点。常数固定之后，这个公式也可以反过来用：搜索预测终点损失最低的调度，再用它训练。论文中，这条优化出的调度在相同预算下，终点损失低于余弦和 WSD 基线。

## 11. In Retrospect

一路走来，我们很多东西推得其实是自然的，有的却恰恰相反。

1. 我们一直在分析向量型的参数，但实际上，我们真的能把所有参数都拉直到一个向量上吗？
2. 整个推导都太过数学化了。不是说数学不好，而就是因为太过像数学一样干净，反而让人有些慌：
   - 比如，我们需要 $$\theta$$ 落在 $$\theta^\star$$ 足够小的邻域里，才能做泰勒展开。
   - 比如，我们在分析时做了两条幂律假设：$$\lambda_i \asymp i^{-\beta}$$，以及 $$\lvert\theta_i^\star\rvert \asymp i^{-1/2}\lambda_i^{(s-1)/2} \asymp i^{-(1+(s-1)\beta)/2}$$（即第 4 节式 (11) 中的 $$a_i=\tfrac12\lambda_i(\theta_i^\star)^2 \asymp i^{-1-s\beta}$$）。其中 $$\beta$$ 是 model-capacity index，$$s$$ 是 task-difficulty index——这背后似乎承接了一些 kernel regression 的理论研究，也来自已有论文对深度网络 Hessian 幂律谱的观测（例如 [Xie 等，*On the Power-Law Hessian Spectrums in Deep Learning*](https://arxiv.org/abs/2201.13011)）。这就容易让人好生疑惑：先有观测，再有类似的数学洞察，再用这样的数学去说明其他观测，总会觉得很奇怪。虽然牛顿力学也是这么出来的，但显然后者更加大道至简。
   - 比如，我们得选取一个特定的模型（高斯线性回归），才能去研究噪声的影响。虽然他们用的是小模型，但也确实放到了大模型上去拟合；一方面，从数学上确实能看到它能解释一些现象，另一方面，也拟合得很好。但我仍然觉得这有点不对——这种解释，还是不够本质。

我会觉得，要研究这背后的科学，应该采用数学的方法，但物理的视角。太过数学，虽然很“第一性原理”，却总让人觉得有种疏离。不过，我还是很欣赏这篇工作给的 insight 的。

---

## 参考文献

- Li, B., Chen, F., Huang, Z., Wang, L., & Wu, L. (2025). [Functional Scaling Laws in Kernel Regression: Loss Dynamics and Learning Rate Schedules](https://arxiv.org/abs/2509.19189). *arXiv:2509.19189*.
- Xie, Z., Tang, Q.-Y., Cai, Y., Sun, M., & Li, P. (2022). [On the Power-Law Hessian Spectrums in Deep Learning](https://arxiv.org/abs/2201.13011). *arXiv:2201.13011*.

<details>
<summary>Cite this post</summary>
<p>If you find this post useful in your work, you can cite it as:</p>
<blockquote>
<p>Chi, Yuhan. “From a Quadratic Hessian to a Functional Scaling Law.” November 29, 2026. <a href="https://yuhanchi.github.io/writing/from-hessian-to-functional-scaling-law/">https://yuhanchi.github.io/writing/from-hessian-to-functional-scaling-law/</a></p>
</blockquote>
<p>This post follows and re-derives parts of the Functional Scaling Law paper. To cite the underlying result, please cite <a href="https://arxiv.org/abs/2509.19189">Li et al., 2025</a>. To cite this post, use the following BibTeX entry:</p>
{% raw %}<pre><code class="language-bibtex">@misc{chi2026functionalscaling,
  author = {Chi, Yuhan},
  title = {{From a Quadratic Hessian to a Functional Scaling Law}},
  year = {2026},
  month = nov,
  howpublished = {Blog post},
  url = {https://yuhanchi.github.io/writing/from-hessian-to-functional-scaling-law/}
}</code></pre>{% endraw %}
</details>
