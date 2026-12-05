---
title: "从二次型 Hessian 到 Functional Scaling Law"
date: "2026-11-29"
slug: "functional-scaling-law"
description: "从极小点处的泰勒展开出发，用前若干个特征方向刻画有限模型，推导确定性的幂律；再选用高斯线性回归，把 SGD 的递推变成一个线性 ODE，算出噪声如何随训练注入和消退。"
category: "tech"
tags: ["AI", "scaling-laws", "optimization"]
math: true
published: true
---

从最基础的损失函数分析出发，一步一步往下推，能把我们带到 scaling law 的哪一步？我们又会在哪里卡住？卡住又说明了什么？

先说整条路线。泰勒展开告诉我们，极小点附近的损失是一个二次型，于是 GD 可以沿 Hessian 的每个特征方向单独求解。模型容量有限，最简单的刻画是：模型只能学有限个特征方向，不妨就是前 $$M$$ 个。再假设谱按幂律衰减，就能一路推出训练时间和模型大小的幂律。从 GD 换成 SGD 时，要算损失的期望，还缺梯度噪声的方差：不知道它，二阶矩递推就无法闭合。于是我们挑一个足够简单、又和 Hessian 二次型分析完全吻合的模型，让这个方差可以算出来。二阶矩递推随之闭合，再用线性 ODE 作连续近似，解出来就是一个带遗忘核的积分。这就把我们带到了 functional scaling law。

### 符号表

GD 指梯度下降，SGD 指随机梯度下降，ODE 指常微分方程。

| 符号 | 含义 |
| --- | --- |
| $$L,\theta,\theta^\star,x,\dot x$$ | 总体损失、参数向量、最优参数，偏差 $$x=\theta-\theta^\star$$，以及其时间导数 $$\dot x=dx/dt$$。 |
| $$H,Q,\Lambda,u_i,\lambda_i,z_i$$ | Hessian 及其特征分解 $$H=Q\Lambda Q^\top$$。$$Q$$ 的第 $$i$$ 列是单位特征向量 $$u_i$$，特征值 $$\lambda_i>0$$ 按降序排列，偏差坐标 $$z_i=u_i^\top x$$。 |
| $$k,\eta_k,\eta_{\max},T_m,t$$ | 更新步编号、步长、最大步长、步长的 $$m$$ 次幂和 $$T_m=\sum_{j<k}\eta_j^m$$，以及内禀时间 $$t=T_1$$。 |
| $$M,a_i,\delta_M,e_M,E_M$$ | 可训练的方向数、第 $$i$$ 个方向的初始损失、截断损失、可训练方向上剩余的损失，以及总超额损失 $$E_M=e_M+\delta_M$$。下标 $$\infty$$ 表示保留全部方向。 |
| $$\beta,s,C$$ | 谱衰减指数（$$\beta>1$$）、正的时间标度指数，以及计算量。$$\asymp$$ 表示上下相差至多常数倍。 |
| $$\xi_k,q_{i,k},v_{i,k},\bar E$$ | 批梯度噪声、它在方向 $$i$$ 上的均方、$$z_{i,k}$$ 的二阶矩，以及 SGD 下超额损失的期望。连续时间下记作 $$v_i(t)$$ 和 $$\bar E(t)$$。 |
| $$\phi,y,\hat y,\epsilon,\sigma^2,\epsilon_M,b_i$$ | 特征向量、标签、预测值、标签噪声及其方差、标签噪声与被截掉的特征合成的残差，以及残差中与第 $$i$$ 个特征独立的部分。 |
| $$B_k,\gamma,\gamma_{\max},D$$ | 批大小、有效学习率 $$\gamma=\eta/B$$、它的上界，以及训练用到的新样本总数。 |
| $$S_i,K_M,r,u,\mathcal T_M$$ | 二阶矩 ODE 的噪声注入项、遗忘核、噪声注入的时刻、注入后经过的时间，以及以 $$K_M$$ 为核的积分算子。$$\ast$$ 表示时间卷积。 |
| $$w,p,q,c,\Gamma$$ | 连续化的特征编号、两次换元后的积分变量、正常数与 Gamma 函数。 |

| $$\phi_M,x_M,\bar g_k$$ | 保留的特征、保留的偏差坐标，以及第 $$k$$ 步的批平均梯度。 |
| $$b,f,i,j,m$$ | 确定性损失加标签噪声方差、积分算子的输入函数、方向编号、求和编号与正整数幂次。 |

## 1. 从泰勒展开得到二次型

在光滑损失的局部极小点，梯度为零，泰勒展开的一阶项消失。记 $$H=\nabla^2L(\theta^\star)$$，有

$$
L(\theta^\star+x)-L(\theta^\star)
=\tfrac12 x^\top Hx+o(\lVert x\rVert^2).
$$

这就是我们先研究二次型的理由。下面固定 Hessian，把这个二次型本身当作研究对象。Hessian 在极小点半正定；我们只讨论正特征值方向，零特征值方向不贡献这个二次型损失。这一步只提供局部动机，并不说明真实网络在整个训练过程中都有固定的 Hessian。

## 2. 沿每个方向求解下降过程

二次型的梯度是 $$Hx$$，其中 $$x$$ 是当前参数到极小点的位移。下面用 $$\dot x(t)=dx(t)/dt$$ 表示对内禀时间 $$t$$ 的导数。梯度流就是

$$
\dot x(t)=\frac{dx(t)}{dt}=-Hx(t).
$$

$$H$$ 是对称矩阵，可以正交对角化：$$H=Q\Lambda Q^\top$$，$$Q^\top Q=I$$，$$\Lambda=\operatorname{diag}(\lambda_1,\lambda_2,\ldots)$$。换到特征坐标 $$z=Q^\top x$$，两边左乘 $$Q^\top$$：

$$
\frac{dz}{dt}=-Q^\top Q\Lambda Q^\top x=-\Lambda z .
$$

各个方向从此互不干扰，每个方向都是一个一维线性 ODE。这里同样有 $$\dot z_i=dz_i/dt$$：

$$
\frac{dz_i}{dt}=-\lambda_i z_i,\qquad
z_i(t)=z_i(0)e^{-\lambda_i t}.
$$

损失在特征坐标下也拆成各方向之和，$$\tfrac12x^\top Hx=\tfrac12\sum_i\lambda_i z_i^2$$。于是第 $$i$$ 个方向对损失的贡献是

$$
\tfrac12\lambda_i z_i(t)^2=a_i e^{-2\lambda_i t},\qquad
a_i=\tfrac12\lambda_i z_i(0)^2 .
$$

曲率越大，学得越快。一个平坦的方向大约需要 $$1/\lambda_i$$ 的时间才会明显变化。

### 连续时间 $$t$$ 是什么？

真实的 GD 是离散的。把更新 $$x_{k+1}=x_k-\eta_kHx_k$$ 投影到 $$u_i$$ 上，用 $$Hu_i=\lambda_iu_i$$，得到

$$
z_{i,k+1}=(1-\eta_k\lambda_i)z_{i,k},\qquad
z_{i,k}=z_{i,0}\prod_{j=0}^{k-1}(1-\eta_j\lambda_i).
$$

这里是乘积，而不是指数。为了和连续情形比较，假设 $$0\le\eta_k\le\eta_{\max}$$ 且 $$\eta_{\max}\lambda_1<1$$，把乘积写成对数之和的指数，再用 $$\log(1-y)=-y-\tfrac{y^2}{2}-\tfrac{y^3}{3}-\cdots$$ 逐项展开：

$$
\begin{aligned}
z_{i,k}
&=z_{i,0}\exp\Bigl(\sum_{j=0}^{k-1}\log(1-\eta_j\lambda_i)\Bigr)\\
&=z_{i,0}\exp\Bigl(-\lambda_iT_1-\frac{\lambda_i^2}{2}T_2-\frac{\lambda_i^3}{3}T_3-\cdots\Bigr),\\
T_m&=\sum_{j=0}^{k-1}\eta_j^m .
\end{aligned}
$$

连续梯度流只保留第一项，所以上一节的 $$t$$ 就是累计步长 $$T_1=\sum_j\eta_j$$，称为内禀时间。$$T_2,T_3,\ldots$$ 不是新的时间变量，而是有限步长带来的逐阶修正。只看 $$T_1$$ 确实会丢掉信息。比如取 $$\lambda_i=1$$，步长序列 $$0.1,0.1,0.1,0.1$$ 和 $$0.01,0.01,0.19,0.19$$ 的 $$T_1$$ 都是 $$0.4$$，但

$$
0.9^4=0.6561,\qquad 0.99^2\times0.81^2=0.64304361 .
$$

两者的差别来自 $$T_2=0.04$$ 与 $$T_2=0.0724$$，以及更高阶的项。

那为什么后面可以只用 $$T_1$$？比较第 $$m$$ 项和第一项。因为 $$T_m\le\eta_{\max}^{m-1}T_1$$，

$$
\frac{\lambda_i^mT_m/m}{\lambda_iT_1}\le\frac{(\lambda_i\eta_{\max})^{m-1}}{m}.
$$

下一节会看到，训练后期剩下的损失主要来自 $$\lambda_i\asymp 1/T_1$$ 附近的慢方向。在这些方向上，这个比值至多是 $$(\eta_{\max}/T_1)^{m-1}/m$$，随训练趋于零。至于曲率大的快方向，由 $$1-y\le e^{-y}$$ 可知离散 GD 的乘积总不大于 $$e^{-\lambda_iT_1}$$，它们只会比梯度流学得更快，早已不贡献损失。所以忽略高阶项，并不是因为我们先验地假定学习率足够小，而是因为决定长期行为的方向，曲率本身就越来越小。

## 3. 用有限个方向刻画模型容量

前面的 Hessian 到底是多少维？参数有多少维，它就有多少维。可是如果我们想研究模型大小 $$M$$ 的影响，又该怎样刻画模型大小？

不难想象，$$M$$ 应该控制这个矩阵的某种"大小"。模型容量有限，最直接的刻画就是：它只能学习有限个特征方向。这里选最简单的模型：它能学习前 $$M$$ 个，也就是曲率最大、最容易学的那些方向。这是一个嵌套的特征截断假设，不是从参数个数推出的结论。

具体地，设不同大小的模型共用一组排好序的特征方向，也共用一个起点。大小为 $$M$$ 的模型只能调整前 $$M$$ 个坐标，其余坐标停在初始值。在特征坐标中，它真正训练的是 Hessian 左上角的 $$M\times M$$ 块，即 $$\operatorname{diag}(\lambda_1,\ldots,\lambda_M)$$。前 $$M$$ 个方向的损失按第 2 节下降，后面的方向一直留在原处：

$$
E_M(t)=e_M(t)+\delta_M,\qquad
e_M(t)=\sum_{i\le M}a_i e^{-2\lambda_i t},\qquad
\delta_M=\sum_{i>M}a_i.
$$

## 4. 推出模型大小和训练时间的幂律

为了讨论随 $$M$$ 增长的规律，我们把这些有限模型放进同一个可数的特征序列中。用连续变量 $$w$$ 代替特征编号，可以通过积分估计和式。进一步假设曲率和初始损失都按幂律衰减：

$$
\lambda_i\asymp i^{-\beta},\qquad
a_i\asymp i^{-1-s\beta}.
$$

这里 $$\beta>1$$、$$s>0$$。谱描述各方向学得有多快，$$a_i$$ 描述初始误差分布在哪些方向。两条幂律都是额外假设，不能只由泰勒展开得到。无穷维下只要求加权误差 $$\sum_i\lambda_i z_i(0)^2$$ 有限，未必要求参数序列本身平方可和。

### 训练时间：第 2 节的和式

先令模型保留全部方向，算 $$e_\infty(t)=\sum_i a_ie^{-2\lambda_i t}$$。设 $$\lambda_i$$ 的常数为 $$c$$，把和式换成积分：

$$
e_\infty(t)\asymp\int_1^\infty w^{-1-s\beta}e^{-2ctw^{-\beta}}\,dw .
$$

直观上，分界点在 $$\lambda_wt\asymp1$$，即 $$w\asymp t^{1/\beta}$$。远在分界点之前的方向已经大幅衰减，之后的方向还保留着同阶的初始损失。只看后一部分，就能猜到时间的幂次：

$$
\int_{t^{1/\beta}}^\infty w^{-1-s\beta}\,dw=\frac{t^{-s}}{s\beta}.
$$

要确认分界点之前的方向加起来也不改变量级，做换元 $$w=t^{1/\beta}p$$。这时 $$tw^{-\beta}=p^{-\beta}$$，$$dw=t^{1/\beta}dp$$，而 $$w^{-1-s\beta}=t^{-1/\beta-s}p^{-1-s\beta}$$，$$t$$ 的幂次合起来正好是 $$-s$$：

$$
e_\infty(t)\asymp t^{-s}\int_{t^{-1/\beta}}^\infty p^{-1-s\beta}e^{-2cp^{-\beta}}\,dp .
$$

当 $$t\to\infty$$ 时，下限趋于零。再令 $$q=p^{-\beta}$$，剩下的积分就是一个 Gamma 函数：

$$
\int_0^\infty p^{-1-s\beta}e^{-2cp^{-\beta}}\,dp
=\frac1\beta\int_0^\infty q^{s-1}e^{-2cq}\,dq
=\frac{\Gamma(s)}{\beta(2c)^s}<\infty .
$$

所以 $$e_\infty(t)\asymp t^{-s}$$。再算上 $$t$$ 较小时损失有界，就是 $$e_\infty(t)\asymp(1+t)^{-s}$$。（严格地说，还要控制和式与积分之差。被积函数先增后减，差值至多是峰值的常数倍，峰值量级为 $$t^{-s-1/\beta}$$，比主项低一阶。）

### 模型大小：第 3 节的截断

此时 $$M$$ 就是一个截断，截掉的尾和直接积出来：

$$
\delta_M=\sum_{i>M}a_i\asymp\int_M^\infty w^{-1-s\beta}\,dw=\frac{M^{-s\beta}}{s\beta}.
$$

### 合起来

有限模型的可训练部分不超过无限模型的同一项，而无限模型的损失又不超过有限模型的总损失：$$e_M\le e_\infty\le e_M+\delta_M$$。因此

$$
\max(\delta_M,e_\infty)\le E_M\le\delta_M+e_\infty,\qquad
E_M(t)\asymp M^{-s\beta}+(1+t)^{-s}.
$$

两项大约在 $$t\asymp M^\beta$$ 时相当，这正是学到最后一个保留方向所需的时间。固定 $$M$$ 继续训练，$$e_M(t)$$ 最终按指数衰减，只剩截断损失。

如果步长固定，每步的成本与 $$M$$ 成正比，那么计算量 $$C\asymp Mt$$。在给定 $$C$$ 下平衡两项：

$$
M^{-s\beta}\asymp\Bigl(\frac CM\Bigr)^{-s}
\;\Longrightarrow\;
M\asymp C^{1/(1+\beta)},\quad
t\asymp C^{\beta/(1+\beta)},\quad
E\asymp C^{-s\beta/(1+\beta)} .
$$

这就是这个无噪声模型里的计算最优 scaling law。

## 5. 从 GD 到 SGD：缺的是噪声的方差

之前的推导都只能算 GD，没有考虑随机噪声。SGD 每步用一批样本估计梯度，记批梯度等于总体梯度加上波动 $$\xi_k$$，并假设它条件无偏：$$\mathbb E[\xi_k\mid\theta_k]=0$$。在第 $$i$$ 个特征方向上，

$$
z_{i,k+1}=(1-\eta_k\lambda_i)z_{i,k}-\eta_k\xi_{i,k}.
$$

损失里出现的是坐标的平方，所以先平方：

$$
z_{i,k+1}^2=(1-\eta_k\lambda_i)^2z_{i,k}^2
-2\eta_k(1-\eta_k\lambda_i)z_{i,k}\xi_{i,k}
+\eta_k^2\xi_{i,k}^2 .
$$

给定 $$\theta_k$$ 时 $$z_{i,k}$$ 是确定的，所以交叉项的期望是 $$\mathbb E\bigl[z_{i,k}\,\mathbb E[\xi_{i,k}\mid\theta_k]\bigr]=0$$。记二阶矩 $$v_{i,k}=\mathbb E[z_{i,k}^2]$$，取期望得到

$$
v_{i,k+1}=(1-\eta_k\lambda_i)^2v_{i,k}+\eta_k^2q_{i,k},
\qquad q_{i,k}=\mathbb E[\xi_{i,k}^2].
$$

现在问题来了：我们还无法从现有的假设推出 $$q_{i,k}$$ 是什么。Hessian 只给出平均梯度，不给出梯度的方差。举一个没有标签噪声的一维例子，单样本梯度为 $$g=\phi^2x$$。无论 $$\phi$$ 等概率取 $$\pm1$$，还是服从标准正态分布，平均梯度都是 $$x$$；但前者的梯度方差是零，后者是 $$2x^2$$。

如果 $$q_{i,k}$$ 是常数，这个递推当然很容易解。但真实训练中的梯度噪声依赖于当前参数，会随训练不断变化。我们希望找到一种结构，使得

$$
q_{i,k}=f_i(v_{1,k},v_{2,k},\ldots,v_{M,k}).
$$

这样，原来的递推就变成一个封闭的系统。所以我们必须主动引入一个精心挑选的结构，让它带来新的信息。它最好满足三点：平均损失本身就是二次型，和前面的 Hessian 分析完全吻合；梯度噪声可以显式算出，而且只依赖于二阶矩；算起来足够简单。

## 6. 用高斯线性回归算出缺的方差

平方损失下的线性回归刚好合适。取相互独立的零均值高斯特征，第 $$i$$ 个特征的方差是 $$\lambda_i$$，这样特征协方差就是对角的 Hessian。标签由完整的线性模型加上独立的零均值噪声生成，噪声方差为 $$\sigma^2$$。学习器从零初始化，所以 $$z_i(0)=-\theta_i^\star$$。它只训练前 $$M$$ 个系数，每一步独立抽取一批新样本。下面用 $$\phi_M$$ 和 $$x_M$$ 表示保留的坐标，用 $$\epsilon_M$$ 表示标签噪声和被截掉的特征合成的残差：

$$
y=\phi^\top\theta^\star+\epsilon,\qquad
\hat y-y=\phi_M^\top\theta_M-\phi^\top\theta^\star-\epsilon=\phi_M^\top x_M-\epsilon_M,
$$

$$
\epsilon_M=\epsilon+\sum_{i>M}\theta_i^\star\phi_i,\qquad
\mathbb E[\epsilon_M^2]=\sigma^2+\sum_{i>M}\lambda_i(\theta_i^\star)^2=\sigma^2+2\delta_M.
$$

实际的一遍式 SGD 算法是：

1. 固定特征谱、完整目标、标签噪声分布、保留方向数 $$M$$、步长和批大小。前 $$M$$ 个系数从零初始化，其余系数始终固定为零。
2. 第 $$k$$ 步独立抽取 $$B_k$$ 个新的特征—标签对。
3. 对这些样本的半平方误差求梯度，只保留前 $$M$$ 个坐标，再取批平均 $$\bar g_k$$；更新 $$\theta_{M,k+1}=\theta_{M,k}-\eta_k\bar g_k$$。
4. 重复抽取新样本并更新。以总体损失减去 $$\sigma^2/2$$ 作为超额损失，再对训练随机性取期望，得到 $$\bar E_k$$。GD 则在第 3 步直接使用总体梯度。

被截掉的特征与保留的特征独立。固定当前参数 $$x$$，对一个新样本的残差平方取期望：

$$
\begin{aligned}
L(\theta)&=\tfrac12\mathbb E\bigl[(\phi_M^\top x_M-\epsilon_M)^2\mid x\bigr]\\
&=\tfrac12\sum_{i\le M}\lambda_i z_i^2+\delta_M+\tfrac12\sigma^2.
\end{aligned}
$$

平均损失正好是前面一直在研究的二次型，再加上两个常数，而且没有泰勒余项。但现在我们还知道了抽到不同样本时梯度会怎么变。沿第 $$i$$ 个方向，单样本梯度为 $$g_i=(\phi_M^\top x_M-\epsilon_M)\phi_i$$。把残差按是否含有第 $$i$$ 个特征拆开：

$$
g_i=z_i\phi_i^2+b_i\phi_i,\qquad
b_i=\sum_{\substack{j\le M\\j\ne i}}z_j\phi_j-\epsilon_M.
$$

给定当前参数，$$b_i$$ 的均值是零，并且与 $$\phi_i$$ 独立。于是 $$\mathbb E[g_i\mid x]=\lambda_iz_i$$，正是二次型的梯度。两项的协方差是 $$z_i\,\mathbb E[\phi_i^3]\,\mathbb E[b_i]=0$$。高斯四阶矩 $$\mathbb E[\phi_i^4]=3\lambda_i^2$$ 给出 $$\operatorname{Var}(\phi_i^2)=2\lambda_i^2$$；另一项的方差是 $$\mathbb E[\phi_i^2]\,\mathbb E[b_i^2\mid x]$$。两项相加：

$$
\begin{aligned}
\operatorname{Var}(g_i\mid x)
&=2\lambda_i^2z_i^2
 +\lambda_i\Bigl(\sum_{\substack{j\le M\\j\ne i}}\lambda_j z_j^2+2\delta_M+\sigma^2\Bigr)\\
&=\lambda_i\Bigl(\sum_{j\le M}\lambda_j z_j^2+2\delta_M+\sigma^2\Bigr)+\lambda_i^2z_i^2\\
&=2\lambda_i L(\theta)+\lambda_i^2 z_i^2 .
\end{aligned}
$$

对 $$B_k$$ 个独立样本取平均，方差除以批大小。再对迭代历史取期望，并把总损失写成超额损失加标签噪声，$$2\mathbb E[L(\theta_k)]=2\bar E_k+\sigma^2$$：

$$
q_{i,k}
=\frac{1}{B_k}
\Bigl[\lambda_i(2\bar E_k+\sigma^2)+\lambda_i^2 v_{i,k}\Bigr],
\qquad
\bar E_k=\delta_M+\tfrac12\sum_{i\le M}\lambda_i v_{i,k}.
$$

式子里的 $$2\bar E_k$$ 也解释了为什么标签完全准确时，SGD 仍然有噪声：只要预测还有误差，抽到不同样本就会得到不同的梯度。更重要的是，$$q_{i,k}$$ 现在只依赖于二阶矩，而且是线性依赖。递推闭合了。

## 7. 把递推写成一阶线性 ODE

把 $$q_{i,k}$$ 代回递推，展开 $$(1-\eta_k\lambda_i)^2$$，两边减去 $$v_{i,k}$$，再除以这一步走过的内禀时间 $$\eta_k$$：

$$
\begin{aligned}
\frac{v_{i,k+1}-v_{i,k}}{\eta_k}
&=-2\lambda_i v_{i,k}+\eta_k\lambda_i^2v_{i,k}\\
&\quad+\frac{\eta_k}{B_k}\Bigl[\lambda_i(2\bar E_k+\sigma^2)+\lambda_i^2v_{i,k}\Bigr].
\end{aligned}
$$

右边前两项来自 GD 的乘子，最后一项来自梯度噪声。一步注入的噪声带有 $$\eta_k^2/B_k$$，除以时间增量后剩下 $$\eta_k/B_k$$，所以记有效学习率 $$\gamma=\eta/B$$。

接下来用一个连续模型描述它：把差分商换成导数，使用梯度流的漂移，同时保留刚算出的完整噪声方差。也就是说，去掉有限步长的漂移修正 $$\eta_k\lambda_i^2v_{i,k}$$，得到

$$
\frac{dv_i}{dt}
=-2\lambda_i v_i
+\gamma(t)\lambda_i\bigl(2\bar E(t)+\sigma^2\bigr)
+\gamma(t)\lambda_i^2v_i,
\qquad
\bar E(t)=\delta_M+\tfrac12\sum_{j\le M}\lambda_j v_j(t).
$$

因为 $$\bar E$$ 是常数 $$\delta_M$$ 加上 $$v_j$$ 的线性组合，这是一个关于 $$(v_1,\ldots,v_M)$$ 的一阶线性 ODE 组（有标签噪声或截断残差时带外源项）。

这里需要区分模型与极限：固定批大小时，$$\eta\to0$$ 也会使 $$\gamma\to0$$，严格极限只剩确定性梯度流。上式是保留有限噪声强度的连续近似，并非离散 SGD 的精确等式。第 2 节关于慢方向的论证解释了确定性幂律，却不足以控制持续注入到快方向的噪声；若要用这个 ODE 近似具体的离散训练，还需核对步长与谱顶部的尺度，例如 $$\eta_{\max}\lambda_1\ll1$$。下面的积分解则是这个 ODE 的精确解。

## 8. 解出每个方向，再把损失加起来

把右侧的两个噪声项合记为 $$S_i(t)$$，方程就是 $$\frac{dv_i}{dt}+2\lambda_i v_i(t)=S_i(t)$$。乘上积分因子 $$e^{2\lambda_i t}$$，左边变成乘积的导数；从 $$0$$ 积分到 $$t$$，再除以这个指数：

$$
\begin{aligned}
\frac{d}{dt}\bigl(e^{2\lambda_i t}v_i(t)\bigr)
&=e^{2\lambda_i t}S_i(t),\\
v_i(t)&=v_i(0)e^{-2\lambda_i t}
+\int_0^t e^{-2\lambda_i(t-r)}S_i(r)\,dr.
\end{aligned}
$$

初始误差和 GD 一样按指数衰减。时刻 $$r$$ 注入的噪声只有从 $$r$$ 到 $$t$$ 这段时间可以消退，所以要乘上 $$e^{-2\lambda_i(t-r)}$$。把每个方向乘上 $$\lambda_i/2$$ 转回损失，求和，再加回截断损失。由 $$v_i(0)=z_i(0)^2$$，第一项加起来正是 $$e_M(t)$$：

$$
\bar E(t)
=\delta_M+e_M(t)
+\tfrac12\int_0^t\sum_{i\le M}\lambda_i e^{-2\lambda_i(t-r)} S_i(r)\,dr .
$$

这在上面的连续二阶矩模型中是一个精确等式。接下来只需估计注入项的大小。每个方向的损失不超过总超额损失，$$0\le\lambda_i v_i\le 2\bar E$$，代进 $$S_i$$ 得到

$$
\gamma\lambda_i(2\bar E+\sigma^2)
\le S_i
\le\gamma\lambda_i(4\bar E+\sigma^2).
$$

两侧都是 $$\lambda_i$$ 乘上一个与方向无关的因子。代回积分，定义遗忘核

$$
K_M(u)=\sum_{i\le M}\lambda_i^2e^{-2\lambda_i u},
$$

就得到上下界

$$
\begin{aligned}
\bar E(t)-\delta_M-e_M(t)
&\ge\int_0^tK_M(t-r)\gamma(r)
 \bigl[\bar E(r)+\tfrac12\sigma^2\bigr]dr,\\
\bar E(t)-\delta_M-e_M(t)
&\le\int_0^tK_M(t-r)\gamma(r)
 \bigl[2\bar E(r)+\tfrac12\sigma^2\bigr]dr.
\end{aligned}
$$

忽略常数倍，

$$
\bar E(t)\asymp \delta_M+e_M(t)
+\int_0^t K_M(t-r)\gamma(r)\bigl[\bar E(r)+\sigma^2\bigr]dr .
$$

核里的第一个 $$\lambda_i$$ 来自注入这个方向的梯度噪声，第二个来自把参数误差的平方换算成损失，指数因子则是这份噪声到时刻 $$t$$ 还剩下的比例。积分只涉及过去的时刻，这是一个 Volterra 型的积分关系。

## 9. 从遗忘核读出 Functional Scaling Law

遗忘核也是一组指数的叠加，可以照搬第 4 节的积分。那里的权重是 $$a_i\asymp i^{-1-s\beta}$$，这里是 $$\lambda_i^2\asymp i^{-2\beta}$$，相当于把 $$s$$ 换成 $$2-1/\beta$$。于是

$$
K_\infty(u)\asymp (1+u)^{-(2-1/\beta)}.
$$

有限核不超过无限核；在 $$u\lesssim M^\beta$$ 内两者同阶，之后有限核转为指数衰减。

### 为什么算一轮噪声就够了

第 8 节的积分里还含有我们要求的 $$\bar E$$ 本身：噪声抬高了损失，抬高的损失又产生更多噪声。记 $$b(t)=\delta_M+e_M(t)+\sigma^2$$ 和积分算子 $$(\mathcal T_Mf)(t)=\int_0^tK_M(t-r)\gamma(r)f(r)\,dr$$。在上下界两边都加上 $$\sigma^2$$，并用 $$\bar E+\tfrac12\sigma^2\ge\tfrac12(\bar E+\sigma^2)$$ 和 $$2\bar E+\tfrac12\sigma^2\le2(\bar E+\sigma^2)$$：

$$
b+\tfrac12\mathcal T_M(\bar E+\sigma^2)
\le \bar E+\sigma^2
\le b+2\mathcal T_M(\bar E+\sigma^2).
$$

下界很容易：积分里的 $$\bar E$$ 至少是确定性部分，$$\bar E+\sigma^2\ge b$$，所以 $$\bar E\ge\delta_M+e_M+\tfrac12\mathcal T_M b$$，第一轮噪声已经在里面了。上界则需要控制反馈。关键是无限核的总质量有限：

$$
\int_0^\infty K_\infty(u)\,du
=\sum_{i\ge1}\lambda_i^2\cdot\frac{1}{2\lambda_i}
=\tfrac12\sum_{i\ge1}\lambda_i<\infty ,
$$

最后一步用到 $$\beta>1$$。只要 $$\gamma_{\max}=\sup_t\gamma(t)$$ 足够小，每做一次积分，输入的最大值就按固定比例缩小，上界可以展开成收敛的级数 $$b+2\mathcal T b+4\mathcal T^2b+\cdots$$，每一项对应一轮噪声。

收敛只控制了总量。要逐时刻比较，还要看两轮噪声是否仍保持第一轮的形状。把中间时刻的有效学习率用 $$\gamma_{\max}$$ 控制住，一份总共传播了 $$u$$ 时间的噪声经过两段衰减：

$$
(K_\infty*K_\infty)(u)
=\int_0^u K_\infty(u-r)K_\infty(r)\,dr
\le 2K_\infty(u/2)\int_0^\infty K_\infty(r)\,dr
\asymp K_\infty(u).
$$

把积分在 $$u/2$$ 处切开，每一半里总有一个时间间隔不小于 $$u/2$$；核是递减的，对应的因子不超过 $$K_\infty(u/2)$$，另一个因子积出总质量。核按幂律衰减，时间减半只改变常数倍。所以两轮噪声至多是第一轮的常数倍再乘 $$\gamma_{\max}$$，更多轮按几何级数缩小。由 $$K_M\le K_\infty$$，上界就是 $$\delta_M+e_M+\mathcal T_\infty b$$ 的常数倍。一轮噪声已经给出了正确的量级。

### 把幂律代进积分

现在下界用的是有限核，上界用的是无限核。时间间隔超过 $$M^\beta$$ 的部分，无限核也只剩

$$
\int_{M^\beta}^\infty K_\infty(u)\,du
\asymp\int_{M^\beta}^\infty u^{-(2-1/\beta)}\,du
\asymp M^{1-\beta}.
$$

学习率和 $$b$$ 都有界，所以这部分对上界的贡献至多是这个量级。在困难区间 $$s\le 1-1/\beta$$，即 $$s\beta\le\beta-1$$，有 $$M^{1-\beta}\le M^{-s\beta}$$，它被截断损失吸收，而下界里本来就有截断损失。所以在这个区间可以在整个积分里用无限核。

最后，把第 4 节的 $$\delta_M+e_M(r)\asymp M^{-s\beta}+(1+r)^{-s}$$ 代入积分。积分里的常数项 $$M^{-s\beta}$$ 因为核的总质量有限，至多再贡献一个同阶的量。合起来便得到

$$
\begin{aligned}
\bar E(t)&\asymp M^{-s\beta}+(1+t)^{-s}\\
&\quad+\int_0^t
\frac{\gamma(r)\bigl[(1+r)^{-s}+\sigma^2\bigr]}
     {(1+t-r)^{2-1/\beta}}\,dr .
\end{aligned}
$$

这就是论文定理 4.2 在保留前若干个特征方向、且处在困难区间时的形式。前两项是第 4 节的确定性幂律；积分项是 SGD 的噪声，时刻 $$r$$ 注入的量正比于 $$\gamma(r)$$ 乘以当时的损失，再按遗忘核衰减到时刻 $$t$$。这里用高斯特征把方差逐项算了出来；论文在更一般的四阶矩条件下，为内禀时间 SDE 得到了相应的界。总体损失还要加上不可约的标签损失 $$\sigma^2/2$$。[Li 等，*Functional Scaling Laws in Kernel Regression*](https://arxiv.org/html/2509.19189v4#S4.SS1)

## 10. 学习率调度在积分里起什么作用

先看有效学习率 $$\gamma$$ 恒定、标签噪声方差为正常数的情况。只看标签噪声这一项，它对积分的贡献是

$$
\gamma\sigma^2\int_0^t (1+u)^{-(2-1/\beta)}\,du
\;\xrightarrow{t\to\infty}\;
\gamma\sigma^2\,\frac{\beta}{\beta-1}.
$$

于是标签噪声会留下量级为 $$\gamma\sigma^2$$ 的损失平台。若总共用掉 $$D$$ 个新样本，每步用 $$B$$ 个样本、走 $$\eta=\gamma B$$ 的内禀时间，所以 $$t=\gamma D$$。当模型足够大、随机项以标签噪声为主时，平衡两项：

$$
(\gamma D)^{-s}\asymp \gamma\sigma^2
\quad\Longrightarrow\quad
\gamma\asymp D^{-s/(1+s)},\qquad
\bar E\asymp D^{-s/(1+s)} .
$$

这里把正的 $$\sigma^2$$ 视为固定。学习率大一些，内禀时间就走得更远，但训练快结束时仍在注入更多噪声。让学习率下降，可以减弱后期的注入，让早先的噪声继续消退。这就是为什么要保留整个积分：累计步长告诉我们梯度流走了多远，有效学习率的历史告诉我们还有多少噪声留了下来。

---

## 参考文献

- Li, B., Chen, F., Huang, Z., Wang, L., & Wu, L. (2025). [Functional Scaling Laws in Kernel Regression: Loss Dynamics and Learning Rate Schedules](https://arxiv.org/abs/2509.19189). *arXiv:2509.19189*.

<details>
<summary>Cite this post</summary>
<p>If you find this post useful in your work, you can cite it as:</p>
<blockquote>
<p>Chi, Yuhan. “From a Quadratic Hessian to a Functional Scaling Law.” November 29, 2026. <a href="https://yuhanchi.github.io/writing/functional-scaling-law/">https://yuhanchi.github.io/writing/functional-scaling-law/</a></p>
</blockquote>
<p>This post follows and re-derives parts of the Functional Scaling Law paper. To cite the underlying result, please cite <a href="https://arxiv.org/abs/2509.19189">Li et al., 2025</a>. To cite this post, use the following BibTeX entry:</p>
{% raw %}<pre><code class="language-bibtex">@misc{chi2026functionalscaling,
  author = {Chi, Yuhan},
  title = {{From a Quadratic Hessian to a Functional Scaling Law}},
  year = {2026},
  month = nov,
  howpublished = {Blog post},
  url = {https://yuhanchi.github.io/writing/functional-scaling-law/}
}</code></pre>{% endraw %}
</details>
