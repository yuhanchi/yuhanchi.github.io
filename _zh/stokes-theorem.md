---
title: "第二型积分与 Stokes 定理的本质"
date: "2026-12-28"
slug: "stokes-theorem"
description: "第二型曲线、曲面积分量的是有向的小块，只需要定向，不需要长度和面积。微分形式把这件事写成代数，d 是小格子边界上积分的密度。于是 Newton–Leibniz、Green、Stokes、Gauss 都是同一句话：把区域切成小格子，内部的边界两两抵消。最后讨论 d² = 0、闭而不恰当的形式，以及高维推广。"
category: "tech"
tags: ["mathematics", "analysis", "differential-forms"]
math: true
preview_image: "/assets/img/posts/stokes-theorem/stokes-cells.png"
preview_alt: "左边是一个小格子及其逆时针的边界；右边是 3×3 个小格子，内部每条边上有两个方向相反的箭头，只有外边界保留下来。"
---

<link rel="stylesheet" href="{{ '/assets/css/mathviz.css' | relative_url }}">

数学分析课上，第二型曲线积分、第二型曲面积分、Green 公式、Gauss 公式、Stokes 公式通常分好几节讲，每一个都有自己的记号、自己的定向约定，还有一张“什么时候取正号”的规则表。学完以后，公式能记住，却不太说得清它们为什么成立，又为什么长得这么像。

这篇文章想讲清楚：它们都是同一个定理

$$
\int_{\partial M}\omega=\int_M d\omega ,
$$

而这个定理背后的想法相当朴素：**把区域切成很多小格子，把每个小格子边界上的积分加起来。内部的每条边（每个面）都被相邻的两个格子以相反的方向各走一次，两两抵消，最后只剩外边界。** 至于 $$d$$，它就是“小格子边界上的积分除以小格子的大小”。文章剩下的部分，都是在把这两句话说准确。

<figure>
  <img src="{{ '/assets/img/posts/stokes-theorem/stokes-cells.png' | relative_url }}" alt="左边是一个小格子及其逆时针的边界；右边是 3×3 个小格子，内部每条边上有两个方向相反的箭头，只有外边界保留下来。" width="1672" height="790" loading="lazy">
  <figcaption><strong>图 1.</strong> 整篇文章的图景。左：一个小格子 \(C_j\) 边界上的积分，近似等于 \(d\omega\) 在这个格子上的值（第 3 节）。右：把区域 \(M\) 切成格子后，内部的边被两个相邻格子以相反方向各走一次（灰色箭头成对抵消），只剩外边界 \(\partial M\)（第 4 节）。</figcaption>
</figure>

路线如下。第 1 节说明第二型积分量的是“有向的小块”，它只需要定向，不需要长度和面积。第 2 节把“吃进一个有向小块、吐出一个数”写成代数，这就是微分形式；楔积就是带符号的面积。第 3 节说明 $$d$$ 是小格子边界上积分的密度。第 4 节用切格子证明 Stokes 定理，并说明 Newton–Leibniz、Green、Stokes、Gauss 公式是它在不同维数下的样子。第 5 节讲 $$d^2=0$$ 与“边界没有边界”。第 6 节讲闭而不恰当的形式：积分可以看见区域里的洞。第 7 节讲高维：三维空间里的旋度其实是一个巧合。

文中有四个可以拖动的小实验，所有数值都是在浏览器里实时算出来的。

### 符号表

| 符号 | 含义 |
| --- | --- |
| $$n,\ k$$ | 所在空间 $$\mathbb R^n$$ 的维数；微分形式的次数，也就是积分区域的维数。 |
| $$M,\ \partial M$$ | 有向的 $$k$$ 维区域（曲线、曲面、立体……），及其带诱导定向的边界。 |
| $$F=(P,Q,R)$$ | 向量场；平面上只用 $$(P,Q)$$。 |
| $$\omega,\ \eta$$ | 微分形式。$$k$$ 次形式在每一点吃进 $$k$$ 个向量，输出一个数。 |
| $$dx,\ dy,\ dz$$ | 坐标 1-形式：$$dx(v)=v_1$$，即取出向量 $$v$$ 的 $$x$$ 分量。 |
| $$\wedge$$ | 楔积。例如 $$dx\wedge dy\,(u,v)=u_1v_2-u_2v_1$$。 |
| $$d,\ \partial$$ | 外微分（$$k$$ 次形式 $$\to$$ $$k+1$$ 次形式）；取边界（$$k$$ 维区域 $$\to$$ $$k-1$$ 维区域）。 |
| $$C_j,\ \varepsilon$$ | 切出来的第 $$j$$ 个小格子；小格子的边长。 |
| $$T,\ \mathbf n,\ ds,\ dS$$ | 单位切向量、单位法向量、弧长元、面积元（第一型积分用到的度量概念）。 |
| $$\Phi^*\omega$$ | 形式 $$\omega$$ 沿映射 $$\Phi$$ 的拉回，即换元之后的形式。 |

## 1. 第二型积分量的是什么

先看第一型曲线积分 $$\int_C f\,ds$$：把曲线切成小段，每一段的长度乘以那里的密度 $$f$$，加起来。它不关心方向，从 $$A$$ 走到 $$B$$ 和从 $$B$$ 走到 $$A$$ 得到同一个数。但它需要“长度”，也就是需要一把尺子。

第二型曲线积分 $$\int_C P\,dx+Q\,dy+R\,dz$$ 则是另一回事。把曲线切成小段，每一段是一个有向的小位移 $$\Delta r=(\Delta x,\Delta y,\Delta z)$$；场在这一小段上“吃”进这个位移，给出一个数 $$P\Delta x+Q\Delta y+R\Delta z$$；再把这些数加起来。物理上，这就是力沿路径做的功。反过来走，每个 $$\Delta r$$ 都变号，整个积分也变号。

关键在于，$$P\Delta x+Q\Delta y+R\Delta z$$ 是 $$\Delta r$$ 的**线性函数**。第二型积分的被积对象不是“一个函数乘以长度”，而是“一个把小位移变成数的线性函数”。

换元时，这个区别更明显。设曲线参数化为 $$r(t)$$，$$t\in[a,b]$$：

$$
\int_C f\,ds=\int_a^b f(r(t))\,\lvert r'(t)\rvert\,dt,
\qquad
\int_C F\cdot dr=\int_a^b F(r(t))\cdot r'(t)\,dt .
\tag{1}
$$

左边要取绝对值 $$\lvert r'(t)\rvert$$（长度），换一个反向的参数不改变结果；右边没有绝对值，$$r'(t)$$ 自己带着方向，参数反向，积分就变号。

曲面上也一样。教材常把第二型曲面积分写成 $$\iint_S F\cdot \mathbf n\,dS$$：先求单位法向量，再乘面积元。但如果曲面参数化为 $$r(u,v)$$，那么

$$
\mathbf n=\frac{r_u\times r_v}{\lvert r_u\times r_v\rvert},\qquad dS=\lvert r_u\times r_v\rvert\,du\,dv,
$$

两者相乘时长度恰好消掉：

$$
F\cdot \mathbf n\,dS=F\cdot(r_u\times r_v)\,du\,dv=\det\,[F,\ r_u,\ r_v]\,du\,dv .
\tag{2}
$$

也就是说，第二型曲面积分其实既不需要单位法向量，也不需要面积。它只需要由 $$r_u$$、$$r_v$$ 张成的小平行四边形，以及这两条边的先后次序（定向）。单位法向量和 $$dS$$ 是先引入一个度量、再把它消掉的绕路。

这是第一个要点：**第一型积分量的是“大小”，需要度量，与方向无关；第二型积分量的是“有向的小块”，不需要度量，方向反了就变号。** 换元时，前者乘 Jacobian 行列式的绝对值，后者乘行列式本身。

<figure class="mv-figure">
  <div class="mv" data-mv="line-integral"></div>
  <figcaption><strong>实验 1.</strong> 拖动曲线的两个端点和两个控制点。曲线上的颜色表示每一小段的贡献 \(F\cdot\Delta r\) 的正负（橙色为正，蓝色为负）。在梯度场里，浅色的线是势函数 \(f\) 的等值线，积分只取决于端点；在旋转场里，端点不动、只改路径，积分也会变。点“反向”，积分变号。</figcaption>
</figure>

梯度场为什么只看端点？若 $$F=\nabla f$$，那么每一小段的贡献 $$F\cdot\Delta r\approx\Delta f$$ 就是 $$f$$ 在这一小段上的增量，加起来逐项相消（望远镜求和），只剩 $$f(B)-f(A)$$。这是全文第一次出现“中间的项两两抵消，只剩边界”，后面还会反复出现。

从图上看，$$df$$ 就是 $$f$$ 的一叠等值线：曲线每穿过一条等值线，积分就增加（或减少）一个固定的量。一般的 1-形式 $$P\,dx+Q\,dy$$ 在每一点附近仍然可以画成一叠平行的短线（值越大，线越密），但这些局部的叠片不一定能拼成某一个函数的等值线。能不能拼起来，正是第 3 节的 $$d$$ 要回答的问题。

## 2. 微分形式：把“吃有向小块”写成代数

**1-形式。** $$dx$$ 是一台机器：吃进一个向量 $$v$$，吐出它的 $$x$$ 分量 $$v_1$$。于是 $$P\,dx+Q\,dy+R\,dz$$ 在每一点 $$p$$ 是一个线性函数 $$v\mapsto P(p)v_1+Q(p)v_2+R(p)v_3$$。沿曲线的积分定义为：把曲线切成小位移 $$\Delta r_i$$，求和 $$\sum_i\omega_{p_i}(\Delta r_i)$$，再取极限。这正是第二型曲线积分，记号 $$\int P\,dx+Q\,dy+R\,dz$$ 一直说的就是这件事。

**2-形式。** 曲面被切成小平行四边形，每一块由两条有向的边 $$u,v$$ 张成。我们想要一台机器 $$\omega_p(u,v)$$，输出“穿过这一块的量”。对它只提两个要求：

1. 对 $$u$$ 和 $$v$$ 分别线性（小块的边加倍，流量加倍；相邻的小块可以拼接）；
2. $$\omega(v,v)=0$$：两条边共线的平行四边形是扁的，没有面积，也就没有流量。

由这两条，

$$
0=\omega(u+v,u+v)=\omega(u,u)+\omega(u,v)+\omega(v,u)+\omega(v,v)=\omega(u,v)+\omega(v,u),
$$

所以 $$\omega(u,v)=-\omega(v,u)$$。反对称性不是人为规定的，而是被“扁的小块为零”逼出来的：交换两条边的顺序，就是翻转小块的定向。

在平面上，满足这两条要求的机器由它在 $$(e_1,e_2)$$ 上的值唯一决定，因此彼此只差一个倍数。标准的那一个是

$$
dx\wedge dy\,(u,v)=\det\begin{pmatrix}u_1&v_1\\u_2&v_2\end{pmatrix}=u_1v_2-u_2v_1 ,
\tag{3}
$$

也就是 $$u,v$$ 张成的平行四边形的**有向面积**：从 $$u$$ 逆时针转到 $$v$$ 为正，顺时针为负。

<figure class="mv-figure">
  <div class="mv" data-mv="wedge"></div>
  <figcaption><strong>实验 2.</strong> 拖动 \(u\) 和 \(v\) 的端点。读数是 \(dx\wedge dy\,(u,v)\)：从 \(u\) 逆时针转到 \(v\) 时为正（橙色），顺时针为负（蓝色），共线时为零。交换 \(u,v\) 就是翻转小块的定向。</figcaption>
</figure>

到了三维空间，一个小平行四边形可以往三个坐标平面上投影。它在 $$yz$$、$$zx$$、$$xy$$ 平面上影子的有向面积分别是

$$
dy\wedge dz\,(u,v),\qquad dz\wedge dx\,(u,v),\qquad dx\wedge dy\,(u,v),
$$

恰好就是叉积 $$u\times v$$ 的三个分量。于是

$$
\big(P\,dy\wedge dz+Q\,dz\wedge dx+R\,dx\wedge dy\big)(u,v)=F\cdot(u\times v)=\det\,[F,u,v],
\tag{4}
$$

与式 (2) 一致。这就是第二型曲面积分 $$\iint P\,dy\,dz+Q\,dz\,dx+R\,dx\,dy$$ 的被积表达式。

<figure>
  <img src="{{ '/assets/img/posts/stokes-theorem/two-form-shadows.png' | relative_url }}" alt="三维空间中一个由 u、v 张成的蓝色小平行四边形，以及它在 xy、yz、zx 三个坐标平面上的三个影子，分别标为 dx∧dy、dy∧dz、dz∧dx。" width="1218" height="1218" loading="lazy" style="max-width: min(100%, 28rem)">
  <figcaption><strong>图 2.</strong> 一个有向小平行四边形 \((u,v)\) 和它在三个坐标平面上的影子。2-形式 \(P\,dy\wedge dz+Q\,dz\wedge dx+R\,dx\wedge dy\) 就是把三个影子的有向面积按 \((P,Q,R)\) 加权求和；这三个有向面积恰好是 \(u\times v\) 的三个分量。</figcaption>
</figure>

顺便澄清一个常见的困惑。第二型曲面积分里写的 $$dy\,dz$$，教材往往另外说明“这里 $$dy\,dz$$ 与 $$dz\,dy$$ 差一个负号”；而重积分 $$\iint f\,dx\,dy$$ 里的 $$dx\,dy$$ 却可以随便交换。原因是两者根本不是同一个东西：前者是楔积 $$dy\wedge dz$$，带符号；后者是不带符号的面积 $$\lvert dx\wedge dy\rvert$$。

**一般的 $$k$$-形式**在每一点吃进 $$k$$ 个向量，对每个变量线性，并且只要有两个向量相同就为零（因此交换任意两个向量会变号）。在 $$\mathbb R^n$$ 中，基本的 $$k$$-形式是 $$dx_{i_1}\wedge\cdots\wedge dx_{i_k}$$（$$i_1<\cdots<i_k$$），它在 $$(v_1,\dots,v_k)$$ 上的值，是这 $$k$$ 个向量在第 $$i_1,\dots,i_k$$ 个坐标张成的 $$k$$ 维坐标平面上投影的有向体积，也就是对应的 $$k\times k$$ 子式。这样的基本形式共有 $$\binom nk$$ 个，一般的 $$k$$-形式是它们以函数为系数的线性组合。

**换元为什么自动正确。** 设 $$\Phi:U\to M$$ 是 $$k$$ 维区域 $$M$$ 的一个保持定向的参数化，$$u=(u_1,\dots,u_k)\in U$$，则

$$
\int_M\omega=\int_U\Phi^*\omega=\int_U \omega_{\Phi(u)}\Big(\frac{\partial\Phi}{\partial u_1},\dots,\frac{\partial\Phi}{\partial u_k}\Big)\,du_1\cdots du_k .
\tag{5}
$$

形式吃进的正是参数方向上的 $$k$$ 个切向量，行列式会自动出现，而且带着符号。特别地，当 $$k=n$$ 时，

$$
\Phi^*(dx_1\wedge\cdots\wedge dx_n)=\det D\Phi\;du_1\wedge\cdots\wedge du_n .
$$

所以第二型积分不需要另外记“乘以 Jacobian 的绝对值”这条规则：形式本身就知道自己在换元时怎样变。

## 3. d：小格子边界上积分的密度

现在到了核心。取平面上的 1-形式 $$\omega=P\,dx+Q\,dy$$，以及一个左下角在 $$(x,y)$$、边长为 $$\varepsilon$$ 的小正方形 $$S_\varepsilon$$，沿逆时针方向绕它的边界走一圈。四条边的贡献，精确到一阶，是：

- 底边（向右）：$$+P(x,y)\,\varepsilon$$；顶边（向左）：$$-P(x,y+\varepsilon)\,\varepsilon$$；
- 右边（向上）：$$+Q(x+\varepsilon,y)\,\varepsilon$$；左边（向下）：$$-Q(x,y)\,\varepsilon$$。

相对的两条边方向相反，所以留下的是**差**：顶边与底边之差给出 $$-\partial_yP\,\varepsilon^2$$，右边与左边之差给出 $$\partial_xQ\,\varepsilon^2$$。合起来（$$P,Q$$ 为 $$C^1$$ 时，由 Taylor 展开严格成立）：

$$
\oint_{\partial S_\varepsilon}P\,dx+Q\,dy=\Big(\frac{\partial Q}{\partial x}-\frac{\partial P}{\partial y}\Big)\varepsilon^2+o(\varepsilon^2).
\tag{6}
$$

<figure>
  <img src="{{ '/assets/img/posts/stokes-theorem/circulation-square.png' | relative_url }}" alt="一个边长为 ε 的小正方形，四条边上标着逆时针方向的贡献：底边 +P(x,y)ε，顶边 −P(x,y+ε)ε，右边 +Q(x+ε,y)ε，左边 −Q(x,y)ε；下方写着它们的和约等于 (∂Q/∂x − ∂P/∂y)ε²。" width="1024" height="690" loading="lazy" style="max-width: min(100%, 30rem)">
  <figcaption><strong>图 3.</strong> 沿小正方形逆时针走一圈。相对的两条边方向相反，几乎抵消；剩下的差正比于偏导数，于是出现了式 (6)。</figcaption>
</figure>

于是我们**定义** $$d\omega$$ 为这样一个 2-形式：它在小正方形上的值，就是 $$\omega$$ 沿这个小正方形边界的积分的主部：

$$
d(P\,dx+Q\,dy)=\Big(\frac{\partial Q}{\partial x}-\frac{\partial P}{\partial y}\Big)\,dx\wedge dy .
\tag{7}
$$

一般情形也一样。对 $$C^1$$ 的 $$k$$-形式 $$\omega$$，可以证明

$$
d\omega_p(v_0,\dots,v_k)=\lim_{h\to0}\frac{1}{h^{k+1}}\int_{\partial P_h}\omega ,
\tag{8}
$$

其中 $$P_h$$ 是以 $$p$$ 为顶点、由 $$hv_0,\dots,hv_k$$ 张成的小平行多面体，其边界带诱导定向。换句话说，**$$d\omega$$ 就是“$$\omega$$ 沿小块边界的积分”的局部密度。** 教材里的计算规则

$$
d\Big(\sum_I f_I\,dx_I\Big)=\sum_I df_I\wedge dx_I,\qquad df=\sum_i\frac{\partial f}{\partial x_i}\,dx_i
$$

只是把“相对的面方向相反、相减得到偏导数”紧凑地写成代数。例如 $$d(P\,dx)=dP\wedge dx=(P_x\,dx+P_y\,dy)\wedge dx=-P_y\,dx\wedge dy$$，与式 (7) 一致。

在每一个维数上看看这句话说的是什么：

- **0-形式**（函数 $$f$$）：一小段有向线段从 $$p$$ 到 $$p+\varepsilon v$$，它的“边界”是终点减起点。$$f$$ 在这个边界上的“积分”是 $$f(p+\varepsilon v)-f(p)\approx df(\varepsilon v)$$。这就是导数，$$d$$ 就是梯度。
- **1-形式**：小正方形边界上的环量。在 $$\mathbb R^3$$ 中，对三个坐标平面各算一次，得到
  $$d(P\,dx+Q\,dy+R\,dz)=(R_y-Q_z)\,dy\wedge dz+(P_z-R_x)\,dz\wedge dx+(Q_x-P_y)\,dx\wedge dy$$，三个系数正是 $$\nabla\times F$$ 的三个分量。旋度就是三个坐标平面上的环量密度。
- **2-形式**：小立方体表面向外的通量。相对的两个面外法向相反，留下的又是差，于是
  $$d(P\,dy\wedge dz+Q\,dz\wedge dx+R\,dx\wedge dy)=(P_x+Q_y+R_z)\,dx\wedge dy\wedge dz$$。散度就是向外通量的密度。

梯度、旋度、散度是同一个 $$d$$ 作用在不同次数的形式上。

## 4. Stokes 定理：切格子，内边抵消

有了 $$d$$ 的这个含义，定理几乎是自明的。把 $$k$$ 维区域 $$M$$ 切成很多小格子 $$C_j$$：

$$
\int_M d\omega\;\approx\;\sum_j d\omega(C_j)\;\approx\;\sum_j\int_{\partial C_j}\omega\;=\;\int_{\partial M}\omega .
\tag{9}
$$

第一个约等号是 Riemann 和。第二个约等号是 $$d$$ 的定义 (8)：每个格子的误差是 $$o(\varepsilon^k)$$，格子数是 $$O(\varepsilon^{-k})$$，总误差趋于零（严格地说，需要误差对所有格子一致地小，这在 $$\omega$$ 为 $$C^1$$、$$M$$ 紧时成立）。最后一个等号是**精确的**：内部的每一个面都恰好是两个相邻格子的公共面，两边的诱导定向相反，积分抵消；只有落在 $$\partial M$$ 上的面不被抵消，而且它们的定向拼起来正好是 $$\partial M$$ 的定向。令 $$\varepsilon\to0$$，两个约等号都变成等号。

<figure class="mv-figure">
  <div class="mv" data-mv="stokes-cells"></div>
  <figcaption><strong>实验 3.</strong> 正方形区域被切成 \(N\times N\) 个小格子，每个格子按它边界上的环量 \(\oint_{\partial C_j}\omega\) 着色。无论 \(N\) 取多少，所有格子环量之和都精确等于外边界上的环量。\(N\) 变大时，每个格子的环量越来越接近“中心处的 \(Q_x-P_y\) 乘以面积”，于是金色的和趋于 \(\iint d\omega\)。切换到涡旋场，看看包含原点的那个格子。</figcaption>
</figure>

如果想要一个不依赖“切格子”图景的严格证明，也只需要在单位立方体上做一次。取 $$[0,1]^k$$ 和 $$(k-1)$$-形式 $$\omega=f\,dx_2\wedge\cdots\wedge dx_k$$，则 $$d\omega=\partial_1f\,dx_1\wedge\cdots\wedge dx_k$$。由 Fubini 定理和一元的 Newton–Leibniz 公式，

$$
\int_{[0,1]^k}d\omega=\int_{[0,1]^{k-1}}\Big(\int_0^1\partial_1f\,dx_1\Big)dx_2\cdots dx_k=\int_{[0,1]^{k-1}}\big[f(1,x')-f(0,x')\big]\,dx' .
$$

另一边，在 $$x_j$$ 为常数（$$j\ge2$$）的那些面上 $$dx_j=0$$，$$\omega$$ 的积分为零；只剩 $$x_1=1$$ 和 $$x_1=0$$ 两个面，诱导定向分别为正和负，恰好给出同一个式子。其余分量同理。所以**立方体上的 Stokes 定理，就是一个变量上的 Newton–Leibniz 公式，再在其余变量上用 Fubini 积分。** 对一般的 $$M$$，因为 $$d$$ 与拉回可交换（$$\Phi^*d\omega=d\,\Phi^*\omega$$），定理可以从立方体搬到它的光滑像上，再用单位分解把这些小片粘起来，粘合处的内部边界同样两两抵消。这里需要 $$M$$ 紧、边界分片光滑等正则性条件；只靠“切格子”的图景，并不能处理分形那样粗糙的边界。

**诱导定向**只有一条规则：**外法向在前**。$$\partial M$$ 上的一组切向量 $$(v_1,\dots,v_{k-1})$$ 是正向的，当且仅当 $$(\mathbf n_{\text{外}},v_1,\dots,v_{k-1})$$ 是 $$M$$ 的正向。平面区域上，这就是“沿边界走，区域在左手边”；曲面上，这就是右手定则；立体上，这就是“取外法向”。三条看起来不同的约定，是同一条规则。

把定理放到不同的维数下，就得到那张熟悉的表：

| 空间 | 形式次数 | $$M$$ 与 $$\partial M$$ | 公式 | 名字 |
| --- | --- | --- | --- | --- |
| $$\mathbb R^1$$ | 0 | 区间与两个端点 | $$\int_a^b f'(x)\,dx=f(b)-f(a)$$ | Newton–Leibniz |
| $$\mathbb R^n$$ | 0 | 曲线与两个端点 | $$\int_C\nabla f\cdot dr=f(B)-f(A)$$ | 梯度定理 |
| $$\mathbb R^2$$ | 1 | 平面区域与边界曲线 | $$\iint_D(Q_x-P_y)\,dx\,dy=\oint_{\partial D}P\,dx+Q\,dy$$ | Green |
| $$\mathbb R^3$$ | 1 | 曲面与边界曲线 | $$\iint_S(\nabla\times F)\cdot dS=\oint_{\partial S}F\cdot dr$$ | Stokes |
| $$\mathbb R^3$$ | 2 | 立体与闭曲面 | $$\iiint_V\nabla\cdot F\,dV=\oint_{\partial V}F\cdot dS$$ | Gauss |

## 5. d² = 0：边界没有边界

圆盘的边界是圆周，圆周没有端点；球体的边界是球面，球面没有边缘。一般地，

$$
\partial\partial M=\varnothing .
$$

从格子的角度看：一个格子的边界上，每一条“边的边”（例如立方体每个面的每条棱）都被两个相邻的面以相反的方向各算一次，于是抵消。

形式那一边对应的事实是 $$d\,d\omega=0$$。直接计算：

$$
d(df)=\sum_{i,j}\frac{\partial^2 f}{\partial x_j\partial x_i}\,dx_j\wedge dx_i=0,
$$

因为混合偏导数关于 $$i,j$$ 对称，而 $$dx_j\wedge dx_i$$ 关于 $$i,j$$ 反对称。（这需要 $$f$$ 是 $$C^2$$ 的；对一般的形式同理。）

这两件事其实是同一个事实，Stokes 定理把它们连在一起：对任意小区域 $$M$$，

$$
\int_M dd\omega=\int_{\partial M}d\omega=\int_{\partial\partial M}\omega=0,
$$

而一个连续的形式若在所有小区域上的积分都是零，它本身就是零。在 $$\mathbb R^3$$ 的语言里，$$d^2=0$$ 就是教材里两个“算一算就知道”的恒等式：

$$
\nabla\times(\nabla f)=0,\qquad \nabla\cdot(\nabla\times F)=0 .
$$

它们的含义是：梯度场绕任何小闭曲线的环量为零（闭曲线是某个小曲面的边界，而 $$df$$ 在闭曲线上的积分等于 $$f$$ 在“闭曲线的边界”上的值，可闭曲线没有边界）；旋度场穿过任何小闭曲面的通量为零。

## 6. 闭而不恰当：积分能看见洞

称 $$\omega$$ 是**闭的**，如果 $$d\omega=0$$；称它是**恰当的**，如果存在 $$\eta$$ 使 $$\omega=d\eta$$。由 $$d^2=0$$，恰当一定闭。反过来呢？在局部（例如任何星形区域上）是对的，这是 Poincaré 引理。在整体上则不一定。经典的例子是

$$
\omega=\frac{-y\,dx+x\,dy}{x^2+y^2}\qquad\text{定义在}\ \mathbb R^2\setminus\{0\}\ \text{上}.
\tag{10}
$$

直接验证 $$d\omega=0$$。在局部，$$\omega=d\theta$$，$$\theta$$ 是极角。可是 $$\theta$$ 不能在整个去心平面上连续地定义：绕原点转一圈，它会多出 $$2\pi$$。相应地，

$$
\oint_{\text{单位圆}}\omega=2\pi\neq0 .
$$

如果 $$\omega$$ 在整个定义域上等于某个 $$df$$，它沿闭曲线的积分就应该是零，所以 $$\omega$$ 不是恰当的。

为什么 Stokes 定理在这里管不住它？单位圆确实是单位圆盘的边界，可是圆盘含有原点，不在 $$\omega$$ 的定义域里。不包含原点的闭曲线，围出的区域整个落在定义域里，Stokes 定理给出积分为零；包含原点的闭曲线，积分等于 $$2\pi$$ 乘以它绕原点的圈数。在不越过原点的前提下连续变形曲线，积分不变，因为新旧两条曲线之间扫过的区域上 $$d\omega=0$$。

<figure class="mv-figure">
  <div class="mv" data-mv="winding"></div>
  <figcaption><strong>实验 4.</strong> 浅色射线是 \(\theta\) 的等值线，也就是 \(d\theta\) 的“叠片”。它们都从原点这个洞里发出，所以拼不成一个整体的函数。拖动闭曲线上的点：只有把曲线拉过原点时，积分才会跳变。点“沿曲线走一圈”，看累计的角度。</figcaption>
</figure>

实验 3 的涡旋场是同一件事：每个格子中心处 $$d\omega=0$$，可边界积分是 $$2\pi$$，这 $$2\pi$$ 全部来自包含原点的那一个格子，因为在那个格子上，式 (6) 的前提（$$\omega$$ 在格子上光滑）不成立。

这件事可以推得很远。“闭形式”模去“恰当形式”得到的空间（de Rham 上同调）数的正是区域里各个维数的洞。在 $$\mathbb R^3\setminus\{0\}$$ 上，2-形式

$$
\frac{x\,dy\wedge dz+y\,dz\wedge dx+z\,dx\wedge dy}{(x^2+y^2+z^2)^{3/2}}
$$

是闭的但不恰当：它穿过任何包住原点的闭曲面的通量都是 $$4\pi$$，穿过不包住原点的闭曲面的通量都是零。这就是点电荷的 Gauss 定律。积分的值由两部分决定：一部分是局部的，由 $$d\omega$$ 决定；另一部分是整体的，由区域的拓扑决定。

## 7. 高维：三维的旋度是一个巧合

在 $$\mathbb R^3$$ 中，各次形式的分量个数是 $$1,3,3,1$$。因为 1-形式和 2-形式都恰好有 3 个分量，我们可以把它们都“伪装”成向量场：

- 1-形式 $$P\,dx+Q\,dy+R\,dz$$ $$\leftrightarrow$$ 向量场 $$F$$（用来算功，$$F\cdot dr$$）；
- 2-形式 $$P\,dy\wedge dz+Q\,dz\wedge dx+R\,dx\wedge dy$$ $$\leftrightarrow$$ 向量场 $$F$$（用来算通量，$$F\cdot dS$$）；
- 3-形式 $$\rho\,dx\wedge dy\wedge dz$$ $$\leftrightarrow$$ 函数 $$\rho$$。

在这套对应下，$$d$$ 依次变成 grad、curl、div。但第二条对应用到了度量和定向（这就是 Hodge 星算子 $$\star$$），而且它能成立只是因为 $$\binom31=\binom32$$。旋度本来是一个 2-形式，穿着向量的衣服。这也是它被称为“赝向量”的原因：在镜面反射下，它不像速度那样变换，因为把 2-形式翻译成向量这一步依赖于定向，而镜面反射翻转了定向。

<figure>
  <img src="{{ '/assets/img/posts/stokes-theorem/form-dimensions.png' | relative_url }}" alt="两行方框。上行 R³：Ω⁰、Ω¹、Ω²、Ω³，分量数 1、3、3、1，箭头 d 分别标为 grad、curl、div。下行 R⁴：Ω⁰ 到 Ω⁴，分量数 1、4、6、4、1，Ω² 下方标着 6 = C(4,2)。" width="1470" height="460" loading="lazy">
  <figcaption><strong>图 4.</strong> 各次形式的分量个数是二项式系数。在 \(\mathbb R^3\) 中，\(\Omega^1\) 和 \(\Omega^2\) 都是 3 维的，所以都能被当成向量场，\(d\) 依次被叫作 grad、curl、div。在 \(\mathbb R^4\) 中，2-形式有 6 个分量，“旋度是一个向量”的说法就不成立了，但 \(d\) 照常工作。</figcaption>
</figure>

到了 $$\mathbb R^4$$，分量个数是 $$1,4,6,4,1$$。一个 1-形式的 $$d$$ 是有 6 个分量的 2-形式，不再能当成向量。电磁学就是一个例子：在时空中，电磁势 $$A$$ 是 1-形式，电磁场 $$F=dA$$ 是 2-形式，它的 6 个分量正好是电场的 3 个分量加上磁场的 3 个分量。$$dF=ddA=0$$ 一句话就包含了两条 Maxwell 方程（$$\nabla\cdot B=0$$ 和 Faraday 电磁感应定律）；另外两条需要用到 Hodge 星算子，写成 $$d\star F=\star J$$（相差的符号和单位取决于约定）。

一般的 Stokes 定理是：设 $$M$$ 是 $$\mathbb R^n$$（或任意光滑流形）中紧的、有向的 $$k$$ 维带边流形，$$\omega$$ 是 $$C^1$$ 的 $$(k-1)$$-形式，则

$$
\int_{\partial M}\omega=\int_M d\omega .
\tag{11}
$$

最后，换一个角度读这个式子。把“在区域 $$M$$ 上积分形式 $$\omega$$”看成一种配对 $$\langle M,\omega\rangle=\int_M\omega$$，式 (11) 就是

$$
\langle\partial M,\ \omega\rangle=\langle M,\ d\omega\rangle .
$$

$$d$$ 是 $$\partial$$ 的**伴随**，就像矩阵的转置。在格子的层面上，这甚至可以写成真正的矩阵：把每个格子、每条边编号，$$\partial$$ 是一个由 $$0,\pm1$$ 组成的关联矩阵，作用在格子上；$$d$$ 就是它的转置，作用在“每条边上的积分值”上。实验 3 里每个格子的环量，算的正是这个离散的 $$d$$。于是 $$\partial^2=0$$ 与 $$d^2=0$$ 只是同一个矩阵等式取了转置。

一个高维的小例子。在 $$\mathbb R^n$$ 中取 $$(n-1)$$-形式

$$
\sigma=\sum_{i=1}^n(-1)^{i-1}x_i\,dx_1\wedge\cdots\wedge\widehat{dx_i}\wedge\cdots\wedge dx_n ,
$$

其中 $$\widehat{dx_i}$$ 表示去掉这一项。直接计算得 $$d\sigma=n\,dx_1\wedge\cdots\wedge dx_n$$；而在单位球面上，$$\sigma$$ 正好是面积元（因为位置向量就是单位外法向）。对单位球 $$B^n$$ 用 Stokes 定理：

$$
\lvert S^{n-1}\rvert=\int_{S^{n-1}}\sigma=\int_{B^n}d\sigma=n\,\lvert B^n\rvert .
$$

球面面积等于 $$n$$ 倍的球体积。这两个量具体是多少，要用到 Γ 函数，见[关于欧拉积分的那一篇]({% link _zh/euler-integrals.md %})。

## 小结

1. **第二型积分量的是有向的小块。** 它只需要定向，不需要尺子；换元时乘的是行列式本身，而不是它的绝对值。
2. **微分形式是“吃有向小块”的机器。** 反对称性来自“扁的小块为零”，楔积就是带符号的投影面积（体积）。
3. **$$d$$ 是边界积分的局部密度。** 梯度、旋度、散度是它在 0、1、2 次形式上的样子。
4. **Stokes 定理就是“内部边界两两抵消”。** Newton–Leibniz、Green、Stokes、Gauss 公式是它在不同维数下的样子；它们的定向约定都是“外法向在前”。
5. **$$d^2=0$$ 与 $$\partial^2=0$$ 互为对偶。** 闭而不恰当的形式记录了区域里的洞。

## 参考

- M. Spivak, *Calculus on Manifolds*, 1965. 第 4 章从立方体上的链出发证明 Stokes 定理。
- V. I. Arnold, *Mathematical Methods of Classical Mechanics*, 第 7 章，微分形式的几何直观。
- J. H. Hubbard and B. B. Hubbard, *Vector Calculus, Linear Algebra, and Differential Forms: A Unified Approach*. 用“小平行多面体”定义 $$d$$，即本文式 (8) 的思路。
- R. Bott and L. W. Tu, *Differential Forms in Algebraic Topology*. 第 1 章是 de Rham 上同调的入门。

<script defer src="{{ '/assets/js/mathviz/core.js' | relative_url }}"></script>
<script defer src="{{ '/assets/js/mathviz/stokes.js' | relative_url }}"></script>
