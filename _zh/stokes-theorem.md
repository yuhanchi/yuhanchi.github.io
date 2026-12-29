---
title: "d 是 ∂ 的转置：第二型积分与 Stokes 定理"
date: "2026-12-28"
slug: "stokes-theorem"
description: "Green、Gauss 和 Stokes 公式都把边界上的积分和内部的积分联系起来。把区域切成小块，就能看出沿切口的积分为什么抵消。可偏导数和它们前面的正负号又是从哪儿来的？"
category: "tech"
tags: ["mathematics", "analysis", "differential-forms"]
math: true
preview_image: "/assets/img/posts/stokes-theorem/stokes-cells.png"
preview_alt: "左边是一个小格子及其逆时针的边界；右边是 3×3 个小格子，内部每条边上有两个方向相反的箭头，只有外边界保留下来。"
---

<link rel="stylesheet" href="{{ '/assets/css/mathviz.css' | relative_url }}">

给我一个正方形，我就能沿着它的四条边走一圈。再给我一个给路径打分的规则，我就能用它给正方形打分。这里的映射到底朝哪个方向走？

## 反过来的箭头

从实向量空间 $$V$$ 出发。所有从 $$V$$ 到 $$\mathbb R$$ 的线性映射组成它的对偶空间 $$V^*$$。比如在平面上，给 $$dx$$ 一小步 $$(a,b)$$，它就返回 $$a$$，也就是这一步往东走了多远，往西走算负数。

现在有一个线性映射 $$A:V\to W$$，手里还有一个 $$\ell\in W^*$$。怎么用它来量 $$V$$ 里的向量 $$v$$？先让 $$v$$ 经过 $$A$$ 就行。

$$
\begin{array}{ccc}
V & \overset{A}{\longrightarrow} & W \\
v & \longmapsto & Av \\[4pt]
A^*\ell & \longleftarrow & \ell \\
V^* & \underset{A^*}{\longleftarrow} & W^*
\end{array}
$$

$$
(A^*\ell)(v)=\ell(Av).
$$

向量往右走，量向量的规则往左走。作用在规则上的这个映射就是**转置** $$A^*$$。

把 $$A$$ 换成 $$\partial$$，再读一遍这张图。上面一行，给定一个定向正方形 $$C$$，取它的边界。下面一行，从右边出发，手里的规则 $$I_\omega$$ 是沿一条路径对 $$\omega$$ 积分。

$$
\begin{array}{ccc}
C & \overset{\partial}{\longrightarrow} & \partial C \\[5pt]
I_{d\omega} & \underset{\partial^*}{\longleftarrow} & I_\omega
\end{array}
$$

$$
\int_C d\omega=\int_{\partial C}\omega .
$$

拿 $$\omega=x\,dy$$ 试试，沿单位正方形 $$[0,1]^2$$ 逆时针走一圈。上下两条边上 $$y$$ 不变，左边那条边上 $$x=0$$。只剩右边那条边，我们沿着它往上走，积出来是 $$1$$。绕着边走一圈，居然量出了面积。

Stokes 定理里让我觉得奇妙的是左下角。转置自然给了我们一个给曲面打分的规则。可这个分数，为什么能靠在曲面的**每一点**上算出一个东西，再把它积起来得到？这个东西又该怎么算？

## 第二型积分吃进去的是什么

取一条曲线 $$r(t)$$，$$t\in[a,b]$$，比较两种曲线积分：

$$
\int_C f\,ds=\int_a^b f(r(t))\,\lvert r'(t)\rvert\,dt,
\qquad
\int_C F\cdot dr=\int_a^b F(r(t))\cdot r'(t)\,dt .
$$

前一个里有 $$\lvert r'(t)\rvert$$。它量的是长度，所以需要一把尺子，而且不在乎曲线朝哪个方向走。后一个里是 $$r'(t)$$ 本身：哪里都没用到长度，曲线反过来走，符号就变。把曲线切成小步 $$\Delta r$$，第二型积分累加的是 $$F\cdot\Delta r$$，它是小步的线性函数。

曲面积分也一样。对曲面 $$r(u,v)$$，教材里的被积式 $$F\cdot\mathbf n\,dS$$ 是

$$
F\cdot\frac{r_u\times r_v}{\lvert r_u\times r_v\rvert}\;\lvert r_u\times r_v\rvert\,du\,dv=\det\,[F,\ r_u,\ r_v]\,du\,dv .
$$

单位法向量和面积元各带进来一个长度，两个长度正好约掉。剩下的是 $$r_u$$、$$r_v$$ 按这个顺序张成的小平行四边形。

所以第二型积分的被积式是一台吃"有向小块"的机器。在点 $$p$$，一个 $$k$$ 维小块由向量 $$v_1,\dots,v_k$$ 张成，机器返回一个数 $$\omega_p(v_1,\dots,v_k)$$。我们只要求两件事：对每个 $$v_i$$ 线性（一条边加倍，小块就加倍）；两条边相同时为零（压扁的小块没有体积）。第二条已经逼出了符号规则：

$$
0=\omega(u+v,u+v)=\omega(u,v)+\omega(v,u).
$$

这样的机器就是 $$k$$ 次微分形式。最基本的是 $$dx_{i_1}\wedge\cdots\wedge dx_{i_k}$$，它返回小块在 $$x_{i_1},\dots,x_{i_k}$$ 坐标平面上投影的有向体积（一个 $$k\times k$$ 子式）。在 $$\mathbb R^3$$ 里取 $$k=2$$，小块在三个坐标平面上的影子正好是 $$u\times v$$ 的三个分量，所以

$$
\big(P\,dy\wedge dz+Q\,dz\wedge dx+R\,dx\wedge dy\big)(u,v)=F\cdot(u\times v)=\det\,[F,u,v],
$$

就是上面的通量被积式。

<figure>
  <img src="{{ '/assets/img/posts/stokes-theorem/two-form-shadows.png' | relative_url }}" alt="三维空间中一个由 u、v 张成的蓝色小平行四边形，以及它在 xy、yz、zx 三个坐标平面上的三个影子，分别标为 dx∧dy、dy∧dz、dz∧dx。" width="1218" height="1218" loading="lazy" style="max-width: min(100%, 28rem)">
  <figcaption><strong>图 1.</strong> 有向平行四边形 \((u,v)\) 及其在三个坐标平面上的影子。\(\mathbb R^3\) 中的 2-形式用 \((P,Q,R)\) 给三块影子的有向面积加权；这三块面积就是 \(u\times v\) 的分量。</figcaption>
</figure>

这也解释了教材记号里的一个小疑问：通量积分里 $$dy\,dz$$ 和 $$dz\,dy$$ 差一个符号，二重积分里却有 $$dx\,dy=dy\,dx$$。前者是 $$dy\wedge dz$$，后者是不带符号的面积 $$\lvert dx\wedge dy\rvert$$。

积分 $$\int_M\omega$$ 是对 $$M$$ 越切越细时 $$\sum_j\omega_{p_j}(\text{第 } j \text{ 块})$$ 的极限。用参数化 $$\Phi$$ 时，小块由切向量 $$\partial\Phi/\partial u_i$$ 张成，Jacobi 行列式会连同符号自己出现，不需要"乘以 Jacobi 行列式的绝对值"这类额外规则。

## 区域与形式的配对

图的下半行可以搬到任意维。记

$$
I_\omega(M)=\langle M,\omega\rangle=\int_M\omega .
$$

它对 $$\omega$$ 线性。允许形式和之后，它对 $$M$$ 也线性：$$-M$$ 是反向定向的 $$M$$，$$M_1+M_2$$ 是两块合在一起。区域在一边，形式在另一边，像列向量和行向量，积分就是它们之间的乘积。

区域这一边有边界算子 $$\partial$$，把 $$k$$ 维区域变成 $$k-1$$ 维区域。它的定向只有一条规则：外法向放在最前面。$$(v_1,\dots,v_{k-1})$$ 是 $$\partial M$$ 的正定向，当且仅当 $$(\mathbf n_{\text{外}},v_1,\dots,v_{k-1})$$ 是 $$M$$ 的正定向。在平面里这是"沿边界走，区域在左手边"；在曲面上是右手定则；对立体是取外法向。

$$\partial$$ 是线性的，熟悉的抵消就是这个线性。把 $$M$$ 切成 $$M_1$$ 和 $$M_2$$，切口在 $$\partial M_1$$ 和 $$\partial M_2$$ 里各出现一次，定向相反，所以

$$
\partial M_1+\partial M_2=\partial M .
$$

固定 $$\omega$$。给我一个格子 $$C$$，我取它的边界，再沿边界积 $$\omega$$，就得到了一个关于 $$C$$ 的线性泛函。这就是 $$\partial$$ 的转置作用在 $$\omega$$ 给出的积分泛函上。能不能找出同一个形式 $$d\omega$$，直接在每个格子上积出这个数？也就是要求

$$
\langle C,\ d\omega\rangle=\langle\partial C,\ \omega\rangle .
$$

准确地说，对 $$k-1$$ 次形式 $$\omega$$，设 $$P_h$$ 是以 $$p$$ 为顶点、由 $$hv_1,\dots,hv_k$$ 张成的小平行多面体，令

$$
d\omega_p(v_1,\dots,v_k)=\lim_{h\to0}\frac{1}{h^k}\int_{\partial P_h}\omega .
\tag{1}
$$

先看证明的思路。把紧区域 $$M$$ 切成边长为 $$\varepsilon$$ 的小格子 $$C_j$$。假设 (1) 中除过体积后的误差在所有格子上一致趋于零，那么

$$
\int_M d\omega\;\approx\;\sum_j\langle C_j,d\omega\rangle\;\approx\;\sum_j\langle\partial C_j,\omega\rangle\;=\;\langle\partial M,\omega\rangle .
$$

最后的等号对每个 $$\varepsilon$$ 都精确成立：这就是 $$\partial$$ 的线性，每个内部的面被两个格子以相反定向共享。第一个 $$\approx$$ 是 Riemann 和；第二个是定义 (1)：每个格子的误差是 $$o(\varepsilon^k)$$，格子有 $$O(\varepsilon^{-k})$$ 个，总误差趋于零（$$\omega$$ 为 $$C^1$$、$$M$$ 紧时这些误差是一致小的）。

<figure>
  <img src="{{ '/assets/img/posts/stokes-theorem/stokes-cells.png' | relative_url }}" alt="左边是一个小格子及其逆时针的边界；右边是 3×3 个小格子，内部每条边上有两个方向相反的箭头，只有外边界保留下来。" width="1672" height="790" loading="lazy">
  <figcaption><strong>图 2.</strong> 左：在一个小格子 \(C_j\) 上，边界积分约等于 \(d\omega\) 在这个格子上的值。右：对所有格子求和，每条内部边被沿相反方向走两次（灰色箭头），只剩下 \(\partial M\)。</figcaption>
</figure>

<figure class="mv-figure">
  <div class="mv" data-mv="stokes-cells"></div>
  <figcaption><strong>实验 1.</strong> 正方形被切成 \(N\times N\) 个格子，每个格子按其边界上的环量着色。无论 \(N\) 是多少，所有格子的环量之和都精确等于外边界上的环量。\(N\) 增大时，每个格子的环量越来越接近"中心处的 \(Q_x-P_y\) 乘以面积"，金色的和趋于 \(\iint d\omega\)。换成涡旋场，看看包含原点的那个格子。</figcaption>
</figure>

抵消只是记账。真正要证明的是，(1) 的极限给出一个形式，可以用偏导数算出来，而且把所有格子的误差加起来，仍然趋于零。

## 计算这个转置

在平面上取 $$\omega=P\,dx+Q\,dy$$，以及左下角为 $$(x,y)$$、边长为 $$\varepsilon$$ 的小正方形，逆时针绕一圈。对边走的方向相反，所以在一阶近似下，每一对边留下一个差：

$$
\big[P(x,y)-P(x,y+\varepsilon)\big]\varepsilon+\big[Q(x+\varepsilon,y)-Q(x,y)\big]\varepsilon=\Big(\frac{\partial Q}{\partial x}-\frac{\partial P}{\partial y}\Big)\varepsilon^2+o(\varepsilon^2).
$$

<figure>
  <img src="{{ '/assets/img/posts/stokes-theorem/circulation-square.png' | relative_url }}" alt="一个边长为 ε 的小正方形，四条边上标着逆时针方向的贡献：底边 +P(x,y)ε，顶边 −P(x,y+ε)ε，右边 +Q(x+ε,y)ε，左边 −Q(x,y)ε；下方写着它们的和约等于 (∂Q/∂x − ∂P/∂y)ε²。" width="1024" height="690" loading="lazy" style="max-width: min(100%, 30rem)">
  <figcaption><strong>图 3.</strong> 绕小正方形一圈，对边几乎抵消。剩下的是横跨正方形的差，也就是偏导数乘以 \(\varepsilon^2\)。</figcaption>
</figure>

所以 $$d(P\,dx+Q\,dy)=(Q_x-P_y)\,dx\wedge dy$$。一般的规则是

$$
d\big(f\,dx_{i_1}\wedge\cdots\wedge dx_{i_k}\big)=df\wedge dx_{i_1}\wedge\cdots\wedge dx_{i_k},\qquad df=\sum_i\frac{\partial f}{\partial x_i}\,dx_i ,
$$

在每个维数里都是同一幅图：小盒子相对的两个面定向相反，它们的差是横跨方向上的导数。

刚才 $$P_y$$ 前面的负号去哪儿了？在 $$df\wedge dx$$ 里，横跨两条边的方向排在前面。对两条水平边，这给出 $$P_y\,dy\wedge dx$$。要按 $$(x,y)$$ 的顺序读，就得交换一次。这一次交换，就是图 3 里沿上边往回走的那一步。

现在把正方形立到 $$yz$$ 平面上，法向朝 $$+x$$。在 $$d(P\,dx+Q\,dy+R\,dz)$$ 里，沿 $$dy\wedge dz$$ 的两项是

$$
R_y\,dy\wedge dz+Q_z\,dz\wedge dy=(R_y-Q_z)\,dy\wedge dz .
$$

这就是旋度的第一个分量。把 $$x,y,z$$ 循环轮换，就得到另外两个。维数再高也一样，每交换一次变一次号，方向重复就为零。

不依赖这幅图的证明，只需要在单位立方体上算一次。在 $$[0,1]^k$$ 上取 $$\omega=f\,dx_2\wedge\cdots\wedge dx_k$$，则 $$d\omega=\partial_1f\,dx_1\wedge\cdots\wedge dx_k$$。由 Fubini 定理，

$$
\int_{[0,1]^k}d\omega=\int_{[0,1]^{k-1}}\Big(\int_0^1\partial_1f\,dx_1\Big)dx'=\int_{[0,1]^{k-1}}\big[f(1,x')-f(0,x')\big]\,dx' .
$$

边界上，某个 $$x_j$$（$$j\ge2$$）为常数的面没有贡献，因为 $$dx_j$$ 在上面为零。$$x_1=1$$ 和 $$x_1=0$$ 两个面的定向分别是 $$+$$ 和 $$-$$，给出同一个表达式。一般 $$\omega$$ 的其他项同理。所以立方体上的 Stokes 定理，就是在一个方向上用一元 Newton–Leibniz 公式，在其余方向上用 Fubini。

在一张方格纸上画好边界的箭头，把纸卷成圆柱面。左右两条边落在同一条接缝上，箭头恰好相反。取参数曲面的边界，就沿着原来的箭头走，每走一次都算一次。这就是链上的 $$\partial(\Phi_\# C)=\Phi_\#(\partial C)$$，即使同一块地方被覆盖了两次也适用。

也可以把整个计算留在摊平的纸上。对 1-形式，拉回 $$\Phi^*\omega$$ 给纸上 $$u$$ 处的一步 $$v$$ 赋的值，就是圆柱面上对应的那一步的值 $$\omega_{\Phi(u)}(D\Phi_u v)$$。写成 $$\Phi=(X,Y,Z)$$，对其中一项 $$f\,dx$$ 用链式法则，

$$
d\big((f\circ\Phi)\,dX\big)
=d(f\circ\Phi)\wedge dX
=\Phi^*(df\wedge dx).
$$

这里 $$d(dX)$$ 中的混合偏导相消了。高次形式里的每个坐标因子也一样，于是 $$d\Phi^*\omega=\Phi^*d\omega$$。这样，纸上的立方体公式就读成

$$
\int_{\Phi_\# C}d\omega
=\int_C d(\Phi^*\omega)
=\int_{\partial C}\Phi^*\omega
=\int_{\Phi_\#(\partial C)}\omega .
$$

在带光滑边界的紧致定向流形上，用单位分解就可以每次只在一张坐标图里计算。

试着把单位正方形拱起来。取 $$\Phi(u,v)=(u,v,4au(1-u))$$ 和 $$\omega=(x+z)\,dy$$。上下两条边虽然弯了，沿边却有 $$dy=0$$。左右两条边没动，所以逆时针走一圈仍然积出 1。内部呢？

$$
\Phi^*\omega=(u+4au(1-u))\,dv,\qquad
d(\Phi^*\omega)=[1+4a(1-2u)]\,du\wedge dv .
$$

<figure class="mv-figure">
  <div class="mv" data-mv="bent-square"></div>
  <figcaption><strong>把方格拱起来。</strong> 同一个小格在两幅图中颜色相同。赭色为正，蓝色为负，颜色越深，贡献的绝对值越大。金色虚线把方格分成左右两半，读数分别给出两半的积分。先把高度调到 0，再慢慢越过 0.25，看看蓝色从哪里出现。</figcaption>
</figure>

为什么右边会变蓝？顺着 $$u$$ 走，$$x$$ 一直在增大，可一旦下坡够陡，$$z$$ 减少得更快，$$x+z$$ 就开始减小。左右两半各积出 $$1/2+a$$ 和 $$1/2-a$$。多出来的那个 $$a$$ 恰好是沿中线向上走时，拱起的高度给积分增加的量。站在右半块看，同一条中线要往下走。

最低的次数里，0 次形式是函数 $$f$$，一维区域是从 $$A$$ 到 $$B$$ 的路径，它的边界是 $$B-A$$。定理变成 $$\int_C\nabla f\cdot dr=f(B)-f(A)$$：每一小步贡献 $$\Delta f$$，求和时逐项相消。

<figure class="mv-figure">
  <div class="mv" data-mv="line-integral"></div>
  <figcaption><strong>实验 2.</strong> 拖动两个端点和两个控制点。曲线上的颜色是每一小步贡献 \(F\cdot\Delta r\) 的符号（橙色为正，蓝色为负）。梯度场里，淡色的线是 \(f\) 的等值线，积分只看端点。旋转场里，只移动路径中间，积分就会变。"反向"让符号翻转。</figcaption>
</figure>

## 从三维看过去

把定理放进各个维数和次数，就得到熟悉的那张表：

| 空间 | $$\omega$$ 的次数 | $$M$$ 与 $$\partial M$$ | 公式 | 名称 |
| --- | --- | --- | --- | --- |
| $$\mathbb R^1$$ | 0 | 区间与两个端点 | $$\int_a^b f'(x)\,dx=f(b)-f(a)$$ | Newton–Leibniz |
| $$\mathbb R^n$$ | 0 | 曲线与两个端点 | $$\int_C\nabla f\cdot dr=f(B)-f(A)$$ | 梯度定理 |
| $$\mathbb R^2$$ | 1 | 平面区域与边界曲线 | $$\iint_D(Q_x-P_y)\,dx\,dy=\oint_{\partial D}P\,dx+Q\,dy$$ | Green |
| $$\mathbb R^3$$ | 1 | 曲面与边界曲线 | $$\iint_S(\nabla\times F)\cdot dS=\oint_{\partial S}F\cdot dr$$ | Stokes |
| $$\mathbb R^3$$ | 2 | 立体与边界曲面 | $$\iiint_V\nabla\cdot F\,dV=\oint_{\partial V}F\cdot dS$$ | Gauss |

为什么它们看起来像不同的定理？在 $$\mathbb R^3$$ 里，0、1、2、3 次形式分别有 $$1,3,3,1$$ 个分量。1 次形式 $$P\,dx+Q\,dy+R\,dz$$ 可以写成向量场 $$F$$（做功，$$F\cdot dr$$），2 次形式 $$P\,dy\wedge dz+Q\,dz\wedge dx+R\,dx\wedge dy$$ 也可以（通量，$$F\cdot dS$$）。经过这层伪装，$$d$$ 在 0、1、2 次上分别改名叫 grad、curl、div。2 次形式的伪装要用到度量和定向（Hodge 星算子），而且只因为 $$\binom31=\binom32$$ 才做得到。这也是旋度被称为"赝向量"的原因：在镜面反射下它不像速度那样变换，因为把 2 次形式变成向量依赖定向，而反射把定向反过来了。

<figure>
  <img src="{{ '/assets/img/posts/stokes-theorem/form-dimensions.png' | relative_url }}" alt="两行方框。上行 R³：Ω⁰、Ω¹、Ω²、Ω³，分量数 1、3、3、1，箭头 d 分别标为 grad、curl、div。下行 R⁴：Ω⁰ 到 Ω⁴，分量数 1、4、6、4、1，Ω² 下方标着 6 = C(4,2)。" width="1470" height="460" loading="lazy">
  <figcaption><strong>图 4.</strong> 分量的个数是二项式系数。在 \(\mathbb R^3\) 里，1 次和 2 次都有 3 个分量，都能写成向量场，于是 \(d\) 有了三个名字。在 \(\mathbb R^4\) 里，2 次形式有 6 个分量，不再是向量；\(d\) 照常工作。</figcaption>
</figure>

在 $$\mathbb R^4$$ 里分量数是 $$1,4,6,4,1$$，1 次形式的导数有 6 个分量。电磁学就在这里。在时空中，电磁势 $$A$$ 是 1 次形式，电磁场 $$F=dA$$ 是 2 次形式，它的 6 个分量是电场的 3 个加上磁场的 3 个。一个方程 $$dF=0$$ 就包含了 $$\nabla\cdot B=0$$ 和 Faraday 电磁感应定律；另外两个 Maxwell 方程要用到 Hodge 星算子，写成 $$d\star F=\star J$$（符号和单位依约定而定）。

### 同一张箭头图，两个积分

回到平面，给每一点画一个箭头 $$F=(P,Q)$$。沿逆时针定向的简单闭曲线走一步 $$(dx,dy)$$。想知道场在多大程度上顺着我走，就拿这一步和箭头做内积。想知道有多少流体穿过这一步往外流，就把这一步顺时针转九十度，得到 $$(dy,-dx)$$，再做内积。于是

$$
\begin{aligned}
\alpha &= P\,dx+Q\,dy, & d\alpha &=(Q_x-P_y)\,dx\wedge dy,\\
\beta &= P\,dy-Q\,dx, & d\beta &=(P_x+Q_y)\,dx\wedge dy.
\end{aligned}
$$

取 $$F=(-y,x)$$。绕单位圆走一圈，箭头处处顺着我，环量是 $$2\pi$$，却没有一滴水穿过圆周。更有意思的是把圆挪开。箭头不再处处相切，环量和净通量却都没变，因为 $$d\alpha$$ 始终是面积元的两倍，而 $$\beta=-d((x^2+y^2)/2)$$。局部可以有水进出，总账仍然是零。

这里也能看清那把尺子用在了哪里。从箭头得到做功的 1-形式要用内积，从箭头得到通量形式要选定有向面积元。形式一旦给定，沿曲线积分就不需要再选一把尺子了。

## 边界没有边界

圆盘的边界是圆周，圆周没有端点；球体的边界是球面，球面没有棱。一般地 $$\partial\partial M=0$$：在立方体的表面上，每条棱属于两个面，被以相反的定向各算一次。

转置过来，不用任何计算就得到 $$dd\omega=0$$：对每个小格子 $$C$$，

$$
\langle C,\ dd\omega\rangle=\langle\partial C,\ d\omega\rangle=\langle\partial\partial C,\ \omega\rangle=0 .
$$

用 $$\mathbb R^3$$ 的语言，$$d^2=0$$ 就是两个恒等式

$$
\nabla\times(\nabla f)=0,\qquad \nabla\cdot(\nabla\times F)=0,
$$

教材用混合偏导数来验证它们（$$\partial_i\partial_j f$$ 对 $$i,j$$ 对称，而 $$dx_i\wedge dx_j$$ 反对称）。通过配对来看，两个恒等式都只是在说：边界没有边界。

## 洞

配对给了两组名字。形式这一边：$$d\omega=0$$ 的 $$\omega$$ 叫闭形式，$$\omega=d\eta$$ 的叫恰当形式。区域这一边：$$\partial Z=0$$ 的 $$Z$$ 叫闭链，$$Z=\partial N$$ 的叫边缘。由 $$d^2=0$$ 和 $$\partial^2=0$$，恰当形式都是闭的，边缘都是闭链。再用转置关系，对每个闭链 $$Z$$ 和每个闭形式 $$\omega$$，

$$
\langle Z,\ d\eta\rangle=\langle\partial Z,\ \eta\rangle=0,\qquad\langle\partial N,\ \omega\rangle=\langle N,\ d\omega\rangle=0 .
$$

所以闭形式的积分要想不为零，只能是在一个不是边缘的闭链上，也就是绕着一个洞的闭链上。

标准的例子是

$$
\omega=\frac{-y\,dx+x\,dy}{x^2+y^2}\qquad\text{定义在}\ \mathbb R^2\setminus\{0\}.
$$

它是闭的，在任何一点附近都等于 $$d\theta$$，$$\theta$$ 是极角。但 $$\theta$$ 无法在整个去心平面上连续地定义，沿单位圆 $$\oint\omega=2\pi$$。单位圆是闭链；它是单位圆盘的边界，但圆盘含有原点，而原点不在 $$\omega$$ 的定义域里。在去心平面里，它不是边缘。不绕原点的闭曲线围出的区域整个落在定义域内，积分为零；绕原点 $$w$$ 圈的曲线给出 $$2\pi w$$，不跨过原点地连续变形，积分不变。

<figure class="mv-figure">
  <div class="mv" data-mv="winding"></div>
  <figcaption><strong>实验 3.</strong> 淡色的射线是 \(\theta\) 的等值线。它们都从原点这个洞里出来，所以拼不成一个整体的函数。拖动闭曲线上的点：只有曲线跨过原点时积分才会变。"沿曲线走一圈"显示累计的角度。</figcaption>
</figure>

实验 1 里的涡旋场就是这个形式。它的 $$d\omega$$ 在每个格子中心都是零，外边界上的环量却是 $$2\pi$$，全部来自包含原点的那个格子，$$\omega$$ 在那里不光滑。

升高一维，在 $$\mathbb R^3\setminus\{0\}$$ 上，2 次形式

$$
\frac{x\,dy\wedge dz+y\,dz\wedge dx+z\,dx\wedge dy}{(x^2+y^2+z^2)^{3/2}}
$$

是闭的，穿过任何包围原点的闭曲面的通量都是 $$4\pi$$，穿过不包围原点的闭曲面的通量是零。这就是点电荷的 Gauss 定律。

de Rham 定理说这幅图没有丢掉任何东西：在流形上，闭形式模掉恰当形式，恰好是闭链模掉边缘之后的线性函数（实系数）。在这个意义上，闭形式的积分度量的是空间里的洞。

## 例子：球面与球体

在 $$\mathbb R^n$$ 里取 $$n-1$$ 次形式

$$
\sigma=\sum_{i=1}^n(-1)^{i-1}x_i\,dx_1\wedge\cdots\wedge\widehat{dx_i}\wedge\cdots\wedge dx_n ,
$$

戴帽子的因子表示略去。直接计算得 $$d\sigma=n\,dx_1\wedge\cdots\wedge dx_n$$。在单位球面上，位置向量就是单位外法向，$$\sigma$$ 就是面积元。对单位球体用定理，

$$
\lvert S^{n-1}\rvert=\int_{S^{n-1}}\sigma=\int_{B^n}d\sigma=n\,\lvert B^n\rvert .
$$

单位球面的面积是单位球体积的 $$n$$ 倍。这两个数具体是多少，是 Γ 函数的问题，见[关于欧拉积分的那一篇]({% link _zh/euler-integrals.md %})。

## 参考文献

- M. Spivak, *Calculus on Manifolds*, 1965. 第 4 章从立方体链出发证明 Stokes 定理。
- J. H. Hubbard and B. B. Hubbard, *Vector Calculus, Linear Algebra, and Differential Forms: A Unified Approach*. 用小平行多面体定义 $$d$$，即本文的式 (1)。
- V. I. Arnold, *Mathematical Methods of Classical Mechanics*, 第 7 章，微分形式的几何图像。
- R. Bott and L. W. Tu, *Differential Forms in Algebraic Topology*, 第 1 章，de Rham 上同调。

<script defer src="{{ '/assets/js/mathviz/core.js' | relative_url }}"></script>
<script defer src="{{ '/assets/js/mathviz/stokes.js' | relative_url }}"></script>
