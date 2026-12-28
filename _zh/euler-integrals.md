---
title: "欧拉积分的本质：Γ 函数与 B 函数"
date: "2026-12-28"
slug: "euler-integrals"
description: "Γ 是指数与幂之间的换算系数：幂律 1/λˢ 可以写成指数 e^(−λt) 的叠加，Γ(s) 就是那个归一化常数。从这一个恒等式出发，Γ(s+1)=sΓ(s) 是对 λ 求导，B 与 Γ 的关系是幂函数的卷积、也是“总量与比例”的分离，对数凸性从所有插值阶乘的函数里挑出 Γ，Stirling 公式是一个 Gauss 峰，球的体积来自 Gauss 函数既是乘积又旋转对称。"
category: "tech"
tags: ["mathematics", "analysis", "special-functions"]
math: true
preview_image: "/assets/img/posts/euler-integrals/gamma-real-line.png"
preview_alt: "Γ(x) 在 −5 到 5 上的图像：正半轴上经过 0!、1!、2!、3!，在 1/2 处取值 √π；在 0、−1、−2、−3、−4 处有极点，相邻极点之间的分支正负交替。"
---

<link rel="stylesheet" href="{{ '/assets/css/mathviz.css' | relative_url }}">

教材里的欧拉积分通常这样出场：先给出两个定义

$$
\Gamma(s)=\int_0^\infty t^{s-1}e^{-t}\,dt,\qquad B(p,q)=\int_0^1x^{p-1}(1-x)^{q-1}\,dx ,
$$

再列出一串性质：$$\Gamma(s+1)=s\Gamma(s)$$，$$\Gamma(n)=(n-1)!$$，$$B(p,q)=\Gamma(p)\Gamma(q)/\Gamma(p+q)$$，$$\Gamma(\tfrac12)=\sqrt\pi$$，余元公式，Stirling 公式……每一条都能证明，但读完以后往往还是不清楚：为什么偏偏是 $$t^{s-1}e^{-t}$$？那个“$$-1$$”是从哪里来的？B 和 Γ 为什么有关系？能插值阶乘的函数有无穷多个，为什么 Γ 是“那一个”？

这篇文章想说明，这些问题可以从同一个恒等式出发回答。对 $$\lambda>0$$、$$s>0$$，

$$
\frac{1}{\lambda^s}=\frac{1}{\Gamma(s)}\int_0^\infty t^{s-1}e^{-\lambda t}\,dt .
\tag{1}
$$

（证明只需换元 $$u=\lambda t$$。）这个式子说的是：**幂律衰减 $$1/\lambda^s$$ 可以写成指数衰减 $$e^{-\lambda t}$$ 的叠加，权重是 $$t^{s-1}$$，而 $$\Gamma(s)$$ 就是这次叠加的归一化常数。** 换句话说，Γ 是指数与幂之间的换算系数。下面会看到：

- $$\Gamma(s+1)=s\Gamma(s)$$ 就是对式 (1) 关于 $$\lambda$$ 求导；
- $$B=\Gamma\Gamma/\Gamma$$ 就是把两个式 (1) 乘起来，也就是幂函数的卷积；从概率上看，这是“总量与比例”的分离；
- 对数凸性来自 Γ 本身也是一族指数的叠加（这次是关于 $$s$$ 的），它从所有插值阶乘的函数里挑出了 Γ；
- Stirling 公式是说，这次叠加被一个 Gauss 形状的峰主导；
- $$\Gamma(\tfrac12)=\sqrt\pi$$ 和球的体积，来自 Gauss 函数 $$e^{-\lvert x\rvert^2}$$ 既是乘积、又旋转对称。

文中有四个可以拖动的小实验，数值都在浏览器里实时计算。

### 符号表

| 符号 | 含义 |
| --- | --- |
| $$s,\ p,\ q$$ | 正实数参数（第 9 节以前都只考虑正实数）。 |
| $$t,\ u,\ v,\ R$$ | 取正值的积分变量；$$R=u+v$$ 表示“总量”。 |
| $$x$$ | $$(0,1)$$ 中的变量，表示“比例”，如 $$x=u/(u+v)$$；第 6 节起也用作 Γ 的自变量。 |
| $$\lambda$$ | 衰减率，$$\lambda>0$$。 |
| $$k_p(t)$$ | 归一化的幂函数核 $$t^{p-1}/\Gamma(p)$$，$$t>0$$。 |
| $$f*g$$ | 半直线上的卷积 $$(f*g)(t)=\int_0^t f(\tau)\,g(t-\tau)\,d\tau$$。 |
| $$\mathcal L$$ | Laplace 变换 $$\mathcal Lf(\lambda)=\int_0^\infty f(t)e^{-\lambda t}\,dt$$。 |
| $$\mathrm{Gamma}(p),\ \mathrm{Beta}(p,q)$$ | 密度分别为 $$t^{p-1}e^{-t}/\Gamma(p)$$（$$t>0$$）和 $$x^{p-1}(1-x)^{q-1}/B(p,q)$$（$$0<x<1$$）的概率分布。 |
| $$\psi'$$ | trigamma 函数 $$(\ln\Gamma)''$$。 |
| $$\lvert S^{n-1}\rvert,\ \lvert B^n\rvert$$ | $$\mathbb R^n$$ 中单位球面的面积、单位球的体积。 |

## 1. 阶乘从哪里来

先忘掉 Γ，从最简单的积分开始：

$$
\int_0^\infty e^{-\lambda t}\,dt=\frac1\lambda .
$$

两边对 $$\lambda$$ 求导，每求一次导，左边的被积函数多乘一个 $$-t$$，右边的 $$1/\lambda$$ 多出一个因子。求 $$n$$ 次以后，

$$
\int_0^\infty t^ne^{-\lambda t}\,dt=\frac{n!}{\lambda^{n+1}} ,
\tag{2}
$$

令 $$\lambda=1$$，就得到 $$n!=\int_0^\infty t^ne^{-t}\,dt$$。阶乘是反复对 $$1/\lambda$$ 求导的产物，而指数函数 $$e^{-\lambda t}$$ 是把“乘以 $$t$$”变成“对 $$\lambda$$ 求导”的那个核。

在这个式子里，$$n$$ 只作为 $$t$$ 的指数出现，而 $$t^s$$ 对任何实数 $$s$$ 都有意义，$$n!$$ 却没有。于是很自然地定义 $$\int_0^\infty t^se^{-t}\,dt$$ 为“$$s!$$”。历史上的记号是 $$\Gamma(s+1)=\int_0^\infty t^se^{-t}\,dt$$，差了一个 1。下一节说明，这个平移并不是随意的。

（式 (2) 在 $$\lambda=1$$ 时还有一个概率解释：$$t^ne^{-t}/n!$$ 是速率为 1 的 Poisson 过程中第 $$n+1$$ 个事件到达时刻的密度，它的积分为 1，于是积分 $$\int_0^\infty t^ne^{-t}\,dt$$ 恰好是 $$n!$$。这只是一个解读，第 5 节会用到它。）

## 2. 为什么是 s − 1：尺度不变的测度 dt/t

把 Γ 的定义改写一下：

$$
\Gamma(s)=\int_0^\infty t^s\,e^{-t}\,\frac{dt}{t} .
\tag{3}
$$

测度 $$dt/t$$ 有一个特别的性质：在伸缩 $$t\mapsto ct$$ 下不变，因为 $$d(ct)/(ct)=dt/t$$。令 $$u=\ln t$$，它就是 $$du$$，即对数刻度上的均匀测度。而 $$t^s$$ 恰好是把伸缩变成乘法的那些函数：$$(ct)^s=c^s\,t^s$$。所以式 (3) 把 $$e^{-t}$$ 和所有的“尺度特征” $$t^s$$ 在尺度不变的测度下做配对（这就是 Mellin 变换）。式 (1) 正是这件事的直接推论：把 $$e^{-t}$$ 伸缩成 $$e^{-\lambda t}$$，结果就乘上 $$\lambda^{-s}$$。

那个“$$-1$$”并不是为了方便而做的平移；它说明，当我们关心的是尺度时，测量 $$(0,\infty)$$ 的自然方式是 $$dt/t$$，而不是 $$dt$$。

在对数刻度上，

$$
\Gamma(s)=\int_{-\infty}^{\infty}e^{su-e^u}\,du .
$$

被积函数在 $$u\to-\infty$$ 时像 $$e^{su}$$ 一样衰减（所以需要 $$s>0$$），在 $$u\to+\infty$$ 时以双重指数的速度衰减；它的峰在 $$s-e^u=0$$ 处，即 $$t=s$$。所以 $$\Gamma(s)$$ 主要“看”的是 $$s$$ 附近的尺度。

<figure class="mv-figure">
  <div class="mv" data-mv="gamma-integrand"></div>
  <figcaption><strong>实验 1.</strong> 拖动 \(s\)。阴影面积就是 \(\Gamma(s)\)。在 \(\ln t\) 横轴上（测度 \(dt/t\)），峰恰好在 \(t=s\)；换成 \(t\) 横轴（测度 \(dt\)），峰移到 \(t=s-1\)，而且 \(s<1\) 时被积函数在 0 附近趋于无穷。峰的位置取决于测度，这就是那个“\(-1\)”的来历。</figcaption>
</figure>

## 3. 幂律是指数的叠加

回到式 (1)。它把一个幂函数拆成了一族指数函数。这个拆法有几个立刻能用上的推论。

**递推公式就是求导。** 对式 (1) 两边关于 $$\lambda$$ 求导：左边得 $$-s\lambda^{-s-1}$$；右边得 $$-\frac{1}{\Gamma(s)}\int_0^\infty t^se^{-\lambda t}\,dt=-\frac{\Gamma(s+1)}{\Gamma(s)}\lambda^{-s-1}$$。比较系数，

$$
\Gamma(s+1)=s\,\Gamma(s).
\tag{4}
$$

“$$\lambda^{-s}$$ 的导数是 $$-s\lambda^{-s-1}$$”和“$$\Gamma(s+1)=s\Gamma(s)$$”是同一句话。分部积分当然也能证明式 (4)，但从这里看，它只是幂函数求导法则的影子。

**Riemann ζ 函数。** $$\zeta(s)=\sum_{n\ge1}n^{-s}$$ 的每一项都可以用式 (1)（取 $$\lambda=n$$）写成指数的叠加，再对 $$n$$ 求和，几何级数 $$\sum_n e^{-nt}=1/(e^t-1)$$ 就出现了：

$$
\zeta(s)\,\Gamma(s)=\int_0^\infty\frac{t^{s-1}}{e^t-1}\,dt\qquad(s>1).
$$

这是研究 ζ 函数的第一步。

**学习曲线。** 在[从 Hessian 到 Functional Scaling Law]({% link _zh/from-hessian-to-functional-scaling-law.md %}) 那篇里，每个特征方向上的损失指数衰减，幂律的谱让它们的和变成了幂律的学习曲线。那里用到的是同一个恒等式，只是 $$t$$ 与 $$\lambda$$ 互换了角色：对衰减率 $$\lambda$$ 按幂律加权，叠加出关于时间 $$t$$ 的幂律，常数里就会出现 Γ。

## 4. B 函数：幂函数的卷积

B 函数出现在幂函数的卷积里。换元 $$\tau=tx$$ 即得

$$
(t^{p-1}*t^{q-1})(t)=\int_0^t\tau^{p-1}(t-\tau)^{q-1}\,d\tau=B(p,q)\,t^{p+q-1}.
\tag{5}
$$

两个幂函数卷积，还是幂函数，指数相加（再减 1），B 是剩下的常数。

现在用 Laplace 变换。由式 (1)，$$\mathcal L[t^{p-1}](\lambda)=\Gamma(p)/\lambda^p$$；而 Laplace 变换把卷积变成乘积。对式 (5) 两边取 Laplace 变换：

$$
\frac{\Gamma(p)}{\lambda^p}\cdot\frac{\Gamma(q)}{\lambda^q}=B(p,q)\,\frac{\Gamma(p+q)}{\lambda^{p+q}} ,
\qquad\text{即}\qquad
B(p,q)=\frac{\Gamma(p)\Gamma(q)}{\Gamma(p+q)} .
\tag{6}
$$

这里不需要 Laplace 变换的唯一性：式 (5) 已经是一个函数等式，两边取变换只是得到一个数的等式。

把式 (6) 换一种写法，意思更清楚。令 $$k_p(t)=t^{p-1}/\Gamma(p)$$，则式 (5) 和式 (6) 合起来就是

$$
k_p*k_q=k_{p+q}.
\tag{7}
$$

**归一化的幂函数核在卷积下构成一个半群，Γ 恰好是让它成为半群的那个归一化。** 这个半群有很具体的含义：$$k_1*f=\int_0^tf$$ 是积分一次；$$k_n*f=\int_0^t\frac{(t-\tau)^{n-1}}{(n-1)!}f(\tau)\,d\tau$$ 是积分 $$n$$ 次（Cauchy 重积分公式）；对非整数的 $$p$$，$$k_p*f$$ 就是“积分 $$p$$ 次”，即 Riemann–Liouville 分数阶积分，式 (7) 说的是先积 $$p$$ 次、再积 $$q$$ 次，等于积 $$p+q$$ 次。

## 5. 总量与比例

式 (6) 还有一个更直观的证明。把两个 Γ 乘起来，写成第一象限上的二重积分：

$$
\Gamma(p)\Gamma(q)=\iint_{u,v>0}u^{p-1}v^{q-1}e^{-(u+v)}\,du\,dv .
$$

注意 $$e^{-(u+v)}$$ 只依赖于**总量** $$R=u+v$$。于是换成“总量与比例”坐标：$$R=u+v\in(0,\infty)$$，$$x=u/(u+v)\in(0,1)$$，即 $$u=Rx$$，$$v=R(1-x)$$，Jacobian 是 $$R$$。被积函数恰好分离：

$$
u^{p-1}v^{q-1}e^{-(u+v)}\,du\,dv=\big(R^{p+q-1}e^{-R}\,dR\big)\big(x^{p-1}(1-x)^{q-1}\,dx\big),
$$

积分后左边是 $$\Gamma(p)\Gamma(q)$$，右边是 $$\Gamma(p+q)\,B(p,q)$$。指数只管总量，幂函数分成“总量的幂”乘以“比例的幂”，B 函数就是比例那一部分。很多教材用 $$u=r^2\cos^2\theta$$、$$v=r^2\sin^2\theta$$ 来做这个计算，结果相同，但把一个线性的分解藏进了三角函数里；用 $$R$$ 和 $$x$$，推广到 $$n$$ 个变量（Dirichlet 积分）也一样直接。

用概率的语言说：若 $$U\sim\mathrm{Gamma}(p)$$ 与 $$V\sim\mathrm{Gamma}(q)$$ 独立，则

$$
R=U+V\sim\mathrm{Gamma}(p+q),\qquad X=\frac{U}{U+V}\sim\mathrm{Beta}(p,q),\qquad R\ \text{与}\ X\ \text{独立}.
$$

反过来，Lukacs 定理说，在两个独立的正随机变量中，只有尺度相同的 Gamma 分布才有“和与比例独立”这个性质。所以这个分离几乎就是 Gamma 分布的定义性质。

<figure class="mv-figure">
  <div class="mv" data-mv="gamma-beta"></div>
  <figcaption><strong>实验 2.</strong> 左：1500 对独立的 \((U,V)\)，颜色表示比例 \(X=U/(U+V)\)。金色虚线是总量相等的线 \(u+v=R\)，浅色射线是比例相等的线。右：总量 \(R\) 和比例 \(X\) 的直方图，金色曲线是 \(\mathrm{Gamma}(p+q)\) 和 \(\mathrm{Beta}(p,q)\) 的密度。无论离原点多远，颜色的配比都一样，这就是独立性。</figcaption>
</figure>

当 $$p,q$$ 是整数时，第 1 节的 Poisson 过程给出一个不用计算的解释：$$U$$ 是第 $$p$$ 个事件的到达时刻，$$U+V$$ 是第 $$p+q$$ 个事件的到达时刻。已知第 $$p+q$$ 个事件在时刻 $$R$$ 到达，前面 $$p+q-1$$ 个事件的时刻就是 $$[0,R]$$ 上的 $$p+q-1$$ 个独立均匀点（排好序），所以第 $$p$$ 个事件所占的比例 $$X$$ 与 $$R$$ 无关。

整数情形还有一个漂亮的组合恒等式（Bayes 的台球论证）。在 $$[0,1]$$ 上独立均匀地扔 $$n+1$$ 个点，把第一个点涂成红色。其余 $$n$$ 个点中恰有 $$k$$ 个落在红点左边的概率是多少？一方面，由对称性，红点在这 $$n+1$$ 个点中的排名是均匀的，概率是 $$\frac1{n+1}$$。另一方面，在红点位于 $$x$$ 的条件下概率是 $$\binom nk x^k(1-x)^{n-k}$$，对 $$x$$ 积分得 $$\binom nk B(k+1,n-k+1)$$。于是

$$
B(k+1,\ n-k+1)=\frac{k!\,(n-k)!}{(n+1)!} .
$$

## 6. 为什么偏偏是 Γ：对数凸性

满足 $$f(1)=1$$、$$f(x+1)=xf(x)$$ 的正函数有无穷多个。例如对任何常数 $$a$$，

$$
f_a(x)=\Gamma(x)\,e^{a\sin 2\pi x}
$$

都满足这两条，并且在每个正整数处都等于对应的阶乘。那么 Γ 凭什么是“那一个”？

答案是 **对数凸性**：$$\ln\Gamma$$ 是凸函数。这一点并不是从外面强加的条件，而是第 2 节那个积分表示留下的痕迹。在对数刻度上，

$$
\Gamma(s)=\int_{-\infty}^\infty e^{su}\,\mu(du),\qquad \mu(du)=e^{-e^u}\,du ,
$$

也就是说，作为 $$s$$ 的函数，Γ 本身是一族指数函数 $$e^{su}$$ 以正权重叠加而成的。每个 $$e^{su}$$ 的对数是 $$s$$ 的线性函数；而正的叠加会让对数变凸。用 Cauchy–Schwarz 不等式写出来就是

$$
\Gamma\Big(\frac{s_1+s_2}{2}\Big)=\int e^{s_1u/2}e^{s_2u/2}\,\mu(du)\le\sqrt{\Gamma(s_1)\Gamma(s_2)} ,
$$

再加上连续性，即得 $$\ln\Gamma$$ 凸。

**Bohr–Mollerup 定理**说，这一条就够了：满足 $$f(1)=1$$、$$f(x+1)=xf(x)$$ 且 $$\ln f$$ 凸的正函数只有 Γ。证明的想法像一把逐渐收紧的钳子。记 $$\varphi=\ln f$$，则 $$\varphi(n)=\ln(n-1)!$$。对 $$0<x\le1$$ 和整数 $$n\ge2$$，凸函数的割线斜率随区间右移而增大，所以

$$
\ln(n-1)=\varphi(n)-\varphi(n-1)\ \le\ \frac{\varphi(n+x)-\varphi(n)}{x}\ \le\ \varphi(n+1)-\varphi(n)=\ln n .
$$

再用递推关系把 $$\varphi(n+x)$$ 拉回到 $$\varphi(x)$$：$$\varphi(n+x)=\varphi(x)+\ln\big[x(x+1)\cdots(x+n-1)\big]$$。代入得

$$
\ln\frac{(n-1)!\,(n-1)^x}{x(x+1)\cdots(x+n-1)}\ \le\ \varphi(x)\ \le\ \ln\frac{(n-1)!\,n^x}{x(x+1)\cdots(x+n-1)} .
$$

上下界之差是 $$x\ln\frac{n}{n-1}\to0$$。所以 $$\varphi(x)$$ 被唯一确定，而 Γ 满足全部三个条件，于是 $$f=\Gamma$$。顺便还得到了 Gauss 的乘积公式

$$
\Gamma(x)=\lim_{n\to\infty}\frac{n!\,n^x}{x(x+1)\cdots(x+n)} .
$$

直观上：递推关系把 $$[1,2]$$ 上的任何“抖动”原样搬到 $$[n,n+1]$$ 上（$$f_a$$ 里的 $$a\sin2\pi x$$ 就是这样），而在远处，$$\ln\Gamma$$ 的曲率 $$\psi'(x)\approx1/x$$ 越来越小，几乎是一条直线。抖动的曲率不会变小，迟早会压过它，破坏凸性。

<figure class="mv-figure">
  <div class="mv" data-mv="gamma-impostor"></div>
  <figcaption><strong>实验 3.</strong> 拖动 \(a\)。上图：Γ（青色）和冒充者 \(f_a\)（橙色），两者都经过所有的点 \((n,(n-1)!)\)。下图：\((\ln f_a)''\) 与 \((\ln\Gamma)''=\psi'\)（虚线），蓝色阴影标出 \((\ln f_a)''<0\) 的地方。无论 \(a\) 多小，\(f_a\) 迟早会失去对数凸性。</figcaption>
</figure>

## 7. 一个峰：Stirling 公式

把 $$n!$$ 写成 $$\int_0^\infty e^{\,n\ln t-t}\,dt$$。指数 $$g(t)=n\ln t-t$$ 在 $$t=n$$ 处取最大值，$$g(n)=n\ln n-n$$，$$g''(n)=-1/n$$。令 $$t=n+z\sqrt n$$，

$$
n\ln t-t=n\ln n-n-\frac{z^2}{2}+O\Big(\frac{z^3}{\sqrt n}\Big),
$$

所以被积函数在峰附近是一个高度为 $$n^ne^{-n}$$、宽度为 $$\sqrt n$$ 的 Gauss 峰：

$$
n!\approx n^ne^{-n}\cdot\sqrt n\int_{-\infty}^\infty e^{-z^2/2}\,dz=\sqrt{2\pi n}\,\Big(\frac ne\Big)^n .
$$

$$(n/e)^n$$ 是峰的高度，$$\sqrt n$$ 是峰的宽度，$$\sqrt{2\pi}$$ 就是 Gauss 积分。上面丢掉了高阶项，这是启发式的一步；把峰外的尾巴控制住以后，它就是一个定理：两边之比趋于 1，更精确地说，比值是 $$1+\frac1{12n}+O(n^{-2})$$。这种“积分被它的最大值附近主导”的方法叫 Laplace 方法。

<figure class="mv-figure">
  <div class="mv" data-mv="stirling"></div>
  <figcaption><strong>实验 4.</strong> 拖动 \(n\)。青色曲线是把 \(t^ne^{-t}\) 的高度除以 \(n^ne^{-n}\)、横轴换成 \(z=(t-n)/\sqrt n\) 之后的样子；金色虚线是标准 Gauss 峰 \(e^{-z^2/2}\)。读数比较 \(n!\) 与 \(\sqrt{2\pi n}(n/e)^n\)。</figcaption>
</figure>

## 8. √π 与球：Gauss 函数既是乘积，又旋转对称

令 $$t=x^2$$，

$$
\Gamma\big(\tfrac12\big)=\int_0^\infty t^{-1/2}e^{-t}\,dt=2\int_0^\infty e^{-x^2}\,dx=\int_{-\infty}^\infty e^{-x^2}\,dx .
$$

为什么会出现 $$\pi$$？因为 $$\mathbb R^n$$ 上的函数 $$e^{-\lvert x\rvert^2}$$ 同时具有两种结构：它是乘积 $$\prod_ie^{-x_i^2}$$，又只依赖于半径。用两种方法计算 $$I_n=\int_{\mathbb R^n}e^{-\lvert x\rvert^2}\,dx$$：

- 按乘积算：$$I_n=\big(\int_{\mathbb R} e^{-x^2}dx\big)^n=\Gamma(\tfrac12)^n$$；
- 按半径算：$$I_n=\int_0^\infty e^{-r^2}\,\lvert S^{n-1}\rvert\,r^{n-1}\,dr=\tfrac12\lvert S^{n-1}\rvert\,\Gamma(\tfrac n2)$$（令 $$t=r^2$$）。

取 $$n=2$$：$$\lvert S^1\rvert=2\pi$$，$$\Gamma(1)=1$$，所以 $$\Gamma(\tfrac12)^2=\pi$$，即 $$\Gamma(\tfrac12)=\sqrt\pi$$。这个 $$\pi$$ 来自圆周。（另一条路：$$\Gamma(\tfrac12)^2=B(\tfrac12,\tfrac12)\Gamma(1)=\int_0^1\frac{dx}{\sqrt{x(1-x)}}=\pi$$，令 $$x=\sin^2\theta$$ 即得。）

有了 $$\Gamma(\tfrac12)=\sqrt\pi$$，对一般的 $$n$$ 反过来解出球面面积和球的体积：

$$
\lvert S^{n-1}\rvert=\frac{2\pi^{n/2}}{\Gamma(n/2)},\qquad
\lvert B^n\rvert=\frac{\lvert S^{n-1}\rvert}{n}=\frac{\pi^{n/2}}{\Gamma(n/2+1)} .
\tag{8}
$$

其中 $$\lvert S^{n-1}\rvert=n\lvert B^n\rvert$$ 可以用 Stokes 定理直接证明，见[关于 Stokes 定理的那一篇]({% link _zh/stokes-theorem.md %})的第 7 节。检验一下：$$n=3$$ 时 $$\lvert S^2\rvert=2\pi^{3/2}/(\sqrt\pi/2)=4\pi$$。

<figure>
  <img src="{{ '/assets/img/posts/euler-integrals/ball-volume.png' | relative_url }}" alt="单位球面面积和单位球体积随维数 n 从 1 到 20 的变化：球体积在 n=5 处最大，约为 5.26；球面面积在 n=7 处最大，约为 33.1；之后两者都迅速趋于零。" width="1316" height="690" loading="lazy">
  <figcaption><strong>图 1.</strong> 由式 (8) 算出的单位球面面积 \(\lvert S^{n-1}\rvert\) 和单位球体积 \(\lvert B^n\rvert\)。分母 \(\Gamma(n/2+1)\) 的增长最终压过 \(\pi^{n/2}\)，所以两者都趋于零；球体积在 \(n=5\) 时最大，球面面积在 \(n=7\) 时最大。</figcaption>
</figure>

## 9. 越过正实轴：极点与余元公式

递推关系也可以往左用：$$\Gamma(x)=\Gamma(x+1)/x$$。反复使用，

$$
\Gamma(x)=\frac{\Gamma(x+n)}{x(x+1)\cdots(x+n-1)},
$$

右边对 $$x>-n$$（除去 $$0,-1,\dots,-(n-1)$$）都有定义。于是 Γ 延拓到了除非正整数以外的整个实轴（在复平面上同样如此）。每往左跨过一个整数，就要除以一个过零的因子，所以在 $$0,-1,-2,\dots$$ 处出现单极点，在 $$-n$$ 处的留数是 $$(-1)^n/n!$$；相邻两个极点之间的分支正负交替。

<figure>
  <img src="{{ '/assets/img/posts/euler-integrals/gamma-real-line.png' | relative_url }}" alt="Γ(x) 在 −5 到 5 上的图像：正半轴上经过 0!、1!、2!、3!，在 1/2 处取值 √π；在 0、−1、−2、−3、−4 处有极点，相邻极点之间的分支正负交替。" width="1470" height="836" loading="lazy">
  <figcaption><strong>图 2.</strong> 实轴上的 \(\Gamma(x)\)。正半轴上它经过所有的阶乘；用 \(\Gamma(x)=\Gamma(x+n)/[x(x+1)\cdots(x+n-1)]\) 往左延拓，在每个非正整数处出现极点，分支正负交替。</figcaption>
</figure>

B 函数给出两侧之间的联系。由式 (6)，并作换元 $$x=t/(1+t)$$，

$$
\Gamma(s)\Gamma(1-s)=B(s,1-s)=\int_0^\infty\frac{t^{s-1}}{1+t}\,dt=\frac{\pi}{\sin\pi s}\qquad(0<s<1).
$$

最后一个等号需要围道积分或 $$\pi/\sin$$ 的部分分式展开，这里不证。这就是余元公式。它的含义可以直接读出来：左边在每个整数处都有极点（$$s$$ 为非正整数时来自 $$\Gamma(s)$$，为正整数时来自 $$\Gamma(1-s)$$），恰好对应 $$\sin\pi s$$ 的全部零点。取 $$s=\tfrac12$$，又一次得到 $$\Gamma(\tfrac12)^2=\pi$$。

关于唯一性还要多说一句。“从 $$(0,\infty)$$ 解析延拓到复平面”是唯一的（恒等定理），但“从正整数插值”远不唯一：$$\Gamma(z)+\sin(\pi z)\,g(z)$$ 在所有正整数处都与 Γ 相等。在实轴上挑出 Γ 的是第 6 节的对数凸性；在复平面上也有类似的刻画（Wielandt 定理：在带形 $$1\le\operatorname{Re}z\le2$$ 上有界）。

## 10. 更远处的影子

最后提一个类比，它不影响前面的任何内容，只是说明这套结构走得有多远。在有限域 $$\mathbb F_p$$ 上，加法特征 $$\psi(x)=e^{2\pi ix/p}$$ 扮演 $$e^{-t}$$ 的角色，乘法特征 $$\chi$$ 扮演 $$t^s$$ 的角色，乘法群上的计数测度扮演 $$dt/t$$ 的角色。于是

$$
g(\chi)=\sum_{x\in\mathbb F_p^\times}\chi(x)\psi(x)\quad\text{（Gauss 和）}
$$

是 $$\Gamma(s)=\int_0^\infty t^se^{-t}\,dt/t$$ 的类比，Jacobi 和 $$J(\chi_1,\chi_2)=\sum_x\chi_1(x)\chi_2(1-x)$$ 是 $$B(p,q)$$ 的类比，并且当 $$\chi_1\chi_2$$ 非平凡时，

$$
J(\chi_1,\chi_2)=\frac{g(\chi_1)\,g(\chi_2)}{g(\chi_1\chi_2)} ,
$$

与式 (6) 的形状一模一样。在 Tate 的博士论文里，Γ 函数正是作为 ζ 函数在“实数位”上的局部因子出现的。加法结构与乘法结构的配对，是 Γ 最深的身份。

## 小结

1. **Γ 是指数与幂之间的换算系数**：$$\lambda^{-s}=\frac{1}{\Gamma(s)}\int_0^\infty t^{s-1}e^{-\lambda t}\,dt$$。那个“$$-1$$”来自尺度不变的测度 $$dt/t$$。
2. **$$\Gamma(s+1)=s\Gamma(s)$$ 是对 $$\lambda$$ 求导。**
3. **$$B=\Gamma\Gamma/\Gamma$$ 是幂函数的卷积**，即 $$k_p*k_q=k_{p+q}$$；从二重积分或概率上看，它是“总量与比例”的分离。
4. **对数凸性**来自 Γ 本身是关于 $$s$$ 的指数叠加，它从所有插值阶乘的函数里唯一地挑出了 Γ。
5. **Stirling 公式是一个 Gauss 峰**；$$\sqrt\pi$$ 和球的体积来自 Gauss 函数既是乘积、又旋转对称。

## 参考

- E. Artin, *The Gamma Function*, 1964（德文原版 1931）。以对数凸性和 Bohr–Mollerup 定理为中心的小书。
- G. E. Andrews, R. Askey and R. Roy, *Special Functions*, Cambridge University Press, 1999. 第 1 章系统讲 Γ 与 B 函数。
- K. Ireland and M. Rosen, *A Classical Introduction to Modern Number Theory*, 第 8 章，Gauss 和与 Jacobi 和。
- J. Tate, *Fourier Analysis in Number Fields and Hecke's Zeta-Functions*, 博士论文，1950。

<script defer src="{{ '/assets/js/mathviz/core.js' | relative_url }}"></script>
<script defer src="{{ '/assets/js/mathviz/euler.js' | relative_url }}"></script>
