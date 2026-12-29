---
title: "从高维看 Γ 函数与 B 函数"
date: "2026-12-28"
slug: "euler-integrals"
description: "代换 t = r² 之后，Γ(s) 就是 ℝⁿ 上 Gauss 积分的径向部分，n = 2s；t^(s−1) 里的 −1 就是 r^(n−1) 里的 n−1。由此，Γ(1/2) = √π 来自 0 维球面只有两个点，Γ(s+1) = sΓ(s) 联系着相差两维的球面，B 函数度量 ℝ^(m+n) 中的球面如何分到 ℝ^m 和 ℝ^n 上，Stirling 公式描述的是 Gauss 分布集中在一层薄壳上。对数凸性说明了为什么 Γ 是向非整数维插值的正确方式。"
category: "tech"
tags: ["mathematics", "analysis", "special-functions"]
math: true
preview_image: "/assets/img/posts/euler-integrals/ball-volume.png"
preview_alt: "单位球面面积和单位球体积随维数 n 从 1 到 20 的变化：球体积在 n=5 处最大，球面面积在 n=7 处最大，之后两者都迅速趋于零。"
---

<link rel="stylesheet" href="{{ '/assets/css/mathviz.css' | relative_url }}">

欧拉的两个积分通常在半直线上登场：

$$
\Gamma(s)=\int_0^\infty t^{s-1}e^{-t}\,dt,\qquad B(p,q)=\int_0^1x^{p-1}(1-x)^{q-1}\,dx ,
$$

接着是一串性质：$$\Gamma(s+1)=s\Gamma(s)$$，$$\Gamma(n)=(n-1)!$$，$$\Gamma(\tfrac12)=\sqrt\pi$$，$$B(p,q)=\Gamma(p)\Gamma(q)/\Gamma(p+q)$$，Stirling 公式。每一条都能在半直线上验证，但半直线解释不了它们。为什么是 $$t^{s-1}$$，那个 $$-1$$ 从哪来？B 为什么是几个 Γ 的比？π 又是从哪来的？

这些问题放到 $$\mathbb R^n$$ 里更好回答。代换 $$t=r^2$$：

$$
\Gamma(s)=2\int_0^\infty r^{2s-1}e^{-r^2}\,dr .
$$

令 $$n=2s$$，权重就是 $$r^{n-1}$$，这正是 $$\mathbb R^n$$ 中体积随半径增长的方式：半径 $$r$$ 到 $$r+dr$$ 之间的球壳体积是 $$\lvert S^{n-1}\rvert\,r^{n-1}\,dr$$，其中 $$\lvert S^{n-1}\rvert$$ 是单位球面的面积。$$t^{s-1}$$ 里的 $$-1$$ 就是 $$r^{n-1}$$ 里的 $$n-1$$：球面比它所在的空间少一维。

## Γ 是除掉球面之后的 Gauss 积分

用两种方法在 $$\mathbb R^n$$ 上积分 $$e^{-\lvert x\rvert^2}$$。这个函数是乘积 $$e^{-x_1^2}\cdots e^{-x_n^2}$$，所以积分等于 $$I^n$$，$$I=\int_{\mathbb R}e^{-x^2}\,dx$$。它又只依赖于 $$\lvert x\rvert$$，所以可以一层一层地按球壳积分。合起来，

$$
I^n=\int_{\mathbb R^n}e^{-\lvert x\rvert^2}\,dx=\lvert S^{n-1}\rvert\int_0^\infty r^{n-1}e^{-r^2}\,dr=\tfrac12\,\lvert S^{n-1}\rvert\,\Gamma\big(\tfrac n2\big).
\tag{1}
$$

所以 $$\Gamma(n/2)$$ 就是 $$\mathbb R^n$$ 上的 Gauss 积分除掉单位球面的面积。半整数处的值都来自 (1)：

- $$n=2$$：单位圆周长 $$2\pi$$，$$\Gamma(1)=1$$，所以 $$I^2=\pi$$。π 就是从这里来的。
- $$n=1$$：单位球面 $$S^0=\{-1,1\}$$ 只有两个点，$$\lvert S^0\rvert=2$$，所以 $$\Gamma(\tfrac12)=I=\sqrt\pi$$。

对一般的 $$n$$，(1) 给出球面的面积。球体由从球心到球面的细锥组成，所以 $$\lvert B^n\rvert=\lvert S^{n-1}\rvert/n$$（也可以由 [Stokes 定理]({% link _zh/stokes-theorem.md %})得到），于是

$$
\lvert S^{n-1}\rvert=\frac{2\pi^{n/2}}{\Gamma(n/2)},\qquad \lvert B^n\rvert=\frac{\pi^{n/2}}{\Gamma(n/2+1)} .
$$

$$n=3$$ 时，$$\lvert S^2\rvert=2\pi^{3/2}/(\sqrt\pi/2)=4\pi$$。

## Γ(s+1) = sΓ(s)：升高两维

写成径向积分，递推就是一次分部积分。因为 $$2re^{-r^2}\,dr=-d(e^{-r^2})$$，

$$
\Gamma\big(\tfrac n2+1\big)=\int_0^\infty r^{n}\cdot 2r\,e^{-r^2}\,dr=n\int_0^\infty r^{n-1}e^{-r^2}\,dr=\tfrac n2\,\Gamma\big(\tfrac n2\big).
$$

通过 (1)，它也是关于球面的一句话。对 $$n$$ 和 $$n+2$$ 各用一次 (1)，再用 $$I^{n+2}=\pi I^n$$，递推就变成

$$
\lvert S^{n+1}\rvert=\frac{2\pi}{n}\,\lvert S^{n-1}\rvert=2\pi\,\lvert B^n\rvert .
$$

高两维的球面，面积等于单位圆周长乘以球的体积。这件事有一个很短的直接证明。把 $$\mathbb R^{n+2}$$ 写成 $$\mathbb R^n\times\mathbb R^2$$，点记为 $$(y,w)$$，对 $$w$$ 用极坐标 $$(\rho,\varphi)$$，则 $$dx=dy\,\rho\,d\rho\,d\varphi$$。记 $$R=\lvert x\rvert$$，有 $$R^2=\lvert y\rvert^2+\rho^2$$，所以固定 $$y$$ 时 $$\rho\,d\rho=R\,dR$$，

$$
dx=dy\;d\varphi\;R\,dR .
$$

在薄壳 $$1\le R\le1+\delta$$ 里，单位球中的每个 $$y$$ 在一阶近似下贡献 $$2\pi\delta$$，所以薄壳的体积是 $$2\pi\lvert B^n\rvert\,\delta$$，它同时也是 $$\lvert S^{n+1}\rvert\,\delta$$。这个计算说的还更多：$$S^{n+1}$$ 落在任一区域 $$A\subset B^n$$ 上方的部分，面积是 $$2\pi\lvert A\rvert$$。在 $$S^{n+1}$$ 上均匀随机取一点，去掉两个坐标，得到的是 $$B^n$$ 中均匀随机的一点。$$n=1$$ 时，这就是 Archimedes 对球面 $$S^2$$ 的观察：等厚的切片面积相等。

为什么偏偏去掉两个坐标？试着藏起 $$k$$ 个。固定 $$y$$，这 $$k$$ 个坐标的径向体积因子是 $$\rho^{k-1}d\rho=\rho^{k-2}R\,dR$$。在单位球面上，投影的密度就正比于 $$(1-\lvert y\rvert^2)^{(k-2)/2}$$。藏一个坐标，点往边缘挤。藏三个，中心的密度更高。只有藏两个时，越靠近边缘，圆周缩短的比例恰好抵消径向切片变厚的比例。

这里有个容易看走眼的地方。即使圆盘上的密度是常数，等宽的外环也比内环容得下更多的点。把半径平方 $$X=r^2$$ 等分，才是把面积等分。保留两个坐标，藏起 $$k$$ 个，半径 $$r$$ 处的面积元 $$2\pi r\,dr=\pi\,dX$$，所以把刚才的密度从 $$x$$ 积到 1 再归一化，得到

$$
\Pr(X>x)=(1-x)^{k/2},\qquad 0\le x\le 1.
$$

<figure class="mv-figure">
  <div class="mv" data-mv="disk-projection"></div>
  <figcaption><strong>投影到圆盘。</strong> 左图把 3000 个均匀随机方向投到前两个坐标上。右图从圆心向外，逐环比较样本频率和理论概率（金线）。虚线是 10%。选最外一环，猜猜藏起一个坐标时，它会接住多少点？</figcaption>
</figure>

最外环只占面积的十分之一。藏一个坐标，它接住约 $$\sqrt{0.1}\approx 31.6\%$$ 的点。藏六个，只剩 $$0.1^3=0.1\%$$。同一个圆环，差了三百多倍。稍后会看到，$$X$$ 就是一个 Beta 随机变量。

## 非整数维

$$r^{n-1}\,dr$$ 里没有任何地方要求 $$n$$ 是整数。实数 $$s>0$$ 处的 $$\Gamma(s)$$，就是"$$2s$$ 维"里同一个径向积分。物理学家确实这样用：在维数正规化里，Feynman 积分在 $$d=4-\varepsilon$$ 维中计算，对非整数的 $$d$$，$$\int e^{-\lvert k\rvert^2}\,d^dk=\pi^{d/2}$$ 和球面因子 $$2\pi^{d/2}/\Gamma(d/2)$$ 被直接当作定义。

但这是正确的插值方式吗？满足 $$f(1)=1$$、$$f(x+1)=xf(x)$$ 的函数多得是；对任意常数 $$a$$，

$$
f_a(x)=\Gamma(x)\,e^{a\sin 2\pi x}
$$

都满足。把 Γ 挑出来的是 $$\ln\Gamma$$ 的凸性。它来自积分本身：$$\Gamma(s)=\int_0^\infty t^se^{-t}\,dt/t$$ 是函数 $$s\mapsto t^s$$ 的正系数混合，而每个 $$t^s$$ 的对数都是 $$s$$ 的线性函数。由 Cauchy–Schwarz 不等式，

$$
\Gamma\Big(\frac{s_1+s_2}{2}\Big)=\int_0^\infty t^{s_1/2}\,t^{s_2/2}\,e^{-t}\,\frac{dt}{t}\le\sqrt{\Gamma(s_1)\,\Gamma(s_2)} .
$$

Bohr–Mollerup 定理说这就够了：$$(0,\infty)$$ 上满足 $$f(1)=1$$、$$f(x+1)=xf(x)$$ 且 $$\ln f$$ 为凸的正函数只有 Γ。从 $$f_a$$ 就能看出道理。递推把 $$[1,2]$$ 上的任何抖动原样复制到 $$[n,n+1]$$ 上。但如果 $$\ln f$$ 是凸的，它在 $$[n,n+1]$$ 上的斜率被夹在 $$\ln(n-1)$$ 和 $$\ln(n+1)$$ 之间，所以越往外 $$\ln f$$ 越接近直线，被复制过去的抖动迟早会破坏凸性。证明就是把 $$\ln f(x)$$ 夹在两条割线斜率之间，顺带得到 Gauss 的乘积公式

$$
\Gamma(x)=\lim_{n\to\infty}\frac{n!\,n^x}{x(x+1)\cdots(x+n)} .
$$

Artin 的小书用几页纸给出了完整证明。

<figure class="mv-figure">
  <div class="mv" data-mv="gamma-impostor"></div>
  <figcaption><strong>实验 1.</strong> 拖动 \(a\)。上图：Γ（青色）和 \(f_a\)（橙色），都经过每个点 \((n,(n-1)!)\)。下图：\((\ln f_a)''\) 和 \((\ln\Gamma)''=\psi'\)（虚线），\((\ln f_a)''<0\) 的地方涂成蓝色。\(a\) 再小，\(f_a\) 迟早都会失去对数凸性。</figcaption>
</figure>

## B 函数：球面怎样分开

现在把 $$\mathbb R^{m+n}$$ 拆成 $$\mathbb R^m\times\mathbb R^n$$，点记为 $$(y,z)$$。每个单位向量都可以写成

$$
(y,z)=(\cos\theta\;u,\ \sin\theta\;v),\qquad u\in S^{m-1},\ v\in S^{n-1},\ \theta\in[0,\tfrac\pi2],
$$

其中 $$\cos^2\theta=\lvert y\rvert^2$$ 是长度平方落在 $$\mathbb R^m$$ 里的份额。在两个因子里各用极坐标，$$y=a\,u$$，$$z=b\,v$$，再令 $$a=R\cos\theta$$，$$b=R\sin\theta$$：

$$
dy\,dz=a^{m-1}\,da\,d\sigma(u)\;b^{n-1}\,db\,d\sigma(v)=R^{m+n-1}\cos^{m-1}\theta\,\sin^{n-1}\theta\;dR\,d\theta\,d\sigma(u)\,d\sigma(v).
$$

和前面一样取 $$R=1$$ 附近的薄壳，最后一步把 $$\cos^2\theta$$ 代作 B 函数的积分变量，得到

$$
\lvert S^{m+n-1}\rvert=\lvert S^{m-1}\rvert\,\lvert S^{n-1}\rvert\int_0^{\pi/2}\cos^{m-1}\theta\,\sin^{n-1}\theta\,d\theta=\tfrac12\,B\big(\tfrac m2,\tfrac n2\big)\,\lvert S^{m-1}\rvert\,\lvert S^{n-1}\rvert .
$$

对 $$k=m,n,m+n$$ 代入 $$\lvert S^{k-1}\rvert=2\pi^{k/2}/\Gamma(k/2)$$，π 的幂次互相抵消，得到

$$
B\big(\tfrac m2,\tfrac n2\big)=\frac{\Gamma(m/2)\,\Gamma(n/2)}{\Gamma\big((m+n)/2\big)} .
\tag{2}
$$

B 函数度量的是球面如何分到两个正交子空间上。用概率的话说：在 $$\mathbb R^{m+n}$$ 中均匀随机地取一个方向，它的长度平方落在前 $$m$$ 个坐标上的份额，密度为 $$x^{m/2-1}(1-x)^{n/2-1}/B(\tfrac m2,\tfrac n2)$$，也就是 $$\mathrm{Beta}(\tfrac m2,\tfrac n2)$$ 分布。

取 $$n=2$$。由刚才的投影，这个份额就是 $$B^m$$ 中均匀随机一点的半径平方。份额不超过 $$x$$，等价于点落在半径为 $$\sqrt x$$ 的球里。这个小球占总体积的 $$x^{m/2}$$。求个导，单凭体积怎样随半径缩放，就得到了 $$\mathrm{Beta}(m/2,1)$$ 的密度。

去掉平方根，同样的计算对实数指数也成立。令 $$u=\lvert y\rvert^2$$，$$v=\lvert z\rvert^2$$；指数函数只看总量 $$R=u+v$$，所以改用总量和份额 $$x=u/(u+v)$$ 作坐标。于是 $$u=Rx$$，$$v=R(1-x)$$，$$du\,dv=R\,dR\,dx$$，被积函数分离开来：

$$
\Gamma(p)\Gamma(q)=\iint_{u,v>0}u^{p-1}v^{q-1}e^{-(u+v)}\,du\,dv=\int_0^\infty R^{p+q-1}e^{-R}\,dR\int_0^1x^{p-1}(1-x)^{q-1}\,dx=\Gamma(p+q)\,B(p,q).
$$

这个分离有概率上的含义。设 $$G=(G_1,G_2)$$ 是 $$\mathbb R^m\times\mathbb R^n$$ 中的随机向量，密度为 $$\pi^{-(m+n)/2}e^{-\lvert y\rvert^2-\lvert z\rvert^2}$$。那么 $$\lvert G_1\rvert^2\sim\mathrm{Gamma}(\tfrac m2)$$ 与 $$\lvert G_2\rvert^2\sim\mathrm{Gamma}(\tfrac n2)$$ 相互独立，它们的和 $$\lvert G\rvert^2$$ 服从 $$\mathrm{Gamma}(\tfrac{m+n}2)$$，份额 $$\lvert G_1\rvert^2/\lvert G\rvert^2$$ 服从 $$\mathrm{Beta}(\tfrac m2,\tfrac n2)$$，而且总量与份额相互独立。这个独立性就是旋转不变性：$$G$$ 的长度与方向独立，而份额只依赖于方向。对实数 $$p,q$$，去掉几何图像，结论依然成立：若 $$U\sim\mathrm{Gamma}(p)$$ 与 $$V\sim\mathrm{Gamma}(q)$$ 独立，则 $$U+V$$ 与 $$U/(U+V)$$ 独立，这正是上面的分离。

这里有两种独立性。换掉 Gauss 分布，哪一种还在？沿均匀随机方向走，走多远独立地掷硬币决定，正面走 1，反面走 2。份额的 Beta 分布原封不动，它和总量仍然独立。可是两个分量的长度平方 $$U,V$$ 已经互相泄露了信息。只要看到 $$U>1$$，就知道走了 2，因而 $$V=4-U$$。

Gauss 分布特别的地方，是换坐标前后都能分开。写成 $$e^{-(u+v)}$$，它只看总量。写成 $$e^{-u}e^{-v}$$，两个分量又各管各的。要让正的连续径向密度因子 $$h(u+v)$$ 也能拆成两个因子的乘积，就必须有 $$h(u+v)h(0)=h(u)h(v)$$。取对数，$$\log(h(t)/h(0))$$ 是连续的可加函数，只能是线性的。可积性又要求斜率为负。这样就从两个分量独立的要求走回了 Gauss 密度。

<figure class="mv-figure">
  <div class="mv" data-mv="gamma-beta"></div>
  <figcaption><strong>实验 2.</strong> 每个点是一对独立的 \(U\sim\mathrm{Gamma}(p)\) 和 \(V\sim\mathrm{Gamma}(q)\)，颜色表示份额 \(X=U/(U+V)\)。当 \(p=m/2\)、\(q=n/2\) 时，这一对就是某个 Gauss 向量 \(G\) 的 \((\lvert G_1\rvert^2,\lvert G_2\rvert^2)\)。金色虚线上总量相等，淡色射线上份额相等。右边是总量和份额的直方图，金色曲线是 \(\mathrm{Gamma}(p+q)\) 和 \(\mathrm{Beta}(p,q)\) 的密度。离原点多远，颜色的配比都一样，这就是独立性。</figcaption>
</figure>

## Stirling：一层薄壳

回到单个 $$\mathbb R^n$$，设 $$G$$ 的密度为 $$\pi^{-n/2}e^{-\lvert x\rvert^2}$$。它的长度平方的密度是 $$t^{n/2-1}e^{-t}/\Gamma(n/2)$$，均值 $$n/2$$，方差 $$n/2$$。所以 $$\lvert G\rvert^2=n/2+O(\sqrt n)$$，$$\lvert G\rvert=\sqrt{n/2}+O(1)$$：半径像 $$\sqrt n$$ 一样增长，壳的厚度却保持有界（$$\lvert G\rvert$$ 的标准差趋于 $$1/2$$）。在高维中，Gauss 分布几乎全部的质量都在一层薄壳上。

<figure class="mv-figure">
  <div class="mv" data-mv="gaussian-shell"></div>
  <figcaption><strong>实验 3.</strong> 拖动维数 \(n\)。曲线是 \(\lvert G\rvert\) 的密度 \(2r^{n-1}e^{-r^2}/\Gamma(n/2)\)。峰像 \(\sqrt{n/2}\) 一样往外移，宽度几乎不变，落在单位球（金线）内的概率很快变得可以忽略。</figcaption>
</figure>

Stirling 公式就是这种集中现象在阶乘上的写法。$$n!=\Gamma(n+1)=\int_0^\infty t^ne^{-t}\,dt$$ 是 $$2n+2$$ 维里的径向积分，被积函数 $$e^{\,n\ln t-t}$$ 在 $$t=n$$ 处取最大值。令 $$t=n+z\sqrt n$$，

$$
n\ln t-t=n\ln n-n-\frac{z^2}{2}+O\Big(\frac{z^3}{\sqrt n}\Big),
$$

所以被积函数接近一个高 $$n^ne^{-n}$$、宽 $$\sqrt n$$ 的 Gauss 峰，

$$
n!\approx n^ne^{-n}\cdot\sqrt n\int_{-\infty}^\infty e^{-z^2/2}\,dz=\sqrt{2\pi n}\,\Big(\frac ne\Big)^n .
$$

控制住尾部，这就成了定理：两边之比趋于 1，更精确地说等于 $$1+\frac1{12n}+O(n^{-2})$$。这种方法叫 Laplace 方法。

<figure class="mv-figure">
  <div class="mv" data-mv="stirling"></div>
  <figcaption><strong>实验 4.</strong> 拖动 \(n\)。青色曲线是 \(t^ne^{-t}\)，高度除以 \(n^ne^{-n}\)，横轴换成 \(z=(t-n)/\sqrt n\)；金色虚线是 \(e^{-z^2/2}\)。读数比较 \(n!\) 与 \(\sqrt{2\pi n}(n/e)^n\)。</figcaption>
</figure>

用到球上，Stirling 公式给出

$$
\lvert B^n\rvert=\frac{\pi^{n/2}}{\Gamma(n/2+1)}\sim\frac{1}{\sqrt{\pi n}}\Big(\frac{2\pi e}{n}\Big)^{n/2},
$$

它趋于零。单位球的体积在 $$n=5$$ 时最大，单位球面的面积在 $$n=7$$ 时最大。

<figure>
  <img src="{{ '/assets/img/posts/euler-integrals/ball-volume.png' | relative_url }}" alt="单位球面面积和单位球体积随维数 n 从 1 到 20 的变化：球体积在 n=5 处最大，约为 5.26；球面面积在 n=7 处最大，约为 33.1；之后两者都迅速趋于零。" width="1316" height="690" loading="lazy">
  <figcaption><strong>图 1.</strong> \(n=1,\dots,20\) 时的 \(\lvert S^{n-1}\rvert=2\pi^{n/2}/\Gamma(n/2)\) 和 \(\lvert B^n\rvert=\pi^{n/2}/\Gamma(n/2+1)\)。分母里的 Γ 终究会比 \(\pi^{n/2}\) 增长得快。</figcaption>
</figure>

## 参考文献

- E. Artin, *The Gamma Function*, 1964（德文原版 1931）。一本围绕对数凸性和 Bohr–Mollerup 定理展开的小书。
- G. E. Andrews, R. Askey and R. Roy, *Special Functions*, Cambridge University Press, 1999. 第 1 章讲 Γ 函数与 B 函数。
- R. Vershynin, *High-Dimensional Probability*, Cambridge University Press, 2018. 第 3 章讲 Gauss 向量范数的集中。

<script defer src="{{ '/assets/js/mathviz/core.js' | relative_url }}"></script>
<script defer src="{{ '/assets/js/mathviz/euler.js' | relative_url }}"></script>
