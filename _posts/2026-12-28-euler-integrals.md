---
title: "Gamma and Beta, Seen from Higher Dimensions"
date: "2026-12-28"
description: "Substituting t = r² turns Γ(s) into the radial part of the Gaussian integral over ℝⁿ with n = 2s, so the −1 in t^(s−1) is the n−1 in r^(n−1). From there, Γ(1/2) = √π comes from the 0-sphere having two points, Γ(s+1) = sΓ(s) relates spheres two dimensions apart, the Beta function measures how a sphere in ℝ^(m+n) splits between ℝ^m and ℝ^n, and Stirling's formula describes a Gaussian concentrating on a thin shell. Log-convexity explains why Γ is the right interpolation to non-integer dimensions."
category: "tech"
tags: ["mathematics", "analysis", "special-functions"]
math: true
preview_image: "/assets/img/posts/euler-integrals/ball-volume.png"
preview_alt: "Area of the unit sphere and volume of the unit ball as the dimension n goes from 1 to 20: the ball's volume is largest at n=5, the sphere's area at n=7, and both then go quickly to zero."
---

<link rel="stylesheet" href="{{ '/assets/css/mathviz.css' | relative_url }}">

Euler's two integrals are usually introduced on the half-line,

$$
\Gamma(s)=\int_0^\infty t^{s-1}e^{-t}\,dt,\qquad B(p,q)=\int_0^1x^{p-1}(1-x)^{q-1}\,dx ,
$$

followed by a list of facts: $$\Gamma(s+1)=s\Gamma(s)$$, $$\Gamma(n)=(n-1)!$$, $$\Gamma(\tfrac12)=\sqrt\pi$$, $$B(p,q)=\Gamma(p)\Gamma(q)/\Gamma(p+q)$$, Stirling's formula. Each one can be checked on the half-line, but the half-line does not explain them. Why $$t^{s-1}$$, with that $$-1$$? Why should B be a ratio of Γs? Where does the π come from?

These questions are easier in $$\mathbb R^n$$. Substitute $$t=r^2$$:

$$
\Gamma(s)=2\int_0^\infty r^{2s-1}e^{-r^2}\,dr .
$$

With $$n=2s$$, the weight is $$r^{n-1}$$, which is how volume in $$\mathbb R^n$$ grows with the radius: the shell between radii $$r$$ and $$r+dr$$ has volume $$\lvert S^{n-1}\rvert\,r^{n-1}\,dr$$, where $$\lvert S^{n-1}\rvert$$ is the area of the unit sphere. The $$-1$$ in $$t^{s-1}$$ is the $$n-1$$ in $$r^{n-1}$$: a sphere has one dimension fewer than the space around it.

## Γ is a Gaussian integral with the sphere divided out

Integrate $$e^{-\lvert x\rvert^2}$$ over $$\mathbb R^n$$ in two ways. The function is a product, $$e^{-x_1^2}\cdots e^{-x_n^2}$$, so the integral is $$I^n$$ with $$I=\int_{\mathbb R}e^{-x^2}\,dx$$. It also depends only on $$\lvert x\rvert$$, so we can integrate shell by shell. Together,

$$
I^n=\int_{\mathbb R^n}e^{-\lvert x\rvert^2}\,dx=\lvert S^{n-1}\rvert\int_0^\infty r^{n-1}e^{-r^2}\,dr=\tfrac12\,\lvert S^{n-1}\rvert\,\Gamma\big(\tfrac n2\big).
\tag{1}
$$

So $$\Gamma(n/2)$$ is the Gaussian integral over $$\mathbb R^n$$ with the area of the unit sphere divided out. The values at half-integers all come from (1):

- $$n=2$$: the unit circle has length $$2\pi$$ and $$\Gamma(1)=1$$, so $$I^2=\pi$$. This is where the π comes from.
- $$n=1$$: the unit sphere $$S^0=\{-1,1\}$$ is two points, so $$\lvert S^0\rvert=2$$ and $$\Gamma(\tfrac12)=I=\sqrt\pi$$.

For general $$n$$, (1) gives the area of the sphere. The ball is made of thin cones from its center to the sphere, so $$\lvert B^n\rvert=\lvert S^{n-1}\rvert/n$$ (this also follows from [Stokes' theorem]({% post_url 2026-12-28-stokes-theorem %})), and

$$
\lvert S^{n-1}\rvert=\frac{2\pi^{n/2}}{\Gamma(n/2)},\qquad \lvert B^n\rvert=\frac{\pi^{n/2}}{\Gamma(n/2+1)} .
$$

For $$n=3$$, $$\lvert S^2\rvert=2\pi^{3/2}/(\sqrt\pi/2)=4\pi$$.

## Γ(s+1) = sΓ(s): two dimensions up

In the radial form, the recursion is one integration by parts. Since $$2re^{-r^2}\,dr=-d(e^{-r^2})$$,

$$
\Gamma\big(\tfrac n2+1\big)=\int_0^\infty r^{n}\cdot 2r\,e^{-r^2}\,dr=n\int_0^\infty r^{n-1}e^{-r^2}\,dr=\tfrac n2\,\Gamma\big(\tfrac n2\big).
$$

Through (1) it is also a statement about spheres. Using (1) for $$n$$ and $$n+2$$, together with $$I^{n+2}=\pi I^n$$, the recursion becomes

$$
\lvert S^{n+1}\rvert=\frac{2\pi}{n}\,\lvert S^{n-1}\rvert=2\pi\,\lvert B^n\rvert .
$$

The sphere two dimensions up has the area of a unit circle times the volume of a ball. This has a short direct proof. Write $$\mathbb R^{n+2}=\mathbb R^n\times\mathbb R^2$$, a point as $$(y,w)$$, and use polar coordinates $$(\rho,\varphi)$$ for $$w$$, so $$dx=dy\,\rho\,d\rho\,d\varphi$$. With $$R=\lvert x\rvert$$ we have $$R^2=\lvert y\rvert^2+\rho^2$$, so at fixed $$y$$, $$\rho\,d\rho=R\,dR$$ and

$$
dx=dy\;d\varphi\;R\,dR .
$$

In a thin shell $$1\le R\le1+\delta$$, each $$y$$ in the unit ball contributes $$2\pi\delta$$ to first order, so the shell has volume $$2\pi\lvert B^n\rvert\,\delta$$, and also $$\lvert S^{n+1}\rvert\,\delta$$. The computation says more: the part of $$S^{n+1}$$ lying over any region $$A\subset B^n$$ has area $$2\pi\lvert A\rvert$$. If you drop two coordinates from a uniformly random point on $$S^{n+1}$$, you get a uniformly random point in $$B^n$$. For $$n=1$$ this is Archimedes' observation about the sphere $$S^2$$: slices of equal thickness have equal area.

Why drop exactly two coordinates? Hide $$k$$ coordinates instead. At fixed $$y$$ their radial volume factor is $$\rho^{k-1}d\rho=\rho^{k-2}R\,dR$$. On the unit sphere this leaves a density proportional to $$(1-\lvert y\rvert^2)^{(k-2)/2}$$. Hide one coordinate and points pile up near the rim. Hide three and they favor the center. Two is the one case where the shrinking sphere over $$y$$ and the thickening radial slice cancel exactly.

There is a trap in looking at a disk full of dots. Even at constant density, the outer rings hold more dots if the rings have equal width. To give them equal area, divide the squared radius $$X=r^2$$ evenly. Keep two coordinates and hide $$k$$. Since $$2\pi r\,dr=\pi\,dX$$, integrating the density above from $$x$$ to 1 and normalizing gives

$$
\Pr(X>x)=(1-x)^{k/2},\qquad 0\le x\le 1.
$$

<figure class="mv-figure">
  <div class="mv" data-mv="disk-projection"></div>
  <figcaption><strong>Project onto a disk.</strong> Left, 3,000 uniform random directions projected onto their first two coordinates. Right, the fraction in each ring, from the center out, with the exact probabilities in gold. The dashed line marks 10%. Select the outermost ring. How many points would you expect there if we hid just one coordinate?</figcaption>
</figure>

The outermost ring takes up a tenth of the area. Hide one coordinate and it catches about $$\sqrt{0.1}\approx 31.6\%$$ of the points. Hide six and it catches only $$0.1^3=0.1\%$$. That is a factor of over 300 for the very same ring. We will meet $$X$$ again as a Beta random variable.

## Non-integer dimensions

Nothing in $$r^{n-1}\,dr$$ requires $$n$$ to be an integer, and $$\Gamma(s)$$ for real $$s>0$$ is the same radial integral in "dimension $$2s$$". Physicists use this: in dimensional regularization, Feynman integrals are computed in $$d=4-\varepsilon$$ dimensions, with $$\int e^{-\lvert k\rvert^2}\,d^dk=\pi^{d/2}$$ and the sphere factor $$2\pi^{d/2}/\Gamma(d/2)$$ taken as definitions for non-integer $$d$$.

Is this the right way to interpolate? Plenty of other functions satisfy $$f(1)=1$$ and $$f(x+1)=xf(x)$$; for any constant $$a$$, so does

$$
f_a(x)=\Gamma(x)\,e^{a\sin 2\pi x}.
$$

What singles out Γ is that $$\ln\Gamma$$ is convex. This comes from the integral: $$\Gamma(s)=\int_0^\infty t^se^{-t}\,dt/t$$ is a positive mixture of the functions $$s\mapsto t^s$$, each of which has a linear logarithm. By Cauchy–Schwarz,

$$
\Gamma\Big(\frac{s_1+s_2}{2}\Big)=\int_0^\infty t^{s_1/2}\,t^{s_2/2}\,e^{-t}\,\frac{dt}{t}\le\sqrt{\Gamma(s_1)\,\Gamma(s_2)} .
$$

The Bohr–Mollerup theorem says this is enough: Γ is the only positive function on $$(0,\infty)$$ with $$f(1)=1$$, $$f(x+1)=xf(x)$$, and $$\ln f$$ convex. The idea is visible in $$f_a$$. The recursion copies any wiggle on $$[1,2]$$ unchanged to $$[n,n+1]$$. But if $$\ln f$$ is convex, its slope on $$[n,n+1]$$ is squeezed between $$\ln(n-1)$$ and $$\ln(n+1)$$, so far out $$\ln f$$ is nearly straight, and the copied wiggle eventually breaks convexity. The proof squeezes $$\ln f(x)$$ between two secant slopes and produces Gauss's product formula on the way,

$$
\Gamma(x)=\lim_{n\to\infty}\frac{n!\,n^x}{x(x+1)\cdots(x+n)} .
$$

Artin's short book gives the proof in a few pages.

<figure class="mv-figure">
  <div class="mv" data-mv="gamma-impostor"></div>
  <figcaption><strong>Experiment 1.</strong> Drag \(a\). Top: Γ (teal) and \(f_a\) (rust), both passing through every \((n,(n-1)!)\). Bottom: \((\ln f_a)''\) and \((\ln\Gamma)''=\psi'\) (dashed), shaded blue where \((\ln f_a)''<0\). However small \(a\) is, \(f_a\) eventually stops being log-convex.</figcaption>
</figure>

## Beta: how a sphere splits

Now split $$\mathbb R^{m+n}=\mathbb R^m\times\mathbb R^n$$ and write a point as $$(y,z)$$. Every unit vector has the form

$$
(y,z)=(\cos\theta\;u,\ \sin\theta\;v),\qquad u\in S^{m-1},\ v\in S^{n-1},\ \theta\in[0,\tfrac\pi2],
$$

where $$\cos^2\theta=\lvert y\rvert^2$$ is the share of the squared length that lies in $$\mathbb R^m$$. Use polar coordinates in each factor, $$y=a\,u$$ and $$z=b\,v$$, and then $$a=R\cos\theta$$, $$b=R\sin\theta$$:

$$
dy\,dz=a^{m-1}\,da\,d\sigma(u)\;b^{n-1}\,db\,d\sigma(v)=R^{m+n-1}\cos^{m-1}\theta\,\sin^{n-1}\theta\;dR\,d\theta\,d\sigma(u)\,d\sigma(v).
$$

Taking a thin shell around $$R=1$$ as before, and substituting $$\cos^2\theta$$ for the Beta variable in the last step,

$$
\lvert S^{m+n-1}\rvert=\lvert S^{m-1}\rvert\,\lvert S^{n-1}\rvert\int_0^{\pi/2}\cos^{m-1}\theta\,\sin^{n-1}\theta\,d\theta=\tfrac12\,B\big(\tfrac m2,\tfrac n2\big)\,\lvert S^{m-1}\rvert\,\lvert S^{n-1}\rvert .
$$

Now put in $$\lvert S^{k-1}\rvert=2\pi^{k/2}/\Gamma(k/2)$$ for $$k=m,n,m+n$$. The powers of π cancel and

$$
B\big(\tfrac m2,\tfrac n2\big)=\frac{\Gamma(m/2)\,\Gamma(n/2)}{\Gamma\big((m+n)/2\big)} .
\tag{2}
$$

The Beta function measures how a sphere splits between two orthogonal subspaces. In probability terms: for a uniformly random direction in $$\mathbb R^{m+n}$$, the share of its squared length in the first $$m$$ coordinates has density $$x^{m/2-1}(1-x)^{n/2-1}/B(\tfrac m2,\tfrac n2)$$, the $$\mathrm{Beta}(\tfrac m2,\tfrac n2)$$ distribution.

Take $$n=2$$. The share is then the squared radius of a uniform point in $$B^m$$, by the projection we just worked out. For this share to be at most $$x$$, the point must land in a ball of radius $$\sqrt x$$. Its volume fraction is $$x^{m/2}$$. Differentiate and we get the $$\mathrm{Beta}(m/2,1)$$ density straight from the scaling of volume.

The same computation works for real exponents once the square roots are removed. Put $$u=\lvert y\rvert^2$$ and $$v=\lvert z\rvert^2$$; the exponential only sees the total $$R=u+v$$, so use the total and the share $$x=u/(u+v)$$ as coordinates. Then $$u=Rx$$, $$v=R(1-x)$$, $$du\,dv=R\,dR\,dx$$, and the integrand separates:

$$
\Gamma(p)\Gamma(q)=\iint_{u,v>0}u^{p-1}v^{q-1}e^{-(u+v)}\,du\,dv=\int_0^\infty R^{p+q-1}e^{-R}\,dR\int_0^1x^{p-1}(1-x)^{q-1}\,dx=\Gamma(p+q)\,B(p,q).
$$

The separation has a probabilistic meaning. Let $$G=(G_1,G_2)$$ be a random vector in $$\mathbb R^m\times\mathbb R^n$$ with density $$\pi^{-(m+n)/2}e^{-\lvert y\rvert^2-\lvert z\rvert^2}$$. Then $$\lvert G_1\rvert^2\sim\mathrm{Gamma}(\tfrac m2)$$ and $$\lvert G_2\rvert^2\sim\mathrm{Gamma}(\tfrac n2)$$ are independent, their sum $$\lvert G\rvert^2$$ is $$\mathrm{Gamma}(\tfrac{m+n}2)$$, the share $$\lvert G_1\rvert^2/\lvert G\rvert^2$$ is $$\mathrm{Beta}(\tfrac m2,\tfrac n2)$$, and the total and the share are independent. The independence is rotation invariance: the length of $$G$$ is independent of its direction, and the share depends only on the direction. For real $$p,q$$ the statement survives without the geometry: if $$U\sim\mathrm{Gamma}(p)$$ and $$V\sim\mathrm{Gamma}(q)$$ are independent, then $$U+V$$ and $$U/(U+V)$$ are independent, which is the separation above.

There are two kinds of independence here. Which survives if we change the Gaussian? Pick a uniform direction and independently toss a coin to decide how far to go, 1 for heads and 2 for tails. The share still has the same Beta law and is still independent of the total. But the two squared lengths $$U,V$$ now tell us something about each other. As soon as I see $$U>1$$, I know we went 2, so $$V=4-U$$.

What is special about the Gaussian is that it separates in both coordinate systems. Written as $$e^{-(u+v)}$$, it sees only the total. Written as $$e^{-u}e^{-v}$$, it gives each block its own factor. For a positive continuous radial density factor $$h(u+v)$$ to split into a product like this, evaluating the product on the two axes gives $$h(u+v)h(0)=h(u)h(v)$$. Taking logs, $$\log(h(t)/h(0))$$ is continuous and additive, hence linear. Integrability forces the slope to be negative. Asking for independence of the two blocks has led us back to the Gaussian.

<figure class="mv-figure">
  <div class="mv" data-mv="gamma-beta"></div>
  <figcaption><strong>Experiment 2.</strong> Each dot is a pair of independent \(U\sim\mathrm{Gamma}(p)\) and \(V\sim\mathrm{Gamma}(q)\), colored by the share \(X=U/(U+V)\). When \(p=m/2\) and \(q=n/2\), the pair is \((\lvert G_1\rvert^2,\lvert G_2\rvert^2)\) for a Gaussian vector \(G\). Gold dashed lines have equal total, faint rays have equal share. Right: histograms of the total and the share, with the \(\mathrm{Gamma}(p+q)\) and \(\mathrm{Beta}(p,q)\) densities in gold. At every distance from the corner the colors are mixed in the same proportions, which is the independence.</figcaption>
</figure>

## Stirling: a thin shell

Go back to a single $$\mathbb R^n$$ and let $$G$$ have density $$\pi^{-n/2}e^{-\lvert x\rvert^2}$$. Its squared length has density $$t^{n/2-1}e^{-t}/\Gamma(n/2)$$, with mean $$n/2$$ and variance $$n/2$$. So $$\lvert G\rvert^2=n/2+O(\sqrt n)$$ and $$\lvert G\rvert=\sqrt{n/2}+O(1)$$: the radius grows like $$\sqrt n$$ while the thickness of the shell stays bounded (the standard deviation of $$\lvert G\rvert$$ tends to $$1/2$$). In high dimensions, almost all of the Gaussian's mass is on a thin shell.

<figure class="mv-figure">
  <div class="mv" data-mv="gaussian-shell"></div>
  <figcaption><strong>Experiment 3.</strong> Drag the dimension \(n\). The curve is the density of \(\lvert G\rvert\), that is \(2r^{n-1}e^{-r^2}/\Gamma(n/2)\). The peak moves out like \(\sqrt{n/2}\), its width hardly changes, and the probability of landing inside the unit ball (gold line) quickly becomes negligible.</figcaption>
</figure>

Stirling's formula is this concentration written for the factorial. $$n!=\Gamma(n+1)=\int_0^\infty t^ne^{-t}\,dt$$ is the radial integral in dimension $$2n+2$$, and its integrand $$e^{\,n\ln t-t}$$ peaks at $$t=n$$. With $$t=n+z\sqrt n$$,

$$
n\ln t-t=n\ln n-n-\frac{z^2}{2}+O\Big(\frac{z^3}{\sqrt n}\Big),
$$

so the integrand is close to a Gaussian bump of height $$n^ne^{-n}$$ and width $$\sqrt n$$, and

$$
n!\approx n^ne^{-n}\cdot\sqrt n\int_{-\infty}^\infty e^{-z^2/2}\,dz=\sqrt{2\pi n}\,\Big(\frac ne\Big)^n .
$$

Controlling the tails turns this into a theorem: the ratio of the two sides tends to 1, and in fact equals $$1+\frac1{12n}+O(n^{-2})$$. This is Laplace's method.

<figure class="mv-figure">
  <div class="mv" data-mv="stirling"></div>
  <figcaption><strong>Experiment 4.</strong> Drag \(n\). The teal curve is \(t^ne^{-t}\), with the height divided by \(n^ne^{-n}\) and the horizontal axis rescaled to \(z=(t-n)/\sqrt n\); the gold dashed curve is \(e^{-z^2/2}\). The readout compares \(n!\) with \(\sqrt{2\pi n}(n/e)^n\).</figcaption>
</figure>

Applied to the ball, Stirling's formula gives

$$
\lvert B^n\rvert=\frac{\pi^{n/2}}{\Gamma(n/2+1)}\sim\frac{1}{\sqrt{\pi n}}\Big(\frac{2\pi e}{n}\Big)^{n/2},
$$

which tends to zero. The volume of the unit ball is largest at $$n=5$$, and the area of the unit sphere at $$n=7$$.

<figure>
  <img src="{{ '/assets/img/posts/euler-integrals/ball-volume.png' | relative_url }}" alt="Area of the unit sphere and volume of the unit ball as the dimension n goes from 1 to 20: the ball's volume is largest at n=5, about 5.26; the sphere's area is largest at n=7, about 33.1; after that both go quickly to zero." width="1316" height="690" loading="lazy">
  <figcaption><strong>Figure 1.</strong> \(\lvert S^{n-1}\rvert=2\pi^{n/2}/\Gamma(n/2)\) and \(\lvert B^n\rvert=\pi^{n/2}/\Gamma(n/2+1)\) for \(n=1,\dots,20\). The Γ in the denominator eventually outgrows \(\pi^{n/2}\).</figcaption>
</figure>

## References

- E. Artin, *The Gamma Function*, 1964 (German original 1931). A short book built around log-convexity and the Bohr–Mollerup theorem.
- G. E. Andrews, R. Askey and R. Roy, *Special Functions*, Cambridge University Press, 1999. Chapter 1 covers the Gamma and Beta functions.
- R. Vershynin, *High-Dimensional Probability*, Cambridge University Press, 2018. Chapter 3 covers the concentration of the norm of a Gaussian vector.

<script defer src="{{ '/assets/js/mathviz/core.js' | relative_url }}"></script>
<script defer src="{{ '/assets/js/mathviz/euler.js' | relative_url }}"></script>
