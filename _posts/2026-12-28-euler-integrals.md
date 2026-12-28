---
title: "The Essence of Euler Integrals: the Gamma and Beta Functions"
date: "2026-12-28"
description: "Γ is the exchange rate between exponentials and powers: a power law 1/λˢ is a superposition of exponentials e^(−λt), and Γ(s) is its normalizing constant. From this one identity, Γ(s+1)=sΓ(s) is a derivative in λ; the Beta–Gamma relation is a convolution of powers and a separation of total and share; log-convexity singles out Γ among all interpolations of the factorial; Stirling's formula is one Gaussian peak; and ball volumes come from the Gaussian being both a product and rotation-invariant."
category: "tech"
tags: ["mathematics", "analysis", "special-functions"]
math: true
preview_image: "/assets/img/posts/euler-integrals/gamma-real-line.png"
preview_alt: "Graph of Γ(x) from −5 to 5: on the positive axis it passes through 0!, 1!, 2!, 3! and takes the value √π at 1/2; it has poles at 0, −1, −2, −3, −4, with branches alternating in sign between them."
---

<link rel="stylesheet" href="{{ '/assets/css/mathviz.css' | relative_url }}">

In textbooks, Euler integrals usually make their entrance like this. First come two definitions,

$$
\Gamma(s)=\int_0^\infty t^{s-1}e^{-t}\,dt,\qquad B(p,q)=\int_0^1x^{p-1}(1-x)^{q-1}\,dx ,
$$

and then a list of properties: $$\Gamma(s+1)=s\Gamma(s)$$, $$\Gamma(n)=(n-1)!$$, $$B(p,q)=\Gamma(p)\Gamma(q)/\Gamma(p+q)$$, $$\Gamma(\tfrac12)=\sqrt\pi$$, the reflection formula, Stirling's formula... Each of them can be proved, but after reading them one often still wonders: why $$t^{s-1}e^{-t}$$, of all things? Where does that "$$-1$$" come from? Why are B and Γ related? Infinitely many functions interpolate the factorial, so why is Γ "the one"?

This post argues that all these questions can be answered starting from a single identity. For $$\lambda>0$$ and $$s>0$$,

$$
\frac{1}{\lambda^s}=\frac{1}{\Gamma(s)}\int_0^\infty t^{s-1}e^{-\lambda t}\,dt .
\tag{1}
$$

(The proof is the substitution $$u=\lambda t$$.) What it says is: **power-law decay $$1/\lambda^s$$ can be written as a superposition of exponential decays $$e^{-\lambda t}$$ with weights $$t^{s-1}$$, and $$\Gamma(s)$$ is the normalizing constant of this superposition.** In other words, Γ is the exchange rate between exponentials and powers. We will see that:

- $$\Gamma(s+1)=s\Gamma(s)$$ is just (1) differentiated in $$\lambda$$;
- $$B=\Gamma\Gamma/\Gamma$$ comes from multiplying two copies of (1), that is, from convolving powers; in probability, it is the separation of "total" and "share";
- log-convexity comes from Γ itself being a superposition of exponentials (this time in $$s$$), and it singles out Γ among all functions that interpolate the factorial;
- Stirling's formula says that this superposition is dominated by one Gaussian-shaped peak;
- $$\Gamma(\tfrac12)=\sqrt\pi$$ and the volumes of balls come from the Gaussian $$e^{-\lvert x\rvert^2}$$ being both a product and rotation-invariant.

There are four small interactive experiments along the way; all numbers are computed live in your browser.

### Notation

| Symbol | Meaning |
| --- | --- |
| $$s,\ p,\ q$$ | Positive real parameters (only positive reals until Section 9). |
| $$t,\ u,\ v,\ R$$ | Positive integration variables; $$R=u+v$$ is the "total". |
| $$x$$ | A variable in $$(0,1)$$ standing for a "share", as in $$x=u/(u+v)$$; from Section 6 on, also the argument of Γ. |
| $$\lambda$$ | A decay rate, $$\lambda>0$$. |
| $$k_p(t)$$ | The normalized power kernel $$t^{p-1}/\Gamma(p)$$, $$t>0$$. |
| $$f*g$$ | Convolution on the half-line, $$(f*g)(t)=\int_0^t f(\tau)\,g(t-\tau)\,d\tau$$. |
| $$\mathcal L$$ | Laplace transform, $$\mathcal Lf(\lambda)=\int_0^\infty f(t)e^{-\lambda t}\,dt$$. |
| $$\mathrm{Gamma}(p),\ \mathrm{Beta}(p,q)$$ | Probability distributions with densities $$t^{p-1}e^{-t}/\Gamma(p)$$ ($$t>0$$) and $$x^{p-1}(1-x)^{q-1}/B(p,q)$$ ($$0<x<1$$). |
| $$\psi'$$ | The trigamma function $$(\ln\Gamma)''$$. |
| $$\lvert S^{n-1}\rvert,\ \lvert B^n\rvert$$ | Area of the unit sphere and volume of the unit ball in $$\mathbb R^n$$. |

## 1. Where the factorial comes from

Forget Γ for a moment and start with the simplest integral:

$$
\int_0^\infty e^{-\lambda t}\,dt=\frac1\lambda .
$$

Differentiate both sides in $$\lambda$$. Each derivative multiplies the integrand on the left by $$-t$$ and brings down one more factor from $$1/\lambda$$ on the right. After $$n$$ derivatives,

$$
\int_0^\infty t^ne^{-\lambda t}\,dt=\frac{n!}{\lambda^{n+1}} ,
\tag{2}
$$

and setting $$\lambda=1$$ gives $$n!=\int_0^\infty t^ne^{-t}\,dt$$. The factorial is what you get by differentiating $$1/\lambda$$ over and over, and the exponential $$e^{-\lambda t}$$ is the kernel that turns "multiply by $$t$$" into "differentiate in $$\lambda$$".

In this formula, $$n$$ appears only as an exponent of $$t$$, and $$t^s$$ makes sense for every real $$s$$, while $$n!$$ does not. So it is natural to define "$$s!$$" as $$\int_0^\infty t^se^{-t}\,dt$$. The historical notation is $$\Gamma(s+1)=\int_0^\infty t^se^{-t}\,dt$$, off by one. The next section explains that this shift is not arbitrary.

((2) with $$\lambda=1$$ also has a probabilistic reading: $$t^ne^{-t}/n!$$ is the density of the arrival time of the $$(n+1)$$-th event in a Poisson process of rate 1. A density integrates to 1, so $$\int_0^\infty t^ne^{-t}\,dt$$ must be exactly $$n!$$. This is only an interpretation; Section 5 will use it.)

## 2. Why s − 1: the scale-invariant measure dt/t

Rewrite the definition of Γ as

$$
\Gamma(s)=\int_0^\infty t^s\,e^{-t}\,\frac{dt}{t} .
\tag{3}
$$

The measure $$dt/t$$ has a special property: it is invariant under rescaling $$t\mapsto ct$$, since $$d(ct)/(ct)=dt/t$$. With $$u=\ln t$$ it becomes $$du$$, the uniform measure on a logarithmic scale. And $$t^s$$ are exactly the functions that turn rescaling into multiplication: $$(ct)^s=c^s\,t^s$$. So (3) pairs $$e^{-t}$$ with all the "scale characters" $$t^s$$ under the scale-invariant measure (this is the Mellin transform). Identity (1) is a direct consequence: rescaling $$e^{-t}$$ to $$e^{-\lambda t}$$ multiplies the result by $$\lambda^{-s}$$.

So the "$$-1$$" is not a shift made for convenience. It says that when what we care about is scale, the natural way to measure $$(0,\infty)$$ is $$dt/t$$, not $$dt$$.

On the logarithmic scale,

$$
\Gamma(s)=\int_{-\infty}^{\infty}e^{su-e^u}\,du .
$$

As $$u\to-\infty$$ the integrand decays like $$e^{su}$$ (which is why $$s>0$$ is needed); as $$u\to+\infty$$ it decays doubly exponentially. Its peak is where $$s-e^u=0$$, i.e. at $$t=s$$. So $$\Gamma(s)$$ mostly "looks at" scales near $$s$$.

<figure class="mv-figure">
  <div class="mv" data-mv="gamma-integrand"></div>
  <figcaption><strong>Experiment 1.</strong> Drag \(s\). The shaded area is \(\Gamma(s)\). On the \(\ln t\) axis (measure \(dt/t\)) the peak is exactly at \(t=s\). Switch to the \(t\) axis (measure \(dt\)) and the peak moves to \(t=s-1\); for \(s<1\) the integrand even blows up near 0. Where the peak sits depends on the measure, and that is where the "\(-1\)" comes from.</figcaption>
</figure>

## 3. A power law is a superposition of exponentials

Back to (1). It breaks a power function into a family of exponentials, and this decomposition has some immediate consequences.

**The recursion is a derivative.** Differentiate both sides of (1) in $$\lambda$$. The left side gives $$-s\lambda^{-s-1}$$; the right side gives $$-\frac{1}{\Gamma(s)}\int_0^\infty t^se^{-\lambda t}\,dt=-\frac{\Gamma(s+1)}{\Gamma(s)}\lambda^{-s-1}$$. Comparing the two,

$$
\Gamma(s+1)=s\,\Gamma(s).
\tag{4}
$$

"The derivative of $$\lambda^{-s}$$ is $$-s\lambda^{-s-1}$$" and "$$\Gamma(s+1)=s\Gamma(s)$$" are the same statement. Integration by parts proves (4) too, of course, but from this angle it is just a shadow of the power rule.

**The Riemann zeta function.** Each term of $$\zeta(s)=\sum_{n\ge1}n^{-s}$$ can be written as a superposition of exponentials using (1) with $$\lambda=n$$. Summing over $$n$$ produces the geometric series $$\sum_n e^{-nt}=1/(e^t-1)$$:

$$
\zeta(s)\,\Gamma(s)=\int_0^\infty\frac{t^{s-1}}{e^t-1}\,dt\qquad(s>1).
$$

This is the first step in the study of the zeta function.

**Learning curves.** In [From a Quadratic Hessian to a Functional Scaling Law]({% post_url 2026-11-29-from-hessian-to-functional-scaling-law %}), the loss along each eigendirection decays exponentially, and a power-law spectrum turns their sum into a power-law learning curve. That is the same identity with the roles of $$t$$ and $$\lambda$$ swapped: weight the decay rates $$\lambda$$ by a power law, superpose, and you get a power law in time $$t$$, with a Γ in the constant.

## 4. The Beta function: convolving powers

The Beta function appears when powers are convolved. The substitution $$\tau=tx$$ gives

$$
(t^{p-1}*t^{q-1})(t)=\int_0^t\tau^{p-1}(t-\tau)^{q-1}\,d\tau=B(p,q)\,t^{p+q-1}.
\tag{5}
$$

The convolution of two powers is again a power, with the exponents added (minus one), and B is the constant left over.

Now take Laplace transforms. By (1), $$\mathcal L[t^{p-1}](\lambda)=\Gamma(p)/\lambda^p$$, and the Laplace transform turns convolution into multiplication. Transforming both sides of (5),

$$
\frac{\Gamma(p)}{\lambda^p}\cdot\frac{\Gamma(q)}{\lambda^q}=B(p,q)\,\frac{\Gamma(p+q)}{\lambda^{p+q}} ,
\qquad\text{that is,}\qquad
B(p,q)=\frac{\Gamma(p)\Gamma(q)}{\Gamma(p+q)} .
\tag{6}
$$

No uniqueness theorem for the Laplace transform is needed: (5) is already an identity between functions, and transforming both sides just gives an identity between numbers.

Written another way, the meaning is clearer. Let $$k_p(t)=t^{p-1}/\Gamma(p)$$. Then (5) and (6) together say

$$
k_p*k_q=k_{p+q}.
\tag{7}
$$

**The normalized power kernels form a semigroup under convolution, and Γ is exactly the normalization that makes them a semigroup.** This semigroup has a very concrete meaning. $$k_1*f=\int_0^tf$$ integrates once; $$k_n*f=\int_0^t\frac{(t-\tau)^{n-1}}{(n-1)!}f(\tau)\,d\tau$$ integrates $$n$$ times (Cauchy's formula for repeated integration). For non-integer $$p$$, $$k_p*f$$ is "integrating $$p$$ times", the Riemann–Liouville fractional integral, and (7) says that integrating $$p$$ times and then $$q$$ times is integrating $$p+q$$ times.

## 5. Total and share

There is an even more direct proof of (6). Multiply two Gammas and write the product as a double integral over the first quadrant:

$$
\Gamma(p)\Gamma(q)=\iint_{u,v>0}u^{p-1}v^{q-1}e^{-(u+v)}\,du\,dv .
$$

Notice that $$e^{-(u+v)}$$ depends only on the **total** $$R=u+v$$. So switch to "total and share" coordinates: $$R=u+v\in(0,\infty)$$ and $$x=u/(u+v)\in(0,1)$$, i.e. $$u=Rx$$, $$v=R(1-x)$$, with Jacobian $$R$$. The integrand separates exactly:

$$
u^{p-1}v^{q-1}e^{-(u+v)}\,du\,dv=\big(R^{p+q-1}e^{-R}\,dR\big)\big(x^{p-1}(1-x)^{q-1}\,dx\big),
$$

and integrating gives $$\Gamma(p)\Gamma(q)$$ on the left and $$\Gamma(p+q)\,B(p,q)$$ on the right. The exponential only cares about the total; the powers split into "a power of the total" times "powers of the share"; and the Beta function is the share part. Many textbooks do this computation with $$u=r^2\cos^2\theta$$ and $$v=r^2\sin^2\theta$$. The result is the same, but a linear decomposition gets hidden inside trigonometry; with $$R$$ and $$x$$, the generalization to $$n$$ variables (the Dirichlet integral) is just as direct.

In the language of probability: if $$U\sim\mathrm{Gamma}(p)$$ and $$V\sim\mathrm{Gamma}(q)$$ are independent, then

$$
R=U+V\sim\mathrm{Gamma}(p+q),\qquad X=\frac{U}{U+V}\sim\mathrm{Beta}(p,q),\qquad R\ \text{and}\ X\ \text{are independent}.
$$

Conversely, Lukacs' theorem says that among pairs of independent positive random variables, only Gamma distributions with a common scale have "sum independent of share". So this separation is almost the defining property of the Gamma distribution.

<figure class="mv-figure">
  <div class="mv" data-mv="gamma-beta"></div>
  <figcaption><strong>Experiment 2.</strong> Left: 1500 independent pairs \((U,V)\), colored by the share \(X=U/(U+V)\). The gold dashed lines are lines of equal total \(u+v=R\); the faint rays are lines of equal share. Right: histograms of the total \(R\) and the share \(X\), with the \(\mathrm{Gamma}(p+q)\) and \(\mathrm{Beta}(p,q)\) densities in gold. However far you go from the corner, the colors are mixed in the same proportions; that is the independence.</figcaption>
</figure>

When $$p$$ and $$q$$ are integers, the Poisson process from Section 1 explains this without computation. $$U$$ is the arrival time of the $$p$$-th event, and $$U+V$$ is the arrival time of the $$(p+q)$$-th event. Given that the $$(p+q)$$-th event arrives at time $$R$$, the times of the $$p+q-1$$ earlier events are $$p+q-1$$ independent uniform points on $$[0,R]$$ (sorted), so the share $$X$$ taken up by the first $$p$$ events does not depend on $$R$$.

The integer case also has a lovely combinatorial identity (Bayes' billiard-ball argument). Throw $$n+1$$ independent uniform points on $$[0,1]$$ and paint the first one red. What is the probability that exactly $$k$$ of the other $$n$$ points land to the left of the red one? On one hand, by symmetry the rank of the red point among the $$n+1$$ points is uniform, so the probability is $$\frac1{n+1}$$. On the other hand, given that the red point is at $$x$$, the probability is $$\binom nk x^k(1-x)^{n-k}$$, and integrating over $$x$$ gives $$\binom nk B(k+1,n-k+1)$$. Hence

$$
B(k+1,\ n-k+1)=\frac{k!\,(n-k)!}{(n+1)!} .
$$

## 6. Why Γ of all functions: log-convexity

There are infinitely many positive functions with $$f(1)=1$$ and $$f(x+1)=xf(x)$$. For example, for any constant $$a$$,

$$
f_a(x)=\Gamma(x)\,e^{a\sin 2\pi x}
$$

satisfies both conditions and equals the right factorial at every positive integer. So what makes Γ "the one"?

The answer is **log-convexity**: $$\ln\Gamma$$ is convex. This is not a condition imposed from outside; it is a trace of the integral representation from Section 2. On the logarithmic scale,

$$
\Gamma(s)=\int_{-\infty}^\infty e^{su}\,\mu(du),\qquad \mu(du)=e^{-e^u}\,du ,
$$

so, as a function of $$s$$, Γ is itself a positive superposition of the exponentials $$e^{su}$$. The logarithm of each $$e^{su}$$ is linear in $$s$$, and a positive superposition makes the logarithm convex. With the Cauchy–Schwarz inequality,

$$
\Gamma\Big(\frac{s_1+s_2}{2}\Big)=\int e^{s_1u/2}e^{s_2u/2}\,\mu(du)\le\sqrt{\Gamma(s_1)\Gamma(s_2)} ,
$$

and together with continuity this gives the convexity of $$\ln\Gamma$$.

The **Bohr–Mollerup theorem** says that this is enough: the only positive function with $$f(1)=1$$, $$f(x+1)=xf(x)$$, and $$\ln f$$ convex is Γ. The proof works like a vise that keeps tightening. Write $$\varphi=\ln f$$, so $$\varphi(n)=\ln(n-1)!$$. For $$0<x\le1$$ and an integer $$n\ge2$$, the slopes of secants of a convex function increase as the interval moves to the right, so

$$
\ln(n-1)=\varphi(n)-\varphi(n-1)\ \le\ \frac{\varphi(n+x)-\varphi(n)}{x}\ \le\ \varphi(n+1)-\varphi(n)=\ln n .
$$

Now use the recursion to pull $$\varphi(n+x)$$ back to $$\varphi(x)$$: $$\varphi(n+x)=\varphi(x)+\ln\big[x(x+1)\cdots(x+n-1)\big]$$. Substituting,

$$
\ln\frac{(n-1)!\,(n-1)^x}{x(x+1)\cdots(x+n-1)}\ \le\ \varphi(x)\ \le\ \ln\frac{(n-1)!\,n^x}{x(x+1)\cdots(x+n-1)} .
$$

The gap between the bounds is $$x\ln\frac{n}{n-1}\to0$$. So $$\varphi(x)$$ is uniquely determined, and since Γ satisfies all three conditions, $$f=\Gamma$$. Along the way we get Gauss's product formula,

$$
\Gamma(x)=\lim_{n\to\infty}\frac{n!\,n^x}{x(x+1)\cdots(x+n)} .
$$

Intuitively: the recursion carries any "wiggle" on $$[1,2]$$ unchanged to $$[n,n+1]$$ (the $$a\sin2\pi x$$ in $$f_a$$ is such a wiggle), while far out, the curvature of $$\ln\Gamma$$, $$\psi'(x)\approx1/x$$, keeps shrinking, so $$\ln\Gamma$$ is almost a straight line there. The curvature of the wiggle does not shrink, so sooner or later it wins and breaks convexity.

<figure class="mv-figure">
  <div class="mv" data-mv="gamma-impostor"></div>
  <figcaption><strong>Experiment 3.</strong> Drag \(a\). Top: Γ (teal) and the impostor \(f_a\) (rust), both passing through every point \((n,(n-1)!)\). Bottom: \((\ln f_a)''\) and \((\ln\Gamma)''=\psi'\) (dashed), with blue shading where \((\ln f_a)''<0\). However small \(a\) is, \(f_a\) eventually loses log-convexity.</figcaption>
</figure>

## 7. One peak: Stirling's formula

Write $$n!$$ as $$\int_0^\infty e^{\,n\ln t-t}\,dt$$. The exponent $$g(t)=n\ln t-t$$ is largest at $$t=n$$, where $$g(n)=n\ln n-n$$ and $$g''(n)=-1/n$$. With $$t=n+z\sqrt n$$,

$$
n\ln t-t=n\ln n-n-\frac{z^2}{2}+O\Big(\frac{z^3}{\sqrt n}\Big),
$$

so near its peak the integrand is a Gaussian bump of height $$n^ne^{-n}$$ and width $$\sqrt n$$:

$$
n!\approx n^ne^{-n}\cdot\sqrt n\int_{-\infty}^\infty e^{-z^2/2}\,dz=\sqrt{2\pi n}\,\Big(\frac ne\Big)^n .
$$

$$(n/e)^n$$ is the height of the peak, $$\sqrt n$$ is its width, and $$\sqrt{2\pi}$$ is the Gaussian integral. Dropping the higher-order terms is the heuristic step; once the tails away from the peak are controlled, it becomes a theorem: the ratio of the two sides tends to 1, and more precisely equals $$1+\frac1{12n}+O(n^{-2})$$. This method, where an integral is dominated by the neighborhood of its maximum, is called Laplace's method.

<figure class="mv-figure">
  <div class="mv" data-mv="stirling"></div>
  <figcaption><strong>Experiment 4.</strong> Drag \(n\). The teal curve is \(t^ne^{-t}\) with its height divided by \(n^ne^{-n}\) and the horizontal axis changed to \(z=(t-n)/\sqrt n\); the gold dashed curve is the standard Gaussian bump \(e^{-z^2/2}\). The readout compares \(n!\) with \(\sqrt{2\pi n}(n/e)^n\).</figcaption>
</figure>

## 8. √π and balls: the Gaussian is a product and rotation-invariant

With $$t=x^2$$,

$$
\Gamma\big(\tfrac12\big)=\int_0^\infty t^{-1/2}e^{-t}\,dt=2\int_0^\infty e^{-x^2}\,dx=\int_{-\infty}^\infty e^{-x^2}\,dx .
$$

Why does $$\pi$$ show up? Because the function $$e^{-\lvert x\rvert^2}$$ on $$\mathbb R^n$$ has two structures at once: it is the product $$\prod_ie^{-x_i^2}$$, and it depends only on the radius. Compute $$I_n=\int_{\mathbb R^n}e^{-\lvert x\rvert^2}\,dx$$ in two ways:

- as a product: $$I_n=\big(\int_{\mathbb R} e^{-x^2}dx\big)^n=\Gamma(\tfrac12)^n$$;
- by radius: $$I_n=\int_0^\infty e^{-r^2}\,\lvert S^{n-1}\rvert\,r^{n-1}\,dr=\tfrac12\lvert S^{n-1}\rvert\,\Gamma(\tfrac n2)$$ (with $$t=r^2$$).

Take $$n=2$$: $$\lvert S^1\rvert=2\pi$$ and $$\Gamma(1)=1$$, so $$\Gamma(\tfrac12)^2=\pi$$, i.e. $$\Gamma(\tfrac12)=\sqrt\pi$$. This $$\pi$$ comes from the circle. (Another route: $$\Gamma(\tfrac12)^2=B(\tfrac12,\tfrac12)\Gamma(1)=\int_0^1\frac{dx}{\sqrt{x(1-x)}}=\pi$$, via $$x=\sin^2\theta$$.)

With $$\Gamma(\tfrac12)=\sqrt\pi$$ in hand, solve the same equation for general $$n$$ to get the area of the sphere and the volume of the ball:

$$
\lvert S^{n-1}\rvert=\frac{2\pi^{n/2}}{\Gamma(n/2)},\qquad
\lvert B^n\rvert=\frac{\lvert S^{n-1}\rvert}{n}=\frac{\pi^{n/2}}{\Gamma(n/2+1)} .
\tag{8}
$$

Here $$\lvert S^{n-1}\rvert=n\lvert B^n\rvert$$ can be proved directly with Stokes' theorem; see Section 7 of [the post on Stokes' theorem]({% post_url 2026-12-28-stokes-theorem %}). A quick check: for $$n=3$$, $$\lvert S^2\rvert=2\pi^{3/2}/(\sqrt\pi/2)=4\pi$$.

<figure>
  <img src="{{ '/assets/img/posts/euler-integrals/ball-volume.png' | relative_url }}" alt="Area of the unit sphere and volume of the unit ball as the dimension n goes from 1 to 20: the ball's volume is largest at n=5, about 5.26; the sphere's area is largest at n=7, about 33.1; after that both go quickly to zero." width="1316" height="690" loading="lazy">
  <figcaption><strong>Figure 1.</strong> The area of the unit sphere \(\lvert S^{n-1}\rvert\) and the volume of the unit ball \(\lvert B^n\rvert\), computed from (8). The growth of the denominator \(\Gamma(n/2+1)\) eventually beats \(\pi^{n/2}\), so both tend to zero; the volume is largest at \(n=5\) and the area at \(n=7\).</figcaption>
</figure>

## 9. Beyond the positive axis: poles and the reflection formula

The recursion can also be used to the left: $$\Gamma(x)=\Gamma(x+1)/x$$. Applying it repeatedly,

$$
\Gamma(x)=\frac{\Gamma(x+n)}{x(x+1)\cdots(x+n-1)},
$$

whose right side makes sense for all $$x>-n$$ except $$0,-1,\dots,-(n-1)$$. So Γ extends to the whole real line except the non-positive integers (and the same works in the complex plane). Each step to the left across an integer divides by a factor passing through zero, which produces simple poles at $$0,-1,-2,\dots$$, with residue $$(-1)^n/n!$$ at $$-n$$; the branches between neighboring poles alternate in sign.

<figure>
  <img src="{{ '/assets/img/posts/euler-integrals/gamma-real-line.png' | relative_url }}" alt="Graph of Γ(x) from −5 to 5: on the positive axis it passes through 0!, 1!, 2!, 3! and takes the value √π at 1/2; it has poles at 0, −1, −2, −3, −4, with branches alternating in sign between them." width="1470" height="836" loading="lazy">
  <figcaption><strong>Figure 2.</strong> \(\Gamma(x)\) on the real line. On the positive axis it passes through every factorial; continued to the left with \(\Gamma(x)=\Gamma(x+n)/[x(x+1)\cdots(x+n-1)]\), it has a pole at each non-positive integer, with branches alternating in sign.</figcaption>
</figure>

The Beta function links the two sides. By (6) and the substitution $$x=t/(1+t)$$,

$$
\Gamma(s)\Gamma(1-s)=B(s,1-s)=\int_0^\infty\frac{t^{s-1}}{1+t}\,dt=\frac{\pi}{\sin\pi s}\qquad(0<s<1).
$$

The last equality needs a contour integral or the partial-fraction expansion of $$\pi/\sin$$, and is not proved here. This is the reflection formula. Its meaning can be read off directly: the left side has a pole at every integer (from $$\Gamma(s)$$ at the non-positive integers and from $$\Gamma(1-s)$$ at the positive ones), matching exactly the zeros of $$\sin\pi s$$. Setting $$s=\tfrac12$$ gives $$\Gamma(\tfrac12)^2=\pi$$ once more.

One more word on uniqueness. "Analytic continuation from $$(0,\infty)$$ to the complex plane" is unique (by the identity theorem), but "interpolation from the positive integers" is far from unique: $$\Gamma(z)+\sin(\pi z)\,g(z)$$ agrees with Γ at every positive integer. On the real line, what singles out Γ is the log-convexity of Section 6; in the complex plane there is a similar characterization (Wielandt's theorem: boundedness on the strip $$1\le\operatorname{Re}z\le2$$).

## 10. A shadow further away

Finally, an analogy. Nothing above depends on it; it only shows how far this structure reaches. Over the finite field $$\mathbb F_p$$, the additive character $$\psi(x)=e^{2\pi ix/p}$$ plays the role of $$e^{-t}$$, a multiplicative character $$\chi$$ plays the role of $$t^s$$, and counting measure on the multiplicative group plays the role of $$dt/t$$. Then

$$
g(\chi)=\sum_{x\in\mathbb F_p^\times}\chi(x)\psi(x)\quad\text{(Gauss sum)}
$$

is the analogue of $$\Gamma(s)=\int_0^\infty t^se^{-t}\,dt/t$$, the Jacobi sum $$J(\chi_1,\chi_2)=\sum_x\chi_1(x)\chi_2(1-x)$$ is the analogue of $$B(p,q)$$, and when $$\chi_1\chi_2$$ is nontrivial,

$$
J(\chi_1,\chi_2)=\frac{g(\chi_1)\,g(\chi_2)}{g(\chi_1\chi_2)} ,
$$

which has exactly the shape of (6). In Tate's thesis, the Gamma function appears precisely as the local factor of the zeta function at the "real place". The pairing of additive and multiplicative structure is Γ's deepest identity.

## Summary

1. **Γ is the exchange rate between exponentials and powers**: $$\lambda^{-s}=\frac{1}{\Gamma(s)}\int_0^\infty t^{s-1}e^{-\lambda t}\,dt$$. The "$$-1$$" comes from the scale-invariant measure $$dt/t$$.
2. **$$\Gamma(s+1)=s\Gamma(s)$$ is a derivative in $$\lambda$$.**
3. **$$B=\Gamma\Gamma/\Gamma$$ is the convolution of powers**, $$k_p*k_q=k_{p+q}$$; as a double integral or in probability, it is the separation of "total" and "share".
4. **Log-convexity** comes from Γ being a superposition of exponentials in $$s$$, and it singles out Γ among all interpolations of the factorial.
5. **Stirling's formula is one Gaussian peak**; $$\sqrt\pi$$ and the volumes of balls come from the Gaussian being both a product and rotation-invariant.

## References

- E. Artin, *The Gamma Function*, 1964 (German original 1931). A short book built around log-convexity and the Bohr–Mollerup theorem.
- G. E. Andrews, R. Askey and R. Roy, *Special Functions*, Cambridge University Press, 1999. Chapter 1 treats the Gamma and Beta functions systematically.
- K. Ireland and M. Rosen, *A Classical Introduction to Modern Number Theory*, Chapter 8, on Gauss and Jacobi sums.
- J. Tate, *Fourier Analysis in Number Fields and Hecke's Zeta-Functions*, PhD thesis, 1950.

<script defer src="{{ '/assets/js/mathviz/core.js' | relative_url }}"></script>
<script defer src="{{ '/assets/js/mathviz/euler.js' | relative_url }}"></script>
