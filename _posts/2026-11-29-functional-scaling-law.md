---
title: "From a Quadratic Hessian to a Functional Scaling Law"
date: "2026-11-29"
description: "A single quadratic direction learns exponentially; a collection of them learns as a power law. Starting from a quadratic Hessian and introducing linear regression only when gradient noise is needed, we derive the functional scaling law of Li et al. and read off its consequences for learning-rate schedules."
category: "tech"
tags: ["AI", "scaling-laws", "optimization"]
math: true
published: true
---

A single quadratic direction learns exponentially; many of them together can learn as a power law. This simple fact goes a long way. Before any stochastic model enters, it already shows how training time, model size, and compute combine in a scaling law.

A Hessian, however, describes the average loss, and says nothing about how a stochastic gradient fluctuates. A learning-rate schedule acts on exactly those fluctuations, so here we need more structure. I bring in linear regression only at that point. The path ends at the functional scaling law (FSL) of [Li et al.](https://arxiv.org/abs/2509.19189), which predicts the whole loss trajectory rather than its final value alone.

The paper already explains how exponentially decaying spectral modes add up, and it introduces the forgetting kernel and the Volterra equation. What this post adds is a separation: which conclusions follow from the quadratic landscape alone, and which need a model of gradient noise. Along the way, a spectral measure links individual directions to the aggregate curve, and a few consequences of the FSL are revisited. The derivations are expository; I claim no priority for them.

Throughout, $a\asymp b$ means equality up to positive constant factors in the stated regime. An asymptotic equality $a\sim b$ is stronger: the ratio tends to one.

## 1. One direction, then a Hessian

Start with the simplest excess loss,

$$
E(x)=\frac12\lambda x^2,\qquad \lambda>0.
$$

Gradient flow gives $\dot x=-\lambda x$, so

$$
x(t)=x(0)e^{-\lambda t},\qquad E(t)=E(0)e^{-2\lambda t}.
$$

The direction is learned on a time scale of $1/\lambda$: sharp directions quickly, flat ones slowly.

Now suppose the loss is quadratic in several parameters:

$$
E(x)=\frac12x^\top Hx,\qquad H=\sum_i\lambda_i u_i u_i^\top.
$$

In the eigenbasis, $z_i=u_i^\top x$ evolves independently. Thus

$$
E(t)=\sum_i a_i e^{-2\lambda_i t},\qquad
 a_i=\frac12\lambda_i z_i(0)^2.
$$

Diagonalizing $H$ is only a change of coordinates. It assumes no power-law spectrum and says nothing about how a family of models changes with size. For a quadratic objective the picture is exact; for a smooth nonlinear loss it holds locally, near a nondegenerate minimum. Zero eigenvalues, and training far from the minimum, are separate matters.

One consequence will return later. With finitely many positive eigenvalues, the loss eventually decays exponentially, at a rate set by the smallest eigenvalue. A power law requires a wide range of time scales, or an infinite spectrum accumulating at zero.

## 2. How exponentials become a power law

The spectrum of the Hessian is not enough by itself; we also need to know how much of the initial error sits in each direction. Define the cumulative spectral measure

$$
F(\varepsilon)=\sum_{\lambda_i\leq\varepsilon} a_i.
$$

the initial loss carried by directions of curvature at most $\varepsilon$. The learning curve is its Laplace transform:

$$
E(t)=\int_0^\infty e^{-2\lambda t}\,dF(\lambda).
$$

By time $t$, directions with $\lambda\gg 1/t$ have largely decayed, while those with $\lambda\ll 1/t$ have hardly moved. So $E(t)$ should be roughly $F(1/t)$. Indeed, if

$$
F(\varepsilon)\sim A\varepsilon^s\quad(\varepsilon\downarrow0),\qquad s>0,
$$

then a Laplace-transform argument gives

$$
E(t)\sim A\Gamma(s+1)(2t)^{-s}.
$$

The constant comes from integrating by parts and substituting $u=2\lambda t$, which turns the leading integral into $A(2t)^{-s}\int_0^\infty u^s e^{-u}du$. If we only know $F(\varepsilon)\asymp\varepsilon^s$, we get the weaker, and usually sufficient, $E(t)\asymp t^{-s}$.

One concrete way to satisfy the assumption is

$$
\lambda_i\asymp i^{-\beta},\qquad a_i\asymp i^{-1-s\beta},\qquad \beta>1,\ s>0.
$$

Directions with $\lambda_i\lesssim\varepsilon$ are those with $i\gtrsim\varepsilon^{-1/\beta}$, and summing their weights gives $F(\varepsilon)\asymp\varepsilon^s$. This is where the signal exponent comes from. It also means two tasks can share a Hessian and still have different learning curves, simply because their initial errors are spread differently.

The number of directions with curvature at least $1/t$ is

$$
d_{\mathrm{eff}}(t)\asymp t^{1/\beta}.
$$

Read this as the number of directions within reach on time scale $t$, rather than a literal count of parameters already learned.

## 3. The learning rate as a clock

For deterministic gradient flow with a time-dependent learning rate $\eta(\tau)$,

$$
\frac{dx}{d\tau}=-\eta(\tau)Hx,\qquad
T(\tau)=\int_0^\tau\eta(r)\,dr,
$$

and $E(\tau)=\sum_i a_i e^{-2\lambda_i T(\tau)}$. The schedule only changes how fast the same trajectory is traversed. This holds for deterministic gradient flow on a nonlinear loss too, wherever the change of variables is valid.

Discrete gradient descent is slightly different. On a fixed quadratic,

$$
x_k=\prod_{j<k}(I-\eta_jH)x_0.
$$

The factors commute, so reordering the step sizes leaves the final iterate unchanged. The result still depends on more than their sum: finite-step corrections bring in $\sum_j\eta_j^2$, $\sum_j\eta_j^3$, and so on. But with bounded, stable steps, the slow directions that dominate the long-time signal have small $\eta\lambda$, so the cumulative step size remains the leading clock.

Order invariance is a property of the fixed quadratic. Nonlinear dynamics or changing features can break it, and, as we will see, so can stochastic noise.

## 4. Model size as a spectral cutoff

A fixed Hessian has no notion of model size. To add one, assume an infinite ordered basis in which a model of size $M$ can optimize only the first $M$ directions. This nested top-$M$ model is an extra assumption. The loss becomes

$$
E_M(t)=\underbrace{\sum_{i\le M}a_i e^{-2\lambda_i t}}_{\text{not yet learned}}
+\underbrace{\sum_{i>M}a_i}_{\text{not representable}}.
$$

The second term is the approximation floor:

$$
\delta_M=\sum_{i>M}a_i\asymp M^{-s\beta}.
$$

The two bottlenecks meet when $1/t$ reaches $\lambda_M\asymp M^{-\beta}$, or $t\asymp M^\beta$. In the scaling regime,

$$
E_M(t)\asymp M^{-s\beta}+t^{-s}.
$$

The sum gives the order of magnitude of the *total* error. For fixed $M$ and very long training, the trainable part becomes exponentially small, so $t^{-s}$ is not its exact asymptotic form; only the floor remains.

If a unit of training time costs in proportion to $M$ and the effective learning rate is fixed, compute is $C\asymp Mt$. Balancing the two terms gives

$$
M\asymp C^{1/(1+\beta)},\qquad
 t\asymp C^{\beta/(1+\beta)},\qquad
 E\asymp C^{-s\beta/(1+\beta)}.
$$

This is a noiseless trade-off under one particular cost model, reached without specifying any data distribution or stochastic gradient. Li et al. study both top-$M$ and random-$M$ features; their random-feature results rest on further conditions and do not follow from diagonalization alone.

## 5. Where noise needs a model

The average loss fixes $\nabla E$ and $H$, but not the covariance of a single stochastic gradient. Two data distributions can share the same quadratic risk yet differ in their fourth moments, and hence in their gradient noise.

Take a concrete model:

$$
y=\phi^\top\theta^*+\epsilon,\qquad
\phi\sim\mathcal N(0,H),\quad \mathbb E[\epsilon]=0,\quad
\mathbb E[\epsilon^2]=\sigma^2,
$$

with independent $\phi$ and $\epsilon$. Write $x=\theta-\theta^*$ and use half squared error. The population excess risk is $E=\tfrac12x^\top Hx$, and a single-sample gradient is $g=(\phi^\top x-\epsilon)\phi$, with mean $Hx$. Gaussian fourth moments give the exact covariance

$$
\Sigma(x)=\operatorname{Cov}(g\mid x)
=(2E+\sigma^2)H+Hxx^\top H.
$$

The noise grows with the prediction error, and its shape follows the curvature. The last term is genuine: subtracting the outer product of the mean gradient still leaves one copy of $Hxx^\top H$, so it cannot in general be dropped from an equality.

For a batch of $B$ independent fresh samples, let $v_{i,k}=\mathbb E[z_{i,k}^2]$ and $\bar E_k=\tfrac12\sum_i\lambda_i v_{i,k}$. The Gaussian model gives the exact discrete recursion

$$
v_{i,k+1}=\left[(1-\eta_k\lambda_i)^2+
\frac{\eta_k^2\lambda_i^2}{B}\right]v_{i,k}
+\frac{\eta_k^2}{B}\lambda_i(2\bar E_k+\sigma^2).
$$

In a truncated Gaussian model, the omitted feature tail adds to the residual variance, and its approximation error belongs in $\bar E$. The example is narrower than the paper: Li et al. assume only a fourth-moment condition, which bounds the noise covariance above and below by curvature-weighted risk, and do not need Gaussian features.

## 6. The forgetting kernel

Set intrinsic time $dt\simeq\eta\,dk$ and effective learning rate $\gamma=\eta/B$. In the paper's continuous-time SDE, noise injected along direction $i$ at time $z$ is damped by $e^{-2\lambda_i(t-z)}$ by time $t$. The noise strength and the loss each contribute a factor of $\lambda_i$. Summing over directions gives

$$
\mathcal K_M(u)=\sum_{i\le M}\lambda_i^2 e^{-2\lambda_i u}.
$$

This is the **forgetting kernel**. Under the paper's covariance bounds, the expected excess loss satisfies a Volterra *comparison*, schematically

$$
\bar E(t)\asymp\delta_M+e_M(t)+
\int_0^t\mathcal K_M(t-z)\gamma(z)
[\bar E(z)+\sigma^2]\,dz,
$$

where $e_M(t)=\sum_{i\le M}a_i e^{-2\lambda_i t}$ and the constants depend on the assumptions. It is not an equality with unit coefficients; the Gaussian term $Hxx^\top H$, for one, is still present in the SDE. The paper controls the feedback with bounds and a Neumann series, which relies on a small effective learning rate and on properties of the kernel.

The spectral calculation we used for the signal now gives, for $1\lesssim u\lesssim M^\beta$,

$$
\mathcal K_M(u)\asymp u^{-(2-1/\beta)}.
$$

In a finite model the kernel eventually decays exponentially. With an infinite spectrum, its tail behaves as

$$
\int_u^\infty\mathcal K_\infty(r)\,dr
=\frac12\sum_i\lambda_i e^{-2\lambda_i u}
\asymp u^{-(1-1/\beta)}.
$$

The flat directions that learn slowly are also the ones that hold on to noise longest. If we fix the target's energy exponent $s\beta$ in a common ordered basis, a smaller $\beta$ raises $s$ and speeds up signal learning, but lowers $2-1/\beta$ and slows the forgetting of noise. A different feature basis changes the target coefficients, so this comparison does not carry over automatically to arbitrary models.

## 7. The functional scaling law

In the hard-learning regime $0<s\le 1-1/\beta$, Theorem 4.2 of Li et al. proves, under their assumptions, the all-time relation

$$
\mathbb E[R(t)]-\frac{\sigma^2}{2}
\asymp M^{-s\beta}+(1+t)^{-s}
+\int_0^t\frac{\gamma(z)[(1+z)^{-s}+\sigma^2]}
{(1+t-z)^{2-1/\beta}}\,dz.
$$

The three terms are the approximation floor, signal learning, and the accumulation and forgetting of noise. The schedule enters twice: through intrinsic time and through the noise strength $\gamma$. Noise injected early has time to fade; noise injected near the end does not. So for SGD the order of the schedule can matter, even though it does not for deterministic gradient descent on a fixed quadratic.

The theorem is about the intrinsic-time SDE, with one-pass sampling, spectral and moment assumptions, a small enough effective learning rate, and a large enough model. It is a two-sided scaling law, not an exact equality. The paper's Theorem 4.3 extends the infinite-width expression to general $s>0$ up to a time of order $M^\beta$; later it gives finite- and infinite-width bounds. Theorem 4.4 gives an all-time finite-$M$ expression for general $s$ under its nonvanishing label-noise assumption, and Theorem 4.5 treats zero label noise in a specified range. The distinctions are needed because, at finite $M$, the signal and kernel terms eventually leave their power-law regimes.

## 8. What the law says about schedules

A constant effective learning rate keeps injecting noise until the very end. For small steps and bounded trace, the stationary contribution dominated by label noise is of order $\gamma\sigma^2$. With $T\asymp\gamma D$, balancing it against $T^{-s}$ gives the illustrative scaling

$$
\gamma_*\asymp D^{-s/(1+s)},\qquad
E_*\asymp D^{-s/(1+s)},
$$

as long as model size and the other assumptions are not the bottleneck. It balances signal against ongoing noise; it is not a universal optimum for every dataset or optimizer.

Decay shifts the balance. For a long enough decay phase, with label noise dominant and logarithms dropped, a rough heuristic is

$$
E_{\mathrm{final}}\approx M^{-s\beta}+T^{-s}
+\sigma^2\frac{\min\{T_2^{1/\beta},M\}}{n_{\mathrm{eff}}}.
$$

Here $T_2$ is the intrinsic time spent decaying and $n_{\mathrm{eff}}$ an effective sample count that depends on the schedule. The last term looks like the variance of least squares, with an effective dimension in the numerator. The resemblance is one of scaling only; the SGD iterate is not an ordinary least-squares estimator. The final learning rate and the logarithms also play a role.

If a constant fraction of the data is spent in decay, then $T_2\asymp T$ and $n_{\mathrm{eff}}\asymp D$ up to schedule factors. For an effectively infinite model we balance $T^{-s}$ against $T^{1/\beta}/D$, subject to $T\lesssim D$ when the effective learning rate is bounded. The unconstrained balance needs $T\asymp D^{\beta/(1+s\beta)}$, which is feasible when $s\ge 1-1/\beta$; otherwise the time budget binds. Seen this way, the paper's easy/hard boundary is a contest between the time needed to reduce bias and the time available.

The paper derives data and compute laws for constant, exponential-decay, and WSD-like schedules under explicit assumptions (Section 5 and Table 1), including the logarithmic factors dropped above. Its WSD advantage holds in that controlled model; it does not prove that every WSD schedule beats every alternative in a neural network.

## 9. What comes from the paper, and what is added here

The central mechanism is the paper's: exponentially decaying spectral modes combine into power laws, both for learning the signal and for forgetting noise. The paper also derives the intrinsic-time SDE, turns the covariance bounds into a Volterra relation, and controls the feedback to prove the FSL. The derivation here follows those results.

What differs is the route. The spectral measure shows that learning speed depends on curvature and initial error together. The deterministic quadratic marks how far the Hessian alone can go: it supplies the drift and the time scales, but not the distribution of stochastic gradients. The Gaussian calculation then shows what a data model adds, including a covariance term that no Hessian-only argument can recover.

The discussion of resource balance and effective dimension is one reading of the paper's results, and its simplified formulas depend on the stated schedule and noise assumptions. The paper goes further, proving bounds for top and random features and comparing specific schedules. Its neural-network experiments, on the other hand, use the FSL as a practical surrogate for fitting and predicting loss curves; they do not extend the kernel-regression theorem to networks whose features change during training.

So the question I find most useful is not whether every network has a fixed Hessian spectrum with these exponents. It is how much of a training curve a distribution of learning time scales can explain, and what more we must know to account for the noise. The quadratic poses the first question in its cleanest form; the regression model makes the second one computable.

## Reference

Binghui Li, Fengling Chen, Zixun Huang, Lean Wang, and Lei Wu, *Functional Scaling Laws in Kernel Regression: Loss Dynamics and Learning Rate Schedules*, NeurIPS 2025. [arXiv:2509.19189](https://arxiv.org/abs/2509.19189). The paper version consulted is arXiv v4, dated February 15, 2026.
