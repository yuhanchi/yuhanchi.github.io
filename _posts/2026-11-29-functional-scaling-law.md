---
title: "From a Quadratic Hessian to a Functional Scaling Law"
date: "2026-11-29"
description: "A single quadratic direction learns exponentially; a collection of them learns as a power law. Starting from a quadratic Hessian and introducing linear regression only when gradient noise is needed, we derive the functional scaling law of Li et al. and read off its consequences for learning-rate schedules."
category: "tech"
tags: ["AI", "scaling-laws", "optimization"]
math: true
published: true
---

A single quadratic direction learns exponentially. A collection of such directions can learn as a power law. That observation takes us surprisingly far: before introducing a stochastic model, we can already understand how training time, model size, and compute enter a scaling law.

But a Hessian describes the average loss, not the fluctuations of a stochastic gradient. To understand how a learning-rate schedule shapes those fluctuations, we need more structure. In this article, we introduce linear regression only when we reach that question. This leads us to the functional scaling law (FSL) of [Li et al.](https://arxiv.org/abs/2509.19189), which describes an entire loss trajectory rather than just its final value.

The paper itself already explains the accumulation of exponentially decaying spectral modes, the forgetting kernel, and the Volterra equation. Our route makes a distinction explicit: which conclusions follow from a quadratic landscape, and which require a model of gradient noise? We also use a spectral measure to connect the individual directions to the aggregate learning curve, and revisit a few consequences of the FSL. These are expository derivations and conditional extensions, not claims of priority.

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

The direction has a characteristic learning time $1/\lambda$. A large curvature is learned quickly; a small curvature takes longer.

Now suppose the loss is quadratic in several parameters:

$$
E(x)=\frac12x^\top Hx,\qquad H=\sum_i\lambda_i u_i u_i^\top.
$$

In the eigenbasis, $z_i=u_i^\top x$ evolves independently. Thus

$$
E(t)=\sum_i a_i e^{-2\lambda_i t},\qquad
 a_i=\frac12\lambda_i z_i(0)^2.
$$

Diagonalizing $H$ is simply a change of coordinates. It does not assume a power-law spectrum, nor does it tell us how a family of models changes with size. For a smooth nonlinear loss, the quadratic is a local approximation near a nondegenerate minimum; for a quadratic objective it is exact. Zero eigenvalues and training far from the minimum need separate treatment.

One immediate observation matters later: with finitely many positive eigenvalues, the true long-time decay is exponential, controlled by the smallest eigenvalue. A power law needs a sufficiently broad range of time scales, or an infinite spectrum accumulating at zero.

## 2. How exponentials become a power law

The Hessian spectrum alone is not enough. We also need to know how much initial error lies in each direction. Define its cumulative spectral measure

$$
F(\varepsilon)=\sum_{\lambda_i\leq\varepsilon} a_i.
$$

This is the initial loss in directions with curvature at most $\varepsilon$. The learning curve is its Laplace transform:

$$
E(t)=\int_0^\infty e^{-2\lambda t}\,dF(\lambda).
$$

At time $t$, directions with $\lambda\gg 1/t$ have mostly decayed, while those with $\lambda\ll 1/t$ have barely moved. This suggests $E(t)$ should be of the order of $F(1/t)$. Indeed, if

$$
F(\varepsilon)\sim A\varepsilon^s\quad(\varepsilon\downarrow0),\qquad s>0,
$$

then a Laplace-transform argument gives

$$
E(t)\sim A\Gamma(s+1)(2t)^{-s}.
$$

To see the constant, integrate by parts and substitute $u=2\lambda t$: the leading integral becomes $A(2t)^{-s}\int_0^\infty u^s e^{-u}du$. With only two-sided bounds $F(\varepsilon)\asymp\varepsilon^s$, the conclusion is the weaker but often sufficient $E(t)\asymp t^{-s}$.

A concrete way to obtain the spectral assumption is

$$
\lambda_i\asymp i^{-\beta},\qquad a_i\asymp i^{-1-s\beta},\qquad \beta>1,\ s>0.
$$

The directions with $\lambda_i\lesssim\varepsilon$ have $i\gtrsim\varepsilon^{-1/\beta}$; summing their weights gives $F(\varepsilon)\asymp\varepsilon^s$. This is the mechanism behind the signal exponent. Two tasks can have the same Hessian and different learning curves because their initial error weights differ.

The number of directions with curvature at least $1/t$ is

$$
d_{\mathrm{eff}}(t)\asymp t^{1/\beta}.
$$

It is useful to think of this as the number of directions accessible on time scale $t$, not as a literal count of perfectly learned parameters.

## 3. Learning rate is a clock—until noise enters

For deterministic gradient flow with a time-dependent learning rate $\eta(\tau)$,

$$
\frac{dx}{d\tau}=-\eta(\tau)Hx,\qquad
T(\tau)=\int_0^\tau\eta(r)\,dr,
$$

and $E(\tau)=\sum_i a_i e^{-2\lambda_i T(\tau)}$. The schedule changes the speed at which the trajectory is traversed. The same time change holds for deterministic gradient flow on a nonlinear loss, wherever the change of variables is valid.

Discrete gradient descent has an instructive distinction. On a fixed quadratic,

$$
x_k=\prod_{j<k}(I-\eta_jH)x_0.
$$

The factors commute, so permuting the same step sizes leaves the final iterate unchanged. But the result depends on more than their sum: finite-step corrections involve $\sum_j\eta_j^2$, $\sum_j\eta_j^3$, and so on. For bounded stable step sizes, the slow directions dominating the long-time signal have small $\eta\lambda$, making cumulative step size the leading clock.

This order invariance is special to a fixed quadratic. It does not rule out schedule-order effects from nonlinear dynamics or changing features. As we will see, stochastic noise also makes the timing of each step matter.

## 4. Model size as a spectral cutoff

A fixed Hessian has no model-size axis. To introduce one, suppose there is an infinite ordered basis, and a model of size $M$ can optimize only its first $M$ directions. This nested top-$M$ model is an additional assumption. The loss becomes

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

The sum is an order-of-magnitude description of the *total* error. For fixed $M$ at very long times, the trainable part becomes exponentially small; the $t^{-s}$ term should not be read as its exact asymptotic. The floor remains.

If a unit of training time costs proportionally to $M$ and the effective learning rate is fixed, let $C\asymp Mt$. Balancing the two terms yields

$$
M\asymp C^{1/(1+\beta)},\qquad
 t\asymp C^{\beta/(1+\beta)},\qquad
 E\asymp C^{-s\beta/(1+\beta)}.
$$

This is a noiseless resource trade-off under a particular cost model. We have reached it without specifying a data distribution or a stochastic gradient. Li et al. study top-$M$ and random-$M$ features; their random-feature comparison has its own conditions and should not be inferred from diagonalization alone.

## 5. Why we now need a model of noise

The average loss determines $\nabla E$ and $H$. It does not determine the covariance of an individual stochastic gradient. Different data distributions can have the same quadratic risk and different fourth moments, hence different gradient noise.

Consider a concrete model:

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

The noise is larger when prediction error is larger, and its geometry follows curvature. The final term is real: subtracting the mean gradient's outer product leaves one copy of $Hxx^\top H$. It cannot generally be discarded from an equality.

For a batch of $B$ independent fresh samples, let $v_{i,k}=\mathbb E[z_{i,k}^2]$ and $\bar E_k=\tfrac12\sum_i\lambda_i v_{i,k}$. The Gaussian model gives the exact discrete recursion

$$
v_{i,k+1}=\left[(1-\eta_k\lambda_i)^2+
\frac{\eta_k^2\lambda_i^2}{B}\right]v_{i,k}
+\frac{\eta_k^2}{B}\lambda_i(2\bar E_k+\sigma^2).
$$

For a truncated Gaussian model, the omitted independent feature tail contributes to the residual variance; its approximation error must be included in $\bar E$. This explicit example is narrower than the paper: Li et al. use a fourth-moment condition to bound the noise covariance above and below by curvature-weighted risk. Their result does not require Gaussian features.

## 6. The forgetting kernel

Set intrinsic time $dt\simeq\eta\,dk$ and effective learning rate $\gamma=\eta/B$. In the paper's continuous-time SDE approximation, a noise contribution injected in direction $i$ at time $z$ is attenuated by $e^{-2\lambda_i(t-z)}$. The curvature in the noise strength and the curvature in the loss contribute one factor of $\lambda_i$ each. Summing over directions gives

$$
\mathcal K_M(u)=\sum_{i\le M}\lambda_i^2 e^{-2\lambda_i u}.
$$

This is the **forgetting kernel**. Under the paper's covariance bounds, the expected excess loss satisfies a Volterra *comparison*, schematically

$$
\bar E(t)\asymp\delta_M+e_M(t)+
\int_0^t\mathcal K_M(t-z)\gamma(z)
[\bar E(z)+\sigma^2]\,dz,
$$

where $e_M(t)=\sum_{i\le M}a_i e^{-2\lambda_i t}$. The constants depend on the assumptions. This is not a literal equality with unit coefficients: in particular, the Gaussian covariance term $Hxx^\top H$ remains in the SDE. The paper controls the feedback through bounds and a Neumann-series argument; small effective learning rates and properties of the kernel matter.

The same spectral calculation used for the signal now gives, for $1\lesssim u\lesssim M^\beta$,

$$
\mathcal K_M(u)\asymp u^{-(2-1/\beta)}.
$$

In a finite model, the kernel eventually decays exponentially. In the infinite-spectrum idealization, the tail of the kernel behaves as

$$
\int_u^\infty\mathcal K_\infty(r)\,dr
=\frac12\sum_i\lambda_i e^{-2\lambda_i u}
\asymp u^{-(1-1/\beta)}.
$$

The connection is striking: the same small-curvature directions that learn slowly also retain noise for a long time. In a family where the target's energy exponent $s\beta$ is held fixed in a common ordered basis, decreasing $\beta$ increases $s$ and speeds up signal learning, but decreases $2-1/\beta$ and slows noise forgetting. Changing the feature basis can change the target coefficients, so this comparison is not automatic for arbitrary models.

## 7. The functional scaling law

For the hard-learning regime $0<s\le 1-1/\beta$, Theorem 4.2 of Li et al. establishes, under their assumptions, the all-time relation

$$
\mathbb E[R(t)]-\frac{\sigma^2}{2}
\asymp M^{-s\beta}+(1+t)^{-s}
+\int_0^t\frac{\gamma(z)[(1+z)^{-s}+\sigma^2]}
{(1+t-z)^{2-1/\beta}}\,dz.
$$

The first term is the approximation floor, the second is signal learning, and the third is the accumulation and forgetting of stochastic noise. The schedule appears both in intrinsic time and in the strength $\gamma$ of noise injection. Early noise has more time to decay; noise injected near the end has less. This is why the order of the schedule can matter for SGD even when it does not matter for deterministic gradient descent on a fixed quadratic.

The theorem concerns the intrinsic-time SDE, with one-pass sampling, spectral and moment assumptions, sufficiently small effective learning rate, and a sufficiently large model. It is a two-sided scaling law, not an exact equality of the displayed functions. The paper's Theorem 4.3 extends the infinite-width expression to general $s>0$ up to a time of order $M^\beta$; later it gives finite- and infinite-width bounds. Theorem 4.4 gives an all-time finite-$M$ expression for general $s$ under its nonvanishing label-noise assumption, and Theorem 4.5 treats zero label noise in a specified range. These distinctions matter because finite-$M$ signal and kernel terms eventually leave their power-law regimes.

## 8. What the law says about schedules

A constant effective learning rate keeps injecting noise near the end. In the small-step approximation, a label-noise-dominated stationary contribution is of order $\gamma\sigma^2$ when the trace is bounded. With $T\asymp\gamma D$, balancing this against $T^{-s}$ gives the illustrative scaling

$$
\gamma_*\asymp D^{-s/(1+s)},\qquad
E_*\asymp D^{-s/(1+s)},
$$

provided model size and the remaining assumptions do not become the bottleneck. This is a balance of signal and ongoing noise, not a universal optimum for every dataset or optimizer.

Decay changes the balance. A useful heuristic for a sufficiently long decay phase, with label noise dominant and logarithmic factors suppressed, is

$$
E_{\mathrm{final}}\approx M^{-s\beta}+T^{-s}
+\sigma^2\frac{\min\{T_2^{1/\beta},M\}}{n_{\mathrm{eff}}}.
$$

Here $T_2$ is intrinsic time spent in decay and $n_{\mathrm{eff}}$ is a schedule-dependent effective sample count. The last term resembles the variance of least squares with an effective dimension and sample count. It is a scaling analogy, not an identity between the SGD iterate and an ordinary least-squares estimator. The endpoint learning-rate floor and logarithms also matter.

With a constant fraction of data in decay, $T_2\asymp T$ and $n_{\mathrm{eff}}\asymp D$ up to schedule factors. In an effectively infinite model, this suggests balancing $T^{-s}$ with $T^{1/\beta}/D$, subject to $T\lesssim D$ when the effective learning rate is bounded. The unconstrained balance requires $T\asymp D^{\beta/(1+s\beta)}$. It is feasible when $s\ge 1-1/\beta$; otherwise the time budget binds. This exposes the paper's easy/hard boundary as a competition between the time needed to reduce bias and the available training budget.

The paper derives schedule-specific data and compute laws for constant, exponential-decay, and WSD-like schedules under explicit assumptions (Section 5 and Table 1). Those results include logarithmic factors that the above heuristic suppresses. Its WSD advantage is a result in that controlled model, not a proof that every WSD schedule dominates every alternative in a neural network.

## 9. What is shared with the paper, and what is added here?

The paper already contains the central mechanism: spectral modes, each decaying exponentially, combine into power laws for signal learning and noise forgetting. It also derives the intrinsic-time SDE, uses the noise covariance bounds to obtain a Volterra relation, and controls the feedback to establish the FSL. Our derivation follows those results rather than claiming them as new.

The emphasis here is the route into them. The spectral-measure view makes clear that learning speed depends jointly on curvature and the initial error placed in each direction. The deterministic quadratic also makes the boundary of what the Hessian can explain visible: it gives the drift and the time scales, but not the distribution of stochastic gradients. The explicit Gaussian calculation then shows exactly what extra information a model supplies, including the covariance term that a purely Hessian-based argument cannot reconstruct.

The resource-balance and effective-dimension discussion is a way to interpret the paper's results; its simplified expressions require the stated scheduling and noise assumptions. The paper goes further in proving bounds for top and random features and comparing specified schedules. Conversely, its neural-network experiments fit and predict loss trajectories as a practical surrogate; they do not establish the kernel-regression theorem for a network whose features evolve during training.

The question I find most useful is therefore not whether every network has a fixed Hessian spectrum with these exponents. It is which part of a training curve can be explained by a distribution of learning time scales, and what additional evidence is needed to explain the noise. The quadratic gives us the first question in its cleanest form; the regression model makes the second one calculable.

## Reference

Binghui Li, Fengling Chen, Zixun Huang, Lean Wang, and Lei Wu, *Functional Scaling Laws in Kernel Regression: Loss Dynamics and Learning Rate Schedules*, NeurIPS 2025. [arXiv:2509.19189](https://arxiv.org/abs/2509.19189). The paper version consulted is arXiv v4, dated February 15, 2026.
