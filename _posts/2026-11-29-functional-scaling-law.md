---
title: "From a Quadratic Hessian to a Functional Scaling Law"
date: "2026-11-29"
description: "Start with a Taylor expansion, keep only the directions a finite model can learn, and derive a power law. Then use Gaussian linear regression to work out what SGD noise adds to the learning curve."
category: "tech"
tags: ["AI", "scaling-laws", "optimization"]
math: true
published: true
---

How far can a Taylor expansion take us in explaining a scaling law? Near a minimum, it gives us a quadratic, and we can solve gradient descent one direction at a time. If a finite model can learn only the first few directions, the same calculation gives a power law in both training time and model size. I want to follow that calculation until it gets stuck. The point where it gets stuck tells us exactly what model we need for SGD.

### Notation

GD is gradient descent, SGD is stochastic gradient descent, and SDE is stochastic differential equation.

| Symbol | Meaning |
| --- | --- |
| $$L,\theta,\theta^\star,x$$ | Population loss, parameter vector, minimizer, and displacement $$x=\theta-\theta^\star$$. In regression, $$\theta^\star$$ is the full target. |
| $$H,u_i,\lambda_i,z_i$$ | Hessian of the quadratic, its unit eigenvectors, positive eigenvalues in decreasing order, and displacement coordinates $$z_i=u_i^\top x$$. The index $$i$$ labels directions. |
| $$M,a_i,\delta_M,e_M,E_M,\bar E$$ | Number of trainable directions, initial loss in direction $$i$$, loss in the omitted tail, remaining deterministic loss in the trainable directions, total excess loss, and its expectation under SGD, written $$\bar E_k$$ at update $$k$$. Losses use half squared error in the regression example. A subscript $$\infty$$ means all directions are included. |
| $$k,\eta_k,B_k,t_k,t,\gamma$$ | Update index, step size, number of fresh samples in the batch, cumulative step size before update $$k$$, its continuous version, and the effective rate $$\gamma=\eta/B$$ in that time coordinate. |
| $$s,\beta,C$$ | Positive time-scaling exponent, spectral decay exponent ($$\beta>1$$), and compute budget in units of feature evaluations up to a constant. The symbol $$\asymp$$ means bounds by positive constant multiples. |
| $$\phi,y,\hat y,\epsilon,\sigma^2,g,\xi,q_{i,k},v_{i,k}$$ | Feature vector, label, prediction, label noise, its variance, single-sample gradient, batch gradient noise, its mean-square component in direction $$i$$, and the second moment of $$z_i$$ at update $$k$$. In continuous time the last moment is written $$v_i(t)$$. |
| $$j,m,T_m$$ | Earlier update index, positive integer power, and the sum of the step sizes raised to that power (see the note at the end). |
| $$r,u,K_M$$ | Earlier time, elapsed time since noise was injected, and the forgetting kernel for $$M$$ directions. |

## From a Taylor expansion to a power law

At a smooth minimum, the linear term vanishes. With $$H=\nabla^2L(\theta^\star)$$,

$$
L(\theta^\star+x)-L(\theta^\star)
=\tfrac12 x^\top Hx+o(\lVert x\rVert^2).
$$

Take the quadratic as our model. One GD step multiplies coordinate $$z_i$$ by $$1-\eta_k\lambda_i$$. In gradient flow, with time measured in cumulative step size, this becomes

$$
\frac{dz_i}{dt}=-\lambda_i z_i,\qquad
z_i(t)=z_i(0)e^{-\lambda_i t}.
$$

So direction $$i$$ contributes $$a_i e^{-2\lambda_i t}$$ to the loss, where $$a_i=\lambda_i z_i(0)^2/2$$. A sharp direction learns quickly. A flat direction needs time on the order of $$1/\lambda_i$$.

How do we put model size into this picture? Imagine a common, ordered set of features. A model of size $$M$$ can adjust the first $$M$$ coordinates and holds the rest at their initial values. This is an assumption about a family of models, made after diagonalizing a single quadratic. It gives

$$
E_M(t)=e_M(t)+\delta_M,\qquad
e_M(t)=\sum_{i\le M}a_i e^{-2\lambda_i t},\qquad
\delta_M=\sum_{i>M}a_i.
$$

Now suppose that curvature and initial error spread across the directions as

$$
\lambda_i\asymp i^{-\beta},\qquad
a_i\asymp i^{-1-s\beta}.
$$

The tail sum gives $$\delta_M\asymp M^{-s\beta}$$. For time scaling, ask which directions have had time to move. The transition is around $$\lambda_i t\approx 1$$, or $$i\asymp t^{1/\beta}$$. Beyond that index, the exponential factors are bounded below by a constant, so the remaining loss in the infinite model is at least of order $$t^{-s}$$. The earlier directions contribute at most the same order. One way to see both bounds is to compare the sum with an integral and rescale the index by $$t^{1/\beta}$$. The weight and the integration measure together contribute $$t^{-s}$$, and the exponential makes the resulting integral finite at the small-index end.

This gives $$e_\infty(t)\asymp (1+t)^{-s}$$. Since $$E_M(t)$$ is at least each of $$\delta_M$$ and $$e_\infty(t)$$ and at most their sum, we get

$$
E_M(t)\asymp M^{-s\beta}+(1+t)^{-s}.
$$

At about $$t\asymp M^\beta$$, the time needed to learn the last retained direction, the two terms meet. At fixed $$M$$, the trainable term $$e_M(t)$$ eventually decays exponentially and the omitted tail remains. If the step size is fixed and a step costs proportional to $$M$$, then $$C\asymp Mt$$. Balancing the two terms gives $$M\asymp C^{1/(1+\beta)}$$ and loss of order $$C^{-s\beta/(1+\beta)}$$ in this noiseless model.

## From GD to SGD: the missing variance

Write the batch gradient as its mean plus a zero-mean fluctuation $$\xi$$. In direction $$i$$ the update and its second-moment recursion are

$$
\begin{aligned}
z_{i,k+1}&=(1-\eta_k\lambda_i)z_{i,k}-\eta_k\xi_{i,k},\\
v_{i,k+1}&=(1-\eta_k\lambda_i)^2v_{i,k}+\eta_k^2q_{i,k},\\
v_{i,k}&=\mathbb E[z_{i,k}^2],\qquad q_{i,k}=\mathbb E[\xi_{i,k}^2].
\end{aligned}
$$

The cross term vanishes because the batch gradient is unbiased conditional on the current iterate. We already know the first term in the recursion. To compute the second, we need the gradient variance at the current iterate. The Hessian gives the mean gradient and leaves this variance undetermined. Even in one dimension with no label noise, a sample gradient $$g=\phi^2 x$$ has mean $$x$$ both for an equally likely sign $$\phi=\pm1$$ and for a standard Gaussian. Its variance is zero in the first case and $$2x^2$$ in the second.

## A quadratic whose gradient noise we can compute

Use linear regression with squared loss. Let the features be independent centered Gaussians with variances $$\lambda_i$$ in our ordered basis. Generate labels with the full linear target and independent, centered label noise of variance $$\sigma^2$$. Start the learner at zero and train just the first $$M$$ coefficients, using a fresh batch of independent samples at each step. In the following formulas $$\phi_M$$ and $$x_M$$ denote the retained coordinates. The residual $$\epsilon_M$$ includes both label noise and the omitted features.

$$
y=\phi^\top\theta^\star+\epsilon,\qquad
\hat y-y=\phi_M^\top x_M-\epsilon_M,\qquad
\mathbb E[\epsilon_M^2]=\sigma^2+2\delta_M.
$$

The omitted features are independent of the retained features. Averaging $$\tfrac12(\hat y-y)^2$$ gives back our quadratic, plus the omitted loss $$\delta_M$$ and the irreducible label loss $$\sigma^2/2$$. The single-sample gradient in direction $$i$$ is $$g_i=(\phi_M^\top x_M-\epsilon_M)\phi_i$$. Its mean is $$\lambda_i z_i$$. For its variance we need a fourth moment. Using $$\mathbb E[\phi_i^4]=3\lambda_i^2$$ and independence across coordinates gives, for the batch,

$$
q_{i,k}
=\frac{1}{B_k}
\left[\lambda_i(2\bar E_k+\sigma^2)+\lambda_i^2 v_{i,k}\right],
\qquad
\bar E_k=\delta_M+\tfrac12\sum_{i\le M}\lambda_i v_{i,k}.
$$

The batch average divides the variance by $$B_k$$. The $$2\bar E_k$$ term explains why SGD can be noisy even with perfect labels. Sample gradients fluctuate while the model still makes prediction errors. And now the recursion closes. Every quantity on its right is known from the current second moments and the model.

## From the recursion to a forgetting kernel

Each update adds $$\eta_k$$ to the gradient-flow clock, so $$t_k=\sum_{j<k}\eta_j$$, where $$j$$ indexes the preceding updates. In one step, the noise contribution to the second moment is proportional to $$\eta_k^2/B_k$$. Per unit of this clock, it is therefore proportional to $$\eta_k/B_k$$. In the continuous diffusion model the second moments obey

$$
\frac{dv_i}{dt}
=-2\lambda_i v_i
+\gamma(t)\lambda_i\bigl(2\bar E(t)+\sigma^2\bigr)
+\gamma(t)\lambda_i^2v_i.
$$

Here $$\bar E(t)=\delta_M+\tfrac12\sum_{i\le M}\lambda_i v_i(t)$$. This ODE keeps the full Gaussian gradient variance. The diffusion model uses a continuous drift in place of discrete GD. The exact difference quotient from the recursion also contains the finite-step drift correction $$\eta_k\lambda_i^2v_{i,k}$$.

The ODE has the form “exponential decay plus a source.” By the integrating factor formula, whatever is injected into direction $$i$$ at time $$r$$ survives until $$t$$ with weight $$e^{-2\lambda_i(t-r)}$$. Also, $$0\le\lambda_i v_i(t)\le 2\bar E(t)$$, so the full source lies between $$\gamma(t)\lambda_i(2\bar E(t)+\sigma^2)$$ and $$\gamma(t)\lambda_i(4\bar E(t)+\sigma^2)$$. Multiply the solution by $$\lambda_i/2$$ and sum over the trainable directions. This gives the two-sided comparison

$$
\begin{aligned}
\bar E(t)&\asymp \delta_M+e_M(t)\\
&\quad+\int_0^t K_M(t-r)\gamma(r)
       [\bar E(r)+\sigma^2]\,dr,\\
K_M(u)&=\sum_{i\le M}\lambda_i^2e^{-2\lambda_i u}.
\end{aligned}
$$

One factor of $$\lambda_i$$ measures how much noise is injected into the direction. The other converts its squared parameter error back to loss. Their product, multiplied by what survives, gives the forgetting kernel. The integral involves only earlier times, so it is a Volterra relation.

## The functional scaling law

The same sum as in the deterministic calculation appears again, now with weights $$\lambda_i^2\asymp i^{-2\beta}$$. Rescaling the index by $$u^{1/\beta}$$ gives $$K_\infty(u)\asymp (1+u)^{-(2-1/\beta)}$$. The finite kernel follows this scaling up to times of order $$M^\beta$$ and eventually decays exponentially.

There is still feedback in the integral: earlier noise adds to $$\bar E(r)$$, and that error generates more noise. [Li et al., *Functional Scaling Laws in Kernel Regression*](https://arxiv.org/html/2509.19189v4#S4.SS1) control the repeated feedback using bounds on the kernel and a sufficiently small effective rate. Under their spectral, fourth-moment, and model-size assumptions, Theorem 4.2 gives the following all-time scaling for the top-direction intrinsic-time SDE in the hard regime $$0<s\le 1-1/\beta$$:

$$
\begin{aligned}
\bar E(t)&\asymp M^{-s\beta}+(1+t)^{-s}\\
&\quad+\int_0^t
\frac{\gamma(r)[(1+r)^{-s}+\sigma^2]}
     {(1+t-r)^{2-1/\beta}}\,dr .
\end{aligned}
$$

The theorem allows more general feature distributions than the Gaussian example. Its expression uses the infinite-spectrum power laws in a comparison for the total error. That comparison relies on the theorem's conditions, even after the finite signal and kernel have left their power-law ranges.

The schedule now has two effects. The cumulative step size determines how far we have traveled along the gradient-flow clock. The effective rate along the way tells us when and how much noise entered. On the fixed quadratic, permuting the same GD step sizes gives the same endpoint because the coordinate multipliers commute. For SGD, a noise contribution from an earlier step has more time to fade. Moving that step can also change the prediction error at which its noise is generated. That history is what the integral records.

## A note on finite GD steps

The exact multiplier after $$k$$ GD steps is $$\prod_{j<k}(1-\eta_j\lambda_i)$$. When $$0\le\eta_j\lambda_i<1$$, expand the logarithm of this product:

$$
\begin{aligned}
\log\!\left(\prod_{j<k}(1-\eta_j\lambda_i)\right)
&=-\sum_{m\ge1}\frac{\lambda_i^m}{m}T_m,\\
T_m&=\sum_{j<k}\eta_j^m.
\end{aligned}
$$

Here $$T_1=t_k$$ is the cumulative step size. The other power sums describe finite-step corrections. Two schedules with the same $$T_1$$ can give different GD endpoints if their step sizes differ. Two schedules that merely reorder the same steps have identical power sums. In the slow directions around $$\lambda_i t_k\approx 1$$, bounded step sizes make the products $$\eta_j\lambda_i$$ small at late times. This is why the first term captures the leading decay in those directions.
