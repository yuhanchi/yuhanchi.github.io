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

GD is gradient descent, SGD is stochastic gradient descent, and ODE is ordinary differential equation.

| Symbol | Meaning |
| --- | --- |
| $$L,\theta,\theta^\star,x,\dot x$$ | Population loss, parameter vector, minimizer, and displacement $$x=\theta-\theta^\star$$, and its time derivative $$\dot x=dx/dt$$. In regression, $$\theta^\star$$ is the full target. |
| $$H,Q,\Lambda,u_i,\lambda_i,z_i$$ | Hessian, orthogonal eigenvector matrix, diagonal eigenvalue matrix, unit eigenvectors, positive eigenvalues in decreasing order, and displacement coordinates $$z_i=u_i^\top x$$. The index $$i$$ labels directions. |
| $$M,a_i,\delta_M,e_M,E_M,\bar E$$ | Number of trainable directions, initial loss in direction $$i$$, loss in the omitted tail, remaining deterministic loss in the trainable directions, total excess loss, and its expectation under SGD, written $$\bar E_k$$ at update $$k$$. Losses use half squared error in the regression example. A subscript $$\infty$$ means all directions are included. |
| $$k,\eta_k,\eta_{\max},T_m,B_k,t_k,t,\gamma$$ | Update index, step size, its upper bound, power sums $$T_m=\sum_{j<k}\eta_j^m$$ for integers $$m\ge1$$, number of fresh samples in the batch, cumulative step size before update $$k$$, its continuous version, and the effective rate $$\gamma=\eta/B$$ in that time coordinate. |
| $$s,\beta,C$$ | Positive time-scaling exponent, spectral decay exponent ($$\beta>1$$), and compute budget in units of feature evaluations up to a constant. The symbol $$\asymp$$ means bounds by positive constant multiples. |
| $$\phi,y,\hat y,\epsilon,\sigma^2,g,\xi,q_{i,k},v_{i,k}$$ | Feature vector, label, prediction, label noise, its variance, single-sample gradient, batch gradient noise, its mean-square component in direction $$i$$, and the second moment of $$z_i$$ at update $$k$$. In continuous time the last moment is written $$v_i(t)$$. |
| $$\epsilon_M,\phi_M,x_M,\bar g_k$$ | Residual from label noise and omitted features, retained features, and retained displacement coordinates, and the batch-average gradient. |
| $$j,D_i,b_i,S_i$$ | Another direction or update index (as indicated by the sum), the rate of change of the discrete second moment per unit of intrinsic time, the part of the regression residual independent of feature $$i$$, and the source term in the continuous second-moment equation. |
| $$r,u,K_M$$ | Earlier time, elapsed time since noise was injected, and the forgetting kernel for $$M$$ directions. |
| $$w,p,q,c,\Gamma$$ | Continuous feature index, two integration variables after substitution, a positive constant in the power-law estimate, and the Gamma function. |
| $$b,f,\mathcal T_M,\gamma_{\max},D$$ | Deterministic loss plus label variance, a time-dependent input, the noise integral acting on that input, the maximum effective rate, and the number of fresh training samples. $$\ast$$ denotes time convolution. |

## 1. Taylor expansion gives a quadratic

At a smooth local minimum, the gradient vanishes. With $$H=\nabla^2L(\theta^\star)$$,

$$
L(\theta^\star+x)-L(\theta^\star)
=\tfrac12 x^\top Hx+o(\lVert x\rVert^2).
$$

This is why we start with a quadratic. We now study the quadratic itself, keeping the Hessian fixed. At a minimum the Hessian is positive semidefinite; we consider its positive eigenvalue directions, since zero eigenvalues contribute no quadratic loss. This local expansion does not imply that a real network has a fixed Hessian throughout training.

## 2. Solve the descent one direction at a time

The gradient is $$Hx$$. A dot denotes a derivative with respect to intrinsic time $$t$$: $$\dot x(t)=dx(t)/dt$$. Gradient flow satisfies

$$
\dot x(t)=\frac{dx(t)}{dt}=-Hx(t).
$$

The symmetric Hessian has an orthogonal decomposition $$H=Q\Lambda Q^\top$$, with $$Q^\top Q=I$$ and $$\Lambda=\operatorname{diag}(\lambda_1,\lambda_2,\ldots)$$. In eigenvector coordinates $$z=Q^\top x$$,

$$
\frac{dz}{dt}=-Q^\top Q\Lambda Q^\top x=-\Lambda z.
$$

Each direction is now an independent one-dimensional ODE:

$$
\frac{dz_i}{dt}=-\lambda_i z_i,\qquad
z_i(t)=z_i(0)e^{-\lambda_i t}.
$$

The loss splits into $$\tfrac12\sum_i\lambda_i z_i^2$$, so direction $$i$$ contributes

$$
\tfrac12\lambda_i z_i(t)^2=a_i e^{-2\lambda_i t},\qquad
a_i=\tfrac12\lambda_i z_i(0)^2.
$$

A sharp direction learns quickly. A flat direction needs time on the order of $$1/\lambda_i$$.

### What does continuous time mean?

Actual GD is discrete. Projecting $$x_{k+1}=x_k-\eta_kHx_k$$ onto direction $$u_i$$ gives

$$
z_{i,k+1}=(1-\eta_k\lambda_i)z_{i,k},\qquad
z_{i,k}=z_{i,0}\prod_{j=0}^{k-1}(1-\eta_j\lambda_i).
$$

This is a product, rather than an exponential. Assume $$0\le\eta_k\le\eta_{\max}$$ and $$\eta_{\max}\lambda_1<1$$. Write the product as an exponential of a sum of logarithms, then expand $$\log(1-y)=-y-y^2/2-y^3/3-\cdots$$:

$$
\begin{aligned}
z_{i,k}
&=z_{i,0}\exp\Bigl(\sum_{j<k}\log(1-\eta_j\lambda_i)\Bigr)\\
&=z_{i,0}\exp\Bigl(-\lambda_iT_1-\frac{\lambda_i^2}{2}T_2
-\frac{\lambda_i^3}{3}T_3-\cdots\Bigr),\\
T_m&=\sum_{j<k}\eta_j^m.
\end{aligned}
$$

Gradient flow keeps only the first term. Its intrinsic time is the cumulative step size $$t=T_1$$. The higher power sums $$T_2,T_3,\ldots$$ describe finite-step corrections. For example, with $$\lambda_i=1$$, the schedules $$0.1,0.1,0.1,0.1$$ and $$0.01,0.01,0.19,0.19$$ both have $$T_1=0.4$$, but

$$
0.9^4=0.6561,\qquad 0.99^2\times0.81^2=0.64304361.
$$

Their second power sums differ: $$0.04$$ versus $$0.0724$$. Higher powers differ too.

Why can we use just $$T_1$$ for the time power law? Since $$T_m\le\eta_{\max}^{m-1}T_1$$, the ratio of the $$m$$th term to the first is bounded by

$$
\frac{\lambda_i^mT_m/m}{\lambda_iT_1}
\le\frac{(\lambda_i\eta_{\max})^{m-1}}m.
$$

Section 4 will locate the relevant scale at $$\lambda_i\asymp1/T_1$$. There the bound is of order $$(\eta_{\max}/T_1)^{m-1}/m$$, which vanishes as intrinsic time grows with bounded step sizes. Sharper directions decay at least as fast as gradient flow because $$1-y\le e^{-y}$$. Thus the deterministic long-time power law is governed by increasingly flat directions, where the corrections become small.

## 3. Give the model a finite number of directions

How should model size enter this quadratic? A simple way to represent limited capacity is to let the model learn only finitely many directions. We choose the first $$M$$, the sharpest and fastest ones. This is an assumption about nested feature truncations, rather than a conclusion derived from parameter count.

Suppose all model sizes share the same ordered basis and starting point. A model of size $$M$$ adjusts the first $$M$$ coordinates and leaves the rest frozen. Its trainable Hessian block is $$\operatorname{diag}(\lambda_1,\ldots,\lambda_M)$$. Hence

$$
E_M(t)=e_M(t)+\delta_M,\qquad
e_M(t)=\sum_{i\le M}a_i e^{-2\lambda_i t},\qquad
\delta_M=\sum_{i>M}a_i.
$$

## 4. Derive the two power laws

To study growing model sizes, put these finite models into a common countable sequence of directions. Assume

$$
\lambda_i\asymp i^{-\beta},\qquad
a_i\asymp i^{-1-s\beta},\qquad \beta>1,\quad s>0.
$$

The spectrum describes how quickly directions learn; the initial losses describe where the error starts. Both power laws are additional assumptions, not consequences of Taylor expansion. In the infinite sequence, we require finite weighted error $$\sum_i\lambda_i z_i(0)^2$$; the parameter sequence itself need not be square summable.

### Training time

First retain all directions. Replace the feature index by a continuous variable $$w$$ and compare the sum with an integral. For an eigenvalue scale $$c>0$$,

$$
e_\infty(t)\asymp\int_1^\infty w^{-1-s\beta}e^{-2ctw^{-\beta}}\,dw.
$$

The transition is around $$\lambda_wt\asymp1$$, or $$w\asymp t^{1/\beta}$$. Directions far before it have largely decayed; those beyond it retain a constant fraction of their initial loss. The latter tail suggests the exponent:

$$
\int_{t^{1/\beta}}^\infty w^{-1-s\beta}\,dw
=\frac{t^{-s}}{s\beta}.
$$

To include the transition region and the faster directions, substitute $$w=t^{1/\beta}p$$ in the full integral:

$$
e_\infty(t)\asymp t^{-s}
\int_{t^{-1/\beta}}^\infty p^{-1-s\beta}e^{-2cp^{-\beta}}\,dp.
$$

As $$t\to\infty$$, the lower limit tends to zero. With $$q=p^{-\beta}$$, the remaining integral is

$$
\begin{aligned}
\int_0^\infty p^{-1-s\beta}e^{-2cp^{-\beta}}\,dp
&=\frac1\beta\int_0^\infty q^{s-1}e^{-2cq}\,dq\\
&=\frac{\Gamma(s)}{\beta(2c)^s}<\infty.
\end{aligned}
$$

Thus $$e_\infty(t)\asymp t^{-s}$$ at large times, or $$e_\infty(t)\asymp(1+t)^{-s}$$ including bounded times. For the sum-to-integral comparison, the continuous power-law envelope has a single peak. The error is at most a constant times its height, of order $$t^{-s-1/\beta}$$, smaller than the main term. Upper and lower eigenvalue bounds supply the corresponding choices of $$c$$.

### Model size

The omitted tail gives the other power law directly:

$$
\delta_M=\sum_{i>M}a_i
\asymp\int_M^\infty w^{-1-s\beta}\,dw
=\frac{M^{-s\beta}}{s\beta}.
$$

### Put them together

We have $$e_M\le e_\infty\le e_M+\delta_M$$. Therefore

$$
\begin{aligned}
\max(\delta_M,e_\infty)&\le E_M\le\delta_M+e_\infty,\\
E_M(t)&\asymp M^{-s\beta}+(1+t)^{-s}.
\end{aligned}
$$

The two terms meet around $$t\asymp M^\beta$$, the time needed to learn the last retained direction. For fixed $$M$$, the trainable loss eventually decays exponentially, leaving the approximation floor.

If the step size is fixed and a step costs proportional to $$M$$, compute satisfies $$C\asymp Mt$$. Balancing the terms at fixed compute gives

$$
\begin{aligned}
M^{-s\beta}&\asymp(C/M)^{-s},\\
M&\asymp C^{1/(1+\beta)},\qquad
t\asymp C^{\beta/(1+\beta)},\\
E&\asymp C^{-s\beta/(1+\beta)}.
\end{aligned}
$$

This is the compute-optimal scaling law in the noiseless model.

## 5. From GD to SGD, what variance do we need?

Keep the same population loss. At update $$k$$, write the batch gradient as the population gradient plus a fluctuation $$\xi_k$$ whose conditional mean given $$x_k$$ is zero. The coordinate update becomes

$$
z_{i,k+1}=(1-\eta_k\lambda_i)z_{i,k}-\eta_k\xi_{i,k}.
$$

The loss depends on squared coordinates, so square the update before taking expectations. The cross term contains $$\mathbb E[z_{i,k}\xi_{i,k}]$$. Since $$z_{i,k}$$ is known once we fix $$x_k$$, this expectation is zero. The other two terms give

$$
\begin{aligned}
v_{i,k+1}&=(1-\eta_k\lambda_i)^2v_{i,k}+\eta_k^2q_{i,k},\\
v_{i,k}&=\mathbb E[z_{i,k}^2],\qquad q_{i,k}=\mathbb E[\xi_{i,k}^2].
\end{aligned}
$$

We already know the first term in the recursion. To compute the second, we need the gradient variance at the current iterate. The Hessian gives the mean gradient and leaves this variance undetermined. Even in one dimension with no label noise, a sample gradient $$g=\phi^2 x$$ has mean $$x$$ both for an equally likely sign $$\phi=\pm1$$ and for a standard Gaussian. Its variance is zero in the first case and $$2x^2$$ in the second.

If this variance were constant, we could solve the recursion directly. In general it changes with the iterate. We want a model in which it is a known function of the second moments, so the recursion closes. Gaussian linear regression is a useful choice: its population loss is exactly quadratic, its gradient variance can be calculated, and that variance depends only on second moments.

## 6. Use Gaussian regression to close the recursion

Use linear regression with squared loss. Let the features be independent centered Gaussians with variances $$\lambda_i$$ in our ordered basis. Generate labels with the full linear target and independent, centered label noise of variance $$\sigma^2$$. Start the learner at zero and train just the first $$M$$ coefficients, using a fresh batch of independent samples at each step. In the following formulas $$\phi_M$$ and $$x_M$$ denote the retained coordinates. The residual $$\epsilon_M$$ includes both label noise and the omitted features.

$$
y=\phi^\top\theta^\star+\epsilon,\qquad
\hat y-y=\phi_M^\top x_M-\epsilon_M.
$$

$$
\epsilon_M=\epsilon+\sum_{i>M}\theta_i^\star\phi_i,\qquad
\mathbb E[\epsilon_M^2]=\sigma^2+
 \sum_{i>M}\lambda_i(\theta_i^\star)^2=\sigma^2+2\delta_M.
$$

The actual one-pass SGD procedure is:

1. Fix the spectrum, full target, label-noise distribution, retained size $$M$$, step sizes, and batch sizes. Initialize the retained coefficients at zero; keep omitted coefficients at zero throughout.
2. At update $$k$$, draw $$B_k$$ fresh independent feature–label pairs from this distribution.
3. Average their half-squared-error gradients over the retained coordinates, then update $$\theta_{M,k+1}=\theta_{M,k}-\eta_k\bar g_k$$, where $$\bar g_k$$ is that batch average.
4. Repeat with new samples. Evaluate population excess loss relative to $$\sigma^2/2$$, and average over training randomness to obtain $$\bar E_k$$. GD uses the population gradient in step 3 instead.

The omitted features are independent of the retained ones. Squaring the residual and taking a fresh-sample expectation at fixed $$x$$ gives

$$
\begin{aligned}
L(\theta)&=\tfrac12\mathbb E[(\phi_M^\top x_M-\epsilon_M)^2\mid x]\\
&=\tfrac12\sum_{i\le M}\lambda_i z_i^2+\delta_M+\tfrac12\sigma^2.
\end{aligned}
$$

So the average loss has exactly the quadratic we were studying. The advantage is that we now know what varies from sample to sample. The single-sample gradient in direction $$i$$ is $$g_i=(\phi_M^\top x_M-\epsilon_M)\phi_i$$. Split it into the term involving that same feature twice and the term combining it with the rest of the prediction error:

$$
g_i=z_i\phi_i^2+b_i\phi_i,\qquad
b_i=\sum_{\substack{j\le M\\j\ne i}}z_j\phi_j-\epsilon_M.
$$

Conditional on the current iterate, $$b_i$$ is centered and independent of $$\phi_i$$. Hence the two terms have zero covariance and the mean gradient is $$\lambda_i z_i$$. The Gaussian fourth moment gives $$\operatorname{Var}(\phi_i^2)=3\lambda_i^2-\lambda_i^2=2\lambda_i^2$$. The other term has variance $$\lambda_i\mathbb E[b_i^2\mid x]$$. Adding gives

$$
\begin{aligned}
\operatorname{Var}(g_i\mid x)
&=2\lambda_i^2z_i^2
 +\lambda_i\left(\sum_{\substack{j\le M\\j\ne i}}\lambda_j z_j^2
                 +2\delta_M+\sigma^2\right)\\
&=2\lambda_i L(\theta)+\lambda_i^2 z_i^2,
\end{aligned}
$$

Divide by the batch size and average over the randomness in the iterate:

$$
q_{i,k}
=\frac{1}{B_k}
\left[\lambda_i(2\bar E_k+\sigma^2)+\lambda_i^2 v_{i,k}\right],
\qquad
\bar E_k=\delta_M+\tfrac12\sum_{i\le M}\lambda_i v_{i,k}.
$$

The $$2\bar E_k$$ term explains why SGD can be noisy even with perfect labels. Sample gradients fluctuate while the model still makes prediction errors. And now the recursion closes. Every quantity on its right is known from the current second moments and the model.

## 7. Turn the recursion into a linear ODE

Insert the variance into the exact recursion, subtract $$v_{i,k}$$, and use $$t_{k+1}-t_k=\eta_k$$. For a positive step size the resulting difference quotient is

$$
\begin{aligned}
D_i&=\frac{v_{i,k+1}-v_{i,k}}{\eta_k}\\
&=-2\lambda_i v_{i,k}+\eta_k\lambda_i^2v_{i,k}\\
&\quad+\frac{\eta_k}{B_k}\bigl[
\lambda_i(2\bar E_k+\sigma^2)+\lambda_i^2v_{i,k}\bigr].
\end{aligned}
$$

The first line on the right comes from expanding the squared GD multiplier. The second comes from the batch variance: the update contributed $$\eta_k^2/B_k$$, and dividing by the time increment leaves $$\eta_k/B_k$$. This is the effective learning rate. In the diffusion model, continuous gradient flow supplies the drift and the batch variance supplies the noise. Its second moments satisfy

$$
\frac{dv_i}{dt}
=-2\lambda_i v_i
+\gamma(t)\lambda_i\bigl(2\bar E(t)+\sigma^2\bigr)
+\gamma(t)\lambda_i^2v_i.
$$

Here $$\bar E(t)=\delta_M+\tfrac12\sum_{i\le M}\lambda_i v_i(t)$$. Since $$\bar E$$ is affine in the second moments, this is a linear ODE system with a possible forcing term. It keeps the full Gaussian gradient variance. The diffusion model uses a continuous drift in place of discrete GD. The exact difference quotient also contains the finite-step drift correction $$\eta_k\lambda_i^2v_{i,k}$$, which this model drops. With fixed batch size, sending $$\eta\to0$$ sends $$\gamma\to0$$ too, leaving deterministic gradient flow. Thus this is a continuous approximation retaining finite noise, rather than an exact limit with nonzero noise. The slow-direction argument in Section 2 explains the deterministic power law; it does not control noise continually injected into sharp directions. Approximating discrete SGD requires a separate step-size check, such as $$\eta_{\max}\lambda_1\ll1$$. The integral solution below is exact for the ODE.

## 8. Solve the ODE and add up the directions

Let $$S_i(t)$$ be the sum of the two noise terms in the ODE. Then the equation is $$\frac{dv_i}{dt}+2\lambda_i v_i(t)=S_i(t)$$. Multiply by $$e^{2\lambda_i t}$$ to turn the left-hand side into a product derivative, integrate from zero to $$t$$, and divide by the same exponential:

$$
\begin{aligned}
\frac{d}{dt}\bigl(e^{2\lambda_i t}v_i(t)\bigr)
&=e^{2\lambda_i t}S_i(t),\\
v_i(t)&=v_i(0)e^{-2\lambda_i t}
+\int_0^t e^{-2\lambda_i(t-r)}S_i(r)\,dr.
\end{aligned}
$$

The initial error follows the same exponential law as in GD. A contribution injected at time $$r$$ has $$t-r$$ units of time to decay, so it carries the weight $$e^{-2\lambda_i(t-r)}$$. Multiplying by $$\lambda_i/2$$, summing over directions, and adding back the fixed tail gives the exact equation in the Gaussian diffusion model:

$$
\begin{aligned}
\bar E(t)
&=\delta_M+e_M(t)\\
&\quad+\tfrac12\int_0^t\sum_{i\le M}
  \lambda_i e^{-2\lambda_i(t-r)} S_i(r)\,dr .
\end{aligned}
$$

All that remains is to identify the size of the source. Since $$0\le\lambda_i v_i(r)\le 2\bar E(r)$$, the two terms in $$S_i(r)$$ give

$$
\begin{aligned}
\gamma(r)\lambda_i(2\bar E(r)+\sigma^2)
&\le S_i(r)\\
&\le\gamma(r)\lambda_i(4\bar E(r)+\sigma^2).
\end{aligned}
$$

The factor $$\gamma(r)[\bar E(r)+\sigma^2]$$ is now common to every direction, up to constants. Take it outside the sum to obtain

$$
\begin{aligned}
\bar E(t)&\asymp \delta_M+e_M(t)\\
&\quad+\int_0^t K_M(t-r)\gamma(r)
       [\bar E(r)+\sigma^2]\,dr,\\
K_M(u)&=\sum_{i\le M}\lambda_i^2e^{-2\lambda_i u}.
\end{aligned}
$$

One factor of $$\lambda_i$$ measures how much noise is injected into the direction. The other converts its squared parameter error back to loss. Their product, multiplied by what survives, gives the forgetting kernel. The integral involves only earlier times, so it is a Volterra relation.

## 9. Read the functional scaling law from the kernel

The kernel is another sum of exponentials. In Section 4 the weights were $$i^{-1-s\beta}$$ and the effective cutoff was $$t^{1/\beta}$$. Here the weights are $$\lambda_i^2\asymp i^{-2\beta}$$ and the cutoff is $$u^{1/\beta}$$. The same integral calculation gives

$$
K_\infty(u)\asymp (1+u)^{-(2\beta-1)/\beta}
=(1+u)^{-(2-1/\beta)}.
$$

The finite kernel follows this scaling up to times of order $$M^\beta$$ and eventually decays exponentially.

### Why one round of noise is enough for the scaling law

The integral in Section 8 contains $$\bar E$$, the very curve we want. Start with the deterministic loss and write $$b(t)=\delta_M+e_M(t)+\sigma^2$$. With label variance added to both sides, the Gaussian comparison reads

$$
b+\tfrac12\mathcal T_M(\bar E+\sigma^2)
\le \bar E+\sigma^2
\le b+2\mathcal T_M(\bar E+\sigma^2),
$$

where $$(\mathcal T_M f)(t)=\int_0^t K_M(t-r)\gamma(r)f(r)\,dr$$ for a time-dependent input $$f$$. Here the lower source bound is $$\bar E+\sigma^2/2\ge(\bar E+\sigma^2)/2$$; the upper one is at most $$2(\bar E+\sigma^2)$$. The lower bound already gives $$\bar E(t)\ge \delta_M+e_M(t)+\tfrac12(\mathcal T_M b)(t)$$. For the upper bound we have to control what happens when the loss from that first round goes back into the integral.

First, the total mass of the infinite kernel is finite:

$$
\int_0^\infty K_\infty(u)\,du
=\tfrac12\sum_{i\ge1}\lambda_i<\infty .
$$

This follows by integrating each exponential and using $$\beta>1$$. If the largest effective rate $$\gamma_{\max}=\sup_t\gamma(t)$$ is small enough, each application of the integral operator reduces the maximum size of its input. This lets us expand the upper bound as a convergent series of repeated integrals. Convergence alone only controls the size of the series. To get a bound at each time, look at two successive applications.

Let $$\mathcal T_\infty$$ use $$K_\infty$$ in the same integral. In the double integral for $$\mathcal T_\infty^2 f$$, bound the intermediate effective rate by $$\gamma_{\max}$$. For a contribution that travels a total time $$u$$, the two decay factors integrate to

$$
\begin{aligned}
(K_\infty*K_\infty)(u)
&=\int_0^u K_\infty(u-r)K_\infty(r)\,dr\\
&\le 2K_\infty(u/2)\int_0^\infty K_\infty(r)\,dr
\asymp K_\infty(u).
\end{aligned}
$$

To get the inequality, split at $$u/2$$. In each half, one of the two lags is at least $$u/2$$. The last comparison uses the power law for $$K_\infty$$, so halving the lag only changes the bound by a constant. Hence two applications are bounded by one application times a constant times $$\gamma_{\max}$$. With a sufficiently small rate, each further round contributes a geometrically shrinking multiple of the first. Since $$K_M\le K_\infty$$, this gives $$\delta_M+e_M+\mathcal T_\infty b$$ as an upper bound up to constants.

### Put the power laws into the integral

The lower bound uses $$K_M$$ and the upper bound uses $$K_\infty$$. For lags up to order $$M^\beta$$, these kernels have the same scale. For larger lags, even the infinite kernel has little mass left:

$$
\int_{M^\beta}^\infty K_\infty(u)\,du
\asymp M^{1-\beta}.
$$

The rate and the input $$b$$ are bounded, so the long-lag contribution to the upper bound is at most of that order. In the hard regime $$s\le 1-1/\beta$$, $$M^{1-\beta}$$ is at most of the order of the approximation floor $$M^{-s\beta}$$, which is already present in the lower bound. This is why we can use the infinite kernel throughout the integral in this regime.

Finally, Section 4 gives both $$\delta_M+e_M(t)\asymp M^{-s\beta}+(1+t)^{-s}$$ and the same comparison for the signal at the source time $$r$$. Inside the integral, the extra constant $$M^{-s\beta}$$ contributes at most another constant multiple of the floor because the kernel has finite mass. Putting these estimates together yields

$$
\begin{aligned}
\bar E(t)&\asymp M^{-s\beta}+(1+t)^{-s}\\
&\quad+\int_0^t
\frac{\gamma(r)[(1+r)^{-s}+\sigma^2]}
     {(1+t-r)^{2-1/\beta}}\,dr .
\end{aligned}
$$

This is the top-feature, hard-regime form of Theorem 4.2. The derivation here used Gaussian features to calculate the variance. The paper obtains comparable bounds with more general fourth-moment assumptions in its intrinsic-time SDE. The total population loss also includes the irreducible label loss $$\sigma^2/2$$. [Li et al., *Functional Scaling Laws in Kernel Regression*](https://arxiv.org/html/2509.19189v4#S4.SS1)

## 10. What the integral says about the schedule

Take a constant effective learning rate $$\gamma$$ and a fixed positive label variance. In the integral, the label noise contributes

$$
\gamma\sigma^2\int_0^t (1+u)^{-(2-1/\beta)}\,du .
$$

As training time grows, the integral approaches a positive constant. So the label component approaches a loss of order $$\gamma\sigma^2$$. With a total of $$D$$ fresh samples, a constant effective rate gives $$t=\gamma D$$. When the model is large enough and label noise dominates the stochastic term, the two terms we can balance are

$$
(\gamma D)^{-s}\asymp \gamma\sigma^2
\quad\Longrightarrow\quad
\gamma\asymp D^{-s/(1+s)}
$$

for fixed $$\sigma^2>0$$. A larger rate lets us travel further in intrinsic time, but keeps injecting more noise at the end. A decaying schedule can slow that injection while the earlier noise fades. This is where the full integral matters: the cumulative step size tells us how far gradient flow has gone, and the history of the effective rate tells us how much noise survives.

---

## References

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
