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
| $$j,D_i,b_i,S_i$$ | Another direction or update index (as indicated by the sum), the rate of change of the discrete second moment per unit of intrinsic time, the part of the regression residual independent of feature $$i$$, and the source term in the continuous second-moment equation. |
| $$r,u,K_M$$ | Earlier time, elapsed time since noise was injected, and the forgetting kernel for $$M$$ directions. |
| $$w,p,c$$ | Continuous feature index, rescaled index, and a positive constant in the power-law estimate. |
| $$b,f,\mathcal T_M,\gamma_{\max},D$$ | Deterministic loss plus label variance, a time-dependent input, the noise integral acting on that input, the maximum effective rate, and the number of fresh training samples. $$\ast$$ denotes time convolution. |

## 1. Taylor expansion gives a quadratic

At a smooth minimum, the linear term vanishes. With $$H=\nabla^2L(\theta^\star)$$,

$$
L(\theta^\star+x)-L(\theta^\star)
=\tfrac12 x^\top Hx+o(\lVert x\rVert^2).
$$

The expansion motivates the rest of the calculation. We now study the quadratic itself, keeping its Hessian fixed.

## 2. Solve the descent one direction at a time

The gradient of the quadratic is $$Hx$$. Project a GD step onto direction $$u_i$$ and use $$Hu_i=\lambda_i u_i$$:

$$
\begin{aligned}
u_i^\top(x_{k+1}-x_k)&=-\eta_k u_i^\top Hx_k,\\
z_{i,k+1}-z_{i,k}&=-\eta_k\lambda_i z_{i,k}.
\end{aligned}
$$

We can read the second line as an Euler step. Put $$t_0=0$$ and $$t_{k+1}-t_k=\eta_k$$, divide by the time increment, and replace the difference quotient by a derivative. The resulting gradient flow is

$$
\frac{dz_i}{dt}=-\lambda_i z_i,\qquad
z_i(t)=z_i(0)e^{-\lambda_i t}.
$$

So direction $$i$$ contributes $$a_i e^{-2\lambda_i t}$$ to the loss, where $$a_i=\lambda_i z_i(0)^2/2$$. A sharp direction learns quickly. A flat direction needs time on the order of $$1/\lambda_i$$.

## 3. Give the model a finite number of directions

To model limited capacity, suppose every model starts at the same point in the same ordered basis. The model of size $$M$$ can change the first $$M$$ coordinates. The remaining coordinates stay at their initial values, so their contributions are frozen. This gives

$$
E_M(t)=e_M(t)+\delta_M,\qquad
e_M(t)=\sum_{i\le M}a_i e^{-2\lambda_i t},\qquad
\delta_M=\sum_{i>M}a_i.
$$

## 4. Derive the two power laws

Assume that curvature and initial loss follow two power laws across directions:

$$
\lambda_i\asymp i^{-\beta},\qquad
a_i\asymp i^{-1-s\beta}.
$$

Start with model size. Compare the omitted tail with the integral of its power law:

$$
\delta_M \asymp \int_M^\infty w^{-1-s\beta}\,dw
=\frac{1}{s\beta}M^{-s\beta},
$$

where $$w$$ is a continuous feature index. For time scaling, first let the model have all directions. Around $$i\asymp t^{1/\beta}$$, the product $$\lambda_i t$$ is of order one. Directions beyond this point have barely moved. Their initial loss has the same tail we just calculated, evaluated at $$t^{1/\beta}$$, which gives $$t^{-s}$$.

To see why the faster directions cannot make the result larger in order, compare the whole sum with an integral. For large $$t$$ and any positive constant $$c$$, the integral that describes the sum's scale is

$$
\begin{aligned}
\int_0^\infty w^{-1-s\beta}e^{-ctw^{-\beta}}\,dw
&= t^{-s}\int_0^\infty p^{-1-s\beta}e^{-cp^{-\beta}}\,dp,\\
p&=w/t^{1/\beta}.
\end{aligned}
$$

The constants bounding the eigenvalues above and below supply two choices of $$c$$. For each choice the summand's continuous envelope increases to a peak and then decreases. The error in comparing its sum with its integral is at most a constant times the peak height, of order $$t^{-s-1/\beta}$$. The integral in $$p$$ is finite and positive. The exponential controls the end near zero and the power controls the tail. Thus the sum has order $$t^{-s}$$.

This gives $$e_\infty(t)\asymp (1+t)^{-s}$$. Since $$E_M(t)$$ is at least each of $$\delta_M$$ and $$e_\infty(t)$$ and at most their sum, we get

$$
E_M(t)\asymp M^{-s\beta}+(1+t)^{-s}.
$$

At about $$t\asymp M^\beta$$, the time needed to learn the last retained direction, the two terms meet. At fixed $$M$$, the trainable term $$e_M(t)$$ eventually decays exponentially and the omitted tail remains. If the step size is fixed and a step costs proportional to $$M$$, then $$C\asymp Mt$$. Balancing the two terms gives $$M\asymp C^{1/(1+\beta)}$$ and loss of order $$C^{-s\beta/(1+\beta)}$$ in this noiseless model.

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

Here $$\bar E(t)=\delta_M+\tfrac12\sum_{i\le M}\lambda_i v_i(t)$$. This ODE keeps the full Gaussian gradient variance. The diffusion model uses a continuous drift in place of discrete GD. The exact difference quotient from the recursion also contains the finite-step drift correction $$\eta_k\lambda_i^2v_{i,k}$$.

## 8. Solve the ODE and add up the directions

Let $$S_i(t)$$ be the sum of the two noise terms in the ODE. Then the equation is $$v_i'(t)+2\lambda_i v_i(t)=S_i(t)$$. Multiply by $$e^{2\lambda_i t}$$ to turn the left-hand side into a product derivative, integrate from zero to $$t$$, and divide by the same exponential:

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
b+\mathcal T_M(\bar E+\sigma^2)
\le \bar E+\sigma^2
\le b+2\mathcal T_M(\bar E+\sigma^2),
$$

where $$(\mathcal T_M f)(t)=\int_0^t K_M(t-r)\gamma(r)f(r)\,dr$$ for a time-dependent input $$f$$. These coefficients follow from the two bounds on $$S_i$$ and the factor of one half in the loss. The lower bound already gives $$\bar E(t)\ge \delta_M+e_M(t)+(\mathcal T_M b)(t)$$. For the upper bound we have to control what happens when the loss from that first round goes back into the integral.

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
