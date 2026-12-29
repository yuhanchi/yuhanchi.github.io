---
title: "d Is the Transpose of ∂: Second-Kind Integrals and Stokes' Theorem"
date: "2026-12-28"
description: "Integrating a form over a region is a pairing, and taking the boundary is a linear operation on regions that involves no calculus. Stokes' theorem says that d is the transpose of ∂, and the calculus inside it is the one-variable fundamental theorem, applied one direction at a time. Green, Gauss, and the classical Stokes formula are this statement in two and three dimensions, where some forms can pass for vector fields."
category: "tech"
tags: ["mathematics", "analysis", "differential-forms"]
math: true
preview_image: "/assets/img/posts/stokes-theorem/stokes-cells.png"
preview_alt: "Left: one small cell with its counterclockwise boundary. Right: a 3×3 grid of cells; every interior edge carries two opposite arrows, and only the outer boundary remains."
---

<link rel="stylesheet" href="{{ '/assets/css/mathviz.css' | relative_url }}">

In a first course, the theorems of Green, Gauss, and Stokes arrive one at a time. They live in two or three dimensions, each comes with its own operator (gradient, curl, divergence), and each has its own rule for the signs. From inside three-dimensional space they look like three theorems. In $$\mathbb R^n$$ there is only one,

$$
\int_{\partial M}\omega=\int_M d\omega ,
$$

and it says less than it seems to. Integration pairs a region with a form. On regions there is an operation that involves no calculus at all: taking the boundary. The theorem says that $$d$$ is the transpose of this operation, and the calculus inside it is $$\int_a^b f'(x)\,dx=f(b)-f(a)$$, applied one direction at a time.

## What a second-kind integral eats

Take a curve $$r(t)$$, $$t\in[a,b]$$, and compare the two kinds of line integral:

$$
\int_C f\,ds=\int_a^b f(r(t))\,\lvert r'(t)\rvert\,dt,
\qquad
\int_C F\cdot dr=\int_a^b F(r(t))\cdot r'(t)\,dt .
$$

The first contains $$\lvert r'(t)\rvert$$. It measures length, so it needs a ruler, and it does not care which way the curve runs. The second contains $$r'(t)$$ itself: no length is used anywhere, and running the curve backwards flips the sign. If we cut the curve into small steps $$\Delta r$$, the second integral adds up $$F\cdot\Delta r$$, a linear function of the step.

Surface integrals behave the same way. For a surface $$r(u,v)$$, the textbook integrand $$F\cdot\mathbf n\,dS$$ is

$$
F\cdot\frac{r_u\times r_v}{\lvert r_u\times r_v\rvert}\;\lvert r_u\times r_v\rvert\,du\,dv=\det\,[F,\ r_u,\ r_v]\,du\,dv .
$$

The unit normal and the area element each bring in a length, and the two lengths cancel. What remains is the small parallelogram spanned by $$r_u$$ and $$r_v$$, taken in that order.

So the integrand of a second-kind integral is a machine that eats small oriented pieces. At a point $$p$$, a $$k$$-dimensional piece is spanned by vectors $$v_1,\dots,v_k$$, and the machine returns a number $$\omega_p(v_1,\dots,v_k)$$. We ask for two things: it is linear in each $$v_i$$ (doubling an edge doubles the piece), and it vanishes when two edges are equal (a flat piece has no volume). The second condition already forces the sign rule, since

$$
0=\omega(u+v,u+v)=\omega(u,v)+\omega(v,u).
$$

Such a machine is a $$k$$-form. The basic ones are $$dx_{i_1}\wedge\cdots\wedge dx_{i_k}$$, which return the signed volume of the piece's shadow on the coordinate plane of $$x_{i_1},\dots,x_{i_k}$$ (a $$k\times k$$ minor). In $$\mathbb R^3$$ with $$k=2$$, the shadows on the three coordinate planes are the components of $$u\times v$$, so

$$
\big(P\,dy\wedge dz+Q\,dz\wedge dx+R\,dx\wedge dy\big)(u,v)=F\cdot(u\times v)=\det\,[F,u,v],
$$

which is the flux integrand above.

<figure>
  <img src="{{ '/assets/img/posts/stokes-theorem/two-form-shadows.png' | relative_url }}" alt="A small blue parallelogram spanned by u and v in three-dimensional space, with its three shadows on the xy-, yz-, and zx-planes, labelled dx∧dy, dy∧dz, and dz∧dx." width="1218" height="1218" loading="lazy" style="max-width: min(100%, 28rem)">
  <figcaption><strong>Figure 1.</strong> An oriented parallelogram \((u,v)\) and its shadows on the coordinate planes. A 2-form in \(\mathbb R^3\) weighs the three signed shadow areas by \((P,Q,R)\); these areas are the components of \(u\times v\).</figcaption>
</figure>

This also explains a small puzzle in the textbook notation. In a flux integral, $$dy\,dz$$ and $$dz\,dy$$ differ by a sign, while in a double integral $$dx\,dy=dy\,dx$$. The first is $$dy\wedge dz$$; the second is the unsigned area $$\lvert dx\wedge dy\rvert$$.

The integral $$\int_M\omega$$ is the limit of $$\sum_j\omega_{p_j}(\text{piece}_j)$$ over finer and finer cuts of $$M$$. For a parametrization $$\Phi$$, the pieces are spanned by the tangent vectors $$\partial\Phi/\partial u_i$$, so the Jacobian determinant appears by itself, sign included. Nothing like "multiply by the absolute value of the Jacobian" is needed.

## Regions and forms are paired

Write

$$
\langle M,\omega\rangle=\int_M\omega .
$$

This is linear in $$\omega$$. It is also linear in $$M$$ once we allow formal sums: $$-M$$ is $$M$$ with the opposite orientation, and $$M_1+M_2$$ is the two regions taken together. Regions on one side and forms on the other are like column vectors and row vectors, and integration is the product between them.

On the side of regions there is the boundary operator $$\partial$$, which takes a $$k$$-dimensional region to a $$(k-1)$$-dimensional one. Its orientation follows one rule, outward normal first: $$(v_1,\dots,v_{k-1})$$ is positively oriented on $$\partial M$$ when $$(\mathbf n_{\text{out}},v_1,\dots,v_{k-1})$$ is positively oriented on $$M$$. In the plane this is "walk with the region on your left"; on a surface it is the right-hand rule; for a solid it is the outward normal.

$$\partial$$ is linear, and the familiar cancellation is just this linearity. Cut $$M$$ into $$M_1$$ and $$M_2$$. The cut appears in $$\partial M_1$$ and in $$\partial M_2$$ with opposite orientations, so

$$
\partial M_1+\partial M_2=\partial M .
$$

A linear map acting on one side of a pairing has a transpose acting on the other side. So define $$d\omega$$ by asking

$$
\langle C,\ d\omega\rangle=\langle\partial C,\ \omega\rangle
$$

for every small cell $$C$$. More precisely, for a $$(k-1)$$-form $$\omega$$, let $$P_h$$ be the small parallelepiped at $$p$$ spanned by $$hv_1,\dots,hv_k$$, and set

$$
d\omega_p(v_1,\dots,v_k)=\lim_{h\to0}\frac{1}{h^k}\int_{\partial P_h}\omega .
\tag{1}
$$

If this limit exists and gives a $$k$$-form, Stokes' theorem follows by cutting $$M$$ into cells $$C_j$$ of size $$\varepsilon$$:

$$
\int_M d\omega\;\approx\;\sum_j\langle C_j,d\omega\rangle\;\approx\;\sum_j\langle\partial C_j,\omega\rangle\;=\;\langle\partial M,\omega\rangle .
$$

The last equality is exact for every $$\varepsilon$$: it is the linearity of $$\partial$$, since every interior face is shared by two cells with opposite orientations. The first $$\approx$$ is a Riemann sum. The second is the definition (1): each cell has an error of $$o(\varepsilon^k)$$ and there are $$O(\varepsilon^{-k})$$ cells, so the total error tends to zero (the errors are uniformly small when $$\omega$$ is $$C^1$$ and $$M$$ is compact).

<figure>
  <img src="{{ '/assets/img/posts/stokes-theorem/stokes-cells.png' | relative_url }}" alt="Left: one small cell with its counterclockwise boundary. Right: a 3×3 grid of cells; every interior edge carries two opposite arrows, and only the outer boundary remains." width="1672" height="790" loading="lazy">
  <figcaption><strong>Figure 2.</strong> Left: on one small cell \(C_j\), the boundary integral is approximately \(d\omega\) evaluated on the cell. Right: summing over cells, each interior edge is walked twice in opposite directions (grey arrows), and only \(\partial M\) remains.</figcaption>
</figure>

<figure class="mv-figure">
  <div class="mv" data-mv="stokes-cells"></div>
  <figcaption><strong>Experiment 1.</strong> A square cut into \(N\times N\) cells, each colored by the circulation around its boundary. For every \(N\), the cell circulations add up exactly to the circulation around the outer boundary. As \(N\) grows, each cell's circulation approaches "\(Q_x-P_y\) at its center times its area", and the gold sum approaches \(\iint d\omega\). Switch to the vortex field and look at the cell containing the origin.</figcaption>
</figure>

The cancellation is bookkeeping. The content of Stokes' theorem is that the transpose of $$\partial$$ exists as a form and can be computed from partial derivatives.

## Computing the transpose

Take $$\omega=P\,dx+Q\,dy$$ in the plane and a square of side $$\varepsilon$$ with lower-left corner $$(x,y)$$. Walk around it counterclockwise. Opposite sides are walked in opposite directions, so to first order each pair leaves a difference:

$$
\big[P(x,y)-P(x,y+\varepsilon)\big]\varepsilon+\big[Q(x+\varepsilon,y)-Q(x,y)\big]\varepsilon=\Big(\frac{\partial Q}{\partial x}-\frac{\partial P}{\partial y}\Big)\varepsilon^2+o(\varepsilon^2).
$$

<figure>
  <img src="{{ '/assets/img/posts/stokes-theorem/circulation-square.png' | relative_url }}" alt="A small square of side ε with the counterclockwise contribution of each side: bottom +P(x,y)ε, top −P(x,y+ε)ε, right +Q(x+ε,y)ε, left −Q(x,y)ε; below, their sum is approximately (∂Q/∂x − ∂P/∂y)ε²." width="1024" height="690" loading="lazy" style="max-width: min(100%, 30rem)">
  <figcaption><strong>Figure 3.</strong> Around a small square, opposite sides almost cancel. What remains is a difference across the square, which is a partial derivative times \(\varepsilon^2\).</figcaption>
</figure>

Hence $$d(P\,dx+Q\,dy)=(Q_x-P_y)\,dx\wedge dy$$. The general rule is

$$
d\big(f\,dx_{i_1}\wedge\cdots\wedge dx_{i_k}\big)=df\wedge dx_{i_1}\wedge\cdots\wedge dx_{i_k},\qquad df=\sum_i\frac{\partial f}{\partial x_i}\,dx_i ,
$$

which is the same picture in every dimension: opposite faces of a small box have opposite orientations, and their difference is a derivative in the direction across them.

A proof that does not lean on the picture takes one computation on the unit cube. Let $$\omega=f\,dx_2\wedge\cdots\wedge dx_k$$ on $$[0,1]^k$$, so $$d\omega=\partial_1f\,dx_1\wedge\cdots\wedge dx_k$$. By Fubini,

$$
\int_{[0,1]^k}d\omega=\int_{[0,1]^{k-1}}\Big(\int_0^1\partial_1f\,dx_1\Big)dx'=\int_{[0,1]^{k-1}}\big[f(1,x')-f(0,x')\big]\,dx' .
$$

On the boundary, the faces where some $$x_j$$ with $$j\ge2$$ is constant contribute nothing, because $$dx_j$$ vanishes on them. The faces $$x_1=1$$ and $$x_1=0$$ come with orientations $$+$$ and $$-$$ and give the same expression. The other terms of a general $$\omega$$ work the same way. So Stokes' theorem on a cube is the one-variable fundamental theorem of calculus in one direction, with Fubini in the others.

To move from cubes to a general $$M$$, map cubes onto pieces of $$M$$. A smooth map $$\Phi$$ commutes with taking boundaries, $$\Phi(\partial C)=\partial\,\Phi(C)$$, and transposing this gives $$\Phi^*d\omega=d\,\Phi^*\omega$$, so the theorem carries over to the images. A partition of unity glues the pieces, and the seams cancel as before. This needs some regularity (for example, $$M$$ compact with a piecewise smooth boundary); fractal boundaries are out of reach of this argument.

In the lowest degree, a 0-form is a function $$f$$, a 1-dimensional region is a path from $$A$$ to $$B$$, and its boundary is $$B-A$$. The theorem becomes $$\int_C\nabla f\cdot dr=f(B)-f(A)$$: each step contributes $$\Delta f$$, and the sum telescopes.

<figure class="mv-figure">
  <div class="mv" data-mv="line-integral"></div>
  <figcaption><strong>Experiment 2.</strong> Drag the endpoints and the two control points. The color along the curve is the sign of each step's contribution \(F\cdot\Delta r\) (rust positive, blue negative). In the gradient field, the faint lines are contours of \(f\), and only the endpoints matter. In the rotating field, moving the middle of the path changes the integral. "Reverse direction" flips the sign.</figcaption>
</figure>

## The view from three dimensions

Put the theorem into each dimension and degree, and the familiar list appears:

| Space | Degree of $$\omega$$ | $$M$$ and $$\partial M$$ | Formula | Name |
| --- | --- | --- | --- | --- |
| $$\mathbb R^1$$ | 0 | an interval and its endpoints | $$\int_a^b f'(x)\,dx=f(b)-f(a)$$ | Newton–Leibniz |
| $$\mathbb R^n$$ | 0 | a curve and its endpoints | $$\int_C\nabla f\cdot dr=f(B)-f(A)$$ | gradient theorem |
| $$\mathbb R^2$$ | 1 | a planar region and its boundary curve | $$\iint_D(Q_x-P_y)\,dx\,dy=\oint_{\partial D}P\,dx+Q\,dy$$ | Green |
| $$\mathbb R^3$$ | 1 | a surface and its boundary curve | $$\iint_S(\nabla\times F)\cdot dS=\oint_{\partial S}F\cdot dr$$ | Stokes |
| $$\mathbb R^3$$ | 2 | a solid and its boundary surface | $$\iiint_V\nabla\cdot F\,dV=\oint_{\partial V}F\cdot dS$$ | Gauss |

Why do they look like different theorems? In $$\mathbb R^3$$, forms of degree $$0,1,2,3$$ have $$1,3,3,1$$ components. A 1-form $$P\,dx+Q\,dy+R\,dz$$ can be written as a vector field $$F$$ (for work, $$F\cdot dr$$), and so can a 2-form $$P\,dy\wedge dz+Q\,dz\wedge dx+R\,dx\wedge dy$$ (for flux, $$F\cdot dS$$). Under this disguise, $$d$$ on degrees 0, 1, 2 is renamed grad, curl, and div. The disguise for 2-forms uses a metric and an orientation (the Hodge star), and it is only possible because $$\binom31=\binom32$$. This is why the curl is a "pseudovector": under a reflection it does not transform like a velocity, because turning a 2-form into a vector depends on the orientation, and a reflection reverses it.

<figure>
  <img src="{{ '/assets/img/posts/stokes-theorem/form-dimensions.png' | relative_url }}" alt="Two rows of boxes. Top row, R³: Ω⁰, Ω¹, Ω², Ω³ with 1, 3, 3, 1 components, and arrows d labelled grad, curl, div. Bottom row, R⁴: Ω⁰ through Ω⁴ with 1, 4, 6, 4, 1 components; below Ω² it says 6 = C(4,2)." width="1470" height="460" loading="lazy">
  <figcaption><strong>Figure 4.</strong> The numbers of components are binomial coefficients. In \(\mathbb R^3\), degrees 1 and 2 both have 3 components, so both can be written as vector fields, and \(d\) gets three names. In \(\mathbb R^4\), a 2-form has 6 components and is no longer a vector; \(d\) works as before.</figcaption>
</figure>

In $$\mathbb R^4$$ the counts are $$1,4,6,4,1$$, and the derivative of a 1-form has 6 components. Electromagnetism lives here. In spacetime, the potential $$A$$ is a 1-form and the field $$F=dA$$ is a 2-form, whose 6 components are the 3 of the electric field and the 3 of the magnetic field. The single equation $$dF=0$$ contains $$\nabla\cdot B=0$$ and Faraday's law; the other two Maxwell equations need the Hodge star and read $$d\star F=\star J$$, up to signs and units that depend on conventions.

## A boundary has no boundary

The boundary of a disk is a circle, which has no endpoints; the boundary of a ball is a sphere, which has no edge. In general $$\partial\partial M=0$$: on the boundary of a cube, each edge belongs to two faces and is counted with opposite orientations.

Transposing this gives $$dd\omega=0$$ with no computation: for every small cell $$C$$,

$$
\langle C,\ dd\omega\rangle=\langle\partial C,\ d\omega\rangle=\langle\partial\partial C,\ \omega\rangle=0 .
$$

In the language of $$\mathbb R^3$$, $$d^2=0$$ is the pair of identities

$$
\nabla\times(\nabla f)=0,\qquad \nabla\cdot(\nabla\times F)=0,
$$

which textbooks check with mixed partial derivatives ($$\partial_i\partial_j f$$ is symmetric in $$i,j$$, while $$dx_i\wedge dx_j$$ is antisymmetric). Seen through the pairing, both identities are the remark that a boundary has no boundary.

## Holes

The pairing gives two pairs of names. On the side of forms, $$\omega$$ is closed if $$d\omega=0$$ and exact if $$\omega=d\eta$$. On the side of regions, $$Z$$ is a cycle if $$\partial Z=0$$ and a boundary if $$Z=\partial N$$. Since $$d^2=0$$ and $$\partial^2=0$$, exact forms are closed and boundaries are cycles. The transpose relation then gives

$$
\langle Z,\ d\eta\rangle=\langle\partial Z,\ \eta\rangle=0,\qquad\langle\partial N,\ \omega\rangle=\langle N,\ d\omega\rangle=0
$$

for every cycle $$Z$$ and every closed $$\omega$$. So a closed form can have a nonzero integral only over a cycle that is not a boundary, which means a cycle that goes around a hole.

The standard example is

$$
\omega=\frac{-y\,dx+x\,dy}{x^2+y^2}\qquad\text{on}\ \mathbb R^2\setminus\{0\}.
$$

It is closed, and near any point it equals $$d\theta$$, where $$\theta$$ is the polar angle. But $$\theta$$ cannot be defined continuously on the whole punctured plane, and $$\oint\omega=2\pi$$ around the unit circle. The circle is a cycle; it bounds the unit disk, but the disk contains the origin, which is not in the domain of $$\omega$$. Within the punctured plane, it is not a boundary. A closed curve that does not go around the origin bounds a region inside the domain, and the integral is zero. A curve that goes around $$w$$ times gives $$2\pi w$$, and deforming it without crossing the origin changes nothing.

<figure class="mv-figure">
  <div class="mv" data-mv="winding"></div>
  <figcaption><strong>Experiment 3.</strong> The faint rays are level lines of \(\theta\). They all come out of the hole at the origin, which is why they do not fit together into one function. Drag the points of the closed curve: the integral changes only when the curve crosses the origin. "Walk around once" shows the accumulated angle.</figcaption>
</figure>

The vortex field in Experiment 1 is the same form. Its $$d\omega$$ is zero at every cell center, yet the outer circulation is $$2\pi$$, all of it coming from the one cell that contains the origin, where $$\omega$$ is not smooth.

One dimension up, on $$\mathbb R^3\setminus\{0\}$$, the 2-form

$$
\frac{x\,dy\wedge dz+y\,dz\wedge dx+z\,dx\wedge dy}{(x^2+y^2+z^2)^{3/2}}
$$

is closed, has flux $$4\pi$$ through any closed surface around the origin, and zero through any closed surface that does not enclose it. This is Gauss's law for a point charge.

De Rham's theorem says that nothing is lost in this picture: on a manifold, closed forms modulo exact forms are exactly the linear functionals on cycles modulo boundaries (with real coefficients). In this sense, the integrals of closed forms measure the holes of a space.

## Example: the sphere and the ball

In $$\mathbb R^n$$, take the $$(n-1)$$-form

$$
\sigma=\sum_{i=1}^n(-1)^{i-1}x_i\,dx_1\wedge\cdots\wedge\widehat{dx_i}\wedge\cdots\wedge dx_n ,
$$

where the hat means the factor is left out. A direct computation gives $$d\sigma=n\,dx_1\wedge\cdots\wedge dx_n$$. On the unit sphere, the position vector is the unit outward normal, and $$\sigma$$ is the area element. Applying the theorem to the unit ball,

$$
\lvert S^{n-1}\rvert=\int_{S^{n-1}}\sigma=\int_{B^n}d\sigma=n\,\lvert B^n\rvert .
$$

The area of the unit sphere is $$n$$ times the volume of the unit ball. What the two numbers are is a question about the Gamma function; see [the post on Euler integrals]({% post_url 2026-12-28-euler-integrals %}).

## References

- M. Spivak, *Calculus on Manifolds*, 1965. Chapter 4 proves Stokes' theorem from chains of cubes.
- J. H. Hubbard and B. B. Hubbard, *Vector Calculus, Linear Algebra, and Differential Forms: A Unified Approach*. Defines $$d$$ through small parallelepipeds, as in (1).
- V. I. Arnold, *Mathematical Methods of Classical Mechanics*, Chapter 7, for the geometric picture of differential forms.
- R. Bott and L. W. Tu, *Differential Forms in Algebraic Topology*, Chapter 1, for de Rham cohomology.

<script defer src="{{ '/assets/js/mathviz/core.js' | relative_url }}"></script>
<script defer src="{{ '/assets/js/mathviz/stokes.js' | relative_url }}"></script>
