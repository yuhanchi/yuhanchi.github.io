---
title: "d Is the Transpose of ∂: Second-Kind Integrals and Stokes' Theorem"
date: "2026-12-28"
description: "Green, Gauss, and Stokes all relate an integral over a boundary to one over the interior. Cutting a region into pieces explains the cancellation along the cuts. Where do the partial derivatives and their signs come from?"
category: "tech"
tags: ["mathematics", "analysis", "differential-forms"]
math: true
preview_image: "/assets/img/posts/stokes-theorem/stokes-cells.png"
preview_alt: "Left: one small cell with its counterclockwise boundary. Right: a 3×3 grid of cells; every interior edge carries two opposite arrows, and only the outer boundary remains."
---

<link rel="stylesheet" href="{{ '/assets/css/mathviz.css' | relative_url }}">

Give me a square and I'll walk around its four edges. Give me a rule for measuring a walk and I can now use it to measure a square. Which way did the map go?

## The arrow that goes backwards

Start with a real vector space $$V$$. Its dual space $$V^*$$ consists of all linear maps from $$V$$ to $$\mathbb R$$. For example, $$dx$$ takes a step $$(a,b)$$ and returns $$a$$. It measures how far east I went, counting west as negative.

Now suppose $$A:V\to W$$ is linear and $$\ell\in W^*$$. How can I use $$\ell$$ to measure a vector $$v\in V$$? Send it through $$A$$ first.

$$
\begin{array}{ccc}
V & \overset{A}{\longrightarrow} & W \\
v & \longmapsto & Av \\[4pt]
A^*\ell & \longleftarrow & \ell \\
V^* & \underset{A^*}{\longleftarrow} & W^*
\end{array}
$$

$$
(A^*\ell)(v)=\ell(Av).
$$

The vector goes to the right. The measuring rule comes back to the left. This map on the rules is the **transpose** $$A^*$$.

Now read the same picture with $$A=\partial$$. Across the top, take the boundary of an oriented square $$C$$. Across the bottom, start on the right with the rule $$I_\omega$$ that integrates $$\omega$$ along a path.

$$
\begin{array}{ccc}
C & \overset{\partial}{\longrightarrow} & \partial C \\[5pt]
I_{d\omega} & \underset{\partial^*}{\longleftarrow} & I_\omega
\end{array}
$$

$$
\int_C d\omega=\int_{\partial C}\omega .
$$

Try $$\omega=x\,dy$$ on the unit square $$[0,1]^2$$, walking counterclockwise. The horizontal edges contribute nothing because $$y$$ stays fixed. On the left $$x=0$$. Only the right edge counts, and we walk up it, so we get $$1$$. We just measured the area by walking around the edge.

The surprising part of Stokes' theorem is the bottom left corner. The transpose automatically gives us a rule for scoring a surface. Why can we compute that score by integrating something defined **at each point** of the surface? And how do we find it?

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

The bottom row of the diagram works in any dimension. Write

$$
I_\omega(M)=\langle M,\omega\rangle=\int_M\omega .
$$

This is linear in $$\omega$$. It is also linear in $$M$$ once we allow formal sums: $$-M$$ is $$M$$ with the opposite orientation, and $$M_1+M_2$$ is the two regions taken together. Regions on one side and forms on the other are like column vectors and row vectors, and integration is the product between them.

On the side of regions there is the boundary operator $$\partial$$, which takes a $$k$$-dimensional region to a $$(k-1)$$-dimensional one. Its orientation follows one rule, outward normal first: $$(v_1,\dots,v_{k-1})$$ is positively oriented on $$\partial M$$ when $$(\mathbf n_{\text{out}},v_1,\dots,v_{k-1})$$ is positively oriented on $$M$$. In the plane this is "walk with the region on your left"; on a surface it is the right-hand rule; for a solid it is the outward normal.

$$\partial$$ is linear, and the familiar cancellation is just this linearity. Cut $$M$$ into $$M_1$$ and $$M_2$$. The cut appears in $$\partial M_1$$ and in $$\partial M_2$$ with opposite orientations, so

$$
\partial M_1+\partial M_2=\partial M .
$$

Fix $$\omega$$. Taking the boundary of $$C$$ and integrating $$\omega$$ over it gives a linear functional of $$C$$. This is the transpose of $$\partial$$ acting on the integration functional of $$\omega$$. Can we represent the result by integrating a single form $$d\omega$$ over the cells themselves? We want

$$
\langle C,\ d\omega\rangle=\langle\partial C,\ \omega\rangle
$$

for every small cell $$C$$. More precisely, for a $$(k-1)$$-form $$\omega$$, let $$P_h$$ be the small parallelepiped at $$p$$ spanned by $$hv_1,\dots,hv_k$$, and set

$$
d\omega_p(v_1,\dots,v_k)=\lim_{h\to0}\frac{1}{h^k}\int_{\partial P_h}\omega .
\tag{1}
$$

For a smooth form on a compact region, suppose the approximation in (1) has error $$o(1)$$ uniformly over the cells. Cutting $$M$$ into cells $$C_j$$ of size $$\varepsilon$$ then gives the idea of the proof:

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

The cancellation is bookkeeping. What needs proving is that the limit in (1) gives a form, that we can compute it from partial derivatives, and that the local errors still vanish when we add them up.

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

Where did the minus sign on $$P_y$$ go? The direction across the square comes first in $$df\wedge dx$$. For the horizontal edges this gives $$P_y\,dy\wedge dx$$. To read it in the order $$(x,y)$$ we swap once. That swap is the backward walk along the top edge in Figure 3.

Now stand the square up in the $$yz$$-plane, with its normal pointing along $$+x$$. The two terms along $$dy\wedge dz$$ in $$d(P\,dx+Q\,dy+R\,dz)$$ are

$$
R_y\,dy\wedge dz+Q_z\,dz\wedge dy=(R_y-Q_z)\,dy\wedge dz .
$$

There is the first component of curl. Cycle $$x,y,z$$ for the other two. In any dimension each swap costs a minus sign, and a repeated direction gives zero.

A proof that does not lean on the picture takes one computation on the unit cube. Let $$\omega=f\,dx_2\wedge\cdots\wedge dx_k$$ on $$[0,1]^k$$, so $$d\omega=\partial_1f\,dx_1\wedge\cdots\wedge dx_k$$. By Fubini,

$$
\int_{[0,1]^k}d\omega=\int_{[0,1]^{k-1}}\Big(\int_0^1\partial_1f\,dx_1\Big)dx'=\int_{[0,1]^{k-1}}\big[f(1,x')-f(0,x')\big]\,dx' .
$$

On the boundary, the faces where some $$x_j$$ with $$j\ge2$$ is constant contribute nothing, because $$dx_j$$ vanishes on them. The faces $$x_1=1$$ and $$x_1=0$$ come with orientations $$+$$ and $$-$$ and give the same expression. The other terms of a general $$\omega$$ work the same way. So Stokes' theorem on a cube is the one-variable fundamental theorem of calculus in one direction, with Fubini in the others.

Draw a square grid on a sheet and roll it into a cylinder. The left and right edges now trace the same seam in opposite directions. To take the boundary of a parametrized patch, follow the original edges with their arrows and count every traversal. This is what $$\partial(\Phi_\# C)=\Phi_\#(\partial C)$$ means for chains, even when the map covers a patch twice.

We can also do the whole calculation on the flat sheet. For a 1-form, the pullback $$\Phi^*\omega$$ assigns to a step $$v$$ on the sheet the value $$\omega_{\Phi(u)}(D\Phi_u v)$$ of the corresponding step on the cylinder. Write $$\Phi=(X,Y,Z)$$. For one term $$f\,dx$$, the chain rule gives

$$
d\big((f\circ\Phi)\,dX\big)
=d(f\circ\Phi)\wedge dX
=\Phi^*(df\wedge dx).
$$

The mixed partials of $$X$$ cancel in $$d(dX)$$. The same happens for every coordinate factor in higher degrees, giving $$d\Phi^*\omega=\Phi^*d\omega$$. So the cube formula on the sheet reads

$$
\int_{\Phi_\# C}d\omega
=\int_C d(\Phi^*\omega)
=\int_{\partial C}\Phi^*\omega
=\int_{\Phi_\#(\partial C)}\omega .
$$

On a compact oriented manifold with smooth boundary, a partition of unity lets us work in one chart at a time.

Bend the unit square into an arch. Take $$\Phi(u,v)=(u,v,4au(1-u))$$ and $$\omega=(x+z)\,dy$$. The top and bottom edges bend, but $$dy=0$$ along both. The left and right edges stay put, so a counterclockwise trip around the square still gives 1. What happens inside?

$$
\Phi^*\omega=(u+4au(1-u))\,dv,\qquad
d(\Phi^*\omega)=[1+4a(1-2u)]\,du\wedge dv .
$$

<figure class="mv-figure">
  <div class="mv" data-mv="bent-square"></div>
  <figcaption><strong>Bend the square.</strong> Matching cells have the same color in both views. Rust is positive, blue negative, and darker cells contribute more in absolute value. The readout gives the integrals on either side of the dashed gold line. Start at zero height and move slowly past 0.25. Where does the blue first appear?</figcaption>
</figure>

Why does the right side turn blue? As we walk along $$u$$, $$x$$ keeps increasing. Once the descent is steep enough, $$z$$ falls faster than $$x$$ rises, so $$x+z$$ starts decreasing. The two halves integrate to $$1/2+a$$ and $$1/2-a$$. The extra $$a$$ is exactly what lifting the middle edge adds to the integral as we walk up it. For the right half we walk down that very same edge.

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

### Two integrals from the same picture of arrows

Back in the plane, draw an arrow $$F=(P,Q)$$ at each point. Take a step $$(dx,dy)$$ counterclockwise along a simple closed curve. How much does the field go along with me? Dot the arrow with my step. How much fluid crosses the step going out? Turn the step clockwise through a right angle to get $$(dy,-dx)$$ and dot the arrow with that. So

$$
\begin{aligned}
\alpha &= P\,dx+Q\,dy, & d\alpha &=(Q_x-P_y)\,dx\wedge dy,\\
\beta &= P\,dy-Q\,dx, & d\beta &=(P_x+Q_y)\,dx\wedge dy.
\end{aligned}
$$

Take $$F=(-y,x)$$. On the unit circle centered at the origin every arrow goes my way. The circulation is $$2\pi$$ and not a drop crosses the circle. Now slide the circle off center. The arrows are no longer tangent everywhere, yet both answers stay the same. Indeed $$d\alpha$$ is twice the area form everywhere, and $$\beta=-d((x^2+y^2)/2)$$. Water can now get in and out, but the net flux is still zero.

This also locates the ruler. Turning an arrow into a work form uses an inner product. Turning it into a flux form uses a choice of oriented area form. Once we have the form, we can integrate it along a curve without choosing a ruler again.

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
