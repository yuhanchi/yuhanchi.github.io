---
title: "The Essence of Second-Kind Integrals and Stokes' Theorem"
date: "2026-12-28"
description: "Line and surface integrals of the second kind measure oriented pieces: they need an orientation, not lengths or areas. Differential forms turn this into algebra, and d is the density of the integral around the boundary of a tiny cell. Newton–Leibniz, Green, Stokes, and Gauss then say one thing: cut the region into cells, and the interior boundaries cancel in pairs. The post ends with d² = 0, closed forms that are not exact, and higher dimensions."
category: "tech"
tags: ["mathematics", "analysis", "differential-forms"]
math: true
preview_image: "/assets/img/posts/stokes-theorem/stokes-cells.png"
preview_alt: "Left: one small cell with its counterclockwise boundary. Right: a 3×3 grid of cells; every interior edge carries two opposite arrows, and only the outer boundary remains."
---

<link rel="stylesheet" href="{{ '/assets/css/mathviz.css' | relative_url }}">

In a mathematical analysis course, line integrals of the second kind, surface integrals of the second kind, and the formulas of Green, Gauss, and Stokes usually take up several separate sections. Each has its own notation, its own orientation convention, and its own table of "when to take the plus sign". After the course, you can remember the formulas, but it is harder to say why they hold, or why they look so alike.

This post tries to make one point clear: they are all the same theorem,

$$
\int_{\partial M}\omega=\int_M d\omega ,
$$

and the idea behind it is quite plain. **Cut the region into many small cells and add up the integrals around the boundaries of the cells. Every interior edge (or face) is traversed by its two neighboring cells once each, in opposite directions, so these contributions cancel in pairs and only the outer boundary is left.** As for $$d$$, it is "the integral around the boundary of a small cell, divided by the size of the cell". The rest of the post makes these two sentences precise.

<figure>
  <img src="{{ '/assets/img/posts/stokes-theorem/stokes-cells.png' | relative_url }}" alt="Left: one small cell with its counterclockwise boundary. Right: a 3×3 grid of cells; every interior edge carries two opposite arrows, and only the outer boundary remains." width="1672" height="790" loading="lazy">
  <figcaption><strong>Figure 1.</strong> The whole post in one picture. Left: the integral around the boundary of a small cell \(C_j\) is approximately the value of \(d\omega\) on that cell (Section 3). Right: after cutting the region \(M\) into cells, each interior edge is traversed by two neighboring cells in opposite directions (the grey arrows cancel in pairs), leaving only the outer boundary \(\partial M\) (Section 4).</figcaption>
</figure>

Here is the plan. Section 1 shows that a second-kind integral measures "oriented pieces": it needs an orientation, not lengths or areas. Section 2 turns "take an oriented piece, return a number" into algebra; this is what a differential form is, and the wedge product is signed area. Section 3 shows that $$d$$ is the density of the integral around the boundary of a small cell. Section 4 proves Stokes' theorem by cutting the region into cells and shows that the Newton–Leibniz, Green, Stokes, and Gauss formulas are this theorem in different dimensions. Section 5 is about $$d^2=0$$ and "a boundary has no boundary". Section 6 is about closed forms that are not exact: integrals can see holes in a region. Section 7 goes to higher dimensions, where the curl in three-dimensional space turns out to be a coincidence.

There are four small interactive experiments along the way; every number in them is computed live in your browser.

### Notation

| Symbol | Meaning |
| --- | --- |
| $$n,\ k$$ | Dimension of the ambient space $$\mathbb R^n$$; degree of a differential form, which is also the dimension of the region it is integrated over. |
| $$M,\ \partial M$$ | An oriented $$k$$-dimensional region (curve, surface, solid, ...) and its boundary with the induced orientation. |
| $$F=(P,Q,R)$$ | A vector field; in the plane, only $$(P,Q)$$. |
| $$\omega,\ \eta$$ | Differential forms. At each point, a $$k$$-form takes $$k$$ vectors and returns a number. |
| $$dx,\ dy,\ dz$$ | Coordinate 1-forms: $$dx(v)=v_1$$ picks out the $$x$$-component of $$v$$. |
| $$\wedge$$ | Wedge product, e.g. $$dx\wedge dy\,(u,v)=u_1v_2-u_2v_1$$. |
| $$d,\ \partial$$ | Exterior derivative ($$k$$-forms $$\to$$ $$(k+1)$$-forms); boundary ($$k$$-dimensional regions $$\to$$ $$(k-1)$$-dimensional regions). |
| $$C_j,\ \varepsilon$$ | The $$j$$-th small cell; the side length of a cell. |
| $$T,\ \mathbf n,\ ds,\ dS$$ | Unit tangent, unit normal, arc-length element, area element (the metric notions used by first-kind integrals). |
| $$\Phi^*\omega$$ | Pullback of $$\omega$$ along a map $$\Phi$$, i.e. the form after a change of variables. |

## 1. What a second-kind integral measures

Start with a line integral of the first kind, $$\int_C f\,ds$$: cut the curve into short pieces, multiply the length of each piece by the density $$f$$ there, and add up. It does not care about direction: going from $$A$$ to $$B$$ gives the same number as going from $$B$$ to $$A$$. But it does need "length", that is, it needs a ruler.

A line integral of the second kind, $$\int_C P\,dx+Q\,dy+R\,dz$$, is a different thing. Cut the curve into short pieces; each piece is a small oriented displacement $$\Delta r=(\Delta x,\Delta y,\Delta z)$$. On each piece the field "takes in" this displacement and returns a number $$P\Delta x+Q\Delta y+R\Delta z$$, and we add these numbers up. Physically, this is the work done by a force along the path. Walk the other way and every $$\Delta r$$ changes sign, so the whole integral changes sign.

The key point is that $$P\Delta x+Q\Delta y+R\Delta z$$ is a **linear function** of $$\Delta r$$. What a second-kind integral integrates is not "a function times a length" but "a linear function that turns a small displacement into a number".

The difference becomes even clearer under a change of variables. Parametrize the curve by $$r(t)$$, $$t\in[a,b]$$:

$$
\int_C f\,ds=\int_a^b f(r(t))\,\lvert r'(t)\rvert\,dt,
\qquad
\int_C F\cdot dr=\int_a^b F(r(t))\cdot r'(t)\,dt .
\tag{1}
$$

The left formula takes an absolute value, $$\lvert r'(t)\rvert$$ (a length), and reversing the parameter does not change the result. The right formula has no absolute value: $$r'(t)$$ carries its own direction, and reversing the parameter flips the sign.

The same holds on surfaces. Textbooks often write a surface integral of the second kind as $$\iint_S F\cdot \mathbf n\,dS$$: first find the unit normal, then multiply by the area element. But if the surface is parametrized as $$r(u,v)$$, then

$$
\mathbf n=\frac{r_u\times r_v}{\lvert r_u\times r_v\rvert},\qquad dS=\lvert r_u\times r_v\rvert\,du\,dv,
$$

and when the two are multiplied, the lengths cancel exactly:

$$
F\cdot \mathbf n\,dS=F\cdot(r_u\times r_v)\,du\,dv=\det\,[F,\ r_u,\ r_v]\,du\,dv .
\tag{2}
$$

So a surface integral of the second kind needs neither a unit normal nor an area. It only needs the small parallelogram spanned by $$r_u$$ and $$r_v$$, together with the order of its two sides (its orientation). The unit normal and $$dS$$ are a detour: a metric is brought in and then cancelled out.

This is the first main point: **a first-kind integral measures "size": it needs a metric and ignores direction. A second-kind integral measures "oriented pieces": it needs no metric, and reversing the direction flips the sign.** Under a change of variables, the first is multiplied by the absolute value of the Jacobian determinant, the second by the determinant itself.

<figure class="mv-figure">
  <div class="mv" data-mv="line-integral"></div>
  <figcaption><strong>Experiment 1.</strong> Drag the two endpoints and the two control points of the curve. The color along the curve shows the sign of each piece's contribution \(F\cdot\Delta r\) (rust for positive, blue for negative). In the gradient field, the faint lines are contour lines of the potential \(f\), and the integral depends only on the endpoints. In the rotating field, moving only the path, with the endpoints fixed, changes the integral. "Reverse direction" flips the sign.</figcaption>
</figure>

Why does a gradient field only see the endpoints? If $$F=\nabla f$$, then each piece contributes $$F\cdot\Delta r\approx\Delta f$$, the increase of $$f$$ along that piece. When these are added up, the terms cancel one after another (a telescoping sum), leaving $$f(B)-f(A)$$. This is the first time in the post that "the middle terms cancel in pairs and only the boundary is left" appears; it will appear again and again.

In pictures, $$df$$ is the stack of contour lines of $$f$$: each time the curve crosses a contour line, the integral goes up (or down) by a fixed amount. A general 1-form $$P\,dx+Q\,dy$$ can still be drawn near each point as a stack of short parallel lines (denser where its value is larger), but these local stacks need not fit together into the contour lines of a single function. Whether they do is exactly the question that $$d$$ answers in Section 3.

## 2. Differential forms: the algebra of oriented pieces

**1-forms.** $$dx$$ is a machine: it takes a vector $$v$$ and returns its $$x$$-component $$v_1$$. So at each point $$p$$, $$P\,dx+Q\,dy+R\,dz$$ is the linear function $$v\mapsto P(p)v_1+Q(p)v_2+R(p)v_3$$. Its integral along a curve is defined by cutting the curve into small displacements $$\Delta r_i$$, summing $$\sum_i\omega_{p_i}(\Delta r_i)$$, and taking the limit. This is exactly the line integral of the second kind; the notation $$\int P\,dx+Q\,dy+R\,dz$$ has been saying this all along.

**2-forms.** A surface is cut into small parallelograms, each spanned by two oriented sides $$u,v$$. We want a machine $$\omega_p(u,v)$$ that returns "the amount passing through this piece". We ask for only two things:

1. It is linear in $$u$$ and in $$v$$ separately (double a side and the flux doubles; adjacent pieces can be glued together).
2. $$\omega(v,v)=0$$: a parallelogram whose two sides are parallel is flat, has no area, and so carries no flux.

From these two requirements,

$$
0=\omega(u+v,u+v)=\omega(u,u)+\omega(u,v)+\omega(v,u)+\omega(v,v)=\omega(u,v)+\omega(v,u),
$$

so $$\omega(u,v)=-\omega(v,u)$$. Antisymmetry is not a convention someone chose; it is forced by "flat pieces give zero". Swapping the order of the two sides means reversing the orientation of the piece.

In the plane, such a machine is determined by its value on $$(e_1,e_2)$$, so any two of them differ only by a constant factor. The standard one is

$$
dx\wedge dy\,(u,v)=\det\begin{pmatrix}u_1&v_1\\u_2&v_2\end{pmatrix}=u_1v_2-u_2v_1 ,
\tag{3}
$$

the **signed area** of the parallelogram spanned by $$u$$ and $$v$$: positive if turning counterclockwise from $$u$$ reaches $$v$$, negative if the turn is clockwise.

<figure class="mv-figure">
  <div class="mv" data-mv="wedge"></div>
  <figcaption><strong>Experiment 2.</strong> Drag the tips of \(u\) and \(v\). The readout is \(dx\wedge dy\,(u,v)\): positive (rust) when \(v\) is counterclockwise from \(u\), negative (blue) when it is clockwise, and zero when they are parallel. Swapping \(u\) and \(v\) reverses the orientation of the piece.</figcaption>
</figure>

In three-dimensional space, a small parallelogram can be projected onto the three coordinate planes. The signed areas of its shadows on the $$yz$$-, $$zx$$-, and $$xy$$-planes are

$$
dy\wedge dz\,(u,v),\qquad dz\wedge dx\,(u,v),\qquad dx\wedge dy\,(u,v),
$$

which are exactly the three components of the cross product $$u\times v$$. Hence

$$
\big(P\,dy\wedge dz+Q\,dz\wedge dx+R\,dx\wedge dy\big)(u,v)=F\cdot(u\times v)=\det\,[F,u,v],
\tag{4}
$$

in agreement with (2). This is the integrand of the second-kind surface integral $$\iint P\,dy\,dz+Q\,dz\,dx+R\,dx\,dy$$.

<figure>
  <img src="{{ '/assets/img/posts/stokes-theorem/two-form-shadows.png' | relative_url }}" alt="A small blue parallelogram spanned by u and v in three-dimensional space, with its three shadows on the xy-, yz-, and zx-planes, labelled dx∧dy, dy∧dz, and dz∧dx." width="1218" height="1218" loading="lazy" style="max-width: min(100%, 28rem)">
  <figcaption><strong>Figure 2.</strong> An oriented small parallelogram \((u,v)\) and its shadows on the three coordinate planes. The 2-form \(P\,dy\wedge dz+Q\,dz\wedge dx+R\,dx\wedge dy\) adds up the signed areas of the three shadows with weights \((P,Q,R)\); these three signed areas are exactly the components of \(u\times v\).</figcaption>
</figure>

This also clears up a common confusion. In a second-kind surface integral, textbooks write $$dy\,dz$$ and then add a note that "here $$dy\,dz$$ and $$dz\,dy$$ differ by a sign", while the $$dx\,dy$$ in a double integral $$\iint f\,dx\,dy$$ can be swapped freely. The reason is that the two are not the same object at all: the first is the wedge product $$dy\wedge dz$$, which carries a sign; the second is unsigned area, $$\lvert dx\wedge dy\rvert$$.

**A general $$k$$-form** takes $$k$$ vectors at each point, is linear in each of them, and vanishes whenever two of the vectors are equal (so swapping any two of them flips the sign). In $$\mathbb R^n$$, the basic $$k$$-forms are $$dx_{i_1}\wedge\cdots\wedge dx_{i_k}$$ with $$i_1<\cdots<i_k$$. Its value on $$(v_1,\dots,v_k)$$ is the signed volume of the projection of these $$k$$ vectors onto the $$k$$-dimensional coordinate plane of the coordinates $$i_1,\dots,i_k$$, which is the corresponding $$k\times k$$ minor. There are $$\binom nk$$ such basic forms, and a general $$k$$-form is a linear combination of them with functions as coefficients.

**Why changes of variables come out right automatically.** Let $$\Phi:U\to M$$ be an orientation-preserving parametrization of a $$k$$-dimensional region $$M$$, with $$u=(u_1,\dots,u_k)\in U$$. Then

$$
\int_M\omega=\int_U\Phi^*\omega=\int_U \omega_{\Phi(u)}\Big(\frac{\partial\Phi}{\partial u_1},\dots,\frac{\partial\Phi}{\partial u_k}\Big)\,du_1\cdots du_k .
\tag{5}
$$

The form takes exactly the $$k$$ tangent vectors along the parameter directions, so the determinant appears by itself, sign included. In particular, when $$k=n$$,

$$
\Phi^*(dx_1\wedge\cdots\wedge dx_n)=\det D\Phi\;du_1\wedge\cdots\wedge du_n .
$$

So a second-kind integral needs no separate rule like "multiply by the absolute value of the Jacobian": the form itself knows how it changes under a change of variables.

## 3. d: the density of the integral around a small cell

Now the core of the matter. Take a 1-form $$\omega=P\,dx+Q\,dy$$ in the plane and a small square $$S_\varepsilon$$ of side $$\varepsilon$$ with lower-left corner $$(x,y)$$, and walk once around its boundary counterclockwise. To first order, the four sides contribute:

- bottom (rightward): $$+P(x,y)\,\varepsilon$$; top (leftward): $$-P(x,y+\varepsilon)\,\varepsilon$$;
- right (upward): $$+Q(x+\varepsilon,y)\,\varepsilon$$; left (downward): $$-Q(x,y)\,\varepsilon$$.

Opposite sides are traversed in opposite directions, so what is left are **differences**: top minus bottom gives $$-\partial_yP\,\varepsilon^2$$, and right minus left gives $$\partial_xQ\,\varepsilon^2$$. Altogether (for $$C^1$$ functions $$P,Q$$ this follows rigorously from Taylor's theorem):

$$
\oint_{\partial S_\varepsilon}P\,dx+Q\,dy=\Big(\frac{\partial Q}{\partial x}-\frac{\partial P}{\partial y}\Big)\varepsilon^2+o(\varepsilon^2).
\tag{6}
$$

<figure>
  <img src="{{ '/assets/img/posts/stokes-theorem/circulation-square.png' | relative_url }}" alt="A small square of side ε with the counterclockwise contribution of each side: bottom +P(x,y)ε, top −P(x,y+ε)ε, right +Q(x+ε,y)ε, left −Q(x,y)ε; below, their sum is approximately (∂Q/∂x − ∂P/∂y)ε²." width="1024" height="690" loading="lazy" style="max-width: min(100%, 30rem)">
  <figcaption><strong>Figure 3.</strong> Going once counterclockwise around a small square. Opposite sides run in opposite directions and almost cancel; what remains is proportional to partial derivatives, which gives (6).</figcaption>
</figure>

So we **define** $$d\omega$$ to be the 2-form whose value on a small square is the leading part of the integral of $$\omega$$ around the boundary of that square:

$$
d(P\,dx+Q\,dy)=\Big(\frac{\partial Q}{\partial x}-\frac{\partial P}{\partial y}\Big)\,dx\wedge dy .
\tag{7}
$$

The same works in general. For a $$C^1$$ $$k$$-form $$\omega$$, one can prove that

$$
d\omega_p(v_0,\dots,v_k)=\lim_{h\to0}\frac{1}{h^{k+1}}\int_{\partial P_h}\omega ,
\tag{8}
$$

where $$P_h$$ is the small parallelepiped with a vertex at $$p$$ spanned by $$hv_0,\dots,hv_k$$, and its boundary carries the induced orientation. In other words, **$$d\omega$$ is the local density of "the integral of $$\omega$$ around the boundary of a small piece".** The textbook rule

$$
d\Big(\sum_I f_I\,dx_I\Big)=\sum_I df_I\wedge dx_I,\qquad df=\sum_i\frac{\partial f}{\partial x_i}\,dx_i
$$

is just a compact algebraic way of writing "opposite faces have opposite orientations, and their difference gives partial derivatives". For example, $$d(P\,dx)=dP\wedge dx=(P_x\,dx+P_y\,dy)\wedge dx=-P_y\,dx\wedge dy$$, in agreement with (7).

Here is what this says in each degree:

- **0-forms** (functions $$f$$): a short oriented segment from $$p$$ to $$p+\varepsilon v$$ has as its "boundary" the endpoint minus the starting point. The "integral" of $$f$$ over this boundary is $$f(p+\varepsilon v)-f(p)\approx df(\varepsilon v)$$. This is the derivative; here $$d$$ is the gradient.
- **1-forms**: circulation around a small square. In $$\mathbb R^3$$, doing this once in each coordinate plane gives
  $$d(P\,dx+Q\,dy+R\,dz)=(R_y-Q_z)\,dy\wedge dz+(P_z-R_x)\,dz\wedge dx+(Q_x-P_y)\,dx\wedge dy$$, whose three coefficients are exactly the components of $$\nabla\times F$$. The curl is the density of circulation in the three coordinate planes.
- **2-forms**: outward flux through the surface of a small cube. Opposite faces have opposite outward normals, so again what is left are differences:
  $$d(P\,dy\wedge dz+Q\,dz\wedge dx+R\,dx\wedge dy)=(P_x+Q_y+R_z)\,dx\wedge dy\wedge dz$$. The divergence is the density of outward flux.

Gradient, curl, and divergence are the same $$d$$ acting on forms of different degrees.

## 4. Stokes' theorem: cut into cells, interior edges cancel

With this meaning of $$d$$, the theorem is almost self-evident. Cut the $$k$$-dimensional region $$M$$ into many small cells $$C_j$$:

$$
\int_M d\omega\;\approx\;\sum_j d\omega(C_j)\;\approx\;\sum_j\int_{\partial C_j}\omega\;=\;\int_{\partial M}\omega .
\tag{9}
$$

The first $$\approx$$ is a Riemann sum. The second $$\approx$$ is the definition (8) of $$d$$: each cell has an error of $$o(\varepsilon^k)$$ and there are $$O(\varepsilon^{-k})$$ cells, so the total error goes to zero. (Strictly speaking, the error has to be uniformly small over all cells; this holds when $$\omega$$ is $$C^1$$ and $$M$$ is compact.) The last equality is **exact**: every interior face is shared by exactly two neighboring cells, which induce opposite orientations on it, so its integrals cancel. Only the faces lying on $$\partial M$$ survive, and their orientations fit together into the orientation of $$\partial M$$. As $$\varepsilon\to0$$, both $$\approx$$ become equalities.

<figure class="mv-figure">
  <div class="mv" data-mv="stokes-cells"></div>
  <figcaption><strong>Experiment 3.</strong> A square region is cut into \(N\times N\) small cells, each colored by the circulation \(\oint_{\partial C_j}\omega\) around its boundary. Whatever \(N\) is, the sum of all cell circulations equals the circulation around the outer boundary exactly. As \(N\) grows, each cell's circulation gets closer to "\(Q_x-P_y\) at its center times its area", so the gold sum approaches \(\iint d\omega\). Switch to the vortex field and look at the cell that contains the origin.</figcaption>
</figure>

For a rigorous proof that does not rely on the picture of cells, one computation on the unit cube is enough. Take $$[0,1]^k$$ and the $$(k-1)$$-form $$\omega=f\,dx_2\wedge\cdots\wedge dx_k$$, so $$d\omega=\partial_1f\,dx_1\wedge\cdots\wedge dx_k$$. By Fubini's theorem and the one-variable Newton–Leibniz formula,

$$
\int_{[0,1]^k}d\omega=\int_{[0,1]^{k-1}}\Big(\int_0^1\partial_1f\,dx_1\Big)dx_2\cdots dx_k=\int_{[0,1]^{k-1}}\big[f(1,x')-f(0,x')\big]\,dx' .
$$

On the other side, on the faces where some $$x_j$$ with $$j\ge2$$ is constant, $$dx_j=0$$ and the integral of $$\omega$$ vanishes. Only the faces $$x_1=1$$ and $$x_1=0$$ remain, with induced orientations $$+$$ and $$-$$, and they give exactly the same expression. The other components work the same way. So **Stokes' theorem on a cube is the Newton–Leibniz formula in one variable, followed by Fubini in the remaining variables.** For a general $$M$$, since $$d$$ commutes with pullback ($$\Phi^*d\omega=d\,\Phi^*\omega$$), the theorem carries over from the cube to its smooth images, and a partition of unity glues these pieces together; the interior boundaries along the seams again cancel in pairs. This requires regularity conditions such as $$M$$ being compact with piecewise smooth boundary; the picture of cells alone cannot handle boundaries as rough as fractals.

The **induced orientation** follows a single rule: **outward normal first**. A list of tangent vectors $$(v_1,\dots,v_{k-1})$$ to $$\partial M$$ is positively oriented if and only if $$(\mathbf n_{\text{out}},v_1,\dots,v_{k-1})$$ is positively oriented for $$M$$. For a planar region, this is "walk along the boundary with the region on your left"; for a surface, it is the right-hand rule; for a solid, it is "take the outward normal". Three conventions that look different are one rule.

Putting the theorem in different dimensions gives the familiar table:

| Space | Degree | $$M$$ and $$\partial M$$ | Formula | Name |
| --- | --- | --- | --- | --- |
| $$\mathbb R^1$$ | 0 | an interval and its two endpoints | $$\int_a^b f'(x)\,dx=f(b)-f(a)$$ | Newton–Leibniz |
| $$\mathbb R^n$$ | 0 | a curve and its two endpoints | $$\int_C\nabla f\cdot dr=f(B)-f(A)$$ | gradient theorem |
| $$\mathbb R^2$$ | 1 | a planar region and its boundary curve | $$\iint_D(Q_x-P_y)\,dx\,dy=\oint_{\partial D}P\,dx+Q\,dy$$ | Green |
| $$\mathbb R^3$$ | 1 | a surface and its boundary curve | $$\iint_S(\nabla\times F)\cdot dS=\oint_{\partial S}F\cdot dr$$ | Stokes |
| $$\mathbb R^3$$ | 2 | a solid and its closed boundary surface | $$\iiint_V\nabla\cdot F\,dV=\oint_{\partial V}F\cdot dS$$ | Gauss |

## 5. d² = 0: a boundary has no boundary

The boundary of a disk is a circle, and a circle has no endpoints; the boundary of a ball is a sphere, and a sphere has no edge. In general,

$$
\partial\partial M=\varnothing .
$$

In terms of cells: on the boundary of a cell, each "edge of an edge" (for example, each edge of each face of a cube) is counted by two neighboring faces in opposite directions, and so cancels.

The matching fact on the side of forms is $$d\,d\omega=0$$. Directly,

$$
d(df)=\sum_{i,j}\frac{\partial^2 f}{\partial x_j\partial x_i}\,dx_j\wedge dx_i=0,
$$

because the mixed partial derivatives are symmetric in $$i,j$$ while $$dx_j\wedge dx_i$$ is antisymmetric. (This needs $$f$$ to be $$C^2$$; general forms work the same way.)

These are really one fact, and Stokes' theorem connects them: for any small region $$M$$,

$$
\int_M dd\omega=\int_{\partial M}d\omega=\int_{\partial\partial M}\omega=0,
$$

and a continuous form whose integral over every small region is zero must itself be zero. In the language of $$\mathbb R^3$$, $$d^2=0$$ is the pair of identities that textbooks prove "by direct computation":

$$
\nabla\times(\nabla f)=0,\qquad \nabla\cdot(\nabla\times F)=0 .
$$

What they mean: a gradient field has zero circulation around any small closed curve (the curve bounds a small surface, and the integral of $$df$$ over the curve equals $$f$$ evaluated on "the boundary of the curve", but a closed curve has no boundary); a curl field has zero flux through any small closed surface.

## 6. Closed but not exact: integrals can see holes

A form $$\omega$$ is **closed** if $$d\omega=0$$, and **exact** if $$\omega=d\eta$$ for some $$\eta$$. Since $$d^2=0$$, every exact form is closed. What about the converse? Locally (for example, on any star-shaped region) it is true; this is the Poincaré lemma. Globally, it can fail. The classic example is

$$
\omega=\frac{-y\,dx+x\,dy}{x^2+y^2}\qquad\text{on}\ \mathbb R^2\setminus\{0\}.
\tag{10}
$$

A direct check gives $$d\omega=0$$. Locally, $$\omega=d\theta$$, where $$\theta$$ is the polar angle. But $$\theta$$ cannot be defined continuously on the whole punctured plane: going once around the origin adds $$2\pi$$. Accordingly,

$$
\oint_{\text{unit circle}}\omega=2\pi\neq0 .
$$

If $$\omega$$ were equal to some $$df$$ on its whole domain, its integral around any closed curve would be zero; so $$\omega$$ is not exact.

Why doesn't Stokes' theorem rule this out? The unit circle is indeed the boundary of the unit disk, but the disk contains the origin, which is not in the domain of $$\omega$$. For a closed curve that does not enclose the origin, the region it bounds lies entirely in the domain, and Stokes' theorem gives zero. For a closed curve that encloses the origin, the integral is $$2\pi$$ times the number of times it winds around the origin. Deform the curve continuously without crossing the origin and the integral does not change, because $$d\omega=0$$ on the region swept out between the old and new curves.

<figure class="mv-figure">
  <div class="mv" data-mv="winding"></div>
  <figcaption><strong>Experiment 4.</strong> The faint rays are the level lines of \(\theta\), i.e. the "stack" of \(d\theta\). They all come out of the hole at the origin, which is why they cannot be pieced together into a single function. Drag the points on the closed curve: the integral only jumps when the curve is pulled across the origin. Press "walk around once" to watch the accumulated angle.</figcaption>
</figure>

The vortex field in Experiment 3 is the same phenomenon: $$d\omega=0$$ at the center of every cell, yet the boundary integral is $$2\pi$$. All of it comes from the single cell that contains the origin, because on that cell the assumption behind (6), that $$\omega$$ is smooth on the cell, fails.

This idea goes a long way. The space of closed forms modulo exact forms (de Rham cohomology) counts exactly the holes of each dimension in a region. On $$\mathbb R^3\setminus\{0\}$$, the 2-form

$$
\frac{x\,dy\wedge dz+y\,dz\wedge dx+z\,dx\wedge dy}{(x^2+y^2+z^2)^{3/2}}
$$

is closed but not exact: its flux through any closed surface enclosing the origin is $$4\pi$$, and through any closed surface not enclosing the origin it is zero. This is Gauss's law for a point charge. The value of an integral is decided by two things: a local part, determined by $$d\omega$$, and a global part, determined by the topology of the region.

## 7. Higher dimensions: the curl in 3D is a coincidence

In $$\mathbb R^3$$, forms of degrees $$0,1,2,3$$ have $$1,3,3,1$$ components. Because 1-forms and 2-forms both have exactly 3 components, we can disguise both of them as vector fields:

- the 1-form $$P\,dx+Q\,dy+R\,dz$$ $$\leftrightarrow$$ the vector field $$F$$ (for work, $$F\cdot dr$$);
- the 2-form $$P\,dy\wedge dz+Q\,dz\wedge dx+R\,dx\wedge dy$$ $$\leftrightarrow$$ the vector field $$F$$ (for flux, $$F\cdot dS$$);
- the 3-form $$\rho\,dx\wedge dy\wedge dz$$ $$\leftrightarrow$$ the function $$\rho$$.

Under this dictionary, $$d$$ becomes grad, curl, and div in turn. But the second identification uses a metric and an orientation (this is the Hodge star operator $$\star$$), and it only works because $$\binom31=\binom32$$. The curl is really a 2-form wearing a vector's clothes. This is also why it is called a "pseudovector": under a mirror reflection it does not transform like a velocity, because translating a 2-form into a vector depends on an orientation, and a reflection reverses orientation.

<figure>
  <img src="{{ '/assets/img/posts/stokes-theorem/form-dimensions.png' | relative_url }}" alt="Two rows of boxes. Top row, R³: Ω⁰, Ω¹, Ω², Ω³ with 1, 3, 3, 1 components, and arrows d labelled grad, curl, div. Bottom row, R⁴: Ω⁰ through Ω⁴ with 1, 4, 6, 4, 1 components; below Ω² it says 6 = C(4,2)." width="1470" height="460" loading="lazy">
  <figcaption><strong>Figure 4.</strong> The numbers of components of forms are binomial coefficients. In \(\mathbb R^3\), \(\Omega^1\) and \(\Omega^2\) are both 3-dimensional, so both can be treated as vector fields, and \(d\) goes by the names grad, curl, and div. In \(\mathbb R^4\), a 2-form has 6 components, so "the curl is a vector" no longer makes sense, but \(d\) works as usual.</figcaption>
</figure>

In $$\mathbb R^4$$ the counts are $$1,4,6,4,1$$. The $$d$$ of a 1-form is a 2-form with 6 components, which can no longer be treated as a vector. Electromagnetism is an example. In spacetime, the electromagnetic potential $$A$$ is a 1-form and the electromagnetic field $$F=dA$$ is a 2-form; its 6 components are the 3 components of the electric field plus the 3 components of the magnetic field. The single statement $$dF=ddA=0$$ contains two of Maxwell's equations ($$\nabla\cdot B=0$$ and Faraday's law of induction). The other two need the Hodge star and read $$d\star F=\star J$$ (up to signs and units that depend on conventions).

The general Stokes theorem says: let $$M$$ be a compact, oriented $$k$$-dimensional manifold with boundary in $$\mathbb R^n$$ (or in any smooth manifold), and $$\omega$$ a $$C^1$$ $$(k-1)$$-form. Then

$$
\int_{\partial M}\omega=\int_M d\omega .
\tag{11}
$$

Finally, read this formula from another angle. Think of "integrating the form $$\omega$$ over the region $$M$$" as a pairing $$\langle M,\omega\rangle=\int_M\omega$$. Then (11) says

$$
\langle\partial M,\ \omega\rangle=\langle M,\ d\omega\rangle .
$$

$$d$$ is the **adjoint** of $$\partial$$, like the transpose of a matrix. At the level of cells, this is literally a matrix: number all the cells and edges, and $$\partial$$ becomes an incidence matrix of $$0$$s and $$\pm1$$s acting on cells; $$d$$ is its transpose, acting on "the integral along each edge". The cell circulations in Experiment 3 compute exactly this discrete $$d$$. Then $$\partial^2=0$$ and $$d^2=0$$ are one matrix identity and its transpose.

A small higher-dimensional example. In $$\mathbb R^n$$, take the $$(n-1)$$-form

$$
\sigma=\sum_{i=1}^n(-1)^{i-1}x_i\,dx_1\wedge\cdots\wedge\widehat{dx_i}\wedge\cdots\wedge dx_n ,
$$

where $$\widehat{dx_i}$$ means that this factor is omitted. A direct computation gives $$d\sigma=n\,dx_1\wedge\cdots\wedge dx_n$$, and on the unit sphere, $$\sigma$$ is exactly the area element (since the position vector is the unit outward normal there). Applying Stokes' theorem to the unit ball $$B^n$$:

$$
\lvert S^{n-1}\rvert=\int_{S^{n-1}}\sigma=\int_{B^n}d\sigma=n\,\lvert B^n\rvert .
$$

The area of the sphere is $$n$$ times the volume of the ball. To find out what these two numbers actually are, we need the Gamma function; see [the post on Euler integrals]({% post_url 2026-12-28-euler-integrals %}).

## Summary

1. **A second-kind integral measures oriented pieces.** It needs an orientation, not a ruler; under a change of variables it is multiplied by the determinant itself, not its absolute value.
2. **A differential form is a machine that takes oriented pieces.** Antisymmetry comes from "flat pieces give zero", and the wedge product is the signed area (or volume) of a projection.
3. **$$d$$ is the local density of boundary integrals.** Gradient, curl, and divergence are what it looks like on forms of degrees 0, 1, and 2.
4. **Stokes' theorem is "interior boundaries cancel in pairs".** The Newton–Leibniz, Green, Stokes, and Gauss formulas are this theorem in different dimensions, and their orientation conventions are all "outward normal first".
5. **$$d^2=0$$ and $$\partial^2=0$$ are dual to each other.** Closed forms that are not exact record the holes in a region.

## References

- M. Spivak, *Calculus on Manifolds*, 1965. Chapter 4 proves Stokes' theorem starting from chains of cubes.
- V. I. Arnold, *Mathematical Methods of Classical Mechanics*, Chapter 7, for the geometric intuition of differential forms.
- J. H. Hubbard and B. B. Hubbard, *Vector Calculus, Linear Algebra, and Differential Forms: A Unified Approach*. Defines $$d$$ through small parallelepipeds, the idea behind (8) in this post.
- R. Bott and L. W. Tu, *Differential Forms in Algebraic Topology*. Chapter 1 is an introduction to de Rham cohomology.

<script defer src="{{ '/assets/js/mathviz/core.js' | relative_url }}"></script>
<script defer src="{{ '/assets/js/mathviz/stokes.js' | relative_url }}"></script>
