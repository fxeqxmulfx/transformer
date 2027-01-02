# How can a gradient be globally Lipschitz on unbounded weights?

Consider one coordinate normalized to $w/\sqrt{a+w^2}$ with $a>0$.
The output stays between $-1$ and $1$ even when the weight diverges.
But bounded values alone say little about derivatives. For example
$\sin(w^2)$ has derivative $2w\cos(w^2)$, which diverges along
$w=\sqrt{2\pi n}$.

What if we keep enough information to describe an entire neighborhood
of the current weight? Write $r=\sqrt{a+w^2}$ and keep
$u=w/r$ and $s=1/r$. For **any** displacement $z$ the new value is

$$
\frac{w+z}{\sqrt{a+(w+z)^2}}
=\frac{u+sz}{\sqrt{1+(u+sz)^2-u^2}}.
$$

The denominator on the right equals one at $z=0$. The parameters
$u,s$ stay in the rectangle $[-1,1]\times[0,1/\sqrt a]$. Every
local slope and second derivative can therefore be read off from
one smooth formula on a compact set.

## 1. Which functions of the displacement do we need?

Let $F$ be an objective on a real Hilbert space. Suppose a compact
set $K$ in a normed space and a family $H(q,z)$ satisfy

$$
\forall w\ \exists q\in K\ \forall z,\quad H(q,z)=F(w+z). \tag{1}
$$

Assume $H$ is jointly twice continuously differentiable at every
$(q,0)$ with $q\in K$. We need no continuity of the choice of $q$
in (1). Differentiate only in $z$, keeping $q$ fixed. Translation
has identity derivative, so the three functions

$$
H(q,0),\qquad D_zH(q,0),\qquad D_z^2H(q,0)
$$

give $F(w)$, $DF(w)$ and $D^2F(w)$ respectively. Each is continuous
on $K$ with values in the corresponding normed space. In particular
the first two are uniformly bounded, and the second bound implies

$$
\|F(x)-F(y)\|\le \sup_{q\in K}\|D_zH(q,0)\|\,\|x-y\|. \tag{2}
$$

Here we used the mean value inequality on the segment between $x$
and $y$. The same argument works for a normed vector output.
Apply it again, this time to the derivative-valued function
$DF$. Its translating family is $(q,z)\mapsto D_zH(q,z)$,
jointly continuously differentiable at the points under consideration.
For scalar $F$ the Riesz isometry identifies $DF$ with $\nabla F$
and preserves distances. Thus

$$
\|\nabla F(x)-\nabla F(y)\|
\le \sup_{q\in K}\|D_z^2H(q,0)\|\,\|x-y\|. \tag{3}
$$

[Lean checks both applications](../../src/Transformer/Rotate90/CapriNanoVersionTwo/CompactTranslates.lean)
using existence of bounds, without computing the suprema.

## 2. Can a whole vector share the same denominator?

For one raw group $w=(w_i)_i$ with offset $a>0$, put

$$
r=\sqrt{a+\sum_i w_i^2},\qquad
u_i=w_i/r,\qquad s=1/r. \tag{4}
$$

The inequalities $w_i^2\le\sum_j w_j^2\le r^2$ and $a\le r^2$
give $|u_i|\le1$ and $0<s\le1/\sqrt a$. As in the scalar example,
form the polynomial and the translated direction

$$
D=1+\sum_i\big((u_i+sz_i)^2-u_i^2\big),\qquad
U_i(u,s,z)=\frac{u_i+sz_i}{\sqrt D}. \tag{5}
$$

For the actual $u,s$ the sum in $D$ is
$(\sum_i(w_i+z_i)^2-\sum_iw_i^2)/r^2$. Since $r^2-\sum_iw_i^2=a$,

$$
D=\frac{a+\sum_i(w_i+z_i)^2}{r^2},\qquad
U_i=\frac{w_i+z_i}{\sqrt{a+\sum_j(w_j+z_j)^2}}. \tag{6}
$$

For arbitrary points of the enclosing box, even ones that cannot
arise from (4), $D=1$ at zero displacement. Continuity gives a
neighborhood with $D>0$, so taking the square root and dividing
are smooth there. [Lean verifies the box, identity and local
smoothness](../../src/Transformer/Rotate90/CapriNanoVersionTwo/GroupTranslation.lean).

## 3. What happens when the groups interact?

Let $B$ be any twice continuously differentiable real function of all
the normalized directions. Use the product $K$ of the closed intervals
in §2 over the finitely many groups and coordinates. Each group $j$
has its own positive offset $a_j$. Define

$$
F(w)=B((u_j(w_j))_j),\qquad
H((u,s),z)=B((U(u_j,s_j,z_j))_j). \tag{7}
$$

Equation (6) gives (1) simultaneously in all groups. The argument
in §1 therefore gives finite $M,G,L$ such that over the **whole**
Euclidean raw parameter space

$$
|F(w)|\le M,\qquad \|\nabla F(w)\|_2\le G,\qquad
\|\nabla F(x)-\nabla F(y)\|_2\le L\|x-y\|_2. \tag{8}
$$

The [Lean theorem](../../src/Transformer/Rotate90/CapriNanoVersionTwo/NormalizedObjective.lean)
allows arbitrary interactions inside $B$. For Nano the embedding
rows use $a_j=32\epsilon$, the projection columns use $a_j=\epsilon$,
and $\epsilon=10^{-5}$. Multiplication of each normalized table row by
$\sqrt{32}$ belongs to $B$, since
$\sqrt{32}w/\sqrt{32\epsilon+\sum_i w_i^2}=
w/\sqrt{\epsilon+\sum_i w_i^2/32}$.

For every coordinate $k$, $|(\nabla F)_k|^2$ is one term of the sum
$\|\nabla F\|_2^2$, so the same $G$ bounds the infinity norm.
These estimates supply the lower bound $F\ge-M$ and
$\|\nabla F\|_2^2\le G^2$ used in the
[three-step argument](paired_chords.md#what-would-imply-an-infinite-limit).
One still has to prove its descent hypothesis. On the split of seed
650495152 [an interior chord](README.md#how-much-does-the-gradient-turn-inside-a-step)
alone forces $L>65.593$, well above the threshold of two for the
usual constant-step descent argument at rate one.

## 4. Does the actual tied addition objective qualify?

Use 97 embedding rows and four sets of 32 projection columns.
Each group has 32 real components, so $(97+4\cdot32)32=7200$
coordinates are trainable. Put $\epsilon=1/100000$. For a table
index $c$ use $a_c=32\epsilon$ and for each column in layer $\ell$
use $a_{\ell,i}=\epsilon$. With directions from (4), the embedding
row $e_c$, column $p_{\ell,i}$ and input for $(a,b)$ are

$$
e_c=\sqrt{32}\,u_c,\qquad p_{\ell,i}=u_{\ell,i},\qquad
h_0=(e_a+J e_b)/\sqrt 2. \tag{9}
$$

Here $J$ takes each consecutive channel pair $(x,y)$ to $(-y,x)$.
For layer $\ell=0,1,2,3$ form the branch vector

$$
v_\ell=\phi\Big(\sum_{i=0}^{31}h_{\ell,i}p_{\ell,i}\Big),\qquad
\phi(x)=\frac{6\tanh(x/6)}{1+\exp(-x)}, \tag{10}
$$

applying $\phi$ separately to each scalar. Then

$$
h_{\ell+1}=h_\ell+\frac12\,
\frac{v_\ell}{\sqrt{\epsilon+\sum_i v_{\ell,i}^2/32}}. \tag{11}
$$

The [layer proof](../../src/Transformer/Rotate90/CapriNanoVersionTwo/AdditionLayer.lean)
uses $\tanh(x)=\sinh(x)/\cosh(x)$ and $\cosh(x)>0$. Also
$1+\exp(-x)>0$ and the square root in (11) is at least
$\sqrt\epsilon>0$. Thus the composition is twice continuously
differentiable in all effective directions, including points
where the branch vanishes.

Take a list $S$ of 4,704 operand pairs. The same $e_c$ as in (9)
gives the score $z_c(a,b)=\sum_i e_{c,i}h_{4,i}$. The effective loss
and the raw loss are

$$
B_S(u)=\frac1{4704}\sum_{(a,b)\in S}
\left(\log\sum_{c=0}^{96}\exp z_c(a,b)
-z_{(a+b)\bmod 97}(a,b)\right), \tag{12}
$$

$$
F_S(w)=B_S((u_j(w_j))_j). \tag{13}
$$

The logarithm is applied to a sum of 97 positive terms. This
verifies the last smoothness condition on $B_S$, so (8) applies
for each list. There are finitely many such lists, even allowing
repetitions. Take common upper bounds for the three sets of
constants. The [final Lean theorem](../../src/Transformer/Rotate90/CapriNanoVersionTwo/AdditionObjective.lean)
places them **before** the quantifier on $S$,

$$
\exists M,G,L<\infty\quad\forall S,x,y,\qquad
\begin{aligned}
|F_S(x)|&\le M,\\
\|\nabla F_S(x)\|_2&\le G,\\
|(\nabla F_S(x))_k|&\le G\quad\text{for every }k,\\
\|\nabla F_S(x)-\nabla F_S(y)\|_2&\le L\|x-y\|_2.
\end{aligned} \tag{14}
$$

The proof uses the real formulas in the
[scalar forward pass](src/model/scalar.rs). It does not identify
floating-point execution with real arithmetic. It also does not
compute the smallest constants in (14). These bounds hold before
choosing any initialization or taking any GD step.

The [quantitative argument](global_bounds.md) bounds the least gradient
constant between $2\cdot10^{27}$ and $10^{28}$ for each seeded split.
It also bounds the least Lipschitz constant of the loss itself. The
[Lean extension](../../src/Transformer/Rotate90/CapriNanoVersionTwo/GlobalLipschitz.lean)
proves (1)–(2) of that note, including the test on three loss values
used for both lower bounds.
