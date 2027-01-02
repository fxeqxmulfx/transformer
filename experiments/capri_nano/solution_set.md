# Where can two different solutions agree?

## 1. Which set do we measure?

Seed 1 and seed 421 can choose different leading Fourier pairs. Both
can answer every addition question correctly. Compare them in the space
of all score tables, with one row per ordered input pair and one column
per class. Denote the correct class of row $i$ by $y_i$. Define

$$
m_i(Z)=\min_{c\ne y_i}(Z_{i,y_i}-Z_{i,c}),\qquad
C_\gamma=\{Z:m_i(Z)\ge\gamma\text{ for every }i\}. \tag{1}
$$

A convex combination of two such tables satisfies every linear
inequality defining the set. The set is closed and contains entire
lines, for instance all translations by row constants. All strict
solutions form the union over positive $\gamma$ since there are
finitely many inequalities. This union is convex too. Its closure
$C_0$ includes ties. Raising every correct score by an arbitrarily
small positive amount resolves them.

The network's image may occupy only a small part of score space.
The average of two outputs need not be realizable by the network.
Equation (1) imposes no corresponding convexity on the weights of
solutions. In the experiment every score comes from the unchanged
training trajectory. The held-out labels enter the diagnostic only.

## 2. How far is a score table from the set?

Use squared Euclidean distance without dividing by the number of rows,

$$
\Psi_\gamma(Z)=\min_{Y\in C_\gamma}\sum_{i,c}(Z_{ic}-Y_{ic})^2. \tag{2}
$$

For one row write $z$ for its scores, $y$ for the answer, and
$v_c=z_c-z_y+\gamma$ for each rival's excess. If we raise the answer
by $a$, every rival above $z_y+a-\gamma$ must be lowered to this
cutoff or below. Stopping at the cutoff minimizes its cost. The
remaining one-variable objective is

$$
a^2+\sum_{c\ne y}(v_c-a)_+^2,\qquad
a=\sum_{c\ne y}(v_c-a)_+\quad\text{at the minimum}. \tag{3}
$$

Here $s_+=\max(s,0)$. Differentiation gives (3), also at a tie because
$s_+^2$ has derivative zero at zero. The derivative of the objective
is strictly increasing and crosses zero once. Sort the positive
excesses in descending order. With $j$ active rivals, $a$ equals
their sum divided by $j+1$. Starting with zero, add the next rival
only if its excess exceeds $a$. The new $a$ lies between the old
$a$ and the new excess. All earlier rivals stay active. Once the
next rival fails the test, the rest do too. This gives the projection
row by row in [Rust](src/comparison/solution_set/projection.rs).

Let $v_i=(\gamma-m_i(Z))_+$. Raising only the answer by $v_i$ works.
For the worst rival the two coordinate changes must differ by at
least $v_i$ when $v_i>0$. Their squared sum costs at least $v_i^2/2$
since $(s-t)^2\le 2(s^2+t^2)$. Thus

$$
\frac12\sum_i v_i^2\le\Psi_\gamma(Z)\le\sum_i v_i^2,\qquad
\operatorname{dist}_\infty(Z,C_\gamma)=\frac12\max_i v_i. \tag{4}
$$

For the last equality, increase each answer and decrease all its
rivals by $v_i/2$. No smaller maximum change can repair the worst
pair. A failure, including any tie for first place, costs at least
$\gamma^2/2$ in (2) for positive $\gamma$. Equality is possible with
one tie, all other constraints slack by enough to leave them inactive.
Consequently $\Psi_\gamma<\gamma^2/2$ suffices for all answers. It
can fail on a correct table with many small positive margins.

For $0\le b\le1$, take a mixture of the two closest feasible tables
as a candidate at the corresponding mixture of their inputs.
If $R$ and $S$ are the two input-minus-projection residuals, the
candidate's squared error is

$$
\|(1-b)R+bS\|^2=(1-b)\|R\|^2+b\|S\|^2-b(1-b)\|R-S\|^2.
$$

The minimum cannot exceed this value. This proves convexity of (2)
and allows many different tables to attain zero.

## 3. How much does a multistep chord smooth the training loss?

Let $w_t$ be the raw weights, $F$ the mean training cross-entropy,
$g_t=\nabla F(w_t)$ and $D=w_{t+h}-w_t$. For a nonzero chord set
$\ell=\|D\|$, $u=D/\ell$, $q=(w_t+w_{t+h})/2$. Average the loss
along this fixed direction and length as the midpoint moves,

$$
A(s)=\frac1\ell\int_{-\ell/2}^{\ell/2} F(q+(s+v)u)\,dv.
$$

Changing variables to $s+v$ and differentiating subtracts the two
endpoint losses and divides by $\ell$. Differentiating again at zero
gives the signed curvature

$$
A''(0)=\frac{\langle g_{t+h}-g_t,D\rangle}{\|D\|^2}. \tag{5}
$$

A negative value rules out convexity of this average near the midpoint.
A positive one tests a single direction at a single point. Changing
the chord also changes the smoothing operation. The two unsmoothed
tangent checks use
$\langle g_t,D\rangle\le F(w_{t+h})-F(w_t)\le\langle g_{t+h},D\rangle$.
They imply a nonnegative (5) together. The converse can fail.

The [window calculation](src/comparison/solution_set/windows.rs)
uses every overlapping chord of each specified length in epochs.
Approach windows end at or before the first strict solution. Continuation
windows start at or after it. The others straddle the first solution.
A zero chord contributes to the count but has no curvature.
Counts use binary64 comparisons with no rounding tolerance. The
independent interval checks in the [experiment](README.md#can-gd-leave-the-set-of-correct-answers)
apply to classification at selected saved weights. They do not
enclose an entire real-arithmetic training trajectory.

## 4. Can time averages settle the original predictions?

Take any of the $9409\cdot96$ choices $q=(i,c)$ of input and wrong
class. Define $G_q(w)=Z_{i,y_i}(w)-Z_{i,c}(w)$ and $g_t=\nabla F(w_t)$.
The difference of two smooth effective scores is smooth. Applying
the [global normalization bound](global_smoothness.md) to this
difference in place of the training loss bounds its raw gradient by
some finite $K_q$. Integrating the derivative along any segment gives

$$
|G_q(v)-G_q(w)|\le K_q\|v-w\|. \tag{6}
$$

Suppose $g_t\to0$ with a fixed finite step $\eta$. From the original
updates and the triangle inequality, for each fixed $j$,

$$
\|w_{t+j}-w_t\|\le|\eta|\sum_{k=0}^{j-1}\|g_{t+k}\|\to0. \tag{7}
$$

Write $M_t(q)=G_q(w_t)$. Equations (6) and (7), with finitely many
comparisons and offsets, give for every fixed $h\ge0$

$$
\max_{q,\,0\le j\le h}|M_{t+j}(q)-M_t(q)|\to0. \tag{8}
$$

The condition on the gradient follows for every training list and
initial vector for [all sufficiently small constant steps](fixed_rate.md).
The threshold in that theorem has no demonstrated numerical value
here. Equation (8) also applies at any other fixed rate for which
gradient convergence can be proved independently.

Let a sequence of margins have a sustained reserve if

$$
\exists\gamma>0,\ \exists T,\ \forall t\ge T,\ \forall q,\quad
 M_t(q)\ge\gamma.
\qquad
\overline M_{t,h}(q)=\frac1{h+1}\sum_{j=0}^h M_{t+j}(q). \tag{9}
$$

The second expression is the corresponding margin of the mean logits.
Suppose that for some $\delta>0$ every sufficiently late window
contains **one favorable state for each comparison**,

$$
\forall t\ge T,\ \forall q,\ \exists j\in\{0,\ldots,h\},\qquad
 M_{t+j}(q)\ge\delta. \tag{10}
$$

The chosen state may depend on both $q$ and $t$. Equation (8) eventually
makes all these changes smaller than $\delta/2$. Subtract this variation
from the witness in (10). It gives $M_t(q)>\delta/2$ simultaneously for
every $q$. A mean at least $\delta$ supplies a witness since a finite
mean cannot exceed every summand. In the other direction, averaging
preserves any sustained reserve, so

$$
\overline M_{\cdot,h}\text{ has a sustained reserve}
\quad\Longleftrightarrow\quad M\text{ has a sustained reserve}. \tag{11}
$$

[Lean checks the variation](../../src/Transformer/Rotate90/CapriNanoVersionTwo/ScoreVariation.lean)
and [the witness and averaging implications](../../src/Transformer/Rotate90/CapriNanoVersionTwo/WindowMargins.lean).
The same proof allows different solutions at different times. No bound
on the final travel of the weights appears in (7). A positive reserve
is stronger than strict classification at each late state since positive
margins might tend to zero. Proving the existence of the reserve for
the specified seeded trajectories is still open. A single favorable
window and a growing, unbounded averaging length both fall outside
this argument.
