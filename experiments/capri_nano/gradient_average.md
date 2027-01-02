# Can a large gradient keep pointing the same way?

Suppose a group repeatedly moves along one coordinate in nearly the
same direction. After enough steps that coordinate must be large.
Normalization then makes the gradient there small. To use this idea,
we need a bound on the **product** of the raw coordinate and its
gradient. A constant bound on each gradient by itself would allow
the product to grow without limit.

The argument below uses the [tied addition objective](global_smoothness.md#4-does-the-actual-tied-addition-objective-qualify).
It applies to every training list $S$ of 4,704 pairs and every finite
initial parameter vector. All limits refer to real arithmetic.

## 1. Which derivative does a raw motion see?

Within one group put $r^2=a+\sum_i w_i^2$, $u_i=w_i/r$, where
$a=32/100000$ for a table row and $a=1/100000$ for a projection
column. For a motion $w+tv$, the derivative at zero of the squared
radius is $2\sum_j w_jv_j$. The radius is positive, so its derivative
is $\sum_j w_jv_j/r=\sum_j u_jv_j$. Differentiating the quotient
gives the velocity of the normalized group

$$
V_i(w,v)=\frac{v_i-u_i\sum_j u_jv_j}{r}. \tag{1}
$$

Write $U$ for the combined normalized directions and $B_S$ for the
effective mean loss. The factor $\sqrt{32}$ on the table rows is in
$B_S$. With group indices $b$ and the raw gradient
$g=\nabla F_S(w)$, differentiating the same scalar along the same
line in two ways gives

$$
\langle g,v\rangle
=DB_S(U)\big[(V(w_b,v_b))_b\big]. \tag{2}
$$

The [Lean proof](../../src/Transformer/Rotate90/CapriNanoVersionTwo/AdditionDerivative.lean)
uses uniqueness of the line derivative. It includes the effect of
the tied table in both the input and the readout.

## 2. Which motions cancel the large radius?

Return to one group. The inequalities

$$
r>0,\qquad r^2=a+\sum_i w_i^2,\qquad |u_i|\le 1 \tag{3}
$$

follow from $a>0$ and $w_i^2\le r^2$. First take $v=r e_k$, where
$e_k$ is one coordinate vector. Equation (1) becomes

$$
V_i=\mathbf 1_{i=k}-u_i u_k,\qquad |V_i|\le 2. \tag{4}
$$

Next take $v=r^2 w$. The sum in (1) is
$\sum_j(w_j/r)r^2w_j=r\sum_j w_j^2$. Substitute and use (3),

$$
V_i=\frac{r^2 w_i-w_i\sum_j w_j^2}{r}
=a u_i,\qquad |V_i|\le a. \tag{5}
$$

The [test motions](../../src/Transformer/Rotate90/CapriNanoVersionTwo/AdditionVelocity.lean)
are differentiation directions. Both leave the velocities of all
other groups zero. Neither modifies the training updates.

## 3. How does this control the raw gradient?

Use the maximum absolute coordinate as the norm on the effective
directions, and its operator norm for $DB_S$. The derivative is
continuous on the whole box $[-1,1]^{7200}$, which contains $U$.
There are finitely many lists $S$, so some finite $C\ge 0$ satisfies

$$
\|DB_S(U)\|_{\rm op}\le C \quad\text{for every }S,w. \tag{6}
$$

If only one group moves, (2) and the operator norm inequality give

$$
\left|\sum_i g_i v_i\right|\le C\max_i|V_i(w,v)|. \tag{7}
$$

The two motions in (4) and (5) now give

$$
|r g_k|\le 2C,\qquad
\left|r^2\sum_i g_i w_i\right|\le a C. \tag{8}
$$

In particular $|w_k||g_k|\le r|g_k|\le2C$. These estimates require
no bound on the radius from above. [Lean verifies them uniformly](../../src/Transformer/Rotate90/CapriNanoVersionTwo/GradientProducts.lean)
before choosing a trajectory.

## 4. Could a gradient converge to a nonzero vector?

Use exactly $w_{t+1}=w_t-g_t$ with $g_t=\nabla F_S(w_t)$. Apply
the [variation argument](convergence.md#can-a-large-gradient-persist-without-turning)
to one coordinate at a time. By (8), its bounded product hypothesis
holds with $2C$ at every epoch. Because convergence in the finite
Euclidean product is equivalent to convergence of every coordinate,

$$
g_t\to0 \quad\Longleftrightarrow\quad g_{t+1}-g_t\to0. \tag{9}
$$

The forward implication follows by subtracting the two limits.
For the reverse, if a coordinate exceeds $2d$ in absolute value
infinitely often, take a fixed integer $k>4C/d^2$. If successive
differences vanish, then far enough along the trajectory their total
absolute change over any $k$ successive steps is less than $d$.
Starting at one of those large values, all $k$ updates have the
same sign and magnitude at least $d$. The two endpoint weights
each have absolute value at most $2C/d$. Their distance is at least
$kd$ and at most $4C/d$, contradicting the choice of $k$.

In particular any vector limit of the gradients must be zero.
The existence of the limit remains open. Alternation between two
different gradients would prevent the right side of (9).
