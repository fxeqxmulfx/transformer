# What would prove convergence of CAPRI Nano v2 for every seed?

For each integer seed from 0 through $2^{32}-1$, use its original shuffled
split and Box–Muller weights of variance $1/32$. Let $S$ be the first 4,704
pairs and $F$ their mean cross-entropy. Use the tied, width-32, four-block
residual model. Write $g_t=\nabla F(\theta_t)$ and
$\theta_{t+1}=T(\theta_t)=\theta_t-\eta g_t$ with one constant
$\eta>0$ for the entire run. There is no decay, momentum or learning
rate schedule. The flags `optimizer=sgd batch=full` implement
deterministic gradient descent (GD). We ask whether **each seed admits a
rate** giving both guarantees. The experiments compare separate runs at
0.1, 0.5, 1 and 2.

The two mathematical goals concern the same continued trajectory.

1. **Correct answers.** Eventually all $97^2=9409$ ordered pairs have
   positive correct-class margins simultaneously. For instance, if each
   correct-versus-rival margin has positive limit inferior, take the
   maximum of the finitely many epochs after which each stays positive.
2. **Stationarity.** $\lim_{t\to\infty}\|g_t\|_2=0$. With 7,200
   coordinates this is equivalent to convergence to zero in the infinity
   norm by $\|g\|_\infty\le\|g\|_2\le\sqrt{7200}\|g\|_\infty$.

The [fixed-rate proof](fixed_rate.md) establishes the second goal
for every training list and every initial point throughout a common
interval of sufficiently small positive rates. In that interval
the [angular stationarity proof](angular_stationarity.md) shows that
every accumulation point of the normalized weights is stationary
along every sphere it touches and in every interior group. The set of
accumulation points is connected. It may contain many solutions.
For [temporal averages](solution_set.md) a positive uniform late
margin suffices for the original network. The first goal and the joint
guarantee remain open.

The **experimental** target is the first simultaneous hit by 100,000
updates. This allows subsequent errors. [Seed 839559434](README.md#which-seed-missed-the-deadline)
missed that deadline at rate 1 despite a training loss below 0.000149.
It solved at rates 0.5 and 2. A missed deadline says nothing conclusive
about eventual correctness. The finite-deadline criteria below address
the experimental target. The arguments concern real arithmetic.
The [replays](README.md#checking-the-first-hit) concern the
binary64 implementation. The [real interval checks](real_steps.md)
cover the first two updates from five original seeds and separate
local steps from saved checkpoints. They show that a unit step can
increase the loss even from the seeded trajectory.

## What does normalization control for the whole trajectory?

Write $w$ for one of the 225 raw groups, $a=32\epsilon$ for a table row
or $a=\epsilon$ for a projection column, with $\epsilon=10^{-5}$. Write
$r^2=\|w\|^2+a$ and $u=w/r$. The effective vector is $\sqrt{32}\,u$ for a
table row and $u$ for a column. Absorb the factor $\sqrt{32}$ into the
loss $B$ as a function of all the $u$'s. The gradient $h=\nabla_u B$
includes both uses of the tied table. On the product of closed unit
balls, $B$ extends smoothly because every internal normalization has
positive epsilon. There is a common finite upper bound $G$ on $\|h\|$
over these groups, effective vectors and finitely many splits.

The [translation argument](global_smoothness.md) also bounds the
raw Hessian. It treats the normalized directions and inverse radii
as compact coordinates and differentiates with respect to a raw
displacement. Lean proves the resulting global bounds for every
twice continuously differentiable effective objective. In particular
it [verifies the tied addition model](global_smoothness.md#4-does-the-actual-tied-addition-objective-qualify)
and gives one set of constants valid across all training lists.

For the raw gradient of this group the chain rule gives

$$
g=\frac{(I-uu^\top)h}{r},\qquad
\|g\|\le G/r,\qquad
\langle w,g\rangle=(1-\|u\|^2)\langle u,h\rangle
=\frac{a}{r^2}\langle u,h\rangle .
$$

The radial term matters. A step changes the squared radius by

$$
r_{t+1}^2-r_t^2=\eta^2\|g_t\|^2-2\eta\langle w_t,g_t\rangle .
$$

For the actual tied model [the Lean argument](gradient_average.md)
tests motions in a coordinate direction and in the radial direction.
It uses a maximum norm on the effective product. If $H$ bounds the
effective derivative in that operator norm, it gives the uniform
coordinate bound $|rg_k|\le 2H$ and $|r^2\langle w,g\rangle|\le aH$.

In particular, $r_{t+1}^2\le r_t^2+C/r_t^2$ where
$C=\eta^2G^2+2\eta aG$. Square the positive right side and use
$r_t^2\ge a$ to obtain

$$
r_t^4\le r_0^4+t(2C+C^2/a^2).
$$

This proves $O(t^{1/4})$ growth at most for every seed. The same bound
applies to the whole parameter vector since there are finitely many
groups. Summing the update gives a small **vector average**
$\|\frac1t\sum_{j<t}g_j\|=O(t^{-3/4})$. Alternating vectors can have a
small average and large individual norms.

### A sufficient condition using signed radial work

For one group, put $A_t=\sum_{j<t}\|g_j\|^2$ and
$D_t=\sum_{j<t}\langle w_j,g_j\rangle$. Suppose for some finite $b$ and
$\alpha<\eta/2$ we can prove $D_t\le b+\alpha A_t$ for all $t$. If the
nondecreasing $A_t$ stays bounded then its increments tend to zero.
Otherwise

$$
r_t^2=r_0^2+\eta^2 A_t-2\eta D_t
\ \ge\ r_0^2-2\eta b+\eta(\eta-2\alpha) A_t\ \longrightarrow\ \infty .
$$

In this case $\|g_t\|\le G/r_t\to0$ too. Applying the condition to each
group suffices for stationarity. Conversely, if stationarity fails then
some group has $\|g_t\|\ge d>0$ infinitely often. Along those times
$r_t\le G/d$ and $A_t\to\infty$, so the exact radial identity forces
$D_t/A_t\to\eta/2$ on that subsequence. The initialization bound alone
gives no control of this ratio.

## Can a large gradient persist without turning?

Take one group, use the chosen unit step, and let

$$
D_{t,k}=\sum_{j=0}^{k-1}\|g_{t+j+1}-g_{t+j}\|.
$$

This is the total variation of the gradient over $k$ updates. The
normalization bound $\|w_t\|\|g_t\|\le G$ above gives a finite test
that is independent of monotone loss. For any $\delta>0$,

$$
\|g_t\|\ge D_{t,k}+\delta\quad\Longrightarrow\quad k\delta^2\le2G.
$$

Indeed, the triangle inequality gives $\|g_{t+j}-g_t\|\le D_{t,k}$
for every $0\le j\le k$. Both endpoint gradients have norm at least
$\delta$, so $\|w_t\|,\|w_{t+k}\|\le G/\delta$. On the other hand,
summing the GD update yields

$$
\begin{aligned}
\|w_{t+k}-w_t+kg_t\|
 &=\left\|\sum_{j=0}^{k-1}(g_t-g_{t+j})\right\|\le kD_{t,k},\\
k\delta&\le k(\|g_t\|-D_{t,k})\le\|w_{t+k}-w_t\|\le 2G/\delta.
\end{aligned}
$$

The factor two is sharp given only these hypotheses. For example,
take weights $1,0,-1,-2,-2,\ldots$ and gradients $1,1,1,0,0,\ldots$.
The product bound is one. The first two updates give equality with
$D_{0,2}=0$ and $\delta=1$.

Consequently, on every original real-arithmetic trajectory,

$$
g_t\to0\quad\Longleftrightarrow\quad g_{t+1}-g_t\to0.
$$

The forward implication follows by subtraction. For the reverse,
fix $\epsilon>0$ and choose an integer $k>8G/\epsilon^2$. For this
fixed $k$, the $k$ terms of $D_{t,k}$ tend to zero. Eventually
$D_{t,k}<\epsilon/2$. A gradient of norm at least $\epsilon$ would
contradict the finite test with $\delta=\epsilon/2$. The
[Lean proof](../../src/Transformer/Rotate90/CapriNanoVersionTwo/GradientVariation.lean)
works on each group. Convergence of all 225 groups is equivalent to
convergence of the full vector, since its squared norm is the sum of
the squared group norms.

This reduces the remaining stationarity question to whether the
gradient differences vanish. A uniform finite Lipschitz constant
alone bounds their size by a multiple of the gradient norm, which
does not settle the limit.

## What would a variable number of steps buy us?

For any energy $V$ bounded below on the trajectory, assume there is a
constant $\gamma>0$ such that **at each starting epoch** $t$ one can find
a finite later epoch $s$ with

$$
V_t-V_s\ \ge\ \gamma\eta\sum_{j=t}^{s-1}\|g_j\|^2. \tag{1}
$$

Start at zero and repeatedly take one such later epoch. After $n$ choices
the endpoint is at least $n$. The intermediate energies cancel when we
sum the inequalities. All squared norms are nonnegative, so every
partial sum satisfies

$$
\gamma\eta\sum_{j=0}^{n-1}\|g_j\|^2\le V_0-\inf_{t\ge0} V_t.
$$

Hence the squared gradient norms are summable and the gradients tend
to zero. No common upper bound on $s-t$ is needed for this conclusion.
A single infinite sequence of adjacent blocks covering all updates is
also enough. More precisely, pick a set of boundaries containing zero.
Require the lower bound and (1) only at boundaries, with the later
epoch also a boundary. The same induction works, replacing the infimum
above by a lower bound $L$ on the boundary energies. The missing input
is a proof of continued progress starting from the actual seeds.

For a fixed upper bound $K$ on the waiting time there is even a one-step
energy. Set $a_t=\gamma\eta\|g_t\|^2$ and define

$$
W_t=\min_{0\le j<K}\left(V_{t+j}+\sum_{i=t}^{t+j-1}a_i\right).
$$

Then $a_t+W_{t+1}$ is the same minimum over $1\le j\le K$. The only
candidate removed was $V_t$. Inequality (1) with $1\le s-t\le K$ supplies
a remaining or new candidate no greater than $V_t$. Thus
$W_t-W_{t+1}\ge a_t$. The minimum is bounded below by the lower bound on
$V$. In either version there is still a separate question about held-out
margins.

On a compact space there is another route. For a bounded waiting time
the [sliding minimum](compact_descent.md) needs only a strict improvement
somewhere in the window at moving states below a ceiling. This gives
stationarity without a uniform quadratic payment. The quantitative
condition (1) has the additional benefit of square summability.

## When does a finite deadline follow?

Use $m_t$ for the smallest correct logit minus the largest competing
logit, taking this difference within each row before minimizing over all
9,409 rows. Let $N$ be the last permitted epoch and $c=\gamma\eta$.
Suppose we can find numbers $b_t$ such that

$$
\begin{aligned}
0\le t\le N,\quad m_t\le0 &\implies b_t\le\|g_t\|^2,\\
\frac{V_0-L}{c} &< \sum_{t=0}^{N} b_t. \tag{2}
\end{aligned}
$$

If every epoch through $N$ had an error or a tie, the sum on the right
would be at most $\sum_{t=0}^N\|g_t\|^2$. Apply the prefix bound with
$n=N+1$ to get a contradiction. This uses the gradient **at** the
deadline on the continued trajectory. It does not require scoring the
state after the deadline. For a constant $b_t=b$ and $N=100000$, the
strict budget test is $100001\,b>(V_0-L)/c$.

The [Lean proof](../../src/Transformer/Rotate90/CapriNanoVersionTwo/VariableBlocks.lean)
gives both conclusions for any sequences satisfying these assumptions.
Its scalar example has energy $5,6,0,0,\ldots$ and gradients $1,2,0,0,\ldots$.
Taking $c=1$ and skipping epoch one as a boundary pays $1^2+2^2=5$
over the first two steps. The error costs $1,4,1$ exceed five in total,
so a positive margin must occur by epoch two. The example reaches it
exactly then.

There is a quick test that can **exclude** the constant choice, even for
a seed that solves the table. The budget must cover at least
$\|g_0\|^2$ by the prefix bound at $n=1$. At any failed epoch $t\le N$,

$$
(N+1)b\le(N+1)\|g_t\|^2.
$$

If the right side is at most $\|g_0\|^2$, (2) is impossible with a
constant $b$. At rate one, seed 421 still misses $(43,19)$ at epoch
1,204. In the binary64 trace, $100001\,\|g_{1204}\|^2\approx5.1264$
while $\|g_0\|^2\approx28.5161$. Thus this particular proof starting
from epoch zero fails on the trace, independently of the chosen energy.
A later starting epoch or time-dependent error costs are still possible.

For CAPRI, (2) would have to link **training** gradients to errors on
**either** split. A finite gradient history does not establish this
implication uniformly over seeds. In fact the stationary family below
rules out a positive constant error cost over arbitrary weights.

## Can the required gradient shrink with the loss?

On a failed state the [profile decomposition](additive_spectrum.md#what-survives-the-map-back-to-weights)
gives two vectors in the original 7,200 coordinates, $g=u+v$. Suppose
we can control their angle by $\langle u,v\rangle\ge-\rho\|u\|\|v\|$.
For the tightest nonnegative choice of $\rho$, take the larger of zero
and the negative cosine, with zero if either vector vanishes. Then

$$
\begin{aligned}
\|g\|^2
&=\|u\|^2+2\langle u,v\rangle+\|v\|^2\\
&\ge (1-\rho^2)\|u\|^2+(\|v\|-\rho\|u\|)^2\\
&\ge (1-\rho^2)\|u\|^2.
\end{aligned}
$$

With that choice of $\rho$ the last expression is $b^2$, the squared
geometric lower bound in the profile note. This also works with looser
angle estimates.

Choose increasing block boundaries $t_0=0,t_1,\ldots$ and coefficients
$c_i\ge c>0$. Assume $F_{t_i}>0$ and

$$
F_{t_i}-F_{t_{i+1}}\ge c_i
  \sum_{j=t_i}^{t_{i+1}-1}\|g_j\|^2.
$$

At failed boundaries before a chosen block count $m$, seek gains
$a_i\ge0$ such that

$$
a_i F_{t_i}^2\le c_i(1-\rho_i^2)\|u_i\|^2.
$$

The first gradient of the block already pays for this gain. Indeed,
$F_{t_i}-F_{t_{i+1}}\ge a_i F_{t_i}^2$ and $F_{t_{i+1}}\le F_{t_i}$.
Since both losses are positive,

$$
\frac1{F_{t_{i+1}}}-\frac1{F_{t_i}}
=\frac{F_{t_i}-F_{t_{i+1}}}{F_{t_i}F_{t_{i+1}}}\ge a_i.
$$

Take $t_m\le100000$. Suppose the [competition bound](additive_spectrum.md#can-probability-alone-certify-the-entire-table)
at this last boundary gives $U\le Bq$ for $B\ge0$. Then every rival
on every row satisfies $1-p_{r,0}+p_{r,d}\le B F_{t_m}$ since $q\le F$.
A single tie or wrong answer would force $1/F_{t_m}\le B$. If no
earlier boundary solved the table, summing the reciprocal gains proves
that the last boundary solves it whenever

$$
B<\frac1{F_0}+\sum_{i=0}^{m-1}a_i .
$$

The [Lean theorem](../../src/Transformer/Rotate90/CapriNanoVersionTwo/ProfileDescent.lean)
uses the direct rival inequality. It gives a simultaneous strict solution
by the deadline and, using continued block descent, summability of the
squared gradient norms and convergence of the gradient to zero. Only the
second part needs the infinite continuation. The same argument can be
applied to a suffix starting at epoch $T$ by shifting the sequences and
using deadline $100000-T$. This shift leaves every GD update unchanged.

For example, half descent and $b\ge F/4$ give $a_i=1/32$ on one-step
blocks. With $1/F_T>3.7$ and $B=39$, after 1,130 steps the reciprocal
would exceed $3.7+1130/32=39.0125$. This is a conditional estimate.
The [seed-421 measurements](README.md#how-much-of-the-additive-signal-reaches-the-gd-step)
can check the constants on its observed failed states. They do not
establish the bounds for other seeds or hypothetical later failures.

## Can a group norm bound alone prove (1) with a common block limit?

No. There is an obstruction even when every embedding row has norm above
0.45 and every raw projection column has norm one. This is a statement
about the scope of a proof. The weights constructed below are outside
the seeded experiments.

### A stationary family with all logits tied

Fix *any* training subset of 4,704 pairs. Write $R$ for the quarter turn
on each channel pair and $\mathbf1$ for the all-ones vector in 32
dimensions. Thus $R^2=-I$ and $R^\top=-R$. Define

$$
\phi(x)=6\tanh(x/6)\,\sigma(x),\quad
x=-1/5,\quad p=-\phi(x),\quad D=\sqrt{p^2+\epsilon},\quad r=p/D .
$$

Give every token the same raw embedding $p(I-R)\mathbf1/\sqrt2$.
Its norm is $\sqrt{32}\,p$ since $(I-R)^\top(I-R)=2I$.
After RMS normalization the input of **every** pair is
$r(I+R)(I-R)\mathbf1/2=r\mathbf1$.

Write $U=\mathbf1\mathbf1^\top/32$ for the orthogonal projector onto
constant vectors. Put $c^2=1/(1+\epsilon)$. For layers $i=1,2$ take
the effective matrices

$$
W_i=\alpha_i U+\beta_i(I-U),\qquad
\alpha_i=ix/r,\qquad \beta_i=\sqrt{(32c^2-\alpha_i^2)/31}.
$$

Both have squared column norms $(\alpha_i^2+31\beta_i^2)/32=c^2$.
Thus taking each raw matrix to be $\sqrt{1+\epsilon}\,W_i$ realizes
these effective matrices with raw column norms one. The two layer
inputs are $r\mathbf1$ and $r\mathbf1/2$, respectively. Both projections
produce $x\mathbf1$. Each activated branch is $-p\mathbf1$ and each
residual update adds $-r\mathbf1/2$. The state after block two is
therefore zero. It stays zero for any remaining two matrices.

Every logit vanishes. The per-row logit gradient
$1/97-\mathbf1_{c=a+b}$ sums to zero over classes $c$, where addition
is modulo 97. The readout rows are identical, so the gradient sent
to the hidden state is zero. The readout weight gradient is zero too
because the final state vanishes. All parameters are stationary and no
answer has positive margin.

### Why the same family precludes uniform quadratic progress

For a perturbation transverse to $\mathbf1$, the derivatives of the first
two blocks multiply it by

$$
d_i=1+\frac{\beta_i\phi'(x)}{2D}.
$$

Indeed the derivative of RMS normalization on a vector perpendicular to
the branch is just division by $D$. At zero $\phi'(0)=1/2$ and the RMS
derivative divides by $\sqrt\epsilon$. The derivative of either later
block at zero is $I+W/q$ where $q=4\sqrt\epsilon$.

Let $A$ and $B$ project onto the half-difference and half-sum subspaces of
$\mathbb R^{16}\oplus\mathbb R^{16}$. For instance
$B(u,v)=((u+v)/2,(u+v)/2)$ and $A=I-B$. Both have diagonal $1/2$.
Set $b=\sqrt{2c^2-q^2}$ and choose the third matrix and two possible
endpoints for the fourth as follows.

$$
W_3=-qA+bB,\quad W_4^{(0)}=bA-qB,\quad
W_4^{(1)}=-qA+\tau bB,\qquad \tau\in\{-1,1\}.
$$

Each effective matrix again has column norm $c$. Move continuously from
one fourth matrix to the other along the circle of coefficients
$u^2+v^2=2c^2$ in $uA+vB$. The shared input of blocks three and four
remains zero throughout. At the first endpoint
$(I+W_4^{(0)}/q)(I+W_3/q)=0$. This kills every earlier first variation,
and perturbing the last matrices directly gives zero variation at their
zero inputs.

To see the Hessian, denote the normalized readout rows by $e_c$ and the
final state by $h$. At the stationary family the first logit variation
$\langle e_c,\delta h\rangle$ is common to all classes. The softmax
Hessian kills a common shift. The second variation of the logit is
$2\langle\delta e_c,\delta h\rangle+\langle e_c,\delta^2h\rangle$,
since $h=0$. The second term is common too. The entire loss Hessian
quadratic form thus equals

$$
\frac{2}{4704}\sum_{(a,b')\in S}\sum_c
(1/97-\mathbf1_{c=a+b'})\langle\delta e_c,\delta h_{a,b'}\rangle .
$$

It is identically zero at $W_4^{(0)}$. At $W_4^{(1)}$, choose a token
$j$ with $0<n_j<97$ occurrences as a left operand. Such a token exists
because $4704=48\cdot97+48$. Vary only its raw row, by the unit vector
$v=(e^{\rm basis}_0-e^{\rm basis}_2+e^{\rm basis}_{16}-e^{\rm basis}_{18})/2$
using zero-based channel numbers. Both $v$ and $Rv$ belong to the range
of $B$, are perpendicular to $\mathbf1$ and to the common embedding, and
are perpendicular to one another. The readout variation is $v/D$ in
row $j$. The hidden input variation is
$(\mathbf1_{a=j}v+\mathbf1_{b'=j}Rv)/(\sqrt2D)$. Only the left term
survives the inner product. The Rayleigh quotient becomes

$$
\frac{\sqrt2\,d_1d_2}{4704D^2}
(1+b/q)(1+\tau b/q)
\left(\frac{n_j}{97}-\mathbf1_{(j,0)\in S}\right).
$$

Use $\tau=1$ for a positive parenthesis at the right and $-1$ otherwise.
The resulting quotient is positive. Here are explicit conservative
bounds for its size.

* $1/31<\tanh(1/30)<1/30$ follows from
  $e^{1/15}>1+1/15$ and $\tanh(t)<t$ for $t>0$.
  Since $1<e^{1/5}<1/(1-1/5)$, we have $4/9<\sigma(x)<1/2$.
  Thus $0.08<p<0.1$, $r>0.99$, $D<0.101$ and $D^{-2}>99$.
* $\phi'(x)=(1-\tanh^2(x/6))\sigma(x)-p(1-\sigma(x))$
  exceeds $(899/900)(4/9)-0.1(5/9)>0.38$. With
  $|\alpha_i|<0.41$ and $\beta_i>1$ this gives $d_i>2.8$.
* $|(1+b/q)(1+\tau b/q)|\ge b^2/q^2-1=
  2/((1+\epsilon)q^2)-2>12000$. The final absolute parenthesis
  is at least $1/97$.

Consequently the quotient exceeds
$1.4\cdot99\cdot2.8^2\cdot12000/(4704\cdot97)>28.57$.
The largest Hessian eigenvalue varies continuously from zero to at
least this value. For **any fixed $\eta\ge0.1$**, some member of the
family has a unit eigenvector $v_*$ of eigenvalue $2/\eta$.

### The gradient reverses to first order

At that member $\theta_*$ the derivative of the update maps $v_*$ to
$-v_*$. For a starting point $\theta_*+s v_*$, smoothness gives, for
every fixed $j$,

$$
T^j(\theta_*+s v_*)=\theta_*+(-1)^j s v_*+O(s^2),\qquad
g_j=(-1)^j(2/\eta)s v_*+O(s^2).
$$

Over any fixed positive block length $k$, the ratio
$\sum_{j<k}\|g_j+g_{j+1}\|^2/\sum_{j<k}\|g_j\|^2$ tends to zero.
For every fixed coefficient $c'$ the energy
$V=F-c'\eta\|\nabla F\|^2$ has zero first derivative at $\theta_*$.
Its quadratic term is unchanged by changing the sign of the direction.
Thus $V_0-V_k=O(s^3)$ while
$\eta\sum_{j<k}\|g_j\|^2=(4k/\eta)s^2+O(s^3)$.
For any fixed $K$ the same conclusion holds uniformly over the finite
choices $1\le k\le K$. No positive uniform $\gamma$ in (1) can cover
all weights satisfying the measured norm lower bounds, even allowing the
block length to vary up to $K$.

The [regression test](src/smoothness/stationary.rs) compares the analytic
quadratic form with centered differences of the full gradient on split 421
for the cancelling endpoint and both signs of the other endpoint. Run
`cargo test --release --locked stationary`. The test evaluates derivatives
at those points without running a different training rule. A proof for the
seeded trajectories would have to use properties beyond the raw group
norms, or allow longer waits or a different progress inequality.
