# Which GD statements survive exact real arithmetic?

A binary64 replay gives a reproducible trajectory. Could rounding alone explain
an increase in the loss? Can one exact gradient step really fix the last
mistake? The [interval calculation](src/smoothness/enclosure.rs) addresses
both questions. It uses the fixed unit step and no weight decay or momentum.

There are two starting rules.

* At epoch zero, generate the original training set and the **real**
  Box–Muller weights from the integer stream. Continue the interval state
  through every requested step without resetting any coordinate.
* For a positive epoch, read the saved weights as **exact dyadic inputs**
  to a new local calculation. Each interval may also be expanded by a
  nonnegative radius. The check covers every real starting point in that
  box. A separate checkpoint never tightens an interval from an earlier
  state.

In either case the checker encloses all 7,200 partial derivatives of the
mean training loss. Subtract each interval from its corresponding weight
interval and evaluate the network again. A reported positive minimum
margin means **strictly** correct on every input in that split throughout
the starting box at the indicated step. An unresolved sign is recorded
separately. Only the 4,704 training examples contribute to the update.

For a single state, [the error report](src/smoothness/enclosure/gaps.rs)
checks that the largest lower endpoint of the 97 logits exceeds every
other upper endpoint on each pair. If any winner is unresolved, the
command fails. It accumulates 96 training averages, one for each
nonzero offset of a rival class from the correct answer. Each incorrect
pair gets three intervals in units of $2^{-96}$ for its margin, the
average at this offset, and their difference. With `boundary=true`
only the raw weight normalizations use their limits as the common raw
scale tends to infinity. See [the sublevel obstruction](compact_descent.md#can-a-bad-fixed-point-have-small-training-loss).
The regular `enclosure` command always applies the original GD rule.

## How sensitive is the path to rounding the first step?

The [first-step checker](src/smoothness/enclosure/first.rs) compares
the original weights and the weights after one binary64 step with
intervals from the real initialization and one full GD update. For
each coordinate subtract the binary64 value from the enclosure to
obtain $[l,u]$. Then $\max(0,l,-u)$ and $\max(u,-l)$ bound the absolute
error from below and above. Taking maxima over the 7,200 coordinates
gives bounds on the maximum norm of the error.

For a diagnostic, round the midpoint of each first-step interval to
binary64. The interval endpoints are in units of $2^{-96}$, so this
requires rounding their integer sum once and scaling by $2^{-97}$.
To test if this is the closest representable number to the exact
coordinate, take the two adjacent floating-point neighbors and their
midpoints with the candidate. Count a success only when the entire
interval lies strictly between those midpoints. On seed 839559434 this
certifies 7,192 coordinates. For the other eight the test is inconclusive.
The maximum error of this rounded vector is below $5.523\cdot10^{-17}$.

The [sensitivity calculation](src/smoothness/blocks/rounding.rs)
continues the standard and midpoint vectors with identical binary64
GD. It checks the original loss and gradient norm against the recorded
history and the original weights against saved checkpoints at 467 and
the terminal epoch when reached. Later differences are measurements
of sensitivity to a single rounding change. Further rounding is common
to the two procedures and its accumulated error is unknown.

### How much separation can a failure tolerate?

With `failure_boxes=true`, the [box checker](src/smoothness/enclosure/failures.rs)
collects the distinct pairs from the failure log through the requested
horizon. It requires a failure at every epoch including epoch zero.
At each epoch it sorts these pairs by a scalar estimate of the winning
rival's lead at the reference weights. This is a search order only.
For acceptance, the interval forward pass must show that **one fixed
rival on one fixed pair** wins against the correct answer throughout
the whole box at that epoch.

Each coordinate may move independently within radius $2^{-k}$.
Start at $k=18$. If no candidate succeeds, increase $k$ and try the
smaller radius. The last radius is valid at every earlier epoch by
inclusion. This procedure gives a sufficient radius and makes no
optimality claim. The lead lower bound and the distance upper bound
between the two binary64 calculations are integers in units of $2^{-96}$.
At epoch zero both use the original binary64 initialization for this
distance comparison. The real seeded vector is checked separately in
the first-step report.

If the maximum of all distance upper bounds is within the final
radius, the same witnesses exclude a perfect table on the diagnostic
path. To exclude the real trajectory this way one would need to bound
its distance from the reference **at every epoch**. None of the box
tests assumes or proves propagation from one epoch to the next.

For seed 839559434 the exponent reached 18, 19, 20, 21, 22, 23 and
24 at epochs 0, 22, 439, 464, 496, 1,773 and 18,280 respectively.
The smallest accepted advantage was
$3889643848780865142353915/2^{96}$.
The largest distance upper bound was
$12328894250996465664/2^{96}$. Compare the latter to the **final**
radius in integer units. Since

$$
383\cdot12328894250996465664 < 2^{72}=2^{96}\cdot 2^{-24},
$$

the diagnostic path stays inside every certified box even after
shrinking all earlier boxes to that common radius.

## What is being compared?

Write $g_j=\nabla F(\theta_j)$, where $F$ is mean training cross-entropy.
With $\theta_{j+1}=\theta_j-g_j$ the signed quantity in the report is

$$
R_j=F(\theta_j)-F(\theta_{j+1})-\tfrac12\|g_j\|^2.
$$

A nonnegative lower endpoint proves half descent. A strictly negative
upper endpoint refutes it. Neither outcome is needed to compute the next
box. The last two columns bound the sum of the squared gradient norms
from the start **through the next state**, inclusive. Thus two updates
give bounds on three squared norms.

There is a way to use this short calculation even for blocks of unlimited
length. Suppose an infinite partition of the original trajectory into
adjacent blocks from epoch zero pays a fixed $c>0$ times the squared
gradient norms on each block, using the loss as energy. Take any prefix
of $m$ gradients. At the first block boundary $s\ge m$,
[the telescoping argument](convergence.md#what-would-a-variable-number-of-steps-buy-us)
and nonnegative loss give

$$
c\sum_{j=0}^{m-1}\|g_j\|^2\le
c\sum_{j=0}^{s-1}\|g_j\|^2\le F(\theta_0)-F(\theta_s)\le F(\theta_0).
$$

Hence a verified upper endpoint for $F(\theta_0)$ divided by a positive
lower endpoint of the prefix sum bounds **every** such coefficient.
The same restriction applies to any single block starting at zero that
reaches or passes $m$.

## What fails on the original seeds?

These are outward enclosures from the real initialization. Seeds 39
and 54 exhibited an early increase and a large initial gradient
respectively. We also included the tuning seed 421 and two extreme
initial group witnesses with large second gradients. Selection used
binary64 measurements on the 500 epoch-100 runs.
Only two **updates** are used here. The third gradient is evaluated at
the resulting enclosed state.

| Seed | Upper bound on $F_0$ | Interval for $F_1$ | Interval for $F_2$ | Lower bound on $\sum_{j=0}^2\|g_j\|^2$ |
| ---: | ---: | ---: | ---: | ---: |
| 39 | 24.764 | [13.46929, 13.46931] | [13.82303, 13.82305] | 164.909 |
| 54 | 25.035 | [13.34812, 13.34813] | [10.43367, 10.43369] | 89.027 |
| 2859140805 | 24.130 | [15.89504, 15.89505] | [11.53280, 11.53282] | 205.249 |
| 650495152 | 24.971 | [14.29169, 14.29170] | [11.37447, 11.37449] | 207.853 |
| 421 | 24.909 | [13.18752, 13.18753] | [10.49542, 10.49544] | 57.43 |

Three consequences concern the original GD rule.

* **One-step descent fails.** On seed 39, $F_2-F_1>0.3537$.
  Thus a Lipschitz bound of two or less for the gradient on that
  step would contradict the descent lemma at unit step. In fact
  $\|g_1\|^2<41.04$ forces a Lipschitz constant greater than
  $2+2(0.3537)/41.04>2.017$ on the segment. This uses
  $F_2-F_1\le (L/2-1)\|g_1\|^2$, obtained by integrating the gradient
  along the step.
* **Waiting longer has a limit.** On seed 54, $\|g_0\|^2>64.156$.
  Half of this exceeds $F_0$ already. No block of any positive length
  starting at zero can pay half the squared gradient cost. For seed
  2859140805 the three-gradient bound gives
  $c<24.130/205.249<0.118$. In particular even $1/8$ is impossible for
  a partition from zero. This leaves the $1/128$ tests open.
* **The corrected energy can go negative.** For seed 2859140805,
  $\|g_1\|^2>156.712$ and
  $V_1=F_1-\|g_1\|^2/4<15.89505-156.712/4<-23.28$.
  If $V$ never increased along any proposed infinite chain of boundaries
  starting at one, then at every such boundary $j$ we would have
  $\|g_j\|^2=4(F_j-V_j)>93.12$ since $F_j\ge0$. This contradicts
  convergence of the gradients to zero. It rules out using a fixed
  block length at *every* start together with the desired limit.
  Selected boundaries can skip epoch one.

These obstructions to the proposed descent bounds leave the question
of stationarity open.

## Can the final error disappear in a single real step?

Take the saved seed-421 weights after 1,204 updates. Include all real
vectors within $2^{-60}$ of them **in each raw coordinate**, using
$2^{36}$ integer units of expansion. Before the update all 4,704 training
answers are strict, exactly one held-out answer loses and none of the
signs is unresolved. After one exact-real update all 9,409 answers are
strict throughout the box. The minimum held margin goes from an interval
inside $[-0.002964,-0.002963]$ to one inside $[0.000321,0.000782]$.
The lower bound on $R$ exceeds $0.0000208$.

At the separate epoch-467 checkpoint on the same run, a real step
increases loss from below 3.035063 to above 3.036646. At epoch 100,000
a real step gives $R>1.69\cdot10^{-9}$ and keeps all predictions strict.
These local calculations do not certify arrival at either checkpoint.
Interval propagation eventually widens the boxes. For example the
same epoch-1,204 calculation with radius $2^{-52}$ leaves the next
held-out margin unresolved.

## How are the numerical bounds obtained?

### Integer intervals

The standard [endpoints](src/smoothness/enclosure/interval.rs) are signed integers
in units of $1/S$, with $S=2^{96}=79228162514264337593543950336$.
Decode normal and subnormal binary64 weights from their bits. Right shifts
round down, and negating a floor of a negative gives a ceiling. Addition
and subtraction are exact on this grid.

For a product write $x=2^{64}h_x+l_x$ for an integer endpoint,
$0\le l_x<2^{64}$, and likewise for $y$. The downward integer product is

$$
\left\lfloor\frac{xy}{S}\right\rfloor =
2^{32}h_x h_y+
\left\lfloor
\frac{h_x l_y+h_y l_x+\lfloor l_x l_y/2^{64}\rfloor}{2^{32}}
\right\rfloor .
$$

The omitted fractional part of the inner division is less than one, so
it cannot change the outer floor. Use the relevant corners of each
interval pair. For squares of intervals containing zero use zero as the
lower endpoint. For a positive denominator $x$ compute
$\lfloor 2^{192}/x\rfloor$ by starting at $2^{120}$ and appending 18
base-16 digits of long division. Adding one gives a safe upper bound.

Endpoint magnitudes are limited to $2^{122}$. The high halves have
magnitude at most $2^{58}$. Each cross term is at most $2^{122}$ in
magnitude and the carry is below $2^{64}$. The low product fits unsigned
128 bits. The scaling of the leading term and the final signed addition
are checked. A long division remainder times 16 is below $2^{126}$.
The quotient times 16 is checked and has four zero low bits before a
digit is added. A range error stops the calculation. The reproduction
also compares an overflow-checked build.

### Elementary functions

The [inverse square root](src/smoothness/enclosure/elementary.rs)
uses a floating estimate and one Newton correction to propose a bracket
for each positive endpoint $x$. Integer inequalities must verify
$x l^2\le1\le x u^2$ with $0\le l\le u$ before returning it. Widen until
both inequalities hold. Reversing endpoints accounts for monotonicity.
No precision assumption about the proposed estimate is required.

For $x\ge0$ evaluate $e^{-x}$. If $x\ge96$ then $e^{-x}<1/S$ because
$e>2$. Otherwise halve $x$ until $t=x/2^k\le1/8$. Evaluate the alternating
series through degree 16 on this interval, expand by one grid unit, then
square $k$ times. Indeed $(1/8)^{17}/17!<1/S$. Use
$\sigma(x)=1/(1+e^{-x})$ for nonnegative inputs, symmetry for negative
inputs, and $\tanh(x/6)=2\sigma(x/3)-1$.

For a positive endpoint factor out an integer power of two to leave
$1\le y\le2$. Set $z=(y-1)/(y+1)\le1/3$. Integrating the geometric
series for $2/(1-z^2)$ gives
$\log y=2\sum_{j\ge0}z^{2j+1}/(2j+1)$.
After degree 63 the tail is at most
$2(1/3)^{65}/(65(1-1/9))<1/S$. The same calculation bounds $\log 2$.

### From the seed to the first input

Use the high 24 bits of each pair of draws from the
[initial stream](src/data.rs), divided by $2^{24}$, to obtain $u,v$.
The [real initializer](src/smoothness/enclosure/initial.rs) uses
$r^2=-\log(1-u)/16$, since the variance is $1/32$. If $u=0$ both
coordinates are zero. Otherwise multiply $r^2$ by its inverse square
root and use $r\cos(2\pi v),r\sin(2\pi v)$.

For completeness, $4\arctan(1/5)-\arctan(1/239)=\pi/4$. The tangent
of twice the first angle is $5/12$ and doubling again gives $120/119$.
Subtracting the second angle gives tangent
$(120\cdot239-119)/(119\cdot239+120)=1$. The resulting angle is positive
and less than $4/5<\pi/2$. Use 20 terms of the alternating series for
each arctangent. The remainder is at most $(1/5)^{41}/41<1/S$.
The top two bits of the turn select a quadrant. The remaining angle is
below $\pi/2<2$. The cosine and sine polynomials through degrees 34 and
35 have remainders bounded by $2^{36}/36!<1/S$.

### The full gradient

The [interval network](src/smoothness/enclosure/network.rs) first computes
$y=v/\sqrt{10^{-5}+\|v\|^2/d}$, using $d=32$ for table rows and
$d=1$ for projection columns. The input is the normalized left embedding
plus the quarter-turned normalized right embedding, divided by $\sqrt2$.
Each of the four blocks adds half a normalized activation with $d=32$.
For $\phi(x)=6\tanh(x/6)\sigma(x)$ its derivative is
$(1-\tanh^2(x/6))\sigma(x)+\phi(x)(1-\sigma(x))$.

Dot the final state with the normalized table. For logits $z_c$ and
answer $a$ evaluate $Z=\sum_c e^{z_c-b}$ and $\log Z+b-z_a$.
When the answer dominates throughout the interval use $b=z_a$, so the
answer term is exactly one and $b-z_a=0$. Otherwise use the largest
upper endpoint. The logit derivative is $e^{z_c-b}/Z-\mathbf1_{c=a}$,
with the answer component evaluated as $-(Z-1)/Z$ in the dominant case.

Propagate these components through the tied readout and four residual
blocks in reverse order. For normalization and incoming vector $q$ the
pullback is $(q-y\langle y,q\rangle/d)/\sqrt{10^{-5}+\|v\|^2/d}$.
The projection derivative contributes the branch cotangent times the
transpose of the block input. Add both the readout and input contributions
to each tied row before its normalization pullback. Divide by 4,704.
The scalar checker uses ordinary safe Rust with integer endpoints. Its
tests compare all partials on a small batch with the original Kernite
0.11.0 training path. The checker is separate from the Lean kernel.

### How can we follow five steps without resetting?

At the stored epoch-675 state of seed 3003371809, the standard
enclosure of $F_2$ is already wider than $10^{-6}$, where the
subscript counts steps from that state. At step three the lower
bound on one softmax sum reaches zero and the calculation stops.
The [extended check](src/smoothness/enclosure/network/extended.rs)
keeps the same draw, forward pass, loss and pullback. It represents
each endpoint in units of $2^{-192}$ until it prints the outward
rounded bounds in units of $2^{-96}$.

The [integer operations](src/smoothness/enclosure/network/extended/fixed.rs)
use four 64-bit words per magnitude. Multiplication accumulates
eight words. One product, one existing word and one carry fit in
128 bits because $(2^{64}-1)^2+2(2^{64}-1)=2^{128}-1$.
The bottom three words give the remainder on division by $2^{192}$.
If it is nonzero, increase the absolute quotient by one for a
negative lower bound or a positive upper bound. Check the high
words before narrowing. A scalar division uses long division
with a remainder smaller than the 64-bit divisor.

For $x>0$, floating point proposes an inverse or an inverse square
root. After three Newton corrections, expand a bracket $[l,h]$
until $0\le l\le h$ and the integer checks give $xl^p\le1\le xh^p$,
using $p=1$ or $p=2$ respectively. The left product is rounded up
and the right one down. Only these checks justify the bracket.

The [series](src/smoothness/enclosure/network/extended/elementary.rs)
use the same reductions as above. Each omitted tail is smaller
than one extended unit, which we add on both sides.

| Function or reduction | Upper bound on absolute truncation error |
| --- | --- |
| $e^{-t}$ on $[0,1/8]$ through degree 32 | $2^{-99}/33!$ |
| Logarithm through degree 127 in $z$ | $2\cdot3^{-129}/(129(1-1/9))$ |
| Arctangent through degree 83 | $5^{-85}/85$ |
| Sine and cosine through degrees 63 and 62 | $2^{64}/64!$ |

For $t\ge192$, $0<e^{-t}<2^{-192}$. The input factor $1/\sqrt2$
and the normalization offset $1/100000$ are also enclosed at the
higher precision. The maximum width of the final loss interval in
the [five-step example](README.md#can-the-energy-decrease-during-several-consecutive-loss-increases)
is below $7.47\cdot10^{-11}$. This precision gives no fixed
guarantee about the number of resolvable future steps.
