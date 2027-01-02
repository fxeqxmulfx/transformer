# Can two longer chords pay for a steep update?

Losses $1,4,0,0,\ldots$ look like a bad start to a descent proof.
They are possible under unit gradient descent. Try the scalar loss

$$
P(x)=\big[(2x+1)(1-3x/2+31x^2/8+35x^3/8)\big]^2 .
$$

At zero the expression inside the square is one and its derivative
is $1/2$, so $P'(0)=1$. At $-1$ they are $-2$ and $1/8$, giving
$P'(-1)=-1/2$. At $-1/2$ the expression vanishes. Thus the iterates
are $0,-1,-1/2,-1/2,\ldots$ with the losses above. This is a check
on an abstract implication. All Nano runs retain their original
initializations and unit GD rule.

## Which two chords fit together?

Use a real objective $F$, $F_t=F(x_t)$, $g_t=\nabla F(x_t)$,
$S_t=\|g_t\|^2$ and $x_{t+1}=x_t-g_t$. The two-step displacement
starting at $t+1$ and the three-step displacement starting at $t$ are

$$
u=g_{t+1}+g_{t+2},\qquad v=g_t+u.
$$

Both chords end at $x_{t+3}$. We use positive sums, so the actual
motion is by $-u$ and $-v$. A pair alone can miss an oscillation.
For $F(x)=x^2$ and $x_0=1$, the iterates alternate between $1$ and
$-1$. Every two-step displacement vanishes while every gradient
has magnitude two. The three-step displacement has magnitude two.

For a pair beginning at $j$ consider
$V_j=F_j+F_{j+1}-S_j/2$. If $d=g_j+g_{j+1}$ then
$2\langle g_j,d\rangle=S_j-S_{j+1}+\|d\|^2$.
This is why subtracting $S_j/2$ works. The difference
$V_j-V_{j+1}$ contains exactly the correction needed to isolate
the square of $d$. For the triple we start with $F_t+F_{t+1}+F_{t+2}$.
Its difference is $F_t-F_{t+3}$. Add three copies of $V_{t+1}$ to get

$$
E_t=F_t+4(F_{t+1}+F_{t+2})-\tfrac32 S_{t+1}. \tag{1}
$$

## How much descent suffices?

With $x_j-d=x_k$, define the signed surplus at coefficient $L$ by

$$
C(j,k,L)=F_j-F_k-\langle g_j,d\rangle+\tfrac L2\|d\|^2. \tag{2}
$$

If the gradient is $L$-Lipschitz along this chord, then
$C(j,k,L)\ge0$. Indeed
$F_j-F_k=\int_0^1\langle \nabla F(x_j-sd),d\rangle\,ds$,
and the integrand is at least
$\langle g_j,d\rangle-Ls\|d\|^2$.
The surplus can be nonnegative even when that Lipschitz estimate fails.

Write $A_t=C(t+1,t+3,1/2)$ and $B_t=C(t,t+3,5/4)$.
The pair identity above gives
$V_{t+1}-V_{t+2}=A_t+\|u\|^2/4$.
The triple gives
$F_t-F_{t+3}=B_t+\langle g_t,v\rangle-5\|v\|^2/8$.
Adding three copies of the first identity to the second leaves the
following quadratic terms

$$
\begin{aligned}
\langle g_t,v\rangle-\tfrac58\|v\|^2+\tfrac34\|u\|^2
 &= \tfrac38 S_t-\tfrac14\langle g_t,u\rangle+\tfrac18\|u\|^2\\
 &= \tfrac14 S_t+\tfrac18\|g_t-u\|^2 .
\end{aligned}
$$

This explains the factor three. It completes a square, giving the exact
identity

$$
E_t-E_{t+1}=\tfrac14 S_t+\tfrac18\|g_t-u\|^2+3A_t+B_t. \tag{3}
$$

The constants are one sufficient choice. The proof places no upper
bound on the curvature of the first individual update. For the scalar
example, $E_0=1+4\cdot4-3/8=16.625$, $E_1=4$, $E_2=0$. For the
two-cycle, $E_t=9-6=3$ and (3) cannot pay even $S_t/4=1$.

## What would imply an infinite limit?

For the normalized Nano objective the [loss and the gradient are
bounded uniformly across all splits](global_smoothness.md#4-does-the-actual-tied-addition-objective-qualify).
Use $F_t\ge m$ and $S_t\le M$, so $E_t\ge9m-3M/2$. It suffices
that for some finite $b$,

$$
\sum_{t<n}(3A_t+B_t)\ge-b\quad\text{for all }n . \tag{4}
$$

Add the sum on the left to $E_n$. By (3) this adjusted energy decreases
by at least $S_t/4$ and is bounded below by $9m-3M/2-b$. Thus
$\sum_{t<n}S_t\le4(E_0-9m+3M/2+b)$, so the gradients tend to zero.
This allows negative individual surpluses.

A second sufficient condition uses only losses and norms,

$$
E_t-E_{t+1}\ge S_t/4\quad\text{for every }t. \tag{5}
$$

Now sum (5) directly. Either argument works starting at any fixed
epoch by reindexing. The [Lean module](../../src/Transformer/Rotate90/CapriNanoVersionTwo/PairedChords.lean)
checks (3), the implications of (4) and (5), and the rising-loss
sequence. Neither infinite hypothesis is established for the seeds.

## What can a finite log decide?

The [checker](src/smoothness/blocks/paired.rs) uses the exact binary64
values of each loss and gradient norm in units of $2^{-192}$ after
squaring the norm. It checks (5) and a stronger inequality sufficient
for $3A_t+B_t\ge0$ regardless of the gradient directions. By the
triangle inequality and Cauchy–Schwarz the slack in (3) is at most
$3(S_t+S_{t+1}+S_{t+2})/8$. Add this amount to the right of (5).
Only (5) itself requires no assumption that the logged data satisfy
the exact GD update for the comparison to have its stated meaning.

At the last recorded epoch $N$ the final available energy is $E_{N-2}$.
There are $N-2$ comparisons, with starts $0,\ldots,N-3$. If the last
one fails, the reported suffix start $N-2$ has zero comparisons. The
checker also compares $9F_t$ at exactly the same starts and coefficient.
For each energy it asks if a partition from zero to $N-2$ pays $S_t/4$
summed over every covered update. A constant shift keeps the integer
representation nonnegative without changing any difference.
Blank block limits indicate failure even with one block over the whole
range. The final two updates never enter the paid sum.

## Does the square in (3) matter on a real trajectory?

Start at the saved dyadic weights of seed 3003371809 at epoch 675.
The [extended calculation](real_steps.md#how-can-we-follow-five-steps-without-resetting)
propagates five exact-real updates in one interval computation. At
each of the three available starts, first compute

$$
R_t=F_t+3F_{t+1}-4F_{t+3}
 -\tfrac32(S_{t+1}-S_{t+2})-\tfrac14 S_t .
$$

Subtracting the two expressions in (1) cancels $4F_{t+2}$ and one
copy of $F_{t+1}$, giving $R_t=E_t-E_{t+1}-S_t/4$. Next compute
$Q_t=\|g_t-g_{t+1}-g_{t+2}\|^2/8$ from all 7,200 coordinates.
By (3), $R_t-Q_t=3A_t+B_t$. The report gives both endpoints for
the drop, $R_t$, $Q_t$ and $R_t-Q_t$ on the row for step $t+3$.

At the first start, $R_t>0.00748$ and $Q_t>0.00873$, with
$-0.001253<R_t-Q_t<-0.001252$. The same sign pattern occurs
twice more. Discarding the square loses all three successful
comparisons. This tests a finite local trajectory. The starting
state comes from binary64 replay, so these inequalities do not
assert that the exact-real trajectory from the seed reaches it.
