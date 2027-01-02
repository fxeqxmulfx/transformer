# How does a width-32 network represent 97 sums?

At the first solution on seed 421, keeping three frequency pairs in the
**actual logits** preserves 9,407 of 9,409 predictions. Removing them
leaves 28 correct. The same number of pairs suffices to solve every row
on seed 0. The selected frequencies differ across seeds.

## One character already separates the sums

Write $\chi_k(x)=e^{2\pi i kx/97}$. For the addition target $s=a+b$
modulo 97 we have

$$
\chi_k(s)=\chi_k(a)\chi_k(b).
$$

Thus the table of one complex character is an outer product of two
vectors. Its rank is one. This is the addition case of Proposition 2
in the [flat-spectrum note](../../review/flat_spectrum.md).
The [spectrum of an arbitrary readout](../../src/Transformer/Grokking/FlatSpectrum/AddReadoutSpectrum.lean)
is already formalized in Lean.

A real score $z_{a,b}(c)=\cos(2\pi k(c-s)/97)$ has a strict maximum at
$s$ for every $1\le k\le48$. Indeed, equality with its value 1 at $s$
would require $97\mid k(c-s)$. Since 97 is prime this forces $c=s$.
For nonnegative weights $w_k$, at least one positive, the margin against
a rival $s+d$ with $d\ne0$ becomes

$$
\sum_{k=1}^{48}w_k(1-\cos(2\pi kd/97))>0.
$$

The worst margin for a unit-weight single pair is only
$1-\cos(2\pi/97)\approx0.00210$. A mixture can separate a rival that is
close in one phase but far away in another. Any perturbation whose
range across classes in each row is below the smallest ideal margin
preserves every prediction.

Can Nano produce such a score using its own tied weights and bounded
activation? The [one-pair construction](character_construction.md)
realizes a perturbed cosine with a uniform margin above 0.029 on all
inputs, with the original width, depth, residual connections and epsilon.

The [loss bound](cosine_capacity.md) explains why a third pair is
necessary for sufficiently small cross-entropy even though one pair
can separate every answer. It uses the training mask to bound the
possible amplitudes for arbitrary network weights.

The exact target in one-hot coordinates uses a different readout. For
$d=c-s$, the centered target $\mathbf1_{d=0}-1/97$ equals
$\sum_{k=1}^{96}\chi_k(d)/97$ by summing a geometric progression.
All 96 nonconstant Fourier coefficients are equal. This flatness is a
property of the full one-hot representation. Strict classification only
asks which logit is largest.

## Which fraction can be shift aligned?

Center the model logits across classes in each row and put
$v_{ab}(d)=z_{ab}(s+d)$. Write $H$ for the average of $v_{ab}$ over all
$97^2$ pairs. The orthogonal projection of the score matrix $Z$ onto
matrices of the form $C_{ab,c}=H(c-a-b)$ is given by exactly this mean,
since the best common value in squared error at each offset is its
average. Thus $\langle Z,C\rangle=\|C\|_F^2$. The reported coherent
fraction is $\rho=\|C\|_F^2/\|Z\|_F^2$.

Set $\lambda_k=97^{-1}\sum_d H(d)\overline{\chi_k(d)}$. The Fourier
coefficient of the corresponding unshifted row of $C$ is
$\lambda_k\overline{\chi_k(a)}\overline{\chi_k(b)}$.
The conjugation follows from using a negative exponent in the transform.
For the real matrix, frequencies $k$ and $97-k$ form one pair.

Here is a width constraint even in the presence of residual errors. The
rows of $Z$ belong to the centered readout space $V$ of dimension at
most 32. Let $P_V$ project onto this space and $f_k=\chi_k/\sqrt{97}$.
Put $h_k=\|P_V f_k\|^2$. Then $0\le h_k\le1$ and
$\sum_k h_k=\dim V\le32$ by taking the trace in an orthonormal basis.
Assume $\|C\|_F>0$. Cauchy–Schwarz gives

$$
\|C\|_F^4=\langle Z,CP_V\rangle^2\le\|Z\|_F^2\|CP_V\|_F^2 .
$$

Every shift occurs 97 times. Expanding the squared norm of the
projected shifts cancels the cross terms between different frequencies
because $\sum_s\chi_{k-j}(s)=0$ for $k\ne j$. Consequently

$$
\rho\le\frac{\|CP_V\|_F^2}{\|C\|_F^2}
=\frac{\sum_k h_k|\lambda_k|^2}{\sum_k|\lambda_k|^2}
\le\frac{\sum_{k\text{ in the largest 16 pairs}}|\lambda_k|^2}
         {\sum_k|\lambda_k|^2}.
$$

The last inequality allocates the available 32 units of weight to the
largest 32 terms, which can be chosen in conjugate pairs. Thus a flat
nonconstant profile would imply $\rho\le32/96=1/3$. A perfectly aligned
profile must use at most 16 pairs. Conversely, high coherent energy
alone gives no uniform bound on the worst row.

## What does the intervention measure?

The [probe](src/additive_spectrum.rs) ranks pairs by the squared Fourier
amplitude of the mean **training** profile. It projects each row's own
scores onto the leading pairs, then separately onto their complement.
Projection commutes with cyclic shifts. Using the true sum to align a row
and undoing that shift gives exactly the projection of the unaligned
logits. A regression test compares the two for all 97 shifts.
The mean profile is never substituted for a row's logits.

For one pair, let $u_{ab,k}$ be the coefficient of the aligned row.
Its coherence is $|\lambda_k|^2/\operatorname{mean}_{ab}|u_{ab,k}|^2$.
This is the energy fraction of that mode explained by the corresponding
rank-one character table. The readout share is computed independently
by transforming the 97 normalized embeddings along the token axis and
summing over the 32 channels, excluding the constant frequency.
For pair power fractions $p_k=2|\lambda_k|^2/\sum_j|\lambda_j|^2$,
the reported effective pair count is $1/\sum_{k=1}^{48}p_k^2$.
A uniform distribution over $m$ pairs gives $m$.

Two sufficient margin tests accompany the exact score counts. The
first subtracts the largest within-row range of the residual from the
minimum margin of the mean training profile. For the second, define

$$
E_{ab}(d)=v_{ab}(0)-(v_{ab}(d)+v_{ab}(-d))/2,\qquad
O_{ab}(d)=(v_{ab}(d)-v_{ab}(-d))/2.
$$

The smaller of the two margins at $\pm d$ is $E_{ab}(d)-|O_{ab}(d)|$.
So $\min_d(\min_{ab} E_{ab}(d)-\max_{ab}|O_{ab}(d)|)$ is a lower
bound on the worst margin. A nonpositive bound is inconclusive. The
probe checks both inequalities, the width constraint, Fourier inversion
and Parseval's identity against the recorded binary64 scores.

## Does cross-entropy favor every cosine?

Index the classes by their offsets $d$ from the sum. For training row
$r$ let $p_{r,d}$ be its softmax probability. Write $\bar p_d$ for the
training mean and $q=1-\bar p_0=\sum_{d\ne0}\bar p_d$. Increase the score
of offset $d$ on **each** row by $s\cos(2\pi kd/97)$. Differentiating
the log-sum-exp minus the correct score at $s=0$ gives

$$
f_k=-\frac{dF}{ds}(0)
=1-\sum_d\bar p_d\cos(2\pi kd/97)
=\sum_{d\ne0}\bar p_d(1-\cos(2\pi kd/97)).
$$

Every summand is positive for $1\le k\le48$ and finite scores. The
smallest possible factor is $1-\cos(2\pi/97)$, since multiplication by
$k$ permutes nonzero residues. For every such $d$, the nonconstant
characters sum to $-1$, so the 48 real cosines sum to $-1/2$. Hence

$$
1-\cos(2\pi/97)\le f_k/q\le2,\qquad
\sum_{k=1}^{48} f_k/q=97/2 .
$$

The [Lean proof](../../src/Transformer/Rotate90/CapriNanoVersionTwo/CosineForces.lean)
computes the derivative at every real $s$ for a row of finite scores.
It writes the loss as
$\log\sum_d\exp(z_d-z_0-s(1-\operatorname{Re}\chi_k(d)))$.
Subtracting the shifted correct score inside the exponential gives
this formula without changing cross-entropy. The force sum in Lean
includes all 97 frequencies. Frequency zero contributes zero and
the two members of a conjugate pair have equal real parts, giving
the factor of two above.

Strict descent for a nonzero cosine even holds for a composite
modulus. Offset one alone gives a strictly positive summand. A
single mode then separates every class only if its frequency is
coprime to the modulus.

The bounds for modulus 97 hold for any training split. Uniform rival probabilities give
$f_k/q=97/96$ for every pair. The individual forces change as the
remaining probability becomes concentrated on particular offsets.

## What survives the map back to weights?

Put $R_{r,d}=p_{r,d}-\mathbf1_{d=0}$ and let $J_r$ send a parameter
perturbation to first-order changes in the 97 aligned logits. With
$n=4704$ the actual gradient is $g=n^{-1}\sum_r J_r^\top R_r$.
Consider two common profiles $A$.

* The **aligned** profile is the training mean $\bar R$.
* The **flat** profile has $A_0=-q$ and $A_d=q/96$ elsewhere. It is
  $-97q/96$ times the centered one-hot target, with equal nonconstant
  Fourier coefficients.

For either choice the repeated profile and the remaining rows are
orthogonal in score space. For the mean this follows by summing the
residuals. For the flat profile the residuals sum to zero in the
correct column and their total across all other columns is zero.
Compute the two parameter vectors independently,

$$
u=\frac1n\sum_r J_r^\top A,\qquad
v=\frac1n\sum_r J_r^\top(R_r-A).
$$

They add to $g$ but can point almost opposite ways. To get a lower
bound that does not depend on the magnitude of the remainder, minimize
$\|u+\lambda v\|$ over $\lambda\ge0$. The squared norm is
$\|u\|^2+2\lambda\langle u,v\rangle+\lambda^2\|v\|^2$. Its minimum
occurs at $\lambda_*=\max(0,-\langle u,v\rangle/\|v\|^2)$ for $v\ne0$.
Take $\lambda_*=0$ for $v=0$. In particular,

$$
b=\|u+\lambda_*v\|\le\|g\|,
$$

since $\lambda=1$ is allowed. A positive uniform lower bound on $b/F$
before a first solution would give a gradient growth condition relative
to the loss. A bound on the score-space forces alone cannot establish
it. The direction of the remainder matters.

## Can probability alone certify the entire table?

For each of the 9,409 rows define $q_r=1-p_{r,0}$. A rival ties or
beats the correct class exactly when $q_r+p_{r,d}\ge1$. Pair opposite
offsets and set

$$
U=\max_{1\le d\le48}\left[
\max_r\left(q_r+\frac{p_{r,d}+p_{r,-d}}2\right)
+\max_r\frac{|p_{r,d}-p_{r,-d}|}2\right].
$$

For each row the larger rival probability is the half-sum plus half
the absolute difference. Thus $U$ bounds the maximum competition from
above, even when two different rows attain the two inner maxima.
The test $U<1$ suffices for a strict solution. Since $-\log x\ge1-x$
on $(0,1]$, the training loss satisfies $F\ge q$. A failed state
therefore satisfies $1/F\le1/q\le U/q$. This is the part that needs
information about generalization. Only the evaluation of $U$ and the
direct competition maximum uses held-out rows in the gradient probe.

## What remains to prove for training?

[Theorem E](../../src/Transformer/Grokking/FlatSpectrum/ConnectedRecovery.lean)
says that for a unit-modulus rank-one target, unique minimum-nuclear-norm
recovery from the observed entries is equivalent to connectivity of the
row–column graph and the presence of a perfect matching. The specialization
`forall_isMinOn_addKernel_iff_connected` applies to every additive character
above. Both tests passed for [all 4,294,967,296 seeded training graphs](README.md#can-the-observed-pairs-determine-every-additive-character).
The finite scan supplies the two hypotheses computationally. The
implication from those hypotheses to unique recovery is proved in Lean.

Nano v2 uses gradient descent (GD) on cross-entropy with a tied readout
and no weight decay. Showing that its trajectory learns the needed phases
and controls the residuals is a separate problem.
The [probability completion bound](probability_completion.md) gives a
quantitative sufficient condition using only training labels and the
character spectra of predictions across all inputs. No exact low-rank
assumption on those predictions is required.
The [descent criteria](convergence.md) describe what must also be
controlled to establish the gradient limit.
