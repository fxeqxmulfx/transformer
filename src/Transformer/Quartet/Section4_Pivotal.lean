module

public import Transformer.Quartet.Section4_Sequential

/-!
# Two-coordinate rounding for a backward contraction

An alternative to Quartet II (arXiv:2601.22813v2), §3.3 Algorithm 1
and §4. Fix the tensor and group scales before drawing any coordinates.
Within the two FP4 neighbors of each coordinate we may move a pair
together. At each move at least one coordinate reaches a neighbor. Choosing
the two endpoint probabilities to preserve the current point preserves the
original input mean through every subsequent step.

For a fixed reference matrix, compare projected error with independent
rounding at the same brackets. Its remaining independent variance is a
quadratic function of each unfinished coordinate. Adding it to the current
squared error leaves just one mixed term in the expected change. The
reference columns determine which sign of the paired move decreases it.
-/

@[expose] public section

namespace Transformer.Quartet.Pivotal

open scoped BigOperators

/-- Expectation of a move by `t` or `-s`, with probabilities inversely
proportional to the two distances to the ends of the feasible segment. -/
noncomputable def step (s t : ℝ) (f : ℝ → ℝ) : ℝ := (s * f t + t * f (-s)) / (s+t)

/-- The §4 alternative preserves both coordinates: use each one's current
value and its signed component of the direction. -/
theorem step_mean (s t x d : ℝ) (h : 0 < s+t) :
    step s t (fun u => x + u*d) = x := by
  unfold step
  field_simp [ne_of_gt h]
  ring

example : (0 : ℝ) < 1/4 + 1/2 := by norm_num

/-- Conditional variance of an independent final FP4 choice at point `x`
between its two dequantized neighbors. This vanishes at both endpoints. -/
def remainder (bounds : ℝ × ℝ) (x : ℝ) : ℝ := (x-bounds.1)*(bounds.2-x)

/-- The remaining variance equals the error of the endpoint coin. The
distances from the current input to the lower and upper endpoints give
the actual coin probabilities in `step`. -/
theorem endpoint_variance (l x h : ℝ) (hl : l ≤ x) (hh : x ≤ h) :
    step (x-l) (h-x) (fun u => u^2) = remainder (l,h) x := by
  by_cases eq : l = h
  · have same : x = l := by linarith
    simp [step, remainder, same, eq]
  · have pos : 0 < (x-l) + (h-x) := by grind
    unfold step remainder
    field_simp [ne_of_gt pos]
    ring

example : (1/2 : ℝ) ≤ 3/4 ∧ (3/4 : ℝ) ≤ 1 := by norm_num

/-- One output's current squared residual plus its remaining independent
rounding variance from these two lanes. Other lanes' terms are constant
through this move. The column entries are `a,b`; `dx,dy` are decoded steps. -/
def potential (r a b : ℝ) (bx by' : ℝ × ℝ) (x y dx dy u : ℝ) : ℝ :=
  (r + u*(a*dx+b*dy))^2 + a^2 * remainder bx (x+u*dx) + b^2 * remainder by' (y+u*dy)

/-- Averaging cancels the linear term and both diagonal quadratic terms.
Only the cross term between the two moving lanes survives. -/
theorem step_identity (s t r a b : ℝ) (bx by' : ℝ × ℝ) (x y dx dy : ℝ) (h : 0 < s+t) :
    step s t (potential r a b bx by' x y dx dy) =
      potential r a b bx by' x y dx dy 0 + 2*s*t*dx*dy*(a*b) := by
  unfold step potential remainder
  field_simp [ne_of_gt h]
  ring

variable {D I : Type*} [Fintype D] [Fintype I]

/-- For §4's whole row objective, choose the sign of the direction after
seeing the reference columns. A nonpositive signed column inner product
makes the total expected potential decrease or stay fixed. -/
theorem projected_bound (s t : ℝ) (r a b : D → ℝ) (bx by' : ℝ × ℝ) (x y dx dy : ℝ)
    (hs : 0 ≤ s) (ht : 0 ≤ t) (h : 0 < s+t) (hsign : dx*dy*(∑ d, a d*b d) ≤ 0) :
    (∑ d, step s t (potential (r d) (a d) (b d) bx by' x y dx dy)) ≤
      ∑ d, potential (r d) (a d) (b d) bx by' x y dx dy 0 := by
  simp_rw [step_identity _ _ _ _ _ _ _ _ _ _ _ h]
  rw [Finset.sum_add_distrib, ← Finset.mul_sum]
  have bound := mul_nonpos_of_nonneg_of_nonpos (show 0 ≤ 2*s*t by positivity) hsign
  linarith only [show 2*s*t*dx*dy*(∑ d, a d*b d) ≤ 0 by convert bound using 1; ring]

example : (0:ℝ) ≤ 1 ∧ (0:ℝ) ≤ 2 ∧ (0:ℝ) < 1+2 ∧
    (1:ℝ)*(-1)*(∑ _d : Fin 2, (1:ℝ)*1) ≤ 0 := by norm_num

/-- With a scalar reference, direction `(b,-a)` preserves its dot product
on both branches of every paired move, before the last endpoint coin. -/
theorem scalar_cancellation (a b x y u : ℝ) :
    a*(x+u*b) + b*(y-u*a) = a*x+b*y := by ring

/-- Finite conditional transition weights. A state may include all earlier
coins and the remaining lane order. Terminal states can repeat themselves
so every path is evaluated at the same finite horizon. -/
noncomputable def iterate (q : I → I → ℝ) (f : I → ℝ) : ℕ → I → ℝ
  | 0 => f
  | n+1 => fun i => ∑ j, q i j * iterate q f n j

/-- A coordinate with unchanged conditional mean keeps its mean through
an adaptive sequence of paired moves and the last endpoint coin. -/
theorem iterate_mean (q : I → I → ℝ) (f : I → ℝ)
    (hf : ∀ i, ∑ j, q i j * f j = f i) (n : ℕ) : iterate q f n = f := by
  induction n with
  | zero => rfl
  | succ n ih => ext i; simpa [iterate, ih] using hf i

/-- Iterating a local expected-potential bound gives the initial bound on
terminal risk. At terminal states every lane is at an endpoint and its
remaining-variance term vanishes. At the original row the squared residual
is zero and the potential is the independent lane variance. -/
theorem iterate_bound (q : I → I → ℝ) (f : I → ℝ)
    (hq : ∀ i j, 0 ≤ q i j) (hf : ∀ i, ∑ j, q i j*f j ≤ f i) (n : ℕ) :
    ∀ i, iterate q f n i ≤ f i := by
  induction n with
  | zero => intro i; exact le_rfl
  | succ n ih =>
    intro i
    exact (Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (ih j) (hq i j)).trans (hf i)

example (f : Fin 1 → ℝ) : (∀ _i _j : Fin 1, (0:ℝ) ≤ 1) ∧
    ∀ i : Fin 1, ∑ j : Fin 1, (1:ℝ)*f j = f i := by simp

/-- Propagate the row bounds through the two stages of §4. At each lane,
`a,b` are sums of squared original entries over the corresponding operand
rows, and `va,vb` sum the FP4-bracket variances. At left state `i`, `energy`
is the summed realized left energy in that lane. Its mean is `a+va` since
the terminal coordinate laws are fixed. The resulting bound is the squared
Frobenius risk of independent rounding in every lane at the same scales. -/
theorem backward_bound (p left right : I → ℝ) (a b va vb : D → ℝ) (energy : I → D → ℝ)
    (hp : ∀ i, 0 ≤ p i) (hl : ∑ i, p i * left i ≤ ∑ d, va d * b d)
    (hr : ∀ i, right i ≤ ∑ d, energy i d * vb d)
    (he : ∀ d, ∑ i, p i * energy i d = a d + va d) :
    (∑ i, p i * (left i + right i)) ≤ ∑ d, (va d * b d + (a d + va d) * vb d) := by
  simp_rw [mul_add, Finset.sum_add_distrib]
  apply add_le_add hl
  calc
    _ ≤ ∑ i, p i * (∑ d, energy i d * vb d) :=
      Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hr i) (hp i)
    _ = ∑ d, (a d + va d) * vb d := by
      simp_rw [Finset.mul_sum, ← mul_assoc]
      rw [Finset.sum_comm]
      simp_rw [← Finset.sum_mul, he]

/-- One active lane with both input energies and both variances equal to
one satisfies the comparison with equality. -/
example : (∀ _i : Fin 1, (0:ℝ) ≤ 1) ∧
    (∑ _i : Fin 1, (1:ℝ)*1) ≤ (∑ _d : Fin 1, (1:ℝ)*1) ∧
    (∀ _i : Fin 1, (2:ℝ) ≤ ∑ _d : Fin 1, (2:ℝ)*1) ∧
    (∀ _d : Fin 1, (∑ _i : Fin 1, (1:ℝ)*2) = 1+1) := by norm_num

/-- A legal §3.1 unit-scale pair at 3/4 against two equal positive entries.
The paired move (1,-1) takes both coordinates to their FP4 neighbors and
the scalar contraction is always 3/2. The independent conditional variance
at these same brackets is 1/8. -/
theorem two_lane_witness :
    (1/2 : ℝ) ∈ fp4 ∧ (1 : ℝ) ∈ fp4 ∧
    step (1/4) (1/4) (fun u => ((3/4+u)+(3/4-u)-3/2)^2) = 0 ∧
    2 * remainder (1/2,1) (3/4) = 1/8 := by
  norm_num [fp4, step, remainder]

end Transformer.Quartet.Pivotal
