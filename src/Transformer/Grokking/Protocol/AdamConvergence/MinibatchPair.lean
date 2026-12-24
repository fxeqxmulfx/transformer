module

public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchCyclic

/-!
# AdamW on two batches in turn: a limit needs equal gradients when `β₁ ≤ β₂`

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` (`β₁ = 0.9`, `β₂ = 0.98`);
`review/flat_spectrum.md`, item WD13.

For two batches in turn with the gradients `g₀`, `g₁` in a coordinate the repeating moments are
`(g₀ + β g₁) / (1 + β)` after the first batch and `(g₁ + β g₀) / (1 + β)` after the second
(`periodicMoment_two_one`, `periodicMoment_two_two`). A run at a constant rate can converge only if
both phases give the same direction. Let `A`, `B` be the first moments, `P`, `Q` the roots of the
second. If `|A| < |B|` and `A / (P + ε) = B / (Q + ε)`, then `|A| Q - |B| P = ε (|B| - |A|) > 0`.
However,

    A² Q² - B² P²  is a positive multiple of
    (g₁² - g₀²) · ((β₁² - β₂) (g₀² + g₁²) + 2 β₁ (1 - β₂) g₀ g₁),

where `|A| < |B|` makes the first factor positive, and `2 g₀ g₁ ≤ g₀² + g₁²` bounds the second by
`(1 + β₁) (β₁ - β₂) (g₀² + g₁²)`, at most `0` for `β₁ ≤ β₂`. So `g₀ = g₁`
(`eq_of_periodicDirection_two_eq`): the limit is a point where both batches have the same gradient,
and there it solves the equation of the full batch (`decay_mul_eq_of_pair`).

The hypothesis `β₁ ≤ β₂` is needed: `MinibatchNotCritical` has `β₁ = 1/2`, `β₂ = 5/16`.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology Transformer.Grokking.AdamW

/-- The repeating moment of two inputs in turn, after the first. -/
lemma periodicMoment_two_one {beta : ℝ} (beta_nonneg : 0 ≤ beta) (beta_lt : beta < 1)
    (input : ℕ → ℝ) : periodicMoment beta 2 input 1 = (input 0 + beta * input 1) / (1 + beta) := by
  have square : 1 - beta ^ 2 ≠ 0 := by nlinarith
  have sum : 1 + beta ≠ 0 := by linarith
  simp only [periodicMoment, momentAt]
  field_simp
  ring

/-- The repeating moment of two inputs in turn, after the second. -/
lemma periodicMoment_two_two {beta : ℝ} (beta_nonneg : 0 ≤ beta) (beta_lt : beta < 1)
    (input : ℕ → ℝ) : periodicMoment beta 2 input 2 = (input 1 + beta * input 0) / (1 + beta) := by
  have square : 1 - beta ^ 2 ≠ 0 := by nlinarith
  have sum : 1 + beta ≠ 0 := by linarith
  simp only [periodicMoment, momentAt]
  field_simp
  ring

/-- If the first quotient has the smaller numerator, its denominator is too small for the
quotients to agree. The statement is for the moments multiplied by `1 + β`. -/
lemma not_quotient_eq_of_abs_lt {beta1 beta2 eps first second firstRoot secondRoot : ℝ}
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta1_le : beta1 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (firstRoot_nonneg : 0 ≤ firstRoot)
    (firstRoot_sq : (1 + beta2) * firstRoot ^ 2 = first ^ 2 + beta2 * second ^ 2)
    (secondRoot_sq : (1 + beta2) * secondRoot ^ 2 = second ^ 2 + beta2 * first ^ 2)
    (smaller : |first + beta1 * second| < |second + beta1 * first|) :
    |first + beta1 * second| * (secondRoot + eps) ≠ |second + beta1 * first| *
      (firstRoot + eps) := by
  intro equal
  have products : |second + beta1 * first| * firstRoot < |first + beta1 * second| * secondRoot := by
    nlinarith [mul_pos eps_pos (sub_pos.2 smaller)]
  have squares := pow_lt_pow_left₀ products (mul_nonneg (abs_nonneg _) firstRoot_nonneg) two_ne_zero
  rw [mul_pow, mul_pow, sq_abs, sq_abs] at squares
  have ordered : (first + beta1 * second) ^ 2 < (second + beta1 * first) ^ 2 := sq_lt_sq.2 smaller
  have larger : 0 < second ^ 2 - first ^ 2 := by
    have room : 0 < 1 - beta1 ^ 2 := by nlinarith
    exact (mul_pos_iff_of_pos_left room).1 (by linarith)
  have scaled := mul_lt_mul_of_pos_left squares (by linarith : 0 < 1 + beta2)
  have factored : 0 < (second ^ 2 - first ^ 2) * ((beta1 ^ 2 - beta2) * (first ^ 2 + second ^ 2) +
      2 * beta1 * (1 - beta2) * (first * second)) := by
    have left : (1 + beta2) * ((second + beta1 * first) ^ 2 * firstRoot ^ 2) =
        (second + beta1 * first) ^ 2 * (first ^ 2 + beta2 * second ^ 2) := by
      rw [← firstRoot_sq]
      ring
    have right : (1 + beta2) * ((first + beta1 * second) ^ 2 * secondRoot ^ 2) =
        (first + beta1 * second) ^ 2 * (second ^ 2 + beta2 * first ^ 2) := by
      rw [← secondRoot_sq]
      ring
    rw [left, right] at scaled
    linarith
  have positive := (mul_pos_iff_of_pos_left larger).1 factored
  have mixed := mul_nonneg (mul_nonneg beta1_nonneg (sub_nonneg.2 beta2_lt.le))
    (sq_nonneg (first - second))
  nlinarith [mul_nonneg (mul_nonneg (by linarith : 0 ≤ 1 + beta1) (sub_nonneg.2 beta1_le))
    (add_nonneg (sq_nonneg first) (sq_nonneg second))]

/-- **Two inputs in turn give one direction only if they are equal**, for `β₁ ≤ β₂`. -/
theorem eq_of_periodicDirection_two_eq {beta1 beta2 eps : ℝ} (beta1_nonneg : 0 ≤ beta1)
    (beta1_lt : beta1 < 1) (beta1_le : beta1 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps)
    {input : ℕ → ℝ} (equal : periodicDirection beta1 beta2 eps 2 input 0 =
      periodicDirection beta1 beta2 eps 2 input 1) : input 0 = input 1 := by
  have beta2_nonneg := beta1_nonneg.trans beta1_le
  have sum1 : 0 < 1 + beta1 := by linarith
  have sum2 : 0 < 1 + beta2 := by linarith
  simp only [periodicDirection, zero_add, Nat.reduceAdd,
    periodicMoment_two_one beta1_nonneg beta1_lt, periodicMoment_two_two beta1_nonneg beta1_lt,
    periodicMoment_two_one beta2_nonneg beta2_lt, periodicMoment_two_two beta2_nonneg beta2_lt]
    at equal
  generalize input 0 = first at equal ⊢
  generalize input 1 = second at equal ⊢
  have firstRoot_sq := Real.sq_sqrt (show 0 ≤ (first ^ 2 + beta2 * second ^ 2) / (1 + beta2) by
    positivity)
  have secondRoot_sq := Real.sq_sqrt (show 0 ≤ (second ^ 2 + beta2 * first ^ 2) / (1 + beta2) by
    positivity)
  have firstRoot_nonneg := Real.sqrt_nonneg ((first ^ 2 + beta2 * second ^ 2) / (1 + beta2))
  have secondRoot_nonneg := Real.sqrt_nonneg ((second ^ 2 + beta2 * first ^ 2) / (1 + beta2))
  generalize √((first ^ 2 + beta2 * second ^ 2) / (1 + beta2)) = firstRoot at *
  generalize √((second ^ 2 + beta2 * first ^ 2) / (1 + beta2)) = secondRoot at *
  rw [eq_div_iff sum2.ne', mul_comm] at firstRoot_sq secondRoot_sq
  rw [div_eq_div_iff (by positivity) (by positivity), div_mul_eq_mul_div, div_mul_eq_mul_div,
    div_left_inj₀ sum1.ne'] at equal
  have absolute := congrArg abs equal
  rw [abs_mul, abs_mul, abs_of_pos (show 0 < secondRoot + eps by positivity),
    abs_of_pos (show 0 < firstRoot + eps by positivity)] at absolute
  rcases lt_trichotomy |first + beta1 * second| |second + beta1 * first| with less | same | more
  · exact absurd absolute (not_quotient_eq_of_abs_lt beta1_nonneg beta1_lt beta1_le beta2_lt eps_pos
      firstRoot_nonneg firstRoot_sq secondRoot_sq less)
  · have moments : first + beta1 * second = second + beta1 * first := by
      rcases abs_eq_abs.1 same with equal_moments | opposite
      · exact equal_moments
      · rw [opposite] at equal ⊢
        have : (second + beta1 * first) * (secondRoot + firstRoot + 2 * eps) = 0 := by linarith
        have zero := (mul_eq_zero.1 this).resolve_right (by positivity)
        rw [zero, neg_zero]
    have : (1 - beta1) * (first - second) = 0 := by linarith
    exact sub_eq_zero.1 ((mul_eq_zero.1 this).resolve_left (by linarith))
  · exact absurd absolute.symm (not_quotient_eq_of_abs_lt beta1_nonneg beta1_lt beta1_le beta2_lt
      eps_pos secondRoot_nonneg secondRoot_sq firstRoot_sq more)

variable {ι : Type*} {rates : ℕ → ℝ} {decays : ι → ℝ} {beta1 beta2 eps rate : ℝ}
  {fields : ℕ → (ι → ℝ) → ι → ℝ} {path : ℕ → ι → ℝ} {limit : ι → ℝ}

/-- **Two batches in turn, `β₁ ≤ β₂`: at a limit of the run both batches have the same gradient**,
and the limit solves the equation of the full batch, `decays i · limit i = -(g / (|g| + ε))`. -/
theorem decay_mul_eq_of_pair (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta1_le : beta1 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps)
    (run : IsMinibatchPath rates decays beta1 beta2 eps fields path) (rate_ne : rate ≠ 0)
    (rates_tendsto : Tendsto rates atTop (𝓝 rate)) (cyclic : Function.Periodic fields 2)
    (converges : Tendsto path atTop (𝓝 limit))
    (continuous : ∀ update coordinate,
      ContinuousAt (fun point => fields update point coordinate) limit) (coordinate : ι) :
    fields 1 limit coordinate = fields 2 limit coordinate ∧ decays coordinate * limit coordinate =
      -(fields 1 limit coordinate / (|fields 1 limit coordinate| + eps)) := by
  have beta2_nonneg := beta1_nonneg.trans beta1_le
  have balance := decay_mul_eq_periodicDirection beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos
    run rate_ne rates_tendsto two_pos cyclic converges fun update => continuous update coordinate
  have same : fields 1 limit coordinate = fields 2 limit coordinate :=
    eq_of_periodicDirection_two_eq beta1_nonneg beta1_lt beta1_le beta2_lt eps_pos
      (neg_injective ((balance 0).symm.trans (balance 1)))
  refine ⟨same, ?_⟩
  have average : ∀ beta value : ℝ, 0 ≤ beta → (value + beta * value) / (1 + beta) = value :=
    fun beta value nonneg => by
      field_simp
  rw [balance 0, periodicDirection, periodicMoment_two_one beta1_nonneg beta1_lt,
    periodicMoment_two_one beta2_nonneg beta2_lt]
  simp only [seenGradient, zero_add, Nat.reduceAdd, ← same]
  rw [average _ _ beta1_nonneg, average _ _ beta2_nonneg, Real.sqrt_sq_eq_abs]

/-! The witnesses: the constant input `3`, and the run that stays at `0` on the zero field. -/

example := not_quotient_eq_of_abs_lt (beta1 := 0) (beta2 := 0) (eps := 1) (first := 1) (second := 2)
  (firstRoot := 1) (secondRoot := 2) le_rfl one_pos le_rfl one_pos one_pos zero_le_one
  (by norm_num) (by norm_num) (by norm_num)

example := eq_of_periodicDirection_two_eq (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) one_pos (input := fun _ => 3) (by
    rw [periodicDirection, periodicDirection]
    simp only [zero_add, Nat.reduceAdd, periodicMoment_two_one, periodicMoment_two_two,
      show (0 : ℝ) ≤ 9 / 10 by norm_num, show (9 / 10 : ℝ) < 1 by norm_num,
      show (0 : ℝ) ≤ 49 / 50 by norm_num, show (49 / 50 : ℝ) < 1 by norm_num])

example := decay_mul_eq_of_pair (coordinate := (1 : Fin 2)) (limit := 0) (fields := fun _ _ => 0)
  (decays := ![0, 1]) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) one_pos (isMinibatchPath_zero (fun _ => 1) ![0, 1] _ _ _)
  one_ne_zero tendsto_const_nhds (fun _ => rfl) tendsto_const_nhds fun _ _ => continuousAt_const

end Transformer.Grokking.Protocol.AdamConvergence
