module

public import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# One row of weights at a limit of AdamW, by its energy

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`, for the identity
`decay · θ = -g / (|g| + ε)` of a limit; `review/flat_spectrum.md`, items WD17 and WD20. The statements
are not there.

`point` is a row of weights with the identity and `slope` its gradient. The energy of the row,
`-⟨slope, point⟩`, is not negative (`slope_mul_point_nonpos`), and with a bound on it

* no number of the gradient is above `ε + 2 decay energy` (`abs_slope_le`);
* the row sends at most `energy / ε` to a vector that the gradient sends to zero
  (`abs_sum_point_mul_le`): without the bending of `g / (|g| + ε)` it would send nothing;
* a unit vector costs at most `4 ε decay (1 + decay energy / ε)²` in the second-order form
  (`unit_cost_le`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits

variable {width : Type*} [Fintype width] {slope point : width → ℝ} {eps decay energy : ℝ}

omit [Fintype width] in
/-- The energy of one number. -/
lemma slope_mul_point_eq (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (limit : ∀ unit, decay * point unit = -(slope unit / (|slope unit| + eps))) (unit : width) :
    -(slope unit * point unit) = slope unit ^ 2 / (decay * (|slope unit| + eps)) := by
  have denominator : 0 < |slope unit| + eps := by positivity
  have value : point unit = -(slope unit / (|slope unit| + eps)) / decay := by
    rw [← limit unit]
    field_simp
  rw [value]
  field_simp

omit [Fintype width] in
lemma slope_mul_point_nonpos (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (limit : ∀ unit, decay * point unit = -(slope unit / (|slope unit| + eps))) (unit : width) :
    0 ≤ -(slope unit * point unit) := by
  rw [slope_mul_point_eq eps_pos decay_pos limit]
  positivity

/-- **Every number of the gradient of a row is bounded by the energy of the row.** -/
lemma abs_slope_le (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (limit : ∀ unit, decay * point unit = -(slope unit / (|slope unit| + eps)))
    (energy_ge : -∑ unit, slope unit * point unit ≤ energy) (unit : width) :
    |slope unit| ≤ eps + 2 * decay * energy := by
  rw [← Finset.sum_neg_distrib] at energy_ge
  have single := (Finset.single_le_sum (f := fun unit => -(slope unit * point unit))
    (fun other _ => slope_mul_point_nonpos eps_pos decay_pos limit other)
      (Finset.mem_univ unit)).trans energy_ge
  have nonneg := (slope_mul_point_nonpos eps_pos decay_pos limit unit).trans single
  rw [slope_mul_point_eq eps_pos decay_pos limit, div_le_iff₀ (by positivity), ← sq_abs] at single
  by_contra! large
  have size := abs_nonneg (slope unit)
  nlinarith [mul_nonneg decay_pos.le nonneg]

/-- **What a row sends to a vector that its gradient sends to zero.** -/
lemma abs_sum_point_mul_le (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (limit : ∀ unit, decay * point unit = -(slope unit / (|slope unit| + eps)))
    (energy_ge : -∑ unit, slope unit * point unit ≤ energy) {vector : width → ℝ}
    (small : ∀ unit, |vector unit| ≤ 1) (still : ∑ unit, slope unit * vector unit = 0) :
    |∑ unit, point unit * vector unit| ≤ energy / eps := by
  have each (unit : width) : eps * decay * (point unit * vector unit) = -(slope unit * vector unit) +
      slope unit * |slope unit| / (|slope unit| + eps) * vector unit := by
    have denominator : |slope unit| + eps ≠ 0 := by positivity
    have scaled : eps * decay * (point unit * vector unit) =
        eps * (decay * point unit) * vector unit := by ring
    rw [scaled, limit unit]
    field_simp
    ring
  have total : eps * decay * ∑ unit, point unit * vector unit =
      ∑ unit, slope unit * |slope unit| / (|slope unit| + eps) * vector unit := by
    rw [Finset.mul_sum]
    simp only [each, Finset.sum_add_distrib, Finset.sum_neg_distrib, still, neg_zero, zero_add]
  have bound : |eps * decay * ∑ unit, point unit * vector unit| ≤ decay * energy := by
    rw [total]
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    refine (Finset.sum_le_sum fun unit _ => ?_ : _ ≤ ∑ unit, decay * -(slope unit * point unit)).trans
      ?_
    · rw [slope_mul_point_eq eps_pos decay_pos limit, abs_mul, abs_div, abs_mul, abs_abs,
        abs_of_pos (by positivity : 0 < |slope unit| + eps)]
      refine (mul_le_of_le_one_right (by positivity) (small unit)).trans_eq ?_
      rw [← sq_abs (slope unit)]
      field_simp
    · rw [← Finset.mul_sum, Finset.sum_neg_distrib]
      exact mul_le_mul_of_nonneg_left energy_ge decay_pos.le
  rw [abs_mul, abs_of_pos (mul_pos eps_pos decay_pos)] at bound
  rw [le_div_iff₀ eps_pos]
  refine le_of_mul_le_mul_left ?_ decay_pos
  linarith

/-- **What a unit vector costs in the second-order form of a row.** -/
lemma unit_cost_le (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (limit : ∀ unit, decay * point unit = -(slope unit / (|slope unit| + eps)))
    (energy_ge : -∑ unit, slope unit * point unit ≤ energy) {vector : width → ℝ}
    (length : ∑ unit, vector unit ^ 2 = 1) :
    decay * ∑ unit, (|slope unit| + eps) ^ 2 / eps * vector unit ^ 2 ≤
      4 * (eps * decay) * (1 + decay * energy / eps) ^ 2 := by
  have each (unit : width) : (|slope unit| + eps) ^ 2 / eps * vector unit ^ 2 ≤
      (2 * eps + 2 * decay * energy) ^ 2 / eps * vector unit ^ 2 := by
    have := abs_slope_le eps_pos decay_pos limit energy_ge unit
    exact mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right (pow_le_pow_left₀ (by positivity)
      (by linarith) 2) eps_pos.le) (sq_nonneg _)
  refine (mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun unit _ => each unit)
    decay_pos.le).trans_eq ?_
  rw [← Finset.mul_sum, length]
  field_simp
  ring

/-! The witnesses: `ε = decay = 1`, the gradient `(1, -1)` and the weights `(-1/2, 1/2)`, whose energy
is `1`. -/

private lemma witness_limit (unit : Fin 2) : (1 : ℝ) * (![-1 / 2, 1 / 2] : Fin 2 → ℝ) unit =
    -((![1, -1] : Fin 2 → ℝ) unit / (|(![1, -1] : Fin 2 → ℝ) unit| + 1)) := by
  fin_cases unit <;> norm_num

example := slope_mul_point_eq one_pos one_pos witness_limit 0

example := slope_mul_point_nonpos one_pos one_pos witness_limit 0

example := abs_slope_le (energy := 1) one_pos one_pos witness_limit (by norm_num) 0

example := abs_sum_point_mul_le (energy := 1) one_pos one_pos witness_limit (by norm_num)
  (vector := ![1 / 2, 1 / 2]) (fun unit => by fin_cases unit <;> norm_num [abs_of_pos]) (by norm_num)

example := unit_cost_le (energy := 1) one_pos one_pos witness_limit (by norm_num)
  (vector := ![1, 0]) (by norm_num)

end Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits
