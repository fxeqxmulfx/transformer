module

public import Transformer.Grokking.Protocol.AdamConvergence.RateWeights

/-!
# One coordinate of AdamW overshoots a sharp minimum

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` (the trainer that
`experiments/capri_milli_v3` shares). One coordinate has the offset `u` from a point where the
gradient vanishes, the first moment `m`, and a gradient of at least `low · u` in size. With
`k = low (1 - β₁) / (1 + β₁)` take the states with `u m ≥ -k u²` (`Overshoots`): the first moment
points away from the minimum, or towards it by no more than `k |u|`. A run from zero moments
starts among them.

If the update multiplies the new first moment by at least `gain` and `gain · k > 2 - rate · decay`,
one update sends such a state across the minimum to another such state, farther away by the factor
`gain · k - (1 - rate · decay) > 1` (`overshoots_step`). Nothing is linearized here: the bias
correction and the second moment enter only through `gain`.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

/-- The first moment does not carry the coordinate to the minimum: `u m ≥ -k u²` with `u ≠ 0`. -/
def Overshoots (bound offset moment : ℝ) : Prop :=
  offset ≠ 0 ∧ -(bound * offset ^ 2) ≤ offset * moment

variable {beta1 shrink low gain effective offset moment gradient : ℝ}

/-- One update on the side `u > 0`. -/
private lemma overshoot_right (beta1_pos : 0 < beta1) (beta1_lt : beta1 < 1)
    (shrink_nonneg : 0 ≤ shrink) (low_pos : 0 < low) (gain_nonneg : 0 ≤ gain)
    (gain_le : gain ≤ effective)
    (strong : 1 + shrink < gain * (low * ((1 - beta1) / (1 + beta1)))) (offset_pos : 0 < offset)
    (moment_ge : -(low * ((1 - beta1) / (1 + beta1)) * offset) ≤ moment)
    (gradient_ge : low * offset ≤ gradient) :
    (gain * (low * ((1 - beta1) / (1 + beta1))) - shrink) * offset ≤
        -(shrink * offset - effective * (beta1 * moment + (1 - beta1) * gradient)) ∧
      beta1 * moment + (1 - beta1) * gradient ≤ low * ((1 - beta1) / (1 + beta1)) *
        -(shrink * offset - effective * (beta1 * moment + (1 - beta1) * gradient)) := by
  have room : 0 < 1 - beta1 := by linarith
  set bound := low * ((1 - beta1) / (1 + beta1)) with bound_eq
  have bound_pos : 0 < bound := by positivity
  set next := beta1 * moment + (1 - beta1) * gradient with next_eq
  have next_ge : bound * offset ≤ next := by
    have balance : (1 - beta1) * (low * offset) - beta1 * (bound * offset) = bound * offset := by
      rw [bound_eq]
      field_simp
      ring
    linarith [mul_le_mul_of_nonneg_left moment_ge beta1_pos.le,
      mul_le_mul_of_nonneg_left gradient_ge room.le]
  have next_pos : 0 < next := (mul_pos bound_pos offset_pos).trans_le next_ge
  have moved : gain * next ≤ effective * next := mul_le_mul_of_nonneg_right gain_le next_pos.le
  constructor
  · nlinarith [mul_le_mul_of_nonneg_left next_ge gain_nonneg]
  · nlinarith [mul_le_mul_of_nonneg_left moved bound_pos.le,
      mul_le_mul_of_nonneg_left next_ge shrink_nonneg,
      mul_lt_mul_of_pos_right strong next_pos]

/-- **One update overshoots by more than it had**: with a gradient of at least `low · |u|` that
points away from the minimum, and `gain · low (1 - β₁) / (1 + β₁) > 1 + shrink`, an overshooting
state goes to an overshooting state, farther away by the factor
`gain · low (1 - β₁) / (1 + β₁) - shrink > 1`. -/
theorem overshoots_step (beta1_pos : 0 < beta1) (beta1_lt : beta1 < 1) (shrink_nonneg : 0 ≤ shrink)
    (low_pos : 0 < low) (gain_nonneg : 0 ≤ gain) (gain_le : gain ≤ effective)
    (strong : 1 + shrink < gain * (low * ((1 - beta1) / (1 + beta1))))
    (state : Overshoots (low * ((1 - beta1) / (1 + beta1))) offset moment)
    (gradient_ge : low * offset ^ 2 ≤ gradient * offset) :
    Overshoots (low * ((1 - beta1) / (1 + beta1)))
        (shrink * offset - effective * (beta1 * moment + (1 - beta1) * gradient))
        (beta1 * moment + (1 - beta1) * gradient) ∧
      (gain * (low * ((1 - beta1) / (1 + beta1))) - shrink) * |offset| ≤
        |shrink * offset - effective * (beta1 * moment + (1 - beta1) * gradient)| := by
  obtain ⟨offset_ne, opposed⟩ := state
  have growth_pos : 0 < gain * (low * ((1 - beta1) / (1 + beta1))) - shrink := by linarith
  rcases lt_or_gt_of_ne offset_ne with negative | positive
  · have side : 0 < -offset := by linarith
    obtain ⟨far, near⟩ := overshoot_right (moment := -moment) (gradient := -gradient) beta1_pos
      beta1_lt shrink_nonneg low_pos gain_nonneg gain_le strong side
      (le_of_mul_le_mul_right (by linear_combination opposed) side)
      (le_of_mul_le_mul_right (by linear_combination gradient_ge) side)
    set next := beta1 * moment + (1 - beta1) * gradient with next_eq
    have flipped : beta1 * -moment + (1 - beta1) * -gradient = -next := by
      rw [next_eq]
      ring
    rw [flipped] at far near
    have across : 0 < shrink * offset - effective * next := by
      nlinarith [mul_pos growth_pos side]
    refine ⟨⟨across.ne', ?_⟩, ?_⟩
    · nlinarith [mul_le_mul_of_nonneg_right near across.le]
    · rw [abs_of_neg negative, abs_of_pos across]
      linarith
  · obtain ⟨far, near⟩ := overshoot_right (moment := moment) (gradient := gradient) beta1_pos
      beta1_lt shrink_nonneg low_pos gain_nonneg gain_le strong positive
      (le_of_mul_le_mul_right (by linear_combination opposed) positive)
      (le_of_mul_le_mul_right (by linear_combination gradient_ge) positive)
    set next := beta1 * moment + (1 - beta1) * gradient with next_eq
    have across : shrink * offset - effective * next < 0 := by
      nlinarith [mul_pos growth_pos positive]
    refine ⟨⟨across.ne, ?_⟩, ?_⟩
    · nlinarith [mul_le_mul_of_nonneg_right near (neg_pos.2 across).le]
    · rw [abs_of_pos positive, abs_of_neg across]
      exact far

/-- A run that passes through the minimum with a first moment `m ≠ 0` overshoots at once: the next
state is `u = -effective · m`. -/
lemma overshoots_of_moment {bound : ℝ} (effective_pos : 0 < effective)
    (strong : 1 ≤ effective * bound) (moment_ne : moment ≠ 0) :
    Overshoots bound (-(effective * moment)) moment := by
  refine ⟨neg_ne_zero.2 (mul_ne_zero effective_pos.ne' moment_ne), ?_⟩
  nlinarith [mul_nonneg effective_pos.le (sq_nonneg moment),
    mul_le_mul_of_nonneg_right strong (mul_nonneg effective_pos.le (sq_nonneg moment))]

/-! The witnesses: `β₁ = 1/3`, so `(1 - β₁) / (1 + β₁) = 1/2`, no decay, the curvature `1` and the
gain `5`: a state at rest at `u = 1` goes to `u = 1 - 5 · 2/3 = -7/3`. -/

example := overshoots_step (beta1 := 1 / 3) (shrink := 1) (low := 1) (gain := 5) (effective := 5)
  (offset := 1) (moment := 0) (gradient := 1) (by norm_num) (by norm_num) zero_le_one one_pos
  (by norm_num) le_rfl (by norm_num) ⟨one_ne_zero, by norm_num⟩ (by norm_num)

example := overshoots_of_moment (effective := 1) (bound := 1) (moment := 1) one_pos (by norm_num)
  one_ne_zero

end Transformer.Grokking.Protocol.AdamConvergence
