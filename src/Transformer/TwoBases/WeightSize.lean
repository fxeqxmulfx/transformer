module

public import Mathlib.Analysis.InnerProductSpace.Basic
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.Complex.Basic
public import Mathlib.Analysis.SpecificLimits.Basic

/-!
# The size of weights whose steps are at a right angle to them, with the decay and without

Source: `experiments/capri_milli_mixed/README.md`, § *How long the switch takes without the decay*.
A step of mean square `kick` at a right angle to the weights adds `kick` to the mean square of the
weights, and the decay's shrink takes a part of it.

* `norm_sq_update`, `isSize_norm_sq`: the law `IsSize` of the size, from the right angle.
* `IsSize.eq_rest`, `IsSize.tendsto_rest`: with the decay the size comes to rest at
  `kick / (1 − shrink²)`, whatever its start.
* `IsSize.eq_line`: without it the size grows on a line of slope `kick`, for ever.
* `IsSize.sum_rest`, `IsSize.log_le_sum`, `IsSize.sum_le_log`: so the sum over the updates of
  `kick / size`, the squares of the steps against the weights, grows on a line with the decay, and
  without it as a logarithm.

One number, `kick`, gives both the line and the rest. In the network it is 7.7 to 8.2 · 10⁻⁵ on the
line, and the rest that it gives is 0.40 where 0.393 is measured. The right angle is that of one
gradient (`sum_mul_coordinateGradient`); AdamW's steps carry past gradients and a preconditioner and
have it only on the mean, so for the network the law is a measured one.
-/

@[expose] public section

namespace Transformer.TwoBases

open Filter Topology Finset

section Law

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **A step at a right angle to the weights adds its square** to what the shrink leaves. -/
theorem norm_sq_update {weights step : E} (hangle : inner ℝ weights step = 0) (shrink : ℝ) :
    ‖shrink • weights - step‖ ^ 2 = shrink ^ 2 * ‖weights‖ ^ 2 + ‖step‖ ^ 2 := by
  rw [norm_sub_sq_real, real_inner_smul_left, hangle, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]
  ring

/-- The law of the weights' size: each update shrinks the weights by `shrink`, and its step adds
`kick`. -/
def IsSize (shrink kick : ℝ) (size : ℕ → ℝ) : Prop := ∀ t, size (t + 1) = shrink ^ 2 * size t + kick

/-- The squared norm of the weights follows the law when every step is at a right angle to them and
the steps are of one size. -/
theorem isSize_norm_sq {weights step : ℕ → E} {shrink kick : ℝ}
    (hrun : ∀ t, weights (t + 1) = shrink • weights t - step t)
    (hangle : ∀ t, inner ℝ (weights t) (step t) = 0) (hkick : ∀ t, ‖step t‖ ^ 2 = kick) :
    IsSize shrink kick fun t => ‖weights t‖ ^ 2 := fun t => by
  simp only [hrun t, norm_sq_update (hangle t), hkick t]

end Law

variable {shrink kick : ℝ} {size : ℕ → ℝ}

/-- **With the decay**: the size's distance from its rest shrinks by `shrink²` an update. -/
theorem IsSize.eq_rest (h : IsSize shrink kick size) (hshrink : shrink ^ 2 ≠ 1) (t : ℕ) :
    size t = kick / (1 - shrink ^ 2) + (shrink ^ 2) ^ t * (size 0 - kick / (1 - shrink ^ 2)) := by
  have hne : 1 - shrink ^ 2 ≠ 0 := sub_ne_zero.mpr hshrink.symm
  induction t with
  | zero => simp
  | succ t ih =>
    rw [h t, ih, pow_succ (shrink ^ 2)]
    field_simp
    ring

/-- **The size comes to rest** at `kick / (1 − shrink²)`, whatever its start. -/
theorem IsSize.tendsto_rest (h : IsSize shrink kick size) (hshrink : shrink ^ 2 < 1) :
    Tendsto size atTop (𝓝 (kick / (1 - shrink ^ 2))) := by
  have hpower := tendsto_pow_atTop_nhds_zero_of_lt_one (sq_nonneg shrink) hshrink
  rw [funext (h.eq_rest hshrink.ne)]
  simpa using
    (hpower.mul_const (size 0 - kick / (1 - shrink ^ 2))).const_add (kick / (1 - shrink ^ 2))

/-- **Without the decay** the size grows on a line. -/
theorem IsSize.eq_line (h : IsSize 1 kick size) (t : ℕ) : size t = size 0 + kick * t := by
  induction t with
  | zero => simp
  | succ t ih =>
    rw [h t, ih]
    push_cast
    ring

/-- At rest the squares of the steps against the weights add up on a line. -/
theorem IsSize.sum_rest (h : IsSize shrink kick size) (hshrink : shrink ^ 2 < 1) (hkick : kick ≠ 0)
    (hstart : size 0 = kick / (1 - shrink ^ 2)) (t : ℕ) :
    ∑ s ∈ range t, kick / size s = (1 - shrink ^ 2) * t := by
  have hrest : ∀ s, kick / size s = 1 - shrink ^ 2 := fun s => by
    rw [h.eq_rest hshrink.ne s, hstart, sub_self, mul_zero, add_zero, div_div_cancel₀ hkick]
  rw [sum_congr rfl fun s _ => hrest s, sum_const, card_range, nsmul_eq_mul, mul_comm]

/-- Without the decay they add up to a logarithm at least. -/
theorem IsSize.log_le_sum (h : IsSize 1 kick size) (hkick : 0 < kick) (hstart : 0 < size 0)
    (t : ℕ) :
    Real.log (size t / size 0) ≤ ∑ s ∈ range t, kick / size s := by
  have hpos : ∀ s, 0 < size s := fun s => by rw [h.eq_line s]; positivity
  induction t with
  | zero => simp [hstart.ne']
  | succ t ih =>
    rw [sum_range_succ, show size (t + 1) / size 0 = size t / size 0 * (size (t + 1) / size t) by
      field_simp [(hpos t).ne'], Real.log_mul (div_pos (hpos t) hstart).ne'
        (div_pos (hpos _) (hpos t)).ne']
    refine add_le_add ih ((Real.log_le_sub_one_of_pos (div_pos (hpos _) (hpos t))).trans_eq ?_)
    rw [h t]
    field_simp [(hpos t).ne']
    ring

/-- And to no more than the first term besides. -/
theorem IsSize.sum_le_log (h : IsSize 1 kick size) (hkick : 0 < kick) (hstart : 0 < size 0)
    (t : ℕ) :
    ∑ s ∈ range t, kick / size s ≤ kick / size 0 + Real.log (size t / size 0) := by
  have hpos : ∀ s, 0 < size s := fun s => by rw [h.eq_line s]; positivity
  have hnext : ∀ s, kick / size (s + 1) ≤ Real.log (size (s + 1) / size s) := fun s => by
    have := Real.one_sub_inv_le_log_of_pos (div_pos (hpos (s + 1)) (hpos s))
    refine le_trans (le_of_eq ?_) this
    have hne := (hpos (s + 1)).ne'
    rw [inv_div, eq_sub_iff_add_eq, ← add_div, div_eq_one_iff_eq hne, h s]
    ring
  have hshifted : ∑ s ∈ range t, kick / size (s + 1) ≤ Real.log (size t / size 0) := by
    induction t with
    | zero => simp [hstart.ne']
    | succ t ih =>
      rw [sum_range_succ, show size (t + 1) / size 0 = size t / size 0 * (size (t + 1) / size t) by
        field_simp [(hpos t).ne'], Real.log_mul (div_pos (hpos t) hstart).ne'
          (div_pos (hpos _) (hpos t)).ne']
      exact add_le_add ih (hnext t)
  have hlast : 0 ≤ kick / size t := (div_pos hkick (hpos t)).le
  have hsplit := sum_range_succ (fun s => kick / size s) t
  rw [sum_range_succ'] at hsplit
  linarith

/-- The weights that a step turns by the angle of the triangle 3, 4, 5 and the decay brings back to
the circle: at rest from the start. -/
lemma isSize_turn : IsSize (4 / 5) (9 / 25)
    fun t => ‖(4 / 5 + 3 / 5 * Complex.I : ℂ) ^ t‖ ^ 2 := by
  have hnorm : ‖(4 / 5 + 3 / 5 * Complex.I : ℂ)‖ = 1 := by
    rw [← sq_eq_sq₀ (norm_nonneg _) zero_le_one, ← Complex.normSq_eq_norm_sq]
    norm_num [Complex.normSq_apply]
  refine isSize_norm_sq (step := fun t => -(3 / 5 * Complex.I) * (4 / 5 + 3 / 5 * Complex.I) ^ t)
    (fun t => ?_) (fun t => ?_) fun t => ?_
  · rw [pow_succ, Complex.real_smul]
    push_cast
    ring
  · generalize (4 / 5 + 3 / 5 * Complex.I : ℂ) ^ t = turned
    have hangle : -(3 / 5 * Complex.I) = ((-(3 / 5) : ℝ) : ℂ) * Complex.I := by push_cast; ring
    rw [hangle, Complex.inner]
    simp only [Complex.mul_re, Complex.mul_im, Complex.conj_re, Complex.conj_im, Complex.ofReal_re,
      Complex.ofReal_im, Complex.I_re, Complex.I_im]
    ring
  · rw [norm_mul, norm_pow, hnorm]
    norm_num

example (t : ℕ) : ∑ s ∈ range t, (9 / 25 : ℝ) / ‖(4 / 5 + 3 / 5 * Complex.I : ℂ) ^ s‖ ^ 2 =
    (1 - (4 / 5) ^ 2) * t :=
  isSize_turn.sum_rest (by norm_num) (by norm_num) (by norm_num) t

example : Tendsto (fun t : ℕ => ‖(4 / 5 + 3 / 5 * Complex.I : ℂ) ^ t‖ ^ 2) atTop
    (𝓝 (9 / 25 / (1 - (4 / 5) ^ 2))) :=
  isSize_turn.tendsto_rest (by norm_num)

/-- Weights of size 1 and steps of size 2, without the decay. -/
lemma isSize_line : IsSize 1 2 fun t => 1 + 2 * (t : ℝ) := fun t => by
  push_cast
  ring

example (t : ℕ) : Real.log ((1 + 2 * (t : ℝ)) / (1 + 2 * ((0 : ℕ) : ℝ))) ≤
    ∑ s ∈ range t, 2 / (1 + 2 * (s : ℝ)) :=
  isSize_line.log_le_sum two_pos (by norm_num) t

example (t : ℕ) : ∑ s ∈ range t, 2 / (1 + 2 * (s : ℝ)) ≤
    2 / (1 + 2 * ((0 : ℕ) : ℝ)) + Real.log ((1 + 2 * (t : ℝ)) / (1 + 2 * ((0 : ℕ) : ℝ))) :=
  isSize_line.sum_le_log two_pos (by norm_num) t

end Transformer.TwoBases
