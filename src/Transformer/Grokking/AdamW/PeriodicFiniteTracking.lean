module

public import Transformer.Grokking.AdamW.PeriodicNormalization

/-!
# Finite errors in the periodic AdamW buffers

Source: `review/flat_spectrum.md`, *A finite entry test for the native attraction region*.
A retained buffer contracts toward the periodic buffer evaluated at the
old weights. Moving the reference then adds at most the change in its
input stream. Bias correction adds a separate error controlled by the clock.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

/-- With the same current input, one update multiplies the raw tracking
error by the moment coefficient. -/
theorem abs_periodicMoment_insert_sub {beta : ℝ} (hb : 0 ≤ beta) (p : ℕ)
    (input : ℕ → ℝ) (t : ℕ) (raw : ℝ) :
    |(beta * raw + (1 - beta) * input t) - periodicMoment beta p input (t + 1)| =
      beta * |raw - periodicMoment beta p input t| := by
  have he : (beta * raw + (1 - beta) * input t) - periodicMoment beta p input (t + 1) =
      beta * (raw - periodicMoment beta p input t) := by
    change _ - (beta * periodicMoment beta p input t + (1 - beta) * input t) = _
    ring
  rw [he, abs_mul, abs_of_nonneg hb]

/-- An input-stream change of at most `shift` adds at most that much error
to the contracted old tracking error. -/
theorem abs_periodicMoment_insert_sub_of_input_change {beta shift : ℝ} {p : ℕ}
    (hp : 0 < p) (hb : 0 ≤ beta) (hβ : beta < 1)
    (input reference : ℕ → ℝ) (hshift : ∀ k, |input k - reference k| ≤ shift)
    (t : ℕ) (raw : ℝ) :
    |(beta * raw + (1 - beta) * input t) - periodicMoment beta p reference (t + 1)| ≤
      beta * |raw - periodicMoment beta p input t| + shift := by
  refine (abs_sub_le _ (periodicMoment beta p input (t + 1)) _).trans ?_
  rw [abs_periodicMoment_insert_sub hb]
  exact add_le_add le_rfl (abs_periodicMoment_sub_le input reference hp hb hβ hshift (t + 1))

/-- The finite bias-correction error from a raw buffer and a bound on the
remaining bias power. -/
theorem abs_bias_corrected_sub_le {raw ref power cap error bound : ℝ}
    (hp : 0 ≤ power) (hcap : power ≤ cap) (hc : cap < 1)
    (herr : |raw - ref| ≤ error) (href : |ref| ≤ bound) :
    |raw / (1 - power) - ref| ≤ (error + cap * bound) / (1 - cap) := by
  have hd : 0 < 1 - power := sub_pos.mpr (hcap.trans_lt hc)
  have he : raw / (1 - power) - ref = ((raw - ref) + power * ref) / (1 - power) := by
    field_simp [hd.ne']
    ring
  have hN : |(raw - ref) + power * ref| ≤ error + cap * bound := by
    refine (abs_add_le _ _).trans (add_le_add herr ?_)
    rw [abs_mul, abs_of_nonneg hp]
    exact mul_le_mul hcap href (abs_nonneg _) (hp.trans hcap)
  rw [he, abs_div, abs_of_pos hd]
  exact (div_le_div_of_nonneg_left (abs_nonneg _) (sub_pos.mpr hc) (by linarith)).trans
    (div_le_div_of_nonneg_right hN (sub_nonneg.mpr hc.le))

example : |(3 : ℝ) / (1 - 1 / 4) - 2| ≤ (1 + (1 / 4) * 2) / (1 - 1 / 4) :=
  abs_bias_corrected_sub_le (power := 1 / 4) (by norm_num) le_rfl (by norm_num)
    (by norm_num) (by norm_num)

end Transformer.Grokking.AdamW
