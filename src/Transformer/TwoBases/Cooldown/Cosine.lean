module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
public import Mathlib.Analysis.Real.Pi.Bounds
public import Transformer.CapriMilli.V3.StaysSchedule
public import Transformer.TwoBases.Cooldown.Spread

/-!
# The cooldown of the recipe, by the updates that are left

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `wsd`, and `warmed` in
`experiments/capri_milli_mixed/src/main.rs`, which is the same schedule. Over the last tenth of the
updates the rate falls as a cosine. By the number `left` of updates that come after an update its rate is
`peak * sin (π * left / (2 * length)) ^ 2` (`cosineRate`, `scheduleRate_eq_cosineRate`), about
`peak * (π / 2 * left / length) ^ 2` near the end.

* `cooling`: the rates of the cooldown in their order.
* `cosineRate_le`, `le_cosineRate`: near the end the rate goes as the square of the updates left.

`Slow` says until when the rate falls slowly.
-/

@[expose] public section

namespace Transformer.TwoBases.Cooldown

open Real

/-- The rate of the update after which `left` updates come, in a cooldown of `length` updates. -/
noncomputable def cosineRate (peak : ℝ) (length left : ℕ) : ℝ :=
  peak * sin (π * left / (2 * length)) ^ 2

/-- The rate of the update `time + 1` of a cooldown of `length` updates; `0` after its end. -/
noncomputable def cooling (peak : ℝ) (length time : ℕ) : ℝ :=
  cosineRate peak length (length - (time + 1))

/-- **It is the program's schedule**, `scheduleRate`, on the updates after `cooldown`. -/
theorem scheduleRate_eq_cosineRate (peak : ℝ) (warmup : ℕ) {cooldown updates step : ℕ}
    (after : cooldown < step) (within : step ≤ updates) :
    CapriMilli.V3.scheduleRate peak warmup cooldown updates step =
      cosineRate peak (updates - cooldown) (updates - step) := by
  have length_pos : (0 : ℝ) < updates - cooldown := by
    rw [sub_pos]
    exact_mod_cast after.trans_le within
  rw [CapriMilli.V3.scheduleRate, ite_eq_left after, cosineRate, Nat.cast_sub within,
    Nat.cast_sub (after.le.trans within), sin_sq_eq_half_sub]
  have angle : 2 * (π * ((updates : ℝ) - step) / (2 * (updates - cooldown))) =
      π - π * ((step : ℝ) - cooldown) / (updates - cooldown) := by
    field_simp
    ring
  rw [angle, cos_pi_sub]
  ring

variable {peak : ℝ} {length left : ℕ}

lemma cosineRate_nonneg (peak_nonneg : 0 ≤ peak) (length left : ℕ) :
    0 ≤ cosineRate peak length left := by
  unfold cosineRate
  positivity

lemma cosineRate_le_peak (peak_nonneg : 0 ≤ peak) (length left : ℕ) :
    cosineRate peak length left ≤ peak :=
  mul_le_of_le_one_right peak_nonneg (sin_sq_le_one _)

/-- The angle of the rate, in the first quarter of the circle. -/
lemma angle_mem (within : left ≤ length) :
    0 ≤ π * left / (2 * length) ∧ π * left / (2 * length) ≤ π / 2 := by
  refine ⟨by positivity, ?_⟩
  rcases Nat.eq_zero_or_pos length with rfl | length_pos
  · have := pi_pos
    simp
    positivity
  · have : (left : ℝ) ≤ length := by exact_mod_cast within
    rw [div_le_div_iff₀ (by positivity) two_pos]
    nlinarith [pi_pos]

lemma sin_angle_mono {fewer more : ℕ} (order : fewer ≤ more) (within : more ≤ length) :
    sin (π * fewer / (2 * length)) ≤ sin (π * more / (2 * length)) := by
  refine sin_le_sin_of_le_of_le_pi_div_two ?_ (angle_mem within).2 ?_
  · linarith [(angle_mem (order.trans within)).1, pi_pos]
  · gcongr

lemma cosineRate_mono (peak_nonneg : 0 ≤ peak) {fewer more : ℕ} (order : fewer ≤ more)
    (within : more ≤ length) : cosineRate peak length fewer ≤ cosineRate peak length more := by
  unfold cosineRate
  have nonneg := sin_nonneg_of_nonneg_of_le_pi (angle_mem (order.trans within)).1
    ((angle_mem (order.trans within)).2.trans (by linarith [pi_pos]))
  exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ nonneg (sin_angle_mono order within) 2)
    peak_nonneg

lemma cooling_antitone (peak_nonneg : 0 ≤ peak) (length : ℕ) : Antitone (cooling peak length) :=
  fun _ _ order => cosineRate_mono peak_nonneg (by lia) (Nat.sub_le _ _)

/-- **At most the square of the updates left**, times the number that the cosine has at its end. -/
theorem cosineRate_le (peak_nonneg : 0 ≤ peak) (length left : ℕ) :
    cosineRate peak length left ≤ peak * (π / 2) ^ 2 * (left / length) ^ 2 := by
  have squares := sin_sq_le_sq (x := π * left / (2 * length))
  calc cosineRate peak length left ≤ peak * (π * left / (2 * length)) ^ 2 :=
        mul_le_mul_of_nonneg_left squares peak_nonneg
    _ = _ := by ring

/-- In the last quarter the angle is small enough for its sine to be near it. -/
lemma le_sin_angle (length_pos : 0 < length) (late : 4 * left ≤ length) :
    97 / 100 * (π / 2) * (left / length) ≤ sin (π * left / (2 * length)) := by
  rcases Nat.eq_zero_or_pos left with rfl | left_pos
  · simp
  have share : (left : ℝ) / length ≤ 1 / 4 := by
    rw [div_le_div_iff₀ (by positivity) (by norm_num)]
    exact_mod_cast (by lia : left * 4 ≤ 1 * length)
  have share_pos : 0 < (left : ℝ) / length := by positivity
  have form : π * left / (2 * length) = π / 2 * (left / length) := by ring
  rw [form]
  generalize (left : ℝ) / length = part at share share_pos ⊢
  have angle_pos : 0 < π / 2 * part := by positivity
  have angle_le : π / 2 * part ≤ 393 / 1000 := by nlinarith [pi_lt_d4, pi_pos]
  have cube := sin_gt_sub_cube angle_pos
  have small := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ angle_pos.le angle_le 2) angle_pos.le
  nlinarith

/-- **And at least 94% of that** in the last quarter of the cooldown. -/
theorem le_cosineRate (peak_nonneg : 0 ≤ peak) (length_pos : 0 < length)
    (late : 4 * left ≤ length) :
    94 / 100 * (peak * (π / 2) ^ 2 * (left / length) ^ 2) ≤ cosineRate peak length left := by
  have low := pow_le_pow_left₀ (by positivity) (le_sin_angle length_pos late) 2
  have scaled := mul_le_mul_of_nonneg_left low peak_nonneg
  have nonneg : 0 ≤ peak * (π / 2) ^ 2 * (left / length) ^ 2 := by positivity
  calc _ ≤ peak * (97 / 100 * (π / 2) * (left / length)) ^ 2 := by linarith
    _ ≤ _ := scaled

end Transformer.TwoBases.Cooldown
