module

public import Transformer.Rotate90.CapriMini.InitialStateBounds
public import Transformer.Rotate90.CapriMicro.DivisionAdamWTrajectory

/-!
# The exact seeded checkpoint is in the invariant weight ball

Source: `review/flat_spectrum.md`, *A bounded region for phase descent*.
The 24-bit uniforms bound the real initializer and the native scalar
parameter box bounds every coordinate at the schedule boundary.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Grokking.AdamW

private theorem abs_normalEntry_le_seven (state offset : ℕ) {variance : ℝ}
    (hvariance : variance ≤ 1) : |Reference.normalEntry state offset variance| ≤ 7 := by
  let first := 2 * (offset / 2)
  let a := Reference.streamWord state first >>> 40
  let Q : ℝ := 2 ^ 24
  have hQ : 0 < Q := by positivity
  have ha : (a : ℝ) + 1 ≤ Q := by
    have hnat : a + 1 ≤ (2 : ℕ) ^ 24 :=
      Nat.succ_le_of_lt (CapriMini.initialUniformHighBits_lt state first)
    dsimp only [Q]
    exact_mod_cast hnat
  have hbound : Q⁻¹ ≤ 1 - Reference.unitDraw state first := by
    change Q⁻¹ ≤ 1 - (a : ℝ) / Q
    have hu : (a : ℝ) / Q ≤ (Q - 1) / Q :=
      div_le_div_of_nonneg_right (by linarith only [ha]) hQ.le
    rw [sub_div, div_self hQ.ne', one_div] at hu
    linarith only [hu]
  have hl := Real.log_le_log (inv_pos.mpr hQ) hbound
  rw [Real.log_inv, show Q = (2 : ℝ) ^ 24 from rfl, Real.log_pow] at hl
  have hlog : Real.log 2 ≤ 1 :=
    (Real.log_lt_sub_one_of_pos (by norm_num) (by norm_num)).le.trans (by norm_num)
  have hr : Real.sqrt (-2 * Real.log (1 - Reference.unitDraw state first)) ≤ 7 := by
    calc
      _ ≤ Real.sqrt 49 := Real.sqrt_le_sqrt (by norm_num at hl; linarith only [hl, hlog])
      _ = 7 := by norm_num
  let angle := 2 * Real.pi * Reference.unitDraw state (first + 1)
  have ht : |if offset % 2 = 0 then Real.cos angle else Real.sin angle| ≤ 1 := by
    split
    · exact Real.abs_cos_le_one _
    · exact Real.abs_sin_le_one _
  have hs : Real.sqrt variance ≤ 1 := by simpa only [Real.sqrt_one] using Real.sqrt_le_sqrt hvariance
  change |Real.sqrt variance * Real.sqrt (-2 * Real.log (1 - Reference.unitDraw state first)) *
    (if offset % 2 = 0 then Real.cos angle else Real.sin angle)| ≤ _
  rw [abs_mul, abs_mul, abs_of_nonneg (Real.sqrt_nonneg variance), abs_of_nonneg (Real.sqrt_nonneg _)]
  have hp := mul_le_mul hs hr (Real.sqrt_nonneg _) zero_le_one
  simpa only [one_mul, mul_one] using mul_le_mul hp ht (abs_nonneg _) (by norm_num : (0 : ℝ) ≤ 1 * 7)

/-- The exact Box–Muller initialization is uniformly bounded without
evaluating a seed or a coordinate stream. -/
theorem division_initialWeights_norm_le (seed : UInt32) : ‖initialWeights 8 16 4 seed‖ ≤ (7 : ℝ) := by
  apply (pi_norm_le_iff_of_nonneg (by norm_num : (0 : ℝ) ≤ 7)).mpr
  intro i
  rw [Real.norm_eq_abs]
  apply abs_normalEntry_le_seven
  rcases i with i | ⟨l, i | i⟩
  all_goals norm_num [CapriMini.Projected.initialVariance, CapriMini.Paired.initialVariance, CapriMini.Paired.width]

private theorem divisionAdamWRate_nonneg_le_one (step : ℕ) :
    0 ≤ divisionAdamWRate step ∧ divisionAdamWRate step ≤ 1 := by
  unfold divisionAdamWRate
  split
  · rename_i h
    have hc : (step : ℝ) ≤ 20 := by exact_mod_cast h
    exact ⟨by positivity, by linarith only [hc]⟩
  · constructor
    · linarith only [Real.neg_one_le_cos (Real.pi * ↑(step - 20) / 1980)]
    · linarith only [Real.cos_le_one (Real.pi * ↑(step - 20) / 1980)]

/-- The exact update-2000 weights of every seed lie in the phase ball
of radius 170. No checkpoint evaluation is required. -/
theorem divisionAdamW_checkpoint_norm_le {seed : UInt32} {s : DivisionAdamWState}
    (hs : divisionAdamWRun 2000 seed = some s) : ‖s.weights‖ ≤ (170 : ℝ) := by
  let tail : ℕ → ℝ := fun _ => 0
  let rate := divisionAdamWExtendedRate tail
  choose state hstate using fun t => scheduledRun_total rate t seed
  have heq : state 2000 = s := by
    apply Option.some.inj
    rw [← hstate 2000]
    exact (scheduledRun_tail tail 0 seed).trans hs
  have hlegal (t : ℕ) : 0 ≤ rate t ∧ 0 ≤ 1 - rate t * (1 / 100 : ℝ) := by
    have hrate : 0 ≤ rate t ∧ rate t ≤ 1 := by
      unfold rate divisionAdamWExtendedRate
      split
      · exact divisionAdamWRate_nonneg_le_one _
      · exact ⟨le_rfl, zero_le_one⟩
    exact ⟨hrate.1, by linarith only [hrate.2]⟩
  subst s
  apply (pi_norm_le_iff_of_nonneg (by norm_num : (0 : ℝ) ≤ 170)).mpr
  intro i
  obtain ⟨hinit, g, hg⟩ := scheduledRun_scalarHistory hstate i
  let u (n : ℕ) := (state n).optimizer i
  have hu : u 0 = seededScalarState (initialWeights 8 16 4 seed i) := hinit
  have hbox := scalar_scheduled_original_parameter_box (1 / 100000000) (1 / 100)
    rate u g hg (by rw [hu]; rfl) (by rw [hu]; rfl) (by rw [hu]; rfl) (by norm_num) (by norm_num) hlegal
  have hi : |(u 0).parameter| ≤ 7 := by
    rw [hu]
    exact (norm_le_pi_norm (initialWeights 8 16 4 seed) i).trans (division_initialWeights_norm_le seed)
  change |(u 2000).parameter| ≤ _
  exact (hbox 2000).trans (max_le (hi.trans (by norm_num)) (by norm_num))

example : ‖initialWeights 8 16 4 17‖ ≤ (7 : ℝ) :=
  division_initialWeights_norm_le 17

example : ∃ s, divisionAdamWRun 2000 11 = some s ∧ ‖s.weights‖ ≤ (170 : ℝ) := by
  obtain ⟨state, hstate⟩ := divisionAdamW_prefix_total 11
  have hs := hstate 2000 le_rfl
  exact ⟨state 2000, hs, divisionAdamW_checkpoint_norm_le hs⟩

end Transformer.Rotate90.CapriMicro
