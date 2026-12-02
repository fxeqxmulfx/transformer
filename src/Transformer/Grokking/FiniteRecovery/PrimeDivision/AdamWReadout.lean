module

public import Transformer.Grokking.AdamW.ScheduledConvergence
public import Transformer.Grokking.FiniteRecovery.PrimeDivision.SGDLogLaw
import Transformer.GRH

/-!
# Native AdamW on a real quotient-coordinate readout

PrimeDivision.SGDCoordinates gives the normalized least-squares
curvature 96 times the batch class frequency. The AdamW update here
uses that scalar gradient, both retained buffers and the actual bias
clock. The parameter is the real quotient value, so the adaptive
normalization is performed in quotient coordinates.
-/

@[expose] public section

open Filter Finset Transformer.Grokking.AdamW
open scoped Topology

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ

/-- Native scalar AdamW with the exact-label least-squares gradient for one quotient class. -/
noncomputable def primeDivisionAdamWCoordinate97 (b1 b2 eps decay target : ℝ)
    (rate curvature : ℕ → ℝ) (initial : ScalarState) : ℕ → ScalarState
  | 0 => initial
  | t + 1 =>
    let s := primeDivisionAdamWCoordinate97 b1 b2 eps decay target rate curvature initial t
    scalarNativeStep b1 b2 eps decay (rate t) s (curvature t * (s.parameter - target))

/-- The SGDCoordinates batch gradient tends to zero at its exact target
even if the class frequency keeps changing within a bounded range. -/
private theorem quotientGradient_tendsto_zero {weight curvature : ℕ → ℝ} {target B : ℝ}
    (hParam : Tendsto weight atTop (𝓝 target)) (hBound : ∀ n, |curvature n| ≤ B) :
    Tendsto (fun t => curvature t * (weight t - target)) atTop (𝓝 0) := by
  have hErr : Tendsto (fun t => weight t - target) atTop (𝓝 0) := by
    simpa only [sub_self] using hParam.sub_const target
  have hlim := (tendsto_zero_iff_norm_tendsto_zero.mp hErr).const_mul B
  rw [mul_zero] at hlim
  apply tendsto_zero_iff_norm_tendsto_zero.mpr
  refine squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) ?_ hlim
  exact Eventually.of_forall fun t => by
    rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_mul]
    exact mul_le_mul_of_nonneg_right (hBound t) (abs_nonneg _)

example := quotientGradient_tendsto_zero (weight := fun _ => 2) (curvature := fun _ => 1)
  (B := 1) tendsto_const_nhds (fun _ => by norm_num)

/-- Positive decoupled decay rules out a nonzero exact target at a positive limiting rate.
The statement is pathwise and allows any bounded sequence of batch curvatures. -/
theorem primeDivisionAdamWCoordinate97_not_tendsto_target (b1 b2 eps decay target limitRate B : ℝ)
    (rate curvature : ℕ → ℝ) (initial : ScalarState)
    (hb1 : 0 ≤ b1) (h1 : b1 < 1) (hb2 : 0 ≤ b2) (h2 : b2 < 1)
    (he : 0 < eps) (hd : 0 < decay) (hη : 0 < limitRate) (hTarget : target ≠ 0)
    (hRate : Tendsto rate atTop (𝓝 limitRate)) (hBound : ∀ n, |curvature n| ≤ B) :
    ¬ Tendsto (fun t =>
      (primeDivisionAdamWCoordinate97 b1 b2 eps decay target rate curvature initial t).parameter)
      atTop (𝓝 target) := by
  intro hParam
  let state := primeDivisionAdamWCoordinate97 b1 b2 eps decay target rate curvature initial
  let gradient (t : ℕ) := curvature t * ((state t).parameter - target)
  have hg : Tendsto gradient atTop (𝓝 0) := quotientGradient_tendsto_zero hParam hBound
  have h := scalar_schedule_limit_balance b1 b2 eps decay limitRate target 0 rate gradient state
    (fun _ => rfl) hb1 h1 hb2 h2 he hη hRate hParam hg
  simp only [zero_div, add_zero] at h
  exact hTarget ((mul_eq_zero.mp h).resolve_left hd.ne')

/-- At infinite total learning rate, even vanishing individual rates
cannot converge to the nonzero exact least-squares quotient target with
positive decoupled decay. All bounded time-varying batch curvatures are
allowed. Source: the quotient-coordinate loss of SGDCoordinates and
WD13's native normalization and decoupled decay. -/
theorem primeDivisionAdamWCoordinate97_not_tendsto_target_of_nonsummable
    {b1 b2 eps decay target B : ℝ} (rate curvature : ℕ → ℝ) (initial : ScalarState)
    (hb1 : 0 ≤ b1) (h1 : b1 < 1) (hb2 : 0 ≤ b2) (h2 : b2 < 1)
    (he : 0 < eps) (hd : 0 < decay) (hTarget : target ≠ 0)
    (hrate : ∀ t, 0 ≤ rate t ∧ rate t * decay ≤ 1) (hsum : ¬ Summable rate)
    (hBound : ∀ t, |curvature t| ≤ B) :
    ¬ Tendsto (fun t =>
      (primeDivisionAdamWCoordinate97 b1 b2 eps decay target rate curvature initial t).parameter)
      atTop (𝓝 target) := by
  intro hParam
  let state := primeDivisionAdamWCoordinate97 b1 b2 eps decay target rate curvature initial
  let gradient (t : ℕ) := curvature t * ((state t).parameter - target)
  have hg : Tendsto gradient atTop (𝓝 0) := quotientGradient_tendsto_zero hParam hBound
  have hz : Tendsto (fun t => (state t).parameter) atTop (𝓝 0) := by
    simpa only [zero_div, neg_zero] using
      scalar_scheduled_tendsto_of_gradient_limit
        (state := state) (fun _ => rfl) hb1 h1 hb2 h2 he hd hrate hsum hg
  exact hTarget (tendsto_nhds_unique hParam hz)

example := primeDivisionAdamWCoordinate97_not_tendsto_target_of_nonsummable
  (b1 := 9 / 10) (b2 := 49 / 50) (eps := 1) (decay := 1) (target := 2) (B := 1)
  (fun _ => 1 / 2) (fun _ => 1) (seededScalarState 0)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (fun _ => by norm_num) (fun h => (by norm_num : (1 / 2 : ℝ) ≠ 0) ((summable_const_iff _).mp h))
  (fun _ => by norm_num)

/-- Every exact-label batch stream has bounded quotient curvature, including
the fresh prime streams from UniformSGD. -/
theorem primeDivisionBatchCurvature97_abs_le {m : ℕ} (batch : Fin m → Units97) (q : Units97) :
    |96 * primeDivisionBatchFrequency97 batch q| ≤ 96 := by
  by_cases hm : m = 0
  · subst m
    simp [primeDivisionBatchFrequency97_eq_hits]
  · have hpos : 0 < (m : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hm)
    have hk : (primeBatchHits97 batch q : ℝ) ≤ m := by exact_mod_cast primeBatchHits97_le batch q
    rw [primeDivisionBatchFrequency97_eq_hits, abs_of_nonneg (by positivity)]
    exact (mul_le_mul_of_nonneg_left ((div_le_iff₀ hpos).mpr (by simpa using hk))
      (by norm_num : (0 : ℝ) ≤ 96)).trans_eq (mul_one _)

/-- The exact-target obstruction applies to every stream of unit quotient batches. -/
theorem primeDivisionAdamWBatch97_not_tendsto_target {m : ℕ} (batches : ℕ → Fin m → Units97)
    (q : Units97) (b1 b2 eps decay target limitRate : ℝ) (rate : ℕ → ℝ)
    (initial : ScalarState) (hb1 : 0 ≤ b1) (h1 : b1 < 1) (hb2 : 0 ≤ b2) (h2 : b2 < 1)
    (he : 0 < eps) (hd : 0 < decay) (hη : 0 < limitRate) (hTarget : target ≠ 0)
    (hRate : Tendsto rate atTop (𝓝 limitRate)) :
    ¬ Tendsto (fun t => (primeDivisionAdamWCoordinate97 b1 b2 eps decay target rate
      (fun n => 96 * primeDivisionBatchFrequency97 (batches n) q) initial t).parameter)
      atTop (𝓝 target) :=
  primeDivisionAdamWCoordinate97_not_tendsto_target b1 b2 eps decay target limitRate 96 rate _
    initial hb1 h1 hb2 h2 he hd hη hTarget hRate
    (fun n => primeDivisionBatchCurvature97_abs_le (batches n) q)

/-- The infinite-total-rate obstruction holds for each quotient class of
every sequence of unit batches. The training batch may change at every
update. Source: the exact batch class frequency of SGDCoordinates. -/
theorem primeDivisionAdamWBatch97_not_tendsto_target_of_nonsummable {m : ℕ}
    (batches : ℕ → Fin m → Units97) (q : Units97)
    {b1 b2 eps decay target : ℝ} (rate : ℕ → ℝ) (initial : ScalarState)
    (hb1 : 0 ≤ b1) (h1 : b1 < 1) (hb2 : 0 ≤ b2) (h2 : b2 < 1)
    (he : 0 < eps) (hd : 0 < decay) (hTarget : target ≠ 0)
    (hrate : ∀ t, 0 ≤ rate t ∧ rate t * decay ≤ 1) (hsum : ¬ Summable rate) :
    ¬ Tendsto (fun t => (primeDivisionAdamWCoordinate97 b1 b2 eps decay target rate
      (fun n => 96 * primeDivisionBatchFrequency97 (batches n) q) initial t).parameter)
      atTop (𝓝 target) :=
  primeDivisionAdamWCoordinate97_not_tendsto_target_of_nonsummable rate _ initial
    hb1 h1 hb2 h2 he hd hTarget hrate hsum (fun n => primeDivisionBatchCurvature97_abs_le (batches n) q)

example :
    let rate (t : ℕ) := 1 / ((t : ℝ) + 2)
    let batches (t : ℕ) (_ : Fin 2) : Units97 := if t % 2 = 0 then 1 else -1
    ¬ Tendsto (fun t => (primeDivisionAdamWCoordinate97 (9 / 10) (49 / 50) (1 / 100000000)
      (1 / 100) 1 rate (fun n => 96 * primeDivisionBatchFrequency97 (batches n) 1)
      (seededScalarState 0) t).parameter) atTop (𝓝 1) := by
  dsimp only
  apply primeDivisionAdamWBatch97_not_tendsto_target_of_nonsummable
    (fun t (_ : Fin 2) => if t % 2 = 0 then 1 else -1) 1 _ _
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  · intro t
    have hpositive : 0 < (t : ℝ) + 2 := by positivity
    refine ⟨by positivity, ?_⟩
    rw [div_mul_eq_mul_div, one_mul]
    exact (div_le_iff₀ hpositive).mpr (by linarith [Nat.cast_nonneg (α := ℝ) t])
  · intro h
    apply Real.not_summable_one_div_natCast
    exact (summable_nat_add_iff 2).mp (by simpa only [Nat.cast_add, Nat.cast_ofNat] using h)

/-- Native AdamW can reach a biased population coordinate at a positive rate,
but its limit must solve the normalized decay balance. -/
theorem primeDivisionAdamWPopulation97_limit_balance
    (b1 b2 eps decay target limitRate curvature w : ℝ)
    (rate : ℕ → ℝ) (initial : ScalarState)
    (hb1 : 0 ≤ b1) (h1 : b1 < 1) (hb2 : 0 ≤ b2) (h2 : b2 < 1)
    (he : 0 < eps) (hη : 0 < limitRate) (hRate : Tendsto rate atTop (𝓝 limitRate))
    (h : Tendsto (fun n => (primeDivisionAdamWCoordinate97 b1 b2 eps decay target rate
      (fun _ => curvature) initial n).parameter) atTop (𝓝 w)) :
    decay * w + curvature * (w - target) / (|curvature * (w - target)| + eps) = 0 := by
  let state := primeDivisionAdamWCoordinate97 b1 b2 eps decay target rate (fun _ => curvature) initial
  let g (n : ℕ) := curvature * ((state n).parameter - target)
  have hg : Tendsto g atTop (𝓝 (curvature * (w - target))) := (h.sub_const target).const_mul curvature
  exact scalar_schedule_limit_balance b1 b2 eps decay limitRate w _ rate g state
    (fun _ => rfl) hb1 h1 hb2 h2 he hη hRate h hg

example := primeDivisionAdamWBatch97_not_tendsto_target (m := 96) (fun _ _ => 1) 1
  (9 / 10) (95 / 100) (1 / 100000000) (1 / 10000) 1 (1 / 1000) (fun _ => 1 / 1000)
  (seededScalarState 0) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) tendsto_const_nhds

end Transformer.Grokking.FiniteRecovery
