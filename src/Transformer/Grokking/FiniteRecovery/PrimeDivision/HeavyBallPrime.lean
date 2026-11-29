module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.HeavyBallProcess
public import Transformer.Grokking.FiniteRecovery.PrimeDivision.SGDLogLaw
import Transformer.Grokking.FiniteRecovery.PrimeDivision.NoiseSGDLimit

/-!
# Unit-step heavy-ball on fresh prime quotient batches

The update uses the same exact-label quotient curvature as
SGDCoordinates, plus β times the previous weight increment. The
mean and variance of its random coefficient are the prime-binomial
moments.
-/

@[expose] public section

open Filter Finset MeasureTheory ProbabilityTheory
open scoped Topology ENNReal

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ
attribute [local instance] unitQuotientMeasurableSpace97 primeNumeratorMeasurableSpace97

/-- The two errors in a quotient coordinate of unit-step heavy-ball. -/
noncomputable def primeDivisionHeavyBallErrorState97 {m : ℕ} {x : ℝ} (b q : Units97)
    (β first previous : ℝ) (n : ℕ) (a : ℕ → Fin m → primeUnitNumerators97 x) : ℝ × ℝ :=
  heavyBallErrorState β (fun t a =>
    (1 - 96 * primeDivisionBatchFrequency97 (fun j => primeUnitQuotient97 b (a t j)) q) + β)
    first previous n a

/-- A prime-batch coordinate follows the three-moment recurrence. -/
theorem heavyBallPairMoments_primeDivision97 {m : ℕ} (hm : 0 < m) {x : ℝ} (hx : 2 ≤ x)
    (b q : Units97) (β first previous : ℝ) (n : ℕ) :
    let p := primeDivisionFrequency97 b q x
    heavyBallPairMoments (primeDivisionSGDMeasure97 m x)
      (primeDivisionHeavyBallErrorState97 b q β first previous n) =
      heavyBallMomentRun β (1 - 96 * p + β) (96 ^ 2 * p * (1 - p) / m) first previous n := by
  dsimp only
  let p := primeDivisionFrequency97 b q x
  let ν := primeDivisionBatchMeasure97 m x
  let μ := primeDivisionSGDMeasure97 m x
  let B := Fin m → primeUnitNumerators97 x
  have hν : IsProbabilityMeasure ν := isProbabilityMeasure_primeDivisionBatchMeasure97 hx
  have hμ : IsProbabilityMeasure μ := by
    change IsProbabilityMeasure (Measure.infinitePi fun _ : ℕ => ν)
    infer_instance
  let Q (a : B) (i : Fin m) := primeUnitQuotient97 b (a i)
  let F (a : B) := 1 - 96 * primeDivisionBatchFrequency97 (Q a) q
  let G (a : B) := F a + β
  let A (t : ℕ) (a : ℕ → B) := G (a t)
  have hF : Measurable F := measurable_of_countable _
  have hG : Measurable G := hF.add_const β
  have hAm (t : ℕ) : Measurable (A t) := hG.comp (measurable_pi_apply t)
  have hInd : iIndepFun A μ :=
    iIndepFun_infinitePi (P := fun _ : ℕ => ν) (X := fun _ => G) (fun _ => hG)
  obtain ⟨LF, hLF⟩ := (Set.finite_range (fun a : B => ‖F a‖)).bddAbove
  have hFLp : MemLp F 2 ν := MemLp.of_bound hF.aestronglyMeasurable LF
    (Eventually.of_forall fun a => hLF (Set.mem_range_self a))
  obtain ⟨LG, hLG⟩ := (Set.finite_range (fun a : B => ‖G a‖)).bddAbove
  have hALp (t : ℕ) : MemLp (A t) ⊤ μ := MemLp.of_bound (hAm t).aestronglyMeasurable LG
    (Eventually.of_forall fun a => hLG (Set.mem_range_self (a t)))
  have hf₁ : (∫ a, F a ∂ν) = 1 - 96 * p :=
    integral_primeDivisionBatchMultiplier97_eq hm (fun i a => Q a i)
      (measurable_primeDivisionBatchQuotient97 b) q p (measureReal_primeDivisionBatchQuotient97 hx b q)
  have hf₂ : (∫ a, F a ^ 2 ∂ν) = (1 - 96 * p) ^ 2 + 96 ^ 2 * p * (1 - p) / m :=
    integral_sq_uniformPrimeBatchMultiplier97_eq hm hx b q
  have hg₁ : (∫ a, G a ∂ν) = 1 - 96 * p + β := by
    dsimp only [G]
    rw [integral_add (hFLp.integrable (by norm_num)) (integrable_const _), hf₁]
    simp
  have hg₂ : (∫ a, G a ^ 2 ∂ν) = (1 - 96 * p + β) ^ 2 + 96 ^ 2 * p * (1 - p) / m := by
    have he (a : B) : G a ^ 2 = F a ^ 2 + (2 * β) * F a + β ^ 2 := by dsimp [G]; ring
    simp_rw [he]
    have hInt := hFLp.integrable (by norm_num)
    have hLin : Integrable (fun a : B => 2 * β * F a) ν := hInt.const_mul _
    have hSum : Integrable (fun a : B => F a ^ 2 + 2 * β * F a) ν := hFLp.integrable_sq.add hLin
    have hConst : Integrable (fun _ : B => β ^ 2) ν := integrable_const _
    rw [integral_add hSum hConst, integral_add hFLp.integrable_sq hLin, integral_const_mul, hf₁, hf₂]
    simp
    ring
  have hMap (t : ℕ) (H : B → ℝ) (hH : Measurable H) :
      (∫ a : ℕ → B, H (a t) ∂μ) = ∫ a, H a ∂ν := by
    have hp := measurePreserving_eval_infinitePi (fun _ : ℕ => ν) t
    change (∫ a, H (Function.eval t a) ∂(Measure.infinitePi fun _ : ℕ => ν)) = _
    rw [← integral_map hp.measurable.aemeasurable hH.aestronglyMeasurable, hp.map_eq]
  exact heavyBallPairMoments_heavyBallErrorState β A first previous hAm hInd hALp
    (fun t => (hMap t G hG).trans hg₁)
    (fun t => (hMap t (fun a => G a ^ 2) (hG.pow_const 2)).trans hg₂) n

/-- At each cutoff where the mean multiplier is in the stable range, the
variance margin is necessary and sufficient for all initial states. -/
theorem primeDivisionHeavyBall97_tendsto_zero_iff {m : ℕ} (hm : 0 < m) {x : ℝ} (hx : 2 ≤ x)
    (b q : Units97) {β : ℝ} (hβ : 0 ≤ β)
    (hc : |1 - 96 * primeDivisionFrequency97 b q x + β| < 1 + β) :
    let p := primeDivisionFrequency97 b q x
    (∀ u v, Tendsto (fun n => ∫ a, (primeDivisionHeavyBallErrorState97 b q β u v n a).1 ^ 2
      ∂(primeDivisionSGDMeasure97 m x)) atTop (𝓝 0)) ↔
      96 ^ 2 * p * (1 - p) / m < heavyBallVarianceMargin β (1 - 96 * p + β) := by
  dsimp only
  let p := primeDivisionFrequency97 b q x
  have hp := primeDivisionFrequency97_mem_Icc b q hx
  have hν : 0 ≤ 96 ^ 2 * p * (1 - p) / m := by
    exact div_nonneg (mul_nonneg (mul_nonneg (by norm_num) hp.1) (sub_nonneg.mpr hp.2))
      (Nat.cast_nonneg m)
  have hEq (u v : ℝ) :
      (fun n => ∫ a, (primeDivisionHeavyBallErrorState97 b q β u v n a).1 ^ 2
        ∂(primeDivisionSGDMeasure97 m x)) =
      (fun n => (heavyBallMomentRun β (1 - 96 * p + β) (96 ^ 2 * p * (1 - p) / m) u v n).current) := by
    funext n
    exact congrArg HeavyBallMoments.current (heavyBallPairMoments_primeDivision97 hm hx b q β u v n)
  simp_rw [hEq]
  exact heavyBallMomentRun_tendsto_zero_iff hβ hν hc

example := primeDivisionHeavyBall97_tendsto_zero_iff (m := 96) (by decide)
  (x := 2) (by norm_num) 1 1 (β := 0)

end Transformer.Grokking.FiniteRecovery
