module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.SGDLogLaw
public import Transformer.Grokking.FiniteRecovery.PrimeDivision.LogDriftCertificate
import Transformer.GRH

/-!
# Almost-sure convergence and the sharp small-batch threshold

The strong law makes the scalar products exponentially contract when
their expected log is negative. With a positive drift at an initially
nonzero coordinate, the iteration cannot converge to the target.
-/

@[expose] public section

open Filter Finset MeasureTheory Set
open scoped Topology

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ
local notation "Weights97" => EuclideanSpace ℂ (MulChar (ZMod 97) ℂ)
attribute [local instance] unitQuotientMeasurableSpace97 primeNumeratorMeasurableSpace97

private theorem tendsto_value_of_sq_norm_tendsto_zero {f : ℕ → Weights97} {wStar : Weights97}
    (h : ∀ q : Units97, Tendsto (fun t => ‖primeDivisionValueEquiv97 (f t - wStar) q‖ ^ 2)
      atTop (𝓝 0)) :
    Tendsto f atTop (𝓝 wStar) := by
  have he : Tendsto (fun t => ‖primeDivisionValueEquiv97 (f t - wStar)‖ ^ 2) atTop (𝓝 0) := by
    simp only [EuclideanSpace.norm_sq_eq]
    simpa using tendsto_finsetSum Finset.univ (fun q _ => h q)
  have hn : Tendsto (fun t => ‖f t - wStar‖ ^ 2) atTop (𝓝 0) := by
    have h' := he.const_mul (1 / 96 : ℝ)
    simp only [norm_sq_primeDivisionValueEquiv97, ← mul_assoc] at h'
    norm_num at h'
    exact h'
  apply tendsto_iff_norm_sub_tendsto_zero.mpr
  simpa only [Function.comp_def, Real.sqrt_zero, Real.sqrt_sq (norm_nonneg _)] using
    (Real.continuous_sqrt.continuousAt (x := 0)).tendsto.comp hn

/-- Negative drift in each class gives almost-sure convergence of unit-step SGD. -/
theorem ae_uniformPrimeSGD97_converges_of_logDrift_neg {m : ℕ} (hm : 0 < m) (hm' : m < 96)
    {x : ℝ} (hx : 2 ≤ x) (b : Units97) (wStar w₀ : Weights97)
    (h : ∀ q, primeBatchLogDrift97 m (primeDivisionFrequency97 b q x) < 0) :
    ∀ᵐ a ∂(primeDivisionSGDMeasure97 m x),
      Tendsto (primeDivisionSGD97 (fun n i => primeUnitQuotient97 b (a n i)) wStar w₀)
        atTop (𝓝 wStar) := by
  have hae := ae_all_iff.mpr (fun q : Units97 => ae_tendsto_uniformPrimeSGD97_log_average (m := m) hx b q)
  filter_upwards [hae] with a ha
  apply tendsto_value_of_sq_norm_tendsto_zero
  intro q
  let B (n : ℕ) (i : Fin m) := primeUnitQuotient97 b (a n i)
  let D := primeBatchLogDrift97 m (primeDivisionFrequency97 b q x)
  let S (t : ℕ) := ∑ n ∈ Finset.range t, Real.log (primeBatchMultiplierAbs97 m (primeBatchHits97 (B n) q))
  let C := ‖primeDivisionValueEquiv97 (w₀ - wStar) q‖ ^ 2
  have hD : D < 0 := h q
  have hS : Tendsto (fun t => S t / t) atTop (𝓝 D) := ha q
  have hEv : ∀ᶠ t : ℕ in atTop, S t ≤ (t : ℝ) * (D / 2) := by
    filter_upwards [hS.eventually (Iio_mem_nhds (show D < D / 2 by linarith)),
      eventually_gt_atTop (0 : ℕ)] with t ht ht₀
    exact ((div_lt_iff₀ (Nat.cast_pos.mpr ht₀)).mp ht).le.trans_eq (mul_comm _ _)
  have hExp : Real.exp D < 1 := by simpa only [Real.exp_zero] using Real.exp_lt_exp.mpr hD
  refine squeeze_zero' (g := fun t : ℕ => (Real.exp D) ^ t * C)
    (Eventually.of_forall fun _ => sq_nonneg _) ?_ ?_
  · filter_upwards [hEv] with t ht
    rw [sq_norm_primeDivisionSGD97_value_sub_eq_exp hm hm', ← Real.exp_natCast_mul]
    change Real.exp (2 * S t) * C ≤ Real.exp ((t : ℝ) * D) * C
    apply mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr ?_) (sq_nonneg _)
    calc
      2 * S t ≤ 2 * ((t : ℝ) * (D / 2)) := mul_le_mul_of_nonneg_left ht (by norm_num)
      _ = (t : ℝ) * D := by ring
  · simpa only [zero_mul] using
      (tendsto_pow_atTop_nhds_zero_of_lt_one (Real.exp_pos _).le hExp).mul_const C

private theorem exists_nonzero_initial_value {wStar w₀ : Weights97} (hne : w₀ ≠ wStar) :
    ∃ q : Units97, primeDivisionValueEquiv97 (w₀ - wStar) q ≠ 0 := by
  by_contra! h
  apply hne
  apply sub_eq_zero.mp
  apply primeDivisionValueEquiv97.injective
  ext q
  simpa only [map_zero, PiLp.zero_apply] using h q

private theorem not_tendsto_of_eventually_value_sq_ge {wStar w₀ : Weights97} {f : ℕ → Weights97}
    {q : Units97} (hq : primeDivisionValueEquiv97 (w₀ - wStar) q ≠ 0)
    (h : ∀ᶠ t in atTop, ‖primeDivisionValueEquiv97 (w₀ - wStar) q‖ ^ 2 ≤
      ‖primeDivisionValueEquiv97 (f t - wStar) q‖ ^ 2) :
    ¬ Tendsto f atTop (𝓝 wStar) := by
  intro hf
  have hz : Tendsto (fun t => primeDivisionValueEquiv97 (f t - wStar) q) atTop (𝓝 0) := by
    have h' := (PiLp.continuous_apply (p := 2) _ q).continuousAt.tendsto.comp
      (primeDivisionValueEquiv97.continuous.continuousAt.tendsto.comp (hf.sub_const wStar))
    simpa only [Function.comp_def, sub_self, map_zero, PiLp.zero_apply] using h'
  have ht : Tendsto (fun t => ‖primeDivisionValueEquiv97 (f t - wStar) q‖ ^ 2) atTop (𝓝 0) := by
    simpa only [norm_zero, zero_pow (by decide : (2 : ℕ) ≠ 0)] using hz.norm.pow 2
  have hp : 0 < ‖primeDivisionValueEquiv97 (w₀ - wStar) q‖ ^ 2 := by
    exact pow_pos (norm_pos_iff.mpr hq) _
  have hc := (h.and (ht.eventually (Iio_mem_nhds hp))).exists
  obtain ⟨t, h₁, h₂⟩ := hc
  exact h₂.not_ge h₁

/-- No path can converge from a different initialization when at most 48 samples are used. -/
theorem not_tendsto_primeDivisionSGD97_of_le_fortyEight {m : ℕ} (hm : 0 < m)
    (hm' : m ≤ 48) (batches : ℕ → Fin m → Units97) {wStar w₀ : Weights97} (hne : w₀ ≠ wStar) :
    ¬ Tendsto (primeDivisionSGD97 batches wStar w₀) atTop (𝓝 wStar) := by
  obtain ⟨q, hq⟩ := exists_nonzero_initial_value hne
  apply not_tendsto_of_eventually_value_sq_ge hq
  refine Eventually.of_forall fun t => ?_
  rw [sq_norm_primeDivisionSGD97_value_sub]
  have hprod : 1 ≤ ∏ n ∈ Finset.range t, (1 - 96 * primeDivisionBatchFrequency97 (batches n) q) ^ 2 := by
    calc
      (1 : ℝ) = ∏ _n ∈ Finset.range t, (1 : ℝ) := Finset.prod_const_one.symm
      _ ≤ _ := by
        refine Finset.prod_le_prod₀ (fun _ _ => zero_le_one) fun n _ => ?_
        rw [primeDivisionBatchFrequency97_eq_hits, ← mul_div_assoc, ← sq_abs]
        simpa only [primeBatchMultiplierAbs97, one_pow] using (sq_le_sq₀ zero_le_one (abs_nonneg _)).mpr
          (one_le_primeBatchMultiplierAbs97_of_le_fortyEight hm hm' (primeBatchHits97 (batches n) q))
  exact le_mul_of_one_le_left (sq_nonneg _) hprod

/-- Positive log drift in every class prevents convergence from any different initialization. -/
theorem ae_uniformPrimeSGD97_not_converges_of_logDrift_pos {m : ℕ} (hm : 0 < m) (hm' : m < 96)
    {x : ℝ} (hx : 2 ≤ x) (b : Units97) {wStar w₀ : Weights97} (hne : w₀ ≠ wStar)
    (h : ∀ q, 0 < primeBatchLogDrift97 m (primeDivisionFrequency97 b q x)) :
    ∀ᵐ a ∂(primeDivisionSGDMeasure97 m x),
      ¬ Tendsto (primeDivisionSGD97 (fun n i => primeUnitQuotient97 b (a n i)) wStar w₀)
        atTop (𝓝 wStar) := by
  obtain ⟨q, hq⟩ := exists_nonzero_initial_value hne
  filter_upwards [ae_tendsto_uniformPrimeSGD97_log_average (m := m) hx b q] with a ha
  apply not_tendsto_of_eventually_value_sq_ge hq
  filter_upwards [ha.eventually (Ioi_mem_nhds (h q)), eventually_gt_atTop (0 : ℕ)] with t ht ht₀
  rw [sq_norm_primeDivisionSGD97_value_sub_eq_exp hm hm']
  apply le_mul_of_one_le_left (sq_nonneg _)
  rw [← Real.exp_zero, Real.exp_le_exp]
  have hs := (lt_div_iff₀ (Nat.cast_pos.mpr ht₀)).mp ht
  exact mul_nonneg (by norm_num) (by simpa only [zero_mul] using hs.le)

/-- Under GRH, sizes 57 through 95 eventually give almost-sure convergence.
The existing second-moment theorem covers all larger sizes. -/
theorem eventually_ae_uniformPrimeSGD97_converges_of_grh (grh : DirichletLZerosOnLine)
    {m : ℕ} (hm : 57 ≤ m) :
    ∀ᶠ x : ℝ in atTop, ∀ (b : Units97) (wStar w₀ : Weights97),
      ∀ᵐ a ∂(primeDivisionSGDMeasure97 m x),
        Tendsto (primeDivisionSGD97 (fun n i => primeUnitQuotient97 b (a n i)) wStar w₀)
          atTop (𝓝 wStar) := by
  by_cases hi : 96 ≤ m
  · exact (eventually_uniformPrimeSGD97_secondMoment_and_ae_converges_of_grh grh hi).mono
      fun x hx b wStar w₀ => (hx b wStar w₀).2
  have h := primeBatchLogDrift97_uniform_neg hm (by omega)
  have he : ∀ᶠ x in atTop, ∀ b q : Units97,
      primeBatchLogDrift97 m (primeDivisionFrequency97 b q x) < 0 := by
    refine Filter.eventually_all.mpr fun b => Filter.eventually_all.mpr fun q => ?_
    exact ((continuous_primeBatchLogDrift97 m).continuousAt.tendsto.comp
      (tendsto_primeDivisionFrequency97_of_grh grh b q)).eventually (Iio_mem_nhds h)
  filter_upwards [he, eventually_ge_atTop (2 : ℝ)] with x hx hx₂ b wStar w₀
  exact ae_uniformPrimeSGD97_converges_of_logDrift_neg (by omega) (by omega) hx₂ b wStar w₀ (hx b)

/-- Below 57, unit-step SGD fails almost surely from each different initialization,
at sufficiently large cutoffs under GRH. -/
theorem eventually_ae_uniformPrimeSGD97_not_converges_of_grh (grh : DirichletLZerosOnLine)
    {m : ℕ} (hm : 0 < m) (hm' : m < 57) :
    ∀ᶠ x : ℝ in atTop, ∀ (b : Units97) (wStar w₀ : Weights97), w₀ ≠ wStar →
      ∀ᵐ a ∂(primeDivisionSGDMeasure97 m x),
        ¬ Tendsto (primeDivisionSGD97 (fun n i => primeUnitQuotient97 b (a n i)) wStar w₀)
          atTop (𝓝 wStar) := by
  by_cases hi : m ≤ 48
  · exact Eventually.of_forall fun _ b _ _ hne => Eventually.of_forall fun _ =>
      not_tendsto_primeDivisionSGD97_of_le_fortyEight hm hi _ hne
  have h := primeBatchLogDrift97_uniform_pos (m := m) (by omega) (by omega)
  have he : ∀ᶠ x in atTop, ∀ b q : Units97,
      0 < primeBatchLogDrift97 m (primeDivisionFrequency97 b q x) := by
    refine Filter.eventually_all.mpr fun b => Filter.eventually_all.mpr fun q => ?_
    exact ((continuous_primeBatchLogDrift97 m).continuousAt.tendsto.comp
      (tendsto_primeDivisionFrequency97_of_grh grh b q)).eventually (Ioi_mem_nhds h)
  filter_upwards [he, eventually_ge_atTop (2 : ℝ)] with x hx hx₂ b wStar w₀ hne
  exact ae_uniformPrimeSGD97_not_converges_of_logDrift_pos hm (by omega) hx₂ b hne (hx b)

example := eventually_ae_uniformPrimeSGD97_converges_of_grh
  Transformer.GRH.LFunction_eq_zero_re (m := 57) (by decide)

example := eventually_ae_uniformPrimeSGD97_not_converges_of_grh
  Transformer.GRH.LFunction_eq_zero_re (m := 56) (by decide) (by decide)

end Transformer.Grokking.FiniteRecovery
