module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.NoiseFreshness
import Mathlib.MeasureTheory.Function.LpSeminorm.TriangleInequality

/-!
# Innovation moments of noisy prime batches

In a quotient coordinate each label residual contributes only on a hit.
An independent centered label error therefore contributes variance
p times its conditional second moment. Off-diagonal terms vanish.
-/

@[expose] public section

open Finset MeasureTheory ProbabilityTheory Set
open scoped ENNReal

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ
attribute [local instance] unitQuotientMeasurableSpace97
local instance instMeasurableSingletonClassUnits97Noise : MeasurableSingletonClass Units97 :=
  ⟨fun _ => trivial⟩

/-- The unit-step innovation from independent noisy labels on rows of a single batch. -/
noncomputable def noisyPrimeBatchInnovation97 {m : ℕ} (batch : Fin m → Units97)
    (noise : Fin m → ℝ) (q : Units97) : ℝ :=
  96 / (m : ℝ) * ∑ i : Fin m, if batch i = q then noise i else 0

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- For each class, the innovation is centered, has zero cross moment with
the error multiplier, and has second moment 96² p σ² / m. -/
theorem noisyPrimeBatchInnovation97_moments {m : ℕ} (hm : 0 < m)
    (draw : Fin m → Ω → Units97) (noise : Fin m → Ω → ℝ)
    (hdraw : ∀ i, Measurable (draw i)) (hnoise : ∀ i, Measurable (noise i))
    (hind : IndepFun (fun ω i => draw i ω) (fun ω i => noise i ω) μ)
    (hindNoise : Pairwise fun i j => IndepFun (noise i) (noise j) μ)
    (hL2 : ∀ i, MemLp (noise i) 2 μ) (hmean : ∀ i, (∫ ω, noise i ω ∂μ) = 0)
    (q : Units97) (p σ₂ : ℝ)
    (hLaw : ∀ i, μ.real {ω | draw i ω = q} = p)
    (hVar : ∀ i, (∫ ω, noise i ω ^ 2 ∂μ) = σ₂) :
    let A (ω : Ω) := 1 - 96 * primeDivisionBatchFrequency97 (fun i => draw i ω) q
    let Z (ω : Ω) := noisyPrimeBatchInnovation97 (fun i => draw i ω) (fun i => noise i ω) q
    MemLp A ⊤ μ ∧ MemLp Z 2 μ ∧
      (∫ ω, Z ω ∂μ) = 0 ∧ (∫ ω, A ω * Z ω ∂μ) = 0 ∧
      (∫ ω, Z ω ^ 2 ∂μ) = 96 ^ 2 * p * σ₂ / m := by
  let D (ω : Ω) (i : Fin m) := draw i ω
  let N (ω : Ω) (i : Fin m) := noise i ω
  let F (b : Fin m → Units97) := 1 - 96 * primeDivisionBatchFrequency97 b q
  let H (i : Fin m) (b : Fin m → Units97) : ℝ := if b i = q then 1 else 0
  let W (i : Fin m) (ω : Ω) := H i (D ω) * noise i ω
  let c : ℝ := 96 / m
  have hD : Measurable D := Measurable.of_eval hdraw
  have hF : Measurable F := measurable_of_countable _
  have hH (i : Fin m) : Measurable (H i) := measurable_of_countable _
  obtain ⟨L, hL⟩ := (Set.finite_range (fun b => ‖F b‖)).bddAbove
  have hA : MemLp (F ∘ D) ⊤ μ := MemLp.of_bound (hF.comp hD).aestronglyMeasurable L
    (Filter.Eventually.of_forall fun ω => hL (Set.mem_range_self (D ω)))
  have hHLp (i : Fin m) : MemLp (H i ∘ D) ⊤ μ := by
    refine MemLp.of_bound ((hH i).comp hD).aestronglyMeasurable 1 (.of_forall fun ω => ?_)
    dsimp [H, D, Function.comp_def]
    split <;> simp
  have hW (i : Fin m) : MemLp (W i) 2 μ := (hHLp i).fun_mul (hL2 i)
  have hZ (ω : Ω) : noisyPrimeBatchInnovation97 (D ω) (N ω) q = c * ∑ i, W i ω := by
    simp only [noisyPrimeBatchInnovation97, c]
    congr 1
    exact Finset.sum_congr rfl (fun i _ => by dsimp [W, H, N]; split <;> simp)
  have hZLp : MemLp (fun ω => noisyPrimeBatchInnovation97 (D ω) (N ω) q) 2 μ := by
    simp_rw [hZ]
    exact (memLp_finsetSum _ fun i _ => hW i).const_mul c
  have hWH (i : Fin m) (f : (Fin m → Units97) → ℝ) (hf : Measurable f) :
      (∫ ω, f (D ω) * noise i ω ∂μ) = 0 := by
    have hi : IndepFun (f ∘ D) (noise i) μ := hind.comp hf (measurable_pi_apply i)
    change (∫ ω, (f ∘ D) ω * noise i ω ∂μ) = 0
    rw [hi.integral_fun_mul_eq_mul_integral (hf.comp hD).aestronglyMeasurable
      (hnoise i).aestronglyMeasurable, hmean, mul_zero]
  have hWHH (i j : Fin m) :
      (∫ ω, W i ω * W j ω ∂μ) = if i = j then p * σ₂ else 0 := by
    have hEq : (fun ω => W i ω * W j ω) =
        (fun ω => (H i (D ω) * H j (D ω)) * (noise i ω * noise j ω)) := by
      funext ω
      dsimp [W]
      ring
    rw [hEq]
    have hi : IndepFun (fun ω => H i (D ω) * H j (D ω))
        (fun ω => noise i ω * noise j ω) μ :=
      hind.comp ((hH i).mul (hH j)) ((measurable_pi_apply i).mul (measurable_pi_apply j))
    rw [hi.integral_fun_mul_eq_mul_integral (by fun_prop)
      ((hnoise i).mul (hnoise j)).aestronglyMeasurable]
    split
    · rename_i hij
      subst j
      have hI : (fun ω => H i (D ω) * H i (D ω)) = {ω | draw i ω = q}.indicator 1 := by
        funext ω
        by_cases h : draw i ω = q <;> simp [D, H, h]
      have hset : MeasurableSet {ω | draw i ω = q} :=
        (measurableSet_singleton q).preimage (hdraw i)
      have hv : (∫ ω, noise i ω * noise i ω ∂μ) = σ₂ := by simpa only [pow_two] using hVar i
      rw [hI, integral_indicator_one hset, hLaw, hv]
    · rename_i hij
      rw [(hindNoise hij).integral_fun_mul_eq_mul_integral
        (hnoise i).aestronglyMeasurable (hnoise j).aestronglyMeasurable, hmean, zero_mul, mul_zero]
  have hWW (i j : Fin m) : Integrable (fun ω => W i ω * W j ω) μ :=
    memLp_one_iff_integrable.mp ((hW i).fun_mul (hW j))
  change MemLp (F ∘ D) ⊤ μ ∧ MemLp (fun ω => noisyPrimeBatchInnovation97 (D ω) (N ω) q) 2 μ ∧
    (∫ ω, noisyPrimeBatchInnovation97 (D ω) (N ω) q ∂μ) = 0 ∧
    (∫ ω, F (D ω) * noisyPrimeBatchInnovation97 (D ω) (N ω) q ∂μ) = 0 ∧
    (∫ ω, noisyPrimeBatchInnovation97 (D ω) (N ω) q ^ 2 ∂μ) = _
  refine ⟨hA, hZLp, ?_, ?_, ?_⟩
  · simp_rw [hZ]
    rw [integral_const_mul, integral_finsetSum _ (fun i _ => (hW i).integrable (by norm_num))]
    simp only [W, show ∀ i, (∫ ω, H i (D ω) * noise i ω ∂μ) = 0 from fun i => hWH i _ (hH i),
      Finset.sum_const_zero, mul_zero]
  · simp_rw [hZ]
    have he (ω : Ω) : F (D ω) * (c * ∑ i, W i ω) = c * ∑ i, (F (D ω) * W i ω) := by
      rw [← mul_assoc, mul_comm (F (D ω)) c, mul_assoc, Finset.mul_sum]
    simp_rw [he]
    have hI (i : Fin m) : Integrable (fun ω => F (D ω) * W i ω) μ :=
      ((hA.fun_mul (hW i) : MemLp _ 2 μ).integrable (by norm_num))
    rw [integral_const_mul, integral_finsetSum _ (fun i _ => hI i)]
    have h₀ (i : Fin m) : (∫ ω, F (D ω) * W i ω ∂μ) = 0 := by
      simp only [W, ← mul_assoc]
      exact hWH i _ (hF.mul (hH i))
    simp only [h₀, Finset.sum_const_zero, mul_zero]
  · simp_rw [hZ, mul_pow]
    rw [integral_const_mul]
    simp_rw [pow_two (∑ i : Fin m, W i _), Finset.sum_mul]
    simp_rw [Finset.mul_sum]
    rw [integral_finsetSum _ (fun i _ =>
      integrable_finsetSum _ (fun j _ => hWW i j))]
    simp_rw [integral_finsetSum _ (fun j _ => hWW _ j), hWHH]
    simp only [Finset.sum_ite_eq, Finset.mem_univ, ite_true, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, c]
    have hm₀ : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
    field_simp [hm₀]

attribute [local instance] primeNumeratorMeasurableSpace97 in
example :=
  let hx : (2 : ℝ) ≤ 100 := by norm_num
  letI := isProbabilityMeasure_primeDivisionBatchMeasure97 (m := 2) hx
  noisyPrimeBatchInnovation97_moments (μ := primeDivisionBatchMeasure97 2 100) (m := 2) (by decide)
    (fun i a => primeUnitQuotient97 1 (a i)) (fun _ _ => 0)
    (measurable_primeDivisionBatchQuotient97 1) (fun _ => measurable_const)
    (indepFun_const_right _ (0 : Fin 2 → ℝ))
    (fun _ _ _ => indepFun_const_right _ 0) (fun _ => memLp_const 0)
    (by simp) 1 (primeDivisionFrequency97 1 1 100) 0
    (measureReal_primeDivisionBatchQuotient97 hx 1 1) (by simp)

end Transformer.Grokking.FiniteRecovery
