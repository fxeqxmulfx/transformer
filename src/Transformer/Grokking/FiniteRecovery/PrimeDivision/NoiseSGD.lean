module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.NoiseAverage
public import Transformer.Grokking.FiniteRecovery.PrimeDivision.NoiseBatch
public import Transformer.Grokking.FiniteRecovery.PrimeDivision.LogDrift
import Transformer.GRH

/-!
# Noise floor and averaged convergence for prime-division SGD

The batch variance sets the floor at constant step size. The same
independent centered labels keep the averaged iterate consistent.
-/

@[expose] public section

open Filter Finset MeasureTheory ProbabilityTheory Set
open scoped ENNReal Topology

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ
attribute [local instance] unitQuotientMeasurableSpace97
local instance instMeasurableSingletonClassUnits97NoiseSGD : MeasurableSingletonClass Units97 :=
  ⟨fun _ => trivial⟩

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

private theorem integral_primeDivisionBatchMultiplier97_eq {m : ℕ} (hm : 0 < m)
    (draw : Fin m → Ω → Units97) (hdraw : ∀ i, Measurable (draw i))
    (q : Units97) (p : ℝ) (hLaw : ∀ i, μ.real {ω | draw i ω = q} = p) :
    (∫ ω, 1 - 96 * primeDivisionBatchFrequency97 (fun i => draw i ω) q ∂μ) = 1 - 96 * p := by
  let I (i : Fin m) : Ω → ℝ := {ω | draw i ω = q}.indicator 1
  have hSet (i : Fin m) : MeasurableSet {ω | draw i ω = q} :=
    (measurableSet_singleton q).preimage (hdraw i)
  have hInd (i : Fin m) : Integrable (I i) μ := (integrable_const _).indicator (hSet i)
  have hEq (ω : Ω) : 96 * primeDivisionBatchFrequency97 (fun i => draw i ω) q =
      (96 / (m : ℝ)) * ∑ i, I i ω := by
    rw [primeDivisionBatchFrequency97_eq_sum]
    simp only [I, Set.indicator, Pi.one_apply, Set.mem_ofPred_eq]
    ring
  have hS : Integrable (fun ω => (96 / (m : ℝ)) * ∑ i, I i ω) μ :=
    (integrable_finsetSum _ (fun i _ => hInd i)).const_mul _
  have hmean (i : Fin m) : ∫ ω, I i ω ∂μ = p := by
    dsimp only [I]
    rw [integral_indicator_one (hSet i), hLaw]
  simp_rw [hEq]
  rw [integral_sub (integrable_const _) hS, integral_const_mul,
    integral_finsetSum _ (fun i _ => hInd i)]
  simp only [hmean, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  simp [measureReal_def]
  have hm₀ : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
  field_simp [hm₀]

/-- The fixed-step population noise floor of a quotient with hit probability p. -/
noncomputable def primeDivisionNoiseFloor97 (m : ℕ) (p σ₂ : ℝ) : ℝ :=
  (96 ^ 2 * p * σ₂ / m) / (1 - primeDivisionBatchSecondMoment97 m p)

/-- Real independent centered label noise yields the stated steady-state
mean square, and the average of the first T iterates has error O(1/T). -/
theorem noisyPrimeDivisionSGD97_floor_and_average {m : ℕ} (hm : 0 < m)
    (draw : ℕ → Fin m → Ω → Units97) (noise : ℕ → Fin m → Ω → ℝ)
    (hdraw : ∀ t i, Measurable (draw t i)) (hnoise : ∀ t i, Measurable (noise t i))
    (hindDraw : ∀ t, iIndepFun (draw t) μ)
    (hindNoise : ∀ t, Pairwise fun i j => IndepFun (noise t i) (noise t j) μ)
    (hindRows : ∀ t, IndepFun (fun ω i => draw t i ω) (fun ω i => noise t i ω) μ)
    (hindEpochs : iIndepFun (fun t ω => ((fun i => draw t i ω), fun i => noise t i ω)) μ)
    (hL2 : ∀ t i, MemLp (noise t i) 2 μ) (hmean : ∀ t i, (∫ ω, noise t i ω ∂μ) = 0)
    (q : Units97) (p σ₂ e₀ : ℝ) (hLaw : ∀ t i, μ.real {ω | draw t i ω = q} = p)
    (hVar : ∀ t i, (∫ ω, noise t i ω ^ 2 ∂μ) = σ₂)
    (hR : primeDivisionBatchSecondMoment97 m p < 1) (ha : |1 - 96 * p| < 1) :
    let A (t : ℕ) (ω : Ω) := 1 - 96 * primeDivisionBatchFrequency97 (fun i => draw t i ω) q
    let Z (t : ℕ) (ω : Ω) := noisyPrimeBatchInnovation97 (fun i => draw t i ω) (fun i => noise t i ω) q
    let E := noisyQuotientError97 A Z e₀
    Tendsto (fun t => ∫ ω, E t ω ^ 2 ∂μ) atTop (𝓝 (primeDivisionNoiseFloor97 m p σ₂)) ∧
      ∀ T : ℕ, 0 < T →
        (∫ ω, ((∑ t ∈ Finset.range T, E t ω) / T) ^ 2 ∂μ) ≤
          2 * (e₀ ^ 2 + primeDivisionNoiseFloor97 m p σ₂) / ((1 - |1 - 96 * p|) * T) := by
  dsimp only
  let F (b : Fin m → Units97) := 1 - 96 * primeDivisionBatchFrequency97 b q
  let G (a : (Fin m → Units97) × (Fin m → ℝ)) := noisyPrimeBatchInnovation97 a.1 a.2 q
  let A (t : ℕ) (ω : Ω) := F (fun i => draw t i ω)
  let Z (t : ℕ) (ω : Ω) := G ((fun i => draw t i ω), fun i => noise t i ω)
  let E := noisyQuotientError97 A Z e₀
  have hF : Measurable F := measurable_of_countable _
  have hG : Measurable G := by
    unfold G noisyPrimeBatchInnovation97
    apply Measurable.const_mul
    refine Finset.measurable_fun_sum _ fun i _ => ?_
    exact Measurable.ite
      ((measurableSet_singleton q).preimage ((measurable_pi_apply i).comp measurable_fst))
      ((measurable_pi_apply i).comp measurable_snd) measurable_const
  have hmA (t : ℕ) : Measurable (A t) := hF.comp (Measurable.of_eval (hdraw t))
  have hmZ (t : ℕ) : Measurable (Z t) :=
    hG.comp ((Measurable.of_eval (hdraw t)).prodMk (Measurable.of_eval (hnoise t)))
  have hind : iIndepFun (fun t ω => (A t ω, Z t ω)) μ :=
    hindEpochs.comp (fun _ a => (F a.1, G a)) (fun _ => (hF.comp measurable_fst).prodMk hG)
  have hMom (t : ℕ) := noisyPrimeBatchInnovation97_moments hm (draw t) (noise t) (hdraw t)
    (hnoise t) (hindRows t) (hindNoise t) (hL2 t) (hmean t) q p σ₂ (hLaw t) (hVar t)
  have hA (t : ℕ) : MemLp (A t) ⊤ μ := (hMom t).1
  have hZ (t : ℕ) : MemLp (Z t) 2 μ := (hMom t).2.1
  have hmeanZ (t : ℕ) : (∫ ω, Z t ω ∂μ) = 0 := (hMom t).2.2.1
  have hCross (t : ℕ) : (∫ ω, A t ω * Z t ω ∂μ) = 0 := (hMom t).2.2.2.1
  have hN (t : ℕ) : (∫ ω, Z t ω ^ 2 ∂μ) = 96 ^ 2 * p * σ₂ / m := (hMom t).2.2.2.2
  have hMeanA (t : ℕ) : (∫ ω, A t ω ∂μ) = 1 - 96 * p :=
    integral_primeDivisionBatchMultiplier97_eq hm (draw t) (hdraw t) q p (hLaw t)
  have hRlaw (t : ℕ) : (∫ ω, A t ω ^ 2 ∂μ) = primeDivisionBatchSecondMoment97 m p :=
    integral_sq_primeDivisionBatchMultiplier97_eq hm (draw t) (hindDraw t) (hdraw t) q p (hLaw t)
  have hI := indepFun_noisyQuotientError97_step A Z e₀ hmA hmZ hind
  change Tendsto (fun t => ∫ ω, E t ω ^ 2 ∂μ) atTop (𝓝 (primeDivisionNoiseFloor97 m p σ₂)) ∧ _
  refine ⟨tendsto_integral_sq_noisyQuotientError97 A Z e₀ hA hZ hI hCross hR hRlaw hN, ?_⟩
  have hR₀ : 0 ≤ primeDivisionBatchSecondMoment97 m p := by
    rw [← hRlaw 0]
    exact integral_nonneg fun _ => sq_nonneg _
  have hFloor : 0 ≤ primeDivisionNoiseFloor97 m p σ₂ := by
    rw [primeDivisionNoiseFloor97, ← hN 0]
    exact div_nonneg (integral_nonneg fun _ => sq_nonneg _) (sub_nonneg.mpr hR.le)
  have hB (t : ℕ) : (∫ ω, E t ω ^ 2 ∂μ) ≤ e₀ ^ 2 + primeDivisionNoiseFloor97 m p σ₂ := by
    rw [integral_sq_noisyQuotientError97_eq A Z e₀ hA hZ hI hCross hR hRlaw hN]
    have ht := pow_le_one₀ hR₀ hR.le (n := t)
    change primeDivisionNoiseFloor97 m p σ₂ +
      (e₀ ^ 2 - primeDivisionNoiseFloor97 m p σ₂) * primeDivisionBatchSecondMoment97 m p ^ t ≤ _
    nlinarith only [hFloor, ht, pow_nonneg hR₀ t, sq_nonneg e₀,
      mul_nonneg hFloor (pow_nonneg hR₀ t), mul_nonneg (sq_nonneg e₀) (sub_nonneg.mpr ht)]
  exact fun T hT => integral_sq_average_noisyQuotientError97_le A Z e₀ hmA hmZ hA hZ hind
    ha hMeanA hmeanZ hB hT

/-- With at least 96 draws, GRH guarantees both multiplier bounds required
for the noise floor and the iterate average at every sufficiently large cutoff. -/
theorem eventually_primeDivisionNoiseStable97_of_grh (grh : DirichletLZerosOnLine)
    {m : ℕ} (hm : 96 ≤ m) :
    ∀ᶠ x : ℝ in atTop, ∀ b q : Units97,
      primeDivisionBatchSecondMoment97 m (primeDivisionFrequency97 b q x) < 1 ∧
        |1 - 96 * primeDivisionFrequency97 b q x| < 1 := by
  filter_upwards [eventually_primeDivisionBatchSecondMoment97_le_of_grh grh hm,
    eventually_primeDivisionRelativeError97_lt_of_grh grh (show (0 : ℝ) < 1 by norm_num)]
    with x hR hε b q
  refine ⟨(hR b q).trans_lt (by norm_num), ?_⟩
  rw [abs_sub_comm]
  exact (abs_primeDivisionFrequency97_le b q x).trans_lt (hε b)

/-- At the GRH uniform limit the floor approaches 96 σ² / (m - 95). -/
theorem tendsto_primeDivisionNoiseFloor97_of_grh (grh : DirichletLZerosOnLine)
    (b q : Units97) {m : ℕ} (hm : 96 ≤ m) (σ₂ : ℝ) :
    Tendsto (fun x => primeDivisionNoiseFloor97 m (primeDivisionFrequency97 b q x) σ₂)
      atTop (𝓝 (96 * σ₂ / ((m : ℝ) - 95))) := by
  have hm₀ : 0 < (m : ℝ) := by exact_mod_cast (show 0 < m by omega)
  have hm₁ : 95 < (m : ℝ) := by exact_mod_cast (show 95 < m by omega)
  have he : primeDivisionBatchSecondMoment97 m (1 / 96) = 95 / m := by
    rw [primeDivisionBatchSecondMoment97]
    norm_num
  have hne : 1 - primeDivisionBatchSecondMoment97 m (1 / 96) ≠ 0 := by
    rw [he]
    exact (sub_pos.mpr ((div_lt_one hm₀).mpr hm₁)).ne'
  have hc : ContinuousAt (fun p => primeDivisionNoiseFloor97 m p σ₂) (1 / 96) := by
    unfold primeDivisionNoiseFloor97
    apply ContinuousAt.div
    · fun_prop
    · unfold primeDivisionBatchSecondMoment97
      fun_prop
    · exact hne
  have h := hc.tendsto.comp (tendsto_primeDivisionFrequency97_of_grh grh b q)
  have heval : primeDivisionNoiseFloor97 m (1 / 96) σ₂ = 96 * σ₂ / ((m : ℝ) - 95) := by
    rw [primeDivisionNoiseFloor97, he]
    field_simp [hm₀.ne', (sub_pos.mpr hm₁).ne']
  simpa only [Function.comp_def, heval] using h

example := tendsto_primeDivisionNoiseFloor97_of_grh Transformer.GRH.LFunction_eq_zero_re
  1 1 (m := 96) (by decide) 1

example := eventually_primeDivisionNoiseStable97_of_grh Transformer.GRH.LFunction_eq_zero_re
  (m := 96) (by decide)

example (draw : ℕ → Fin 96 → Ω → Units97) (hdraw : ∀ t i, Measurable (draw t i))
    (hindDraw : ∀ t, iIndepFun (draw t) μ)
    (hindEpochs : iIndepFun (fun t ω i => draw t i ω) μ)
    (hLaw : ∀ t i, μ.real {ω | draw t i ω = 1} = 1 / 96) :=
  noisyPrimeDivisionSGD97_floor_and_average (μ := μ) (m := 96) (by decide) draw
    (fun _ _ _ => 0) hdraw (fun _ _ => measurable_const) hindDraw
    (fun _ _ _ _ => indepFun_const_right _ 0)
    (fun _ => indepFun_const_right _ (0 : Fin 96 → ℝ))
    (hindEpochs.comp (fun _ b => (b, fun _ : Fin 96 => (0 : ℝ)))
      (fun _ => measurable_id.prodMk measurable_const))
    (fun _ _ => memLp_const 0) (by simp) 1 (1 / 96) 0 1 hLaw (by simp)
    (by norm_num [primeDivisionBatchSecondMoment97]) (by norm_num)

end Transformer.Grokking.FiniteRecovery
