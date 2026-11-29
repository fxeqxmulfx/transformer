module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.NoiseSGDLimit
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

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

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
  have h := noisyPrimeDivisionSGD97_floor_average_and_limit hm draw noise hdraw hnoise
    hindDraw hindNoise hindRows hindEpochs hL2 hmean q p σ₂ e₀ hLaw hVar hR ha
  exact ⟨h.1, h.2.1⟩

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
