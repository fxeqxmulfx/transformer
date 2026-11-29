module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.HeavyBallPrime
import Transformer.GRH

/-!
# The sharp heavy-ball batch threshold at unit step

The coefficient mean is β under uniform quotient sampling and its
variance is 95/m. GRH transfers either strict side of the uniform
threshold to actual prime batches at a sufficiently large cutoff.
-/

@[expose] public section

open Filter MeasureTheory
open scoped Topology

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ
attribute [local instance] primeNumeratorMeasurableSpace97

/-- The uniform unit-step mean-square threshold as a real batch size. -/
noncomputable def primeDivisionHeavyBallThreshold97 (β : ℝ) : ℝ :=
  95 * (1 + β) / ((1 - β) * (1 + 2 * β))

private noncomputable def heavyBallGap97 (m : ℕ) (β p : ℝ) : ℝ :=
  heavyBallVarianceMargin β (1 - 96 * p + β) - 96 ^ 2 * p * (1 - p) / m

private theorem varianceMargin_at_beta {β : ℝ} (hβ : 0 ≤ β) :
    heavyBallVarianceMargin β β = (1 - β) * (1 + 2 * β) / (1 + β) := by
  unfold heavyBallVarianceMargin
  have h : 1 + β ≠ 0 := (show 0 < 1 + β by linarith).ne'
  field_simp
  ring

private theorem heavyBallGap97_uniform_signs {m : ℕ} (hm : 0 < m)
    {β : ℝ} (hβ : β ∈ Set.Ico (0 : ℝ) 1) :
    (0 < heavyBallGap97 m β (1 / 96) ↔ primeDivisionHeavyBallThreshold97 β < m) ∧
    (heavyBallGap97 m β (1 / 96) < 0 ↔ (m : ℝ) < primeDivisionHeavyBallThreshold97 β) := by
  let a := (1 - β) * (1 + 2 * β) / (1 + β)
  have hb := hβ.1
  have h₁ : 0 < 1 - β := sub_pos.mpr hβ.2
  have h₂ : 0 < 1 + 2 * β := by positivity
  have h₃ : 0 < 1 + β := by positivity
  have ha : 0 < a := div_pos (mul_pos h₁ h₂) h₃
  have hm' : 0 < (m : ℝ) := Nat.cast_pos.mpr hm
  have hK : primeDivisionHeavyBallThreshold97 β = 95 / a := by
    dsimp [primeDivisionHeavyBallThreshold97, a]
    field_simp [h₁.ne', h₂.ne', h₃.ne']
  have hg : heavyBallGap97 m β (1 / 96) = a - 95 / m := by
    rw [heavyBallGap97, show 1 - 96 * (1 / 96 : ℝ) + β = β by ring, varianceMargin_at_beta hb]
    norm_num [a]
  rw [hK, hg]
  constructor
  · rw [sub_pos, div_lt_iff₀ hm', div_lt_iff₀ ha, mul_comm a]
  · rw [sub_neg, lt_div_iff₀ hm', lt_div_iff₀ ha, mul_comm a]

/-- Uniform sampling has the exact sharp batch threshold, including failure
of all-initialization convergence at equality. -/
theorem heavyBallMomentRun_uniform97_tendsto_iff {m : ℕ} (hm : 0 < m)
    {β : ℝ} (hβ : β ∈ Set.Ico (0 : ℝ) 1) :
    (∀ u v, Tendsto (fun n => (heavyBallMomentRun β β (95 / m) u v n).current)
      atTop (𝓝 0)) ↔ primeDivisionHeavyBallThreshold97 β < m := by
  have hb := hβ.1
  have hc : |β| < 1 + β := by rw [abs_of_nonneg hb]; linarith
  rw [heavyBallMomentRun_tendsto_zero_iff hb (by positivity) hc]
  have hg : heavyBallGap97 m β (1 / 96) = heavyBallVarianceMargin β β - 95 / m := by
    unfold heavyBallGap97
    rw [show 1 - 96 * (1 / 96 : ℝ) + β = β by ring]
    norm_num
  rw [← sub_pos, ← hg]
  exact (heavyBallGap97_uniform_signs hm hβ).1

/-- For all quotient classes and denominators, GRH transfers the two strict
sides of the uniform mean-square threshold to fresh prime batches. -/
theorem eventually_primeDivisionHeavyBall97_tendsto_iff_of_grh (grh : DirichletLZerosOnLine)
    {m : ℕ} (hm : 0 < m) {β : ℝ} (hβ : β ∈ Set.Ico (0 : ℝ) 1)
    (hStrict : (m : ℝ) ≠ primeDivisionHeavyBallThreshold97 β) :
    ∀ᶠ x : ℝ in atTop, ∀ b q : Units97,
      (∀ u v, Tendsto (fun n => ∫ a, (primeDivisionHeavyBallErrorState97 b q β u v n a).1 ^ 2
        ∂(primeDivisionSGDMeasure97 m x)) atTop (𝓝 0)) ↔ primeDivisionHeavyBallThreshold97 β < m := by
  have hb := hβ.1
  have hc₀ : |β| < 1 + β := by rw [abs_of_nonneg hb]; linarith
  have hc : ∀ᶠ x : ℝ in atTop, ∀ b q : Units97,
      |1 - 96 * primeDivisionFrequency97 b q x + β| < 1 + β := by
    refine Filter.eventually_all.mpr fun b => Filter.eventually_all.mpr fun q => ?_
    have hcont : Continuous (fun p : ℝ => |1 - 96 * p + β|) := by fun_prop
    have h := hcont.continuousAt.tendsto.comp (tendsto_primeDivisionFrequency97_of_grh grh b q)
    exact h.eventually (Iio_mem_nhds (by simpa only [show 1 - 96 * (1 / 96 : ℝ) = 0 by ring,
      zero_add] using hc₀))
  have hD : Continuous (heavyBallGap97 m β) := by
    unfold heavyBallGap97 heavyBallVarianceMargin
    fun_prop
  have hsign := heavyBallGap97_uniform_signs hm hβ
  have he : ∀ᶠ x : ℝ in atTop, ∀ b q : Units97,
      (0 < heavyBallGap97 m β (primeDivisionFrequency97 b q x)) ↔
        primeDivisionHeavyBallThreshold97 β < m := by
    refine Filter.eventually_all.mpr fun b => Filter.eventually_all.mpr fun q => ?_
    have h := hD.continuousAt.tendsto.comp (tendsto_primeDivisionFrequency97_of_grh grh b q)
    rcases lt_or_gt_of_ne hStrict with hlo | hhi
    · filter_upwards [h.eventually (Iio_mem_nhds (hsign.2.mpr hlo))] with x hx
      have hx' : heavyBallGap97 m β (primeDivisionFrequency97 b q x) < 0 := hx
      exact iff_of_false (not_lt_of_ge hx'.le) (not_lt_of_ge hlo.le)
    · filter_upwards [h.eventually (Ioi_mem_nhds (hsign.1.mpr hhi))] with x hx
      exact iff_of_true hx hhi
  filter_upwards [hc, he, eventually_ge_atTop (2 : ℝ)] with x hc he hx b q
  have h := primeDivisionHeavyBall97_tendsto_zero_iff hm hx b q hb (hc b q)
  dsimp only at h
  exact h.trans (sub_pos.symm.trans (he b q))

example := heavyBallMomentRun_uniform97_tendsto_iff (m := 645) (by decide)
  (β := 9 / 10) (by constructor <;> norm_num)

example : (644 : ℝ) < primeDivisionHeavyBallThreshold97 (9 / 10) ∧
    primeDivisionHeavyBallThreshold97 (9 / 10) < 645 := by
  norm_num [primeDivisionHeavyBallThreshold97]

example := eventually_primeDivisionHeavyBall97_tendsto_iff_of_grh Transformer.GRH.LFunction_eq_zero_re
  (m := 645) (by decide) (β := 9 / 10) (by constructor <;> norm_num)
  (by norm_num [primeDivisionHeavyBallThreshold97])

end Transformer.Grokking.FiniteRecovery
