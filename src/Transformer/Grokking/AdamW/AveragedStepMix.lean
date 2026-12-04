module

public import Transformer.Grokking.AdamW.AveragedStepContraction

/-!
# Perturbing the target of a contracting averaged step

Source: `review/flat_spectrum.md`, *Keeping every phase rate positive*.
A small convex share of another Lipschitz target preserves strict room
in both the contraction factor and the balance defect.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Set Filter
open scoped Topology

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

private theorem dist_convex_mix_le {ε : ℝ} (hε : ε ∈ Icc 0 1) (x y v w : E) :
    dist ((1 - ε) • x + ε • y) ((1 - ε) • v + ε • w) ≤
      (1 - ε) * dist x v + ε * dist y w := by
  simp only [dist_eq_norm]
  rw [add_sub_add_comm, ← smul_sub, ← smul_sub]
  simpa only [norm_smul, Real.norm_eq_abs, abs_of_nonneg hε.1, abs_of_nonneg (sub_nonneg.mpr hε.2)]
    using norm_add_le ((1 - ε) • (x - v)) (ε • (y - w))

/-- A Lipschitz bound controls averaged steps for gains up to one,
with the Lipschitz constant as the target coefficient. -/
theorem AveragedStepPairwiseContracts.of_lipschitz_bound {F : E → E} {U : Set E} {q : ℝ}
    (hF : ∀ x ∈ U, ∀ y ∈ U, dist (F x) (F y) ≤ q * dist x y) :
    AveragedStepPairwiseContracts F U q 1 := by
  intro x hx y hy a ha
  calc
    _ ≤ (1 - a) * dist x y + a * dist (F x) (F y) := dist_convex_mix_le ha x (F x) y (F y)
    _ ≤ (1 - a) * dist x y + a * (q * dist x y) :=
      add_le_add le_rfl (mul_le_mul_of_nonneg_left (hF x hx y hy) ha.1)
    _ = _ := by ring

/-- Pairwise distance bounds for two targets can be averaged with the
same shares as the targets. The gains must be admissible for both. -/
theorem AveragedStepPairwiseContracts.mix {F G : E → E} {U : Set E} {q L capF capG ε : ℝ}
    (hF : AveragedStepPairwiseContracts F U q capF)
    (hG : AveragedStepPairwiseContracts G U L capG) (hε : ε ∈ Icc 0 1) :
    AveragedStepPairwiseContracts (fun x => (1 - ε) • F x + ε • G x)
      U ((1 - ε) * q + ε * L) (min capF capG) := by
  intro x hx y hy a ha
  have he (v : E) :
      (1 - a) • v + a • ((1 - ε) • F v + ε • G v) =
        (1 - ε) • ((1 - a) • v + a • F v) + ε • ((1 - a) • v + a • G v) := by
    module
  rw [he x, he y]
  refine (dist_convex_mix_le hε _ _ _ _).trans ?_
  have hF' := hF x hx y hy a ⟨ha.1, ha.2.trans (min_le_left _ _)⟩
  have hG' := hG x hx y hy a ⟨ha.1, ha.2.trans (min_le_right _ _)⟩
  have h := add_le_add (mul_le_mul_of_nonneg_left hF' (sub_nonneg.mpr hε.2))
    (mul_le_mul_of_nonneg_left hG' hε.1)
  refine h.trans_eq ?_
  ring

/-- A strict contraction and balance budget can absorb a positive
share of any other Lipschitz target, however large its finite bound. -/
theorem AveragedStepPairwiseContracts.exists_pos_mix {F G : E → E} {U : Set E}
    {candidate : E} {q L cap displacement : ℝ}
    (hF : AveragedStepPairwiseContracts F U q cap)
    (hG : ∀ x ∈ U, ∀ y ∈ U, dist (G x) (G y) ≤ L * dist x y)
    (hq : 0 ≤ q) (hq' : q < 1) (hL : 0 ≤ L)
    (hdefect : dist (F candidate) candidate < (1 - q) * displacement) :
    ∃ ε ∈ Ioo (0 : ℝ) 1, let qMix := (1 - ε) * q + ε * L
      let H (x : E) := (1 - ε) • F x + ε • G x
      0 ≤ qMix ∧ qMix < 1 ∧
        dist (H candidate) candidate ≤ (1 - qMix) * displacement ∧
        AveragedStepPairwiseContracts H U qMix (min cap 1) := by
  let factor (ε : ℝ) := (1 - ε) * q + ε * L
  let defect (ε : ℝ) := (1 - ε) * dist (F candidate) candidate + ε * dist (G candidate) candidate
  let budget (ε : ℝ) := (1 - factor ε) * displacement
  have hfactor : ContinuousAt factor 0 := by unfold factor; fun_prop
  have hdef : ContinuousAt defect 0 := by unfold defect; fun_prop
  have hbud : ContinuousAt budget 0 := by unfold budget factor; fun_prop
  have hlt : factor 0 < 1 := by simpa only [factor, sub_zero, one_mul, zero_mul, add_zero] using hq'
  have hslot : defect 0 < budget 0 := by
    simpa only [defect, budget, factor, sub_zero, one_mul, zero_mul, add_zero] using hdefect
  have hnear := (hfactor.eventually_lt_const hlt).and (hdef.eventually_lt hbud hslot)
  obtain ⟨r, hr, hr'⟩ := Metric.eventually_nhds_iff.mp hnear
  let ε := min (r / 2) (1 / 2)
  have hε₀ : 0 < ε := lt_min (by positivity) (by norm_num)
  have hε₁ : ε < 1 := (min_le_right _ _).trans_lt (by norm_num)
  have hεr : dist ε 0 < r := by
    rw [Real.dist_eq, sub_zero, abs_of_pos hε₀]
    exact (min_le_left _ _).trans_lt (by linarith only [hr])
  have hε : ε ∈ Icc (0 : ℝ) 1 := ⟨hε₀.le, hε₁.le⟩
  have hcombine := dist_convex_mix_le (E := E) hε (F candidate) (G candidate) candidate candidate
  rw [← add_smul, sub_add_cancel, one_smul] at hcombine
  refine ⟨ε, ⟨hε₀, hε₁⟩, add_nonneg (mul_nonneg (sub_nonneg.mpr hε.2) hq) (mul_nonneg hε.1 hL),
    (hr' hεr).1, hcombine.trans (hr' hεr).2.le, hF.mix (of_lipschitz_bound hG) hε⟩

example :
    AveragedStepPairwiseContracts (fun _ : ℝ => (2 / 5 : ℝ)) (univ : Set ℝ) 0 1 :=
  AveragedStepPairwiseContracts.of_lipschitz_bound (fun _ _ _ _ => by simp)

end Transformer.Grokking.AdamW
