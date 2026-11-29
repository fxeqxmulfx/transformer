module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.CompensatedMellin
public import TauCeti.NumberTheory.DirichletCharacter.LFunction.GRH
import TauCeti.NumberTheory.DirichletCharacter.LFunction.Entire
import TauCeti.NumberTheory.DirichletCharacter.LFunction.ZeroReflection
import Mathlib.Analysis.Analytic.IsolatedZeros
import Mathlib.Analysis.Calculus.LogDeriv

/-!
# A square-root summatory error implies the critical-line statement

The compensated Mellin transform continues the logarithmic derivative in
`Re s > 1/2`. A zero would give that derivative a nonzero residue.
See Davenport, *Multiplicative Number Theory*, Chapters 13–14.
-/

public section

open ArithmeticFunction Asymptotics Complex Filter Set TauCeti
open scoped Topology

namespace Transformer.Grokking.FiniteRecovery

private theorem entireLFunction_ne_zero_of_continued_logDeriv {N : ℕ} [NeZero N]
    (χ : DirichletCharacter ℂ N) {F : ℂ → ℂ}
    (hF : DifferentiableOn ℂ F {s | 1 / 2 < s.re})
    (heq : ∀ s : ℂ, 1 < s.re → F s = -logDeriv χ.entireLFunction s)
    {s : ℂ} (hs : 1 / 2 < s.re) : χ.entireLFunction s ≠ 0 := by
  let U : Set ℂ := {z | 1 / 2 < z.re}
  have hU : IsOpen U := isOpen_lt continuous_const Complex.continuous_re
  have hconn : IsPreconnected U :=
    (convex_halfSpace_gt Complex.reCLM.toLinearMap.isLinear (1 / 2)).isPreconnected
  let H (z : ℂ) := F z * χ.entireLFunction z + deriv χ.entireLFunction z
  have hE : AnalyticOnNhd ℂ χ.entireLFunction U := fun z _ => χ.analyticAt_entireLFunction z
  have hH : AnalyticOnNhd ℂ H U :=
    ((hF.analyticOnNhd hU).mul hE).add hE.deriv
  have hH0 : H =ᶠ[𝓝 (2 : ℂ)] fun _ => 0 := by
    have hopen : IsOpen {z : ℂ | 1 < z.re} := isOpen_lt continuous_const Complex.continuous_re
    filter_upwards [hopen.mem_nhds (show (2 : ℂ) ∈ {z : ℂ | 1 < z.re} by norm_num)] with z hz
    have hz' : 1 < z.re := hz
    dsimp [H]
    rw [heq z hz', logDeriv_apply, neg_mul,
      div_mul_cancel₀ _ (χ.entireLFunction_ne_zero_of_one_le_re hz'.le), neg_add_cancel]
  have hzero := hH.eqOn_of_preconnected_of_eventuallyEq analyticOnNhd_const hconn
    (z₀ := (2 : ℂ)) (by change (1 / 2 : ℝ) < (2 : ℂ).re; norm_num) hH0
  have hEs := χ.analyticAt_entireLFunction s
  have horder := χ.analyticOrderAt_entireLFunction_ne_top s
  have hpunct : ∀ᶠ z in 𝓝[≠] s, χ.entireLFunction z ≠ 0 := by
    apply hEs.eventually_eq_zero_or_eventually_ne_zero.resolve_left
    intro hz
    exact horder (analyticOrderAt_eq_top.mpr hz)
  have hlocal : logDeriv χ.entireLFunction =ᶠ[𝓝[≠] s] fun z => -F z := by
    filter_upwards [hpunct, nhdsWithin_le_nhds (hU.mem_nhds hs)] with z hz hzU
    have h := hzero hzU
    change F z * χ.entireLFunction z + deriv χ.entireLFunction z = 0 at h
    rw [logDeriv_apply, div_eq_iff hz, neg_mul]
    exact eq_neg_iff_add_eq_zero.mpr (by simpa only [add_comm] using h)
  have hc : ContinuousAt (fun z => (z - s) * (-F z)) s :=
    (continuousAt_id.sub continuousAt_const).mul
      ((hF.differentiableAt (hU.mem_nhds hs)).continuousAt.neg)
  have ht : Tendsto (fun z => (z - s) * logDeriv χ.entireLFunction z) (𝓝[≠] s) (𝓝 0) := by
    refine Tendsto.congr' (f₁ := fun z => (z - s) * (-F z)) ?_ ?_
    · exact hlocal.symm.mono fun z hz => congrArg ((z - s) * ·) hz
    · simpa only [sub_self, zero_mul] using hc.tendsto.mono_left
        (nhdsWithin_le_nhds : 𝓝[≠] s ≤ 𝓝 s)
  have hn : analyticOrderNatAt χ.entireLFunction s = 0 := by
    exact_mod_cast tendsto_nhds_unique (χ.tendsto_sub_mul_logDeriv_entireLFunction s) ht
  exact hEs.analyticOrderAt_eq_zero.mp ((ENat.toNat_eq_zero.mp hn).resolve_right horder)

open Classical in
/-- A square-root error in the twisted von Mangoldt sum forces the Dirichlet
critical-line statement for that character, including the principal case. -/
theorem dirichletGRH_of_compensatedSummatory {N : ℕ} [NeZero N] (χ : DirichletCharacter ℂ N)
    (h : compensatedSummatory (fun n => χ n * (vonMangoldt n : ℂ))
        (if χ = 1 then 1 else 0) =O[atTop] fun t => Real.sqrt t * Real.log t ^ 2) :
    TauCeti.DirichletGRH χ := by
  classical
  let a (n : ℕ) : ℂ := χ n * (vonMangoldt n : ℂ)
  let A : ℂ := if χ = 1 then 1 else 0
  have heq (s : ℂ) (hs : 1 < s.re) :
      compensatedSummatoryMellin a A s = -logDeriv χ.entireLFunction s := by
    obtain ⟨ha, he⟩ := LSeriesHasSum_iff.mp (χ.LSeriesHasSum_twist_vonMangoldt hs)
    rw [compensatedSummatoryMellin_eq A hs ha, show LSeries a s = _ from he]
    dsimp [A]
    ring
  rw [χ.dirichletGRH_def, ← χ.zeroFreeRightOf_one_half_LFunction_iff_forall_re_pos,
    zeroFreeRightOf_iff]
  intro s hs
  have hE := entireLFunction_ne_zero_of_continued_logDeriv χ
    (differentiableOn_compensatedSummatoryMellin h) heq hs
  by_contra! hz
  obtain ⟨hL, hguard⟩ := χ.meromorphicOrderAt_LFunction_pos_iff.mp hz
  apply hE
  by_cases hχ : χ = 1
  · subst χ
    rw [DirichletCharacter.entireLFunction_one_apply (hguard.resolve_right (not_not.mpr rfl)), hL, mul_zero]
  · rwa [DirichletCharacter.entireLFunction_of_ne_one hχ]

end Transformer.Grokking.FiniteRecovery
