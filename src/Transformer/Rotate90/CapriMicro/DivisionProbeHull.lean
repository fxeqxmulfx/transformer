module

public import Transformer.Grokking.FiniteRecovery.AffineContrast
public import Transformer.Rotate90.CapriMicro.DivisionProbeMargin

/-!
# Convex hulls for the phase and principal probes

Source: `review/flat_spectrum.md`, *The convex hull test for the two probes*.
Each code records the complex phase and the nonzero indicator. A row's
native softmax probes mix these codes. For each wrong answer, the
comparison hull is determined by the codebook before training.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Set
open CapriMini (softmaxValue)
open Landscape.Neural (sum_exp_pos)
open Grokking.FiniteRecovery (comparisonHull exists_affineContrast_iff)

/-- One answer's phase and principal code. -/
noncomputable def divisionProbeCode (χ : MulChar (ZMod 97) ℂ) (q : Token) : ℂ × ℝ :=
  (χ (q.val : ZMod 97), ((1 : MulChar (ZMod 97) ℂ) (q.val : ZMod 97)).re)

/-- The phase expectation and mass on nonzero labels at a native row. -/
noncomputable def divisionProbePair (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4)
    (cell : Token × Fin 96) : ℂ × ℝ :=
  (divisionFeature χ w cell.1 cell.2, (divisionFeature 1 w cell.1 cell.2).re)

/-- The same probes on a supplied score table. -/
noncomputable def divisionProbePairOfLogits (χ : MulChar (ZMod 97) ℂ)
    (z : Token → Fin 96 → Token → ℝ) (cell : Token × Fin 96) : ℂ × ℝ :=
  (divisionFeatureOfLogits χ z cell.1 cell.2, (divisionFeatureOfLogits 1 z cell.1 cell.2).re)

/-- The linear part of a joint phase and principal probe contrast. -/
noncomputable def divisionProbeLinear (d : ℂ) (s : ℝ) : (ℂ × ℝ) →L[ℝ] ℝ :=
  let fst := ContinuousLinearMap.fst ℝ ℂ ℝ
  d.re • Complex.reCLM.comp fst + d.im • Complex.imCLM.comp fst +
    s • ContinuousLinearMap.snd ℝ ℂ ℝ

theorem divisionProbeLinear_apply (d : ℂ) (s : ℝ) (x : ℂ × ℝ) :
    divisionProbeLinear d s x = (star d * x.1).re + s * x.2 := by
  change d.re * x.1.re + d.im * x.1.im + s * x.2 = _
  simp only [Complex.star_def, Complex.mul_re, Complex.conj_re, Complex.conj_im]
  ring

/-- The probes are the softmax-weighted average of the answer codes. -/
theorem divisionProbePairOfLogits_eq_sum (χ : MulChar (ZMod 97) ℂ)
    (z : Token → Fin 96 → Token → ℝ)
    (cell : Token × Fin 96) :
    divisionProbePairOfLogits χ z cell = ∑ q, softmaxValue (z cell.1 cell.2) q • divisionProbeCode χ q := by
  let logits := z cell.1 cell.2
  let p := softmaxValue logits
  apply Prod.ext
  · rw [Prod.fst_sum]
    rfl
  · rw [Prod.snd_sum]
    change (∑ q : Token, p q • (1 : MulChar (ZMod 97) ℂ) (q.val : ZMod 97)).re =
      ∑ q : Token, p q * ((1 : MulChar (ZMod 97) ℂ) (q.val : ZMod 97)).re
    rw [← Complex.coe_reAddGroupHom, map_sum]
    simp only [Complex.coe_reAddGroupHom, Complex.real_smul, Complex.re_ofReal_mul]

/-- The probes lie in the convex hull of the answer codes. -/
theorem divisionProbePairOfLogits_mem_convexHull (χ : MulChar (ZMod 97) ℂ)
    (z : Token → Fin 96 → Token → ℝ)
    (cell : Token × Fin 96) :
    divisionProbePairOfLogits χ z cell ∈ convexHull ℝ (range (divisionProbeCode χ)) := by
  let logits := z cell.1 cell.2
  let p := softmaxValue logits
  have hden := sum_exp_pos logits 0
  have hp (q : Token) : 0 ≤ p q := (div_pos (Real.exp_pos _) hden).le
  have hsum : ∑ q, p q = 1 := by
    simp only [p, softmaxValue, ← Finset.sum_div, div_self hden.ne']
  rw [divisionProbePairOfLogits_eq_sum]
  exact (convex_convexHull ℝ _).sum_mem (fun q _ => hp q) hsum
    (fun q _ => subset_convexHull ℝ _ (mem_range_self q))

/-- The native probes are the softmax-weighted average of the answer codes. -/
theorem divisionProbePair_eq_sum (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4)
    (cell : Token × Fin 96) :
    divisionProbePair χ w cell = ∑ q,
      softmaxValue (CapriNorm.logits w cell.1 (divisionDenominator cell.2)) q • divisionProbeCode χ q :=
  divisionProbePairOfLogits_eq_sum χ (fun a b => CapriNorm.logits w a (divisionDenominator b)) cell

/-- The native probes lie in the convex hull of the answer codes. -/
theorem divisionProbePair_mem_convexHull (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4)
    (cell : Token × Fin 96) :
    divisionProbePair χ w cell ∈ convexHull ℝ (range (divisionProbeCode χ)) :=
  divisionProbePairOfLogits_mem_convexHull χ
    (fun a b => CapriNorm.logits w a (divisionDenominator b)) cell

private theorem probeLinear_formula (f : (ℂ × ℝ) →L[ℝ] ℝ) (z : ℂ) (m : ℝ) :
    f (z, m) = (star (⟨f (1, 0), f (Complex.I, 0)⟩ : ℂ) * z).re + f (0, 1) * m := by
  have hb : (z, m) = z.re • ((1 : ℂ), (0 : ℝ)) + z.im • (Complex.I, (0 : ℝ)) +
      m • ((0 : ℂ), (1 : ℝ)) := by
    apply Prod.ext
    · change z = (z.re : ℂ) * 1 + (z.im : ℂ) * Complex.I + (m : ℂ) * 0
      apply Complex.ext <;> simp
    · change m = z.re * 0 + z.im * 0 + m * 1
      ring
  calc
    f (z, m) = f (z.re • ((1 : ℂ), (0 : ℝ)) + z.im • (Complex.I, (0 : ℝ)) +
      m • ((0 : ℂ), (1 : ℝ))) := congrArg f hb
    _ = _ := by
      simp only [map_add, map_smul, smul_eq_mul, Complex.star_def, Complex.mul_re,
        Complex.conj_re, Complex.conj_im]
      ring

/-- A held-out row has the full signed recovery certificate exactly when
its two probes avoid the fixed comparison hull for every competitor.
The same test applies to zero and nonzero numerators. -/
theorem division_affineLogitRecovery_iff_avoids_comparisonHulls (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (z : Token → Fin 96 → Token → ℝ) :
    HasDivisionAffineLogitRecovery χ observed z ↔
      ∀ cell ∉ observed, let correct := division97Label cell.1 (divisionDenominator cell.2)
        ∀ wrong, wrong ≠ correct → divisionProbePairOfLogits χ z cell ∉
          comparisonHull (divisionProbeCode χ) correct wrong := by
  constructor
  · intro h cell hc
    dsimp only
    intro wrong hw
    let correct := division97Label cell.1 (divisionDenominator cell.2)
    obtain ⟨d, s, b, htokens, herror⟩ := h cell hc wrong hw
    apply (exists_affineContrast_iff (divisionProbeCode χ) correct wrong hw
      (divisionProbePairOfLogits_mem_convexHull χ z cell)).mp
    refine ⟨divisionProbeLinear d s, b, ?_, ?_⟩
    · intro q
      simpa only [divisionProbeLinear_apply, divisionProbeCode] using htokens q
    · rw [divisionProbeLinear_apply, divisionProbePairOfLogits]
      rw [mul_sub, Complex.sub_re, Complex.sub_re, mul_sub] at herror
      linarith only [herror]
  · intro h cell hc
    dsimp only
    intro wrong hw
    let correct := division97Label cell.1 (divisionDenominator cell.2)
    obtain ⟨f, b, htokens, hpositive⟩ :=
      (exists_affineContrast_iff (divisionProbeCode χ) correct wrong hw
        (divisionProbePairOfLogits_mem_convexHull χ z cell)).mpr (h cell hc wrong hw)
    let d : ℂ := ⟨f (1, 0), f (Complex.I, 0)⟩
    refine ⟨d, f (0, 1), b, ?_, ?_⟩
    · intro q
      have hq := htokens q
      rw [divisionProbeCode, probeLinear_formula] at hq
      exact hq
    · rw [divisionProbePairOfLogits, probeLinear_formula] at hpositive
      rw [mul_sub, Complex.sub_re, Complex.sub_re, mul_sub]
      dsimp only [d]
      linarith only [hpositive]

/-- The comparison-hull criterion specializes to the native forward pass. -/
theorem division_affineRecovery_iff_avoids_comparisonHulls (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4) :
    HasDivisionAffineRecovery χ observed w ↔
      ∀ cell ∉ observed, let correct := division97Label cell.1 (divisionDenominator cell.2)
        ∀ wrong, wrong ≠ correct → divisionProbePair χ w cell ∉
          comparisonHull (divisionProbeCode χ) correct wrong :=
  division_affineLogitRecovery_iff_avoids_comparisonHulls χ observed
    (fun a b => CapriNorm.logits w a (divisionDenominator b))

example (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) :
    HasDivisionAffineRecovery χ Finset.univ w := by
  rw [division_affineRecovery_iff_avoids_comparisonHulls]
  intro cell hc
  simp only [Finset.mem_univ, not_true_eq_false] at hc

end Transformer.Rotate90.CapriMicro
