module

public import Transformer.Rotate90.CapriMicro.DivisionProbeHull

/-!
# A phase-deficit test for both kinds of division answers

Source: `review/flat_spectrum.md`, *The convex hull test for the two probes*.
For a nonzero label the alignment of the phase probe is compared with the
entire mass on nonzero labels. The deficit relative to perfect alignment
controls every nonzero competitor at once. A separate inequality compares
the same deficit with the competing mass at zero.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Grokking.FiniteRecovery (comparisonHull comparisonHull_subset_halfSpace)

/-- A nonzero token in the division alphabet represents a nonzero field
element. Source: `review/flat_spectrum.md`, *The convex hull test for the two probes*. -/
theorem divisionProbeToken_cast_ne_zero {q : Token} (h : q ≠ 0) :
    (q.val : ZMod 97) ≠ 0 := by
  intro he
  have hv := congrArg ZMod.val he
  rw [ZMod.val_natCast_of_lt q.isLt, ZMod.val_zero] at hv
  exact h (Fin.ext hv)

/-- The zero answer has zero phase and zero principal code. -/
theorem divisionProbeCode_zero (χ : MulChar (ZMod 97) ℂ) :
    divisionProbeCode χ 0 = (0, 0) := by
  let : Fact (Nat.Prime 97) := ⟨by decide⟩
  change (χ 0, ((1 : MulChar (ZMod 97) ℂ) 0).re) = (0, 0)
  simp only [MulChar.map_zero, Complex.zero_re]

/-- A nonzero token contributes one to the principal probe. -/
theorem divisionProbeCode_nonzero_snd (χ : MulChar (ZMod 97) ℂ) {q : Token} (hq : q ≠ 0) :
    (divisionProbeCode χ q).2 = 1 := by
  let : Fact (Nat.Prime 97) := ⟨by decide⟩
  change ((1 : MulChar (ZMod 97) ℂ) (q.val : ZMod 97)).re = 1
  rw [MulChar.one_apply (isUnit_iff_ne_zero.mpr (divisionProbeToken_cast_ne_zero hq)), Complex.one_re]

/-- The phase of a nonzero token has unit modulus. -/
theorem divisionProbeCode_nonzero_norm (χ : MulChar (ZMod 97) ℂ) {q : Token} (hq : q ≠ 0) :
    ‖(divisionProbeCode χ q).1‖ = 1 := by
  let : Fact (Nat.Prime 97) := ⟨by decide⟩
  exact DirichletCharacter.unit_norm_eq_one χ (Units.mk0 _ (divisionProbeToken_cast_ne_zero hq))

private theorem probeCode_self (χ : MulChar (ZMod 97) ℂ) {q : Token} (hq : q ≠ 0) :
    (star (divisionProbeCode χ q).1 * (divisionProbeCode χ q).1).re = 1 := by
  rw [Complex.star_def, Complex.conj_mul', divisionProbeCode_nonzero_norm χ hq]
  norm_num

/-- With a zero correct answer, a nonzero mass below one half
excludes every competing hull. -/
theorem division_zero_avoids_comparisonHull (χ : MulChar (ZMod 97) ℂ)
    (wrong : Token) (hw : wrong ≠ 0) (x : ℂ × ℝ) (h : x.2 < 1 / 2) :
    x ∉ comparisonHull (divisionProbeCode χ) 0 wrong := by
  let f := divisionProbeLinear 0 (-1)
  have hf (z : ℂ × ℝ) : f z = -z.2 := by
    rw [divisionProbeLinear_apply]
    simp
  have hle := comparisonHull_subset_halfSpace (divisionProbeCode χ) 0 wrong f.toLinearMap
    (a := -1 / 2)
    (fun q hq => by
      change f (divisionProbeCode χ q) ≤ _
      rw [hf, divisionProbeCode_nonzero_snd χ hq]
      norm_num)
    (by
      change f (divisionProbeCode χ 0) + f (divisionProbeCode χ wrong) ≤ _
      rw [hf, hf, divisionProbeCode_zero, divisionProbeCode_nonzero_snd χ hw]
      norm_num)
  intro hx
  have ht : f x ≤ -1 / 2 := hle hx
  rw [hf] at ht
  linarith only [h, ht]

/-- With a nonzero correct answer, two scalar inequalities on the phase
deficit exclude every competing hull. The cap bounds the alignment of any
other nonzero code with the correct phase. -/
theorem division_nonzero_avoids_comparisonHull (χ : MulChar (ZMod 97) ℂ)
    (correct wrong : Token) (hc : correct ≠ 0) (hw : wrong ≠ correct)
    {cap : ℝ} (hcap₁ : cap < 1)
    (hcap : ∀ q, q ≠ 0 → q ≠ correct →
      (star (divisionProbeCode χ correct).1 * (divisionProbeCode χ q).1).re ≤ cap)
    (x : ℂ × ℝ)
    (hD : let D := x.2 - (star (divisionProbeCode χ correct).1 * x.1).re
      D < (1 - cap) * x.2 / 2 ∧ D < (1 - cap) * (2 * x.2 - 1)) :
    x ∉ comparisonHull (divisionProbeCode χ) correct wrong := by
  let u := (divisionProbeCode χ correct).1
  have hu : (star u * u).re = 1 := probeCode_self χ hc
  have hp := divisionProbeCode_nonzero_snd χ hc
  obtain ⟨hD₁, hD₂⟩ := hD
  by_cases hw₀ : wrong = 0
  · subst wrong
    let f := divisionProbeLinear u (1 - 2 * cap)
    have hf (z : ℂ × ℝ) : f z = (star u * z.1).re + (1 - 2 * cap) * z.2 :=
      divisionProbeLinear_apply u _ z
    have hother (q : Token) (hq : q ≠ correct) : f (divisionProbeCode χ q) ≤ 1 - cap := by
      by_cases hz : q = 0
      · rw [hz, divisionProbeCode_zero, hf]
        simp only [mul_zero, Complex.zero_re, zero_add]
        linarith only [hcap₁]
      · rw [hf, divisionProbeCode_nonzero_snd χ hz, mul_one]
        linarith only [hcap q hz hq]
    have hmid : f (divisionProbeCode χ correct) + f (divisionProbeCode χ 0) ≤ 2 * (1 - cap) := by
      rw [hf, hp, mul_one, divisionProbeCode_zero, hf]
      change (star u * u).re + (1 - 2 * cap) + ((star u * 0).re + (1 - 2 * cap) * 0) ≤ _
      simp only [hu, mul_zero, Complex.zero_re, add_zero]
      linarith
    intro hx
    have hle : f x ≤ 1 - cap :=
      comparisonHull_subset_halfSpace _ _ _ f.toLinearMap hother hmid hx
    rw [hf] at hle
    change x.2 - (star u * x.1).re < (1 - cap) * (2 * x.2 - 1) at hD₂
    linarith only [hle, hD₂]
  · let f := divisionProbeLinear u (-(1 + cap) / 2)
    have hf (z : ℂ × ℝ) : f z = (star u * z.1).re - (1 + cap) / 2 * z.2 := by
      rw [divisionProbeLinear_apply]
      ring
    have hnonzero (q : Token) (hq : q ≠ 0) (hy : q ≠ correct) :
        f (divisionProbeCode χ q) ≤ -(1 - cap) / 2 := by
      rw [hf, divisionProbeCode_nonzero_snd χ hq, mul_one]
      linarith only [hcap q hq hy]
    have hother (q : Token) (hq : q ≠ correct) : f (divisionProbeCode χ q) ≤ 0 := by
      by_cases hz : q = 0
      · rw [hz, divisionProbeCode_zero, hf]
        simp
      · linarith only [hnonzero q hz hq, hcap₁]
    have hmid : f (divisionProbeCode χ correct) + f (divisionProbeCode χ wrong) ≤ 2 * 0 := by
      rw [hf (divisionProbeCode χ correct), hp, mul_one]
      change (star u * u).re - (1 + cap) / 2 + f (divisionProbeCode χ wrong) ≤ _
      rw [hu]
      linarith only [hnonzero wrong hw₀ hw]
    intro hx
    have hle : f x ≤ 0 :=
      comparisonHull_subset_halfSpace _ _ _ f.toLinearMap hother hmid hx
    rw [hf] at hle
    change x.2 - (star u * x.1).re < (1 - cap) * x.2 / 2 at hD₁
    linarith only [hle, hD₁]

example (χ : MulChar (ZMod 97) ℂ) (wrong : Token) (hw : wrong ≠ 0) :
    divisionProbeCode χ 0 ∉ comparisonHull (divisionProbeCode χ) 0 wrong := by
  apply division_zero_avoids_comparisonHull χ wrong hw
  rw [divisionProbeCode_zero]
  norm_num

example (χ : MulChar (ZMod 97) ℂ) (correct wrong : Token) (hc : correct ≠ 0) (hw : wrong ≠ correct)
    {cap : ℝ} (hcap₁ : cap < 1)
    (hcap : ∀ q, q ≠ 0 → q ≠ correct →
      (star (divisionProbeCode χ correct).1 * (divisionProbeCode χ q).1).re ≤ cap) :
    divisionProbeCode χ correct ∉ comparisonHull (divisionProbeCode χ) correct wrong := by
  apply division_nonzero_avoids_comparisonHull χ correct wrong hc hw hcap₁ hcap
  dsimp only
  rw [divisionProbeCode_nonzero_snd χ hc, probeCode_self χ hc]
  constructor <;> linarith only [hcap₁]

end Transformer.Rotate90.CapriMicro
