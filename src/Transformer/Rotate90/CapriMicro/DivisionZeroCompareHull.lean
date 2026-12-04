module

public import Transformer.Grokking.FiniteRecovery.PhaseReflection
public import Transformer.Rotate90.CapriMicro.DivisionProbeDeficit
public import Mathlib.Analysis.Convex.Join

/-!
# Comparison hulls for a zero division answer

Source: `review/flat_spectrum.md`, *The closest phase on zero-answer rows*.
For fixed nonzero mass, a zero-answer comparison hull is a translate of a
scaled nonzero phase polygon. The most aligned wrong phase gives the
comparison hull that is hardest for the probe pair to avoid.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Set Complex
open Grokking.FiniteRecovery (comparisonHull phaseReflection phaseReflection_apply
  exists_phase_translate_of_alignment)
open scoped ComplexConjugate

/-- The phase polygon at principal mass one. -/
noncomputable def divisionNonzeroPhaseHull (χ : MulChar (ZMod 97) ℂ) : Set ℂ :=
  {z | (z, (1 : ℝ)) ∈ convexHull ℝ (divisionProbeCode χ '' {q | q ≠ 0})}

/-- The phase slice of the probe hull is convex. Source:
`review/flat_spectrum.md`, *The closest phase on zero-answer rows*. -/
theorem convex_divisionNonzeroPhaseHull (χ : MulChar (ZMod 97) ℂ) :
    Convex ℝ (divisionNonzeroPhaseHull χ) := by
  intro z hz t ht a b ha hb hab
  let B := divisionProbeCode χ '' {q | q ≠ 0}
  have hz' : (z, (1 : ℝ)) ∈ convexHull ℝ B := hz
  have ht' : (t, (1 : ℝ)) ∈ convexHull ℝ B := ht
  have hc := convex_convexHull ℝ B hz' ht' ha hb hab
  have hpair : a • (z, (1 : ℝ)) + b • (t, (1 : ℝ)) = (a • z + b • t, 1) := by
    apply Prod.ext
    · rfl
    · change a * 1 + b * 1 = 1
      simpa only [mul_one] using hab
  rw [hpair] at hc
  exact hc

private theorem divisionBaseHull_snd (χ : MulChar (ZMod 97) ℂ)
    {x : ℂ × ℝ} (hx : x ∈ convexHull ℝ (divisionProbeCode χ '' {q | q ≠ 0})) :
    x.2 = 1 := by
  let f := LinearMap.snd ℝ ℂ ℝ
  have h : x ∈ f ⁻¹' ({1} : Set ℝ) := by
    apply convexHull_min _ ((convex_singleton (𝕜 := ℝ) (1 : ℝ)).linear_preimage f) hx
    rintro _ ⟨q, hq, rfl⟩
    exact divisionProbeCode_nonzero_snd χ hq
  exact h

private theorem divisionProbePhase_mul_conj (χ : MulChar (ZMod 97) ℂ)
    {q : Token} (hq : q ≠ 0) :
    (divisionProbeCode χ q).1 * conj (divisionProbeCode χ q).1 = 1 := by
  rw [mul_comm, Complex.conj_mul', divisionProbeCode_nonzero_norm χ hq]
  norm_num

private theorem divisionProbePhase_reflection_code (χ : MulChar (ZMod 97) ℂ)
    {a b q : Token} (ha : a ≠ 0) (hb : b ≠ 0) (hq : q ≠ 0) :
    ∃ next : Token, next ≠ 0 ∧
      (divisionProbeCode χ next).1 = phaseReflection (divisionProbeCode χ a).1
        (divisionProbeCode χ b).1 (divisionProbeCode χ q).1 := by
  let : Fact (Nat.Prime 97) := ⟨by decide⟩
  let z : ZMod 97 := (a.val : ZMod 97) * (b.val : ZMod 97) * (q.val : ZMod 97)⁻¹
  let next : Token := ⟨z.val, ZMod.val_lt z⟩
  have hz : z ≠ 0 := mul_ne_zero
    (mul_ne_zero (divisionProbeToken_cast_ne_zero ha) (divisionProbeToken_cast_ne_zero hb))
    (inv_ne_zero (divisionProbeToken_cast_ne_zero hq))
  have hcast : (next.val : ZMod 97) = z := ZMod.natCast_zmod_val z
  have hnext : next ≠ 0 := by
    intro he
    apply hz
    rw [← hcast, he]
    rfl
  have hunit : χ (q.val : ZMod 97) * χ (q.val : ZMod 97)⁻¹ = 1 := by
    rw [← map_mul, mul_inv_cancel₀ (divisionProbeToken_cast_ne_zero hq), map_one]
  have hc : χ (q.val : ZMod 97)⁻¹ = conj (χ (q.val : ZMod 97)) :=
    mul_left_cancel₀ (left_ne_zero_of_mul (hunit.trans_ne one_ne_zero))
      (hunit.trans (divisionProbePhase_mul_conj χ hq).symm)
  refine ⟨next, hnext, ?_⟩
  change χ (next.val : ZMod 97) = (χ (a.val : ZMod 97) * χ (b.val : ZMod 97)) *
    conj (χ (q.val : ZMod 97))
  rw [hcast]
  simp only [z, map_mul, hc]

private theorem divisionNonzeroPhaseHull_reflects (χ : MulChar (ZMod 97) ℂ)
    {a b : Token} (ha : a ≠ 0) (hb : b ≠ 0) {z : ℂ}
    (hz : z ∈ divisionNonzeroPhaseHull χ) :
    phaseReflection (divisionProbeCode χ a).1 (divisionProbeCode χ b).1 z ∈
      divisionNonzeroPhaseHull χ := by
  let B := divisionProbeCode χ '' {q | q ≠ 0}
  let f := (phaseReflection (divisionProbeCode χ a).1 (divisionProbeCode χ b).1).prodMap
    (LinearMap.id (R := ℝ) (M := ℝ))
  have hsub : convexHull ℝ B ⊆ f ⁻¹' convexHull ℝ B := by
    apply convexHull_min _ ((convex_convexHull ℝ B).linear_preimage f)
    rintro _ ⟨q, hq, rfl⟩
    obtain ⟨next, hnext, hphase⟩ := divisionProbePhase_reflection_code χ ha hb hq
    change f (divisionProbeCode χ q) ∈ convexHull ℝ B
    apply subset_convexHull ℝ B
    refine ⟨next, hnext, Prod.ext hphase ?_⟩
    change (divisionProbeCode χ next).2 = (divisionProbeCode χ q).2
    rw [divisionProbeCode_nonzero_snd χ hnext, divisionProbeCode_nonzero_snd χ hq]
  exact hsub (show (z, (1 : ℝ)) ∈ convexHull ℝ B from hz)

/-- In `review/flat_spectrum.md` (*The closest phase on zero-answer rows*),
the slice at nonzero mass `M` is the phase polygon scaled by `2 M - 1`
and translated by `(1 - M)` times the wrong phase. -/
theorem division_zero_comparisonHull_slice (χ : MulChar (ZMod 97) ℂ)
    {wrong : Token} (hw : wrong ≠ 0) (x : ℂ × ℝ) :
    x ∈ comparisonHull (divisionProbeCode χ) 0 wrong ↔
      1 / 2 ≤ x.2 ∧ x.2 ≤ 1 ∧ ∃ z ∈ divisionNonzeroPhaseHull χ,
        x.1 = (1 - x.2) • (divisionProbeCode χ wrong).1 + (2 * x.2 - 1) • z := by
  let u := (divisionProbeCode χ wrong).1
  let B := divisionProbeCode χ '' {q | q ≠ 0}
  have hmid : (1 / 2 : ℝ) • (divisionProbeCode χ 0 + divisionProbeCode χ wrong) =
      ((1 / 2 : ℝ) • u, (1 / 2 : ℝ)) := by
    rw [divisionProbeCode_zero χ]
    apply Prod.ext
    · change (1 / 2 : ℝ) • ((0 : ℂ) + u) = (1 / 2 : ℝ) • u
      rw [zero_add]
    · change (1 / 2 : ℝ) * (0 + (divisionProbeCode χ wrong).2) = 1 / 2
      rw [divisionProbeCode_nonzero_snd χ hw, zero_add, mul_one]
  have hB : B.Nonempty := ⟨divisionProbeCode χ wrong, wrong, hw, rfl⟩
  change x ∈ convexHull ℝ (insert _ B) ↔ _
  rw [hmid, convexHull_insert hB, mem_convexJoin]
  constructor
  · rintro ⟨mid, hmid', y, hy, hseg⟩
    have he := mem_singleton_iff.mp hmid'
    subst mid
    obtain ⟨a, b, ha, hb, hab, hxy⟩ := hseg
    have hy2 := divisionBaseHull_snd χ hy
    have hm := congrArg Prod.snd hxy
    change a * (1 / 2) + b * y.2 = x.2 at hm
    rw [hy2, mul_one] at hm
    have hhalf : a * (1 / 2) = 1 - x.2 := by linarith
    have hb' : b = 2 * x.2 - 1 := by linarith
    have hz : y.1 ∈ divisionNonzeroPhaseHull χ := by
      change (y.1, (1 : ℝ)) ∈ convexHull ℝ B
      rw [← hy2]
      exact hy
    have hp := congrArg Prod.fst hxy
    change a • ((1 / 2 : ℝ) • u) + b • y.1 = x.1 at hp
    rw [smul_smul, hhalf, hb'] at hp
    exact ⟨by linarith, by linarith, y.1, hz, hp.symm⟩
  · rintro ⟨hm, hm', z, hz, he⟩
    refine ⟨_, mem_singleton _, (z, 1), hz, 2 * (1 - x.2), 2 * x.2 - 1,
      by linarith, by linarith, by ring, ?_⟩
    apply Prod.ext
    · change (2 * (1 - x.2)) • ((1 / 2 : ℝ) • u) + (2 * x.2 - 1) • z = x.1
      rw [smul_smul, show (2 * (1 - x.2)) * (1 / 2) = 1 - x.2 by ring]
      exact he.symm
    · change (2 * (1 - x.2)) * (1 / 2) + (2 * x.2 - 1) * 1 = x.2
      ring

/-- A zero-answer probe pair inside any wrong class's comparison hull is
inside the hull of any more aligned wrong phase. See `review/flat_spectrum.md`,
*The closest phase on zero-answer rows*. -/
theorem division_zero_comparisonHull_transfer (χ : MulChar (ZMod 97) ℂ)
    {a b : Token} (ha : a ≠ 0) (hb : b ≠ 0) {x : ℂ × ℝ}
    (hle : (conj (divisionProbeCode χ a).1 * x.1).re ≤ (conj (divisionProbeCode χ b).1 * x.1).re)
    (hx : x ∈ comparisonHull (divisionProbeCode χ) 0 a) :
    x ∈ comparisonHull (divisionProbeCode χ) 0 b := by
  obtain ⟨hm, hm', hz⟩ := (division_zero_comparisonHull_slice χ ha x).mp hx
  exact (division_zero_comparisonHull_slice χ hb x).mpr ⟨hm, hm',
    exists_phase_translate_of_alignment (convex_divisionNonzeroPhaseHull χ)
      (divisionProbePhase_mul_conj χ ha) (divisionProbePhase_mul_conj χ hb)
      (fun _ => divisionNonzeroPhaseHull_reflects χ ha hb) hle (sub_nonneg.mpr hm') hz⟩

example (χ : MulChar (ZMod 97) ℂ) {x : ℂ × ℝ}
    (hx : x ∈ comparisonHull (divisionProbeCode χ) 0 1) : (1 / 2 : ℝ) ≤ x.2 :=
  ((division_zero_comparisonHull_slice χ (by decide : (1 : Token) ≠ 0) x).mp hx).1

end Transformer.Rotate90.CapriMicro
