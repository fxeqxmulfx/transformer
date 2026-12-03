module

public import Transformer.Rotate90.CapriMicro.DivisionZeroRecovery
public import Transformer.Rotate90.CapriMicro.DivisionProbeNeighbors

/-!
# Edge inequalities of the nonzero phase polygon

Source: `review/flat_spectrum.md`, *Edge tests for zero answers*.
The sum of two adjacent phases is normal to their edge. To prove
sufficiency, rotate a most aligned vertex to one and decompose the
point into that vertex, its neighbor on the same side, and zero.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Set
open scoped ComplexConjugate

/-- A normal to the edge between a nonzero phase and its chosen neighbor. -/
noncomputable def divisionPhaseEdgeNormal (χ : MulChar (ZMod 97) ℂ) (q : Token)
    (forward : Bool) : ℂ :=
  (divisionProbeCode χ q).1 + (divisionProbeCode χ (divisionPhaseNeighbor q forward)).1

private theorem divisionPhaseCap_pos : 0 < divisionPhaseCap := by
  apply Real.cos_pos_of_mem_Ioo
  constructor <;> linarith [Real.pi_pos]

private theorem division_phase_conj_mul_self (χ : MulChar (ZMod 97) ℂ) {q : Token} (hq : q ≠ 0) :
    conj (divisionProbeCode χ q).1 * (divisionProbeCode χ q).1 = 1 := by
  rw [Complex.conj_mul', divisionProbeCode_nonzero_norm χ hq, Complex.ofReal_one, one_pow]

/-- Each nonzero phase lies on or inside every edge's supporting line. -/
theorem divisionPhaseEdge_supports (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    {edge q : Token} (he : edge ≠ 0) (hq : q ≠ 0) (f : Bool) :
    (conj (divisionPhaseEdgeNormal χ edge f) * (divisionProbeCode χ q).1).re ≤
      1 + divisionPhaseCap := by
  let n := divisionPhaseNeighbor edge f
  have hn₀ : n ≠ 0 := (divisionPhaseNeighbor_ne he f).1
  have hn : n ≠ edge := (divisionPhaseNeighbor_ne he f).2
  unfold divisionPhaseEdgeNormal
  rw [map_add, add_mul, Complex.add_re]
  change (conj (divisionProbeCode χ edge).1 * (divisionProbeCode χ q).1).re +
    (conj (divisionProbeCode χ n).1 * (divisionProbeCode χ q).1).re ≤ _
  by_cases hqe : q = edge
  · subst q
    rw [division_phase_conj_mul_self χ he, Complex.one_re]
    simpa only [Complex.star_def, add_comm] using
      add_le_add_left (divisionProbeCode_alignment_le_phaseCap χ hfive n edge hn₀ he hn.symm) 1
  by_cases hqn : q = n
  · rw [hqn, division_phase_conj_mul_self χ hn₀, Complex.one_re, add_comm]
    simpa only [Complex.star_def, add_comm] using
      add_le_add_left (divisionProbeCode_alignment_le_phaseCap χ hfive edge n he hn₀ hn) 1
  have h₁ := divisionProbeCode_alignment_le_phaseCap χ hfive edge q he hq hqe
  have h₂ := divisionProbeCode_alignment_le_phaseCap χ hfive n q hn₀ hq hqn
  rw [Complex.star_def] at h₁ h₂
  linarith only [h₁, h₂, divisionPhaseCap_lt_one]

/-- The edge inequalities characterize the scaled phase polygon,
including zero scale. -/
theorem division_scaledPhaseHull_iff_edge (χ : MulChar (ZMod 97) ℂ)
    (hχ : Function.Injective χ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (z : ℂ) {r : ℝ} (hr : 0 ≤ r) :
    (∃ y ∈ divisionNonzeroPhaseHull χ, z = r • y) ↔
      ∀ q : Token, q ≠ 0 → ∀ f : Bool,
        (conj (divisionPhaseEdgeNormal χ q f) * z).re ≤ (1 + divisionPhaseCap) * r := by
  constructor
  · rintro ⟨y, hy, rfl⟩ q hq f
    let n := divisionPhaseEdgeNormal χ q f
    let F := (divisionProbeLinear n 0).toLinearMap
    have hF (x : ℂ × ℝ) : F x = (conj n * x.1).re := by
      simp [F, divisionProbeLinear_apply]
    have hy' : (y, (1 : ℝ)) ∈ F ⁻¹' Iic (1 + divisionPhaseCap) := by
      refine convexHull_min ?_ ((convex_Iic _).linear_preimage F) hy
      rintro _ ⟨other, ho, rfl⟩
      change F (divisionProbeCode χ other) ≤ _
      rw [hF]
      exact divisionPhaseEdge_supports χ hfive hq ho f
    change F (y, (1 : ℝ)) ≤ _ at hy'
    rw [hF] at hy'
    change (conj n * (r • y)).re ≤ _
    rw [mul_smul_comm, Complex.real_smul, Complex.re_ofReal_mul, mul_comm (1 + divisionPhaseCap)]
    exact mul_le_mul_of_nonneg_left hy' hr
  · intro hall
    let φ (q : Token) := (divisionProbeCode χ q).1
    let labels := (univ : Finset Token).erase 0
    have hlabels : labels.Nonempty := ⟨1, mem_erase.mpr ⟨by decide, mem_univ _⟩⟩
    obtain ⟨q, hq, hmax⟩ := exists_max_image labels (fun q => (conj (φ q) * z).re) hlabels
    have hq₀ := (mem_erase.mp hq).1
    let v := conj (φ q) * z
    let f := decide (0 ≤ v.im)
    let s := if f then divisionPhaseSine else -divisionPhaseSine
    let c := divisionPhaseCap
    let n := divisionPhaseNeighbor q f
    let β := |v.im| / divisionPhaseSine
    let α := v.re - c * β
    have hn₀ : n ≠ 0 := (divisionPhaseNeighbor_ne hq₀ f).1
    have hβ : 0 ≤ β := div_nonneg (abs_nonneg _) divisionPhaseSine_pos.le
    have hs : v.im = β * s := by
      by_cases h : 0 ≤ v.im
      · simp [s, f, h, β, abs_of_nonneg h, divisionPhaseSine_pos.ne']
      · simp [s, f, h, β, abs_of_neg (lt_of_not_ge h), neg_div,
          divisionPhaseSine_pos.ne']
    have hss : s ^ 2 = (1 - c) * (1 + c) := by
      have h := divisionPhaseCap_sq_add_sine_sq
      dsimp only [s]
      split <;> nlinarith only [h]
    have hφn : φ n = φ q * (⟨c, s⟩ : ℂ) := divisionProbeCode_neighbor_phase χ hfive q f
    have hdot : (conj (φ n) * z).re = c * v.re + s * v.im := by
      rw [hφn, map_mul, mul_comm (conj (φ q)), mul_assoc]
      change (conj (⟨c, s⟩ : ℂ) * v).re = _
      rw [Complex.mul_re, Complex.conj_re, Complex.conj_im]
      change c * v.re - -s * v.im = _
      ring
    have hmax' := hmax n (mem_erase.mpr ⟨hn₀, mem_univ _⟩)
    rw [hdot] at hmax'
    change c * v.re + s * v.im ≤ v.re at hmax'
    rw [hs] at hmax'
    have hg : (1 - c) * ((1 + c) * β) ≤ (1 - c) * v.re := by
      nlinarith only [hmax', congrArg (fun a : ℝ => β * a) hss]
    have hα : 0 ≤ α := by
      have hm := (mul_le_mul_iff_right₀ (sub_pos.mpr divisionPhaseCap_lt_one)).mp hg
      dsimp only [α]
      linarith only [hm, hβ]
    have hedge := hall q hq₀ f
    change (conj (φ q + φ n) * z).re ≤ (1 + c) * r at hedge
    rw [map_add, add_mul, Complex.add_re, hdot] at hedge
    change v.re + (c * v.re + s * v.im) ≤ (1 + c) * r at hedge
    rw [hs] at hedge
    have hr' : α + β ≤ r := by
      have hprod : (1 + c) * (α + β) ≤ (1 + c) * r := by
        dsimp only [α]
        nlinarith only [hedge, congrArg (fun a : ℝ => β * a) hss]
      exact (mul_le_mul_iff_right₀ (by linarith [divisionPhaseCap_pos] : 0 < 1 + c)).mp hprod
    have hv : v = (α : ℂ) + (β : ℂ) * (⟨c, s⟩ : ℂ) := by
      apply Complex.ext
      · simp only [Complex.add_re, Complex.ofReal_re, Complex.mul_re, Complex.ofReal_im, zero_mul, sub_zero]
        change v.re = (v.re - c * β) + β * c
        ring
      · simp only [Complex.add_im, Complex.ofReal_im, Complex.mul_im, Complex.ofReal_re, zero_mul,
          add_zero, zero_add]
        exact hs
    have hz : z = α • φ q + β • φ n := by
      have hunit : φ q * conj (φ q) = 1 := by
        rw [mul_comm]
        exact division_phase_conj_mul_self χ hq₀
      calc
        z = φ q * v := by rw [show v = conj (φ q) * z from rfl, ← mul_assoc, hunit, one_mul]
        _ = _ := by rw [hv, hφn, Complex.real_smul, Complex.real_smul]; ring
    rcases hr.eq_or_lt with hr₀ | hp
    · have hα₀ : α = 0 := by linarith only [hr₀, hr', hβ, hα]
      have hβ₀ : β = 0 := by linarith only [hr₀, hr', hβ, hα]
      exact ⟨0, division_zero_mem_nonzeroPhaseHull χ hχ, by simp [hz, hα₀, hβ₀]⟩
    · let a := α / r
      let b := β / r
      have ha : 0 ≤ a := div_nonneg hα hr
      have hb : 0 ≤ b := div_nonneg hβ hr
      have hab : a + b ≤ 1 := by
        dsimp only [a, b]
        rw [← add_div]
        exact (div_le_one₀ hp).mpr hr'
      let points : Fin 3 → ℂ := ![φ q, φ n, 0]
      let shares : Fin 3 → ℝ := ![a, b, 1 - (a + b)]
      have hpnts (i : Fin 3) (_ : i ∈ (univ : Finset (Fin 3))) :
          points i ∈ divisionNonzeroPhaseHull χ := by
        fin_cases i
        · exact divisionPhase_mem_baseHull χ hq₀
        · exact divisionPhase_mem_baseHull χ hn₀
        · exact division_zero_mem_nonzeroPhaseHull χ hχ
      have hshares (i : Fin 3) (_ : i ∈ (univ : Finset (Fin 3))) : 0 ≤ shares i := by
        fin_cases i
        · exact ha
        · exact hb
        · exact sub_nonneg.mpr hab
      have hsum : ∑ i, shares i = 1 := by rw [Fin.sum_univ_three]; change a + b + (1 - (a + b)) = 1; ring
      have hy := (convex_divisionNonzeroPhaseHull χ).sum_mem hshares hsum hpnts
      rw [Fin.sum_univ_three] at hy
      change a • φ q + b • φ n + (1 - (a + b)) • (0 : ℂ) ∈ divisionNonzeroPhaseHull χ at hy
      rw [smul_zero, add_zero] at hy
      refine ⟨_, hy, ?_⟩
      rw [hz, smul_add, smul_smul, smul_smul, mul_comm r a, mul_comm r b]
      dsimp only [a, b]
      rw [div_mul_cancel₀ _ hp.ne', div_mul_cancel₀ _ hp.ne']

example (χ : MulChar (ZMod 97) ℂ) (hχ : Function.Injective χ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) :=
  division_scaledPhaseHull_iff_edge χ hχ hfive 0 (r := 1) zero_le_one

example (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) :=
  divisionPhaseEdge_supports χ hfive (edge := 1) (q := 5) (by decide) (by decide) true

end Transformer.Rotate90.CapriMicro
