module

public import Transformer.Rotate90.CapriMicro.DivisionProbeNeighbors

/-!
# Phase coordinates at a nonzero correct answer

Source: `review/flat_spectrum.md`, *Scalar recovery tests for nonzero answers*.
The correct, adjacent, and zero codes are an affine coordinate system
for the two probes. The three coefficients other than the correct one
are nonnegative throughout the feasible probe region.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Set Finset

/-- The three competitors used as the face opposite the correct code. -/
def divisionCoordinateCompetitor (correct : Token) : Fin 3 → Token :=
  ![divisionPhaseNeighbor correct true, divisionPhaseNeighbor correct false, 0]

/-- The affine weight of the correct code, read from phase alignment
and total nonzero mass. -/
noncomputable def divisionApexCoordinate (u : ℂ) : (ℂ × ℝ) →L[ℝ] ℝ :=
  (1 - divisionPhaseCap)⁻¹ • divisionProbeLinear u (-divisionPhaseCap)

/-- The linear parts of the two adjacent-code weights and the zero-code weight. -/
noncomputable def divisionFaceLinear (u : ℂ) : Fin 3 → (ℂ × ℝ) →L[ℝ] ℝ :=
  let V := ContinuousLinearMap.snd ℝ ℂ ℝ - divisionApexCoordinate u
  let Y := divisionPhaseSine⁻¹ • divisionProbeLinear (u * Complex.I) 0
  ![(1 / 2 : ℝ) • (V + Y), (1 / 2 : ℝ) • (V - Y), -ContinuousLinearMap.snd ℝ ℂ ℝ]

/-- The last face weight is the zero-class mass, with offset one. -/
def divisionFaceOffset : Fin 3 → ℝ := ![0, 0, 1]

/-- The face weights determined by the phase and nonzero probes. -/
noncomputable def divisionFaceCoordinate (u : ℂ) (j : Fin 3) (x : ℂ × ℝ) : ℝ :=
  divisionFaceLinear u j x + divisionFaceOffset j

theorem divisionApexCoordinate_apply (u : ℂ) (x : ℂ × ℝ) :
    divisionApexCoordinate u x =
      ((star u * x.1).re - divisionPhaseCap * x.2) / (1 - divisionPhaseCap) := by
  simp only [divisionApexCoordinate, smul_apply, smul_eq_mul,
    divisionProbeLinear_apply, neg_mul, sub_eq_add_neg, div_eq_mul_inv]
  ring

private theorem divisionProbeLinear_im (u : ℂ) (x : ℂ × ℝ) :
    divisionProbeLinear (u * Complex.I) 0 x = (star u * x.1).im := by
  rw [divisionProbeLinear_apply]
  simp only [Complex.star_def, Complex.mul_re, Complex.mul_im, Complex.conj_re, Complex.conj_im,
    Complex.I_re, Complex.I_im, zero_mul, mul_zero, mul_one, zero_sub, add_zero]
  ring

theorem divisionFaceCoordinate_apply (u : ℂ) (x : ℂ × ℝ) :
    divisionFaceCoordinate u 0 x =
      (x.2 - divisionApexCoordinate u x + (star u * x.1).im / divisionPhaseSine) / 2 ∧
    divisionFaceCoordinate u 1 x =
      (x.2 - divisionApexCoordinate u x - (star u * x.1).im / divisionPhaseSine) / 2 ∧
    divisionFaceCoordinate u 2 x = 1 - x.2 := by
  dsimp [divisionFaceCoordinate, divisionFaceLinear, divisionFaceOffset]
  simp only [smul_apply, add_apply,
    sub_apply, neg_apply,
    smul_eq_mul, divisionProbeLinear_im, div_eq_mul_inv]
  have h : (ContinuousLinearMap.snd ℝ ℂ ℝ) x = x.2 := rfl
  simp only [h]
  simp only [Complex.star_def, Complex.mul_im, Complex.conj_re, Complex.conj_im]
  refine ⟨?_, ?_, ?_⟩ <;> ring

/-- The two wedge inequalities at the apex of the unit disk. -/
private theorem unitDisk_wedge {c s a b : ℝ} (hc : c < 1) (hs : 0 < s)
    (hunit : c ^ 2 + s ^ 2 = 1) (ha : a ≤ c) (hdisk : a ^ 2 + b ^ 2 ≤ 1) :
    (1 - c) * |b| ≤ (1 - a) * s := by
  have h₁ := mul_nonneg (sub_nonneg.mpr (ha.trans hc.le))
    (mul_nonneg (mul_nonneg (by norm_num : (0 : ℝ) ≤ 2) (sub_nonneg.mpr hc.le)) (sub_nonneg.mpr ha))
  have h₂ := mul_nonneg (sq_nonneg (1 - c)) (sub_nonneg.mpr hdisk)
  have h₃ := congrArg (fun z : ℝ => (1 - a) ^ 2 * (z - 1)) hunit
  have hsq : ((1 - c) * |b|) ^ 2 ≤ ((1 - a) * s) ^ 2 := by
    rw [mul_pow, sq_abs]
    apply sub_nonneg.mp
    calc
      _ = (1 - a) * (2 * (1 - c) * (c - a)) + (1 - c) ^ 2 * (1 - (a ^ 2 + b ^ 2)) +
          (1 - a) ^ 2 * (c ^ 2 + s ^ 2 - 1) := by ring
      _ ≥ 0 := by linarith only [h₁, h₂, h₃]
  exact (sq_le_sq₀ (mul_nonneg (sub_nonneg.mpr hc.le) (abs_nonneg b))
    (mul_nonneg (sub_nonneg.mpr (ha.trans hc.le)) hs.le)).mp hsq

/-- After rotating the correct code to one, the three comparison vertices
are the two chord endpoints and the zero code. -/
theorem divisionCoordinateCompetitor_rotate (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    {correct : Token} (hc : correct ≠ 0) (j : Fin 3) :
    let u := (divisionProbeCode χ correct).1
    let x := divisionProbeCode χ (divisionCoordinateCompetitor correct j)
    (star u * x.1, x.2) =
      ((![⟨divisionPhaseCap, divisionPhaseSine⟩, ⟨divisionPhaseCap, -divisionPhaseSine⟩, 0] : Fin 3 → ℂ) j,
        (![1, 1, 0] : Fin 3 → ℝ) j) := by
  dsimp only
  have hself : star (divisionProbeCode χ correct).1 * (divisionProbeCode χ correct).1 = 1 := by
    rw [Complex.star_def, Complex.conj_mul', divisionProbeCode_nonzero_norm χ hc]
    norm_num
  have hnear (forward : Bool) :
      let x := divisionProbeCode χ (divisionPhaseNeighbor correct forward)
      (star (divisionProbeCode χ correct).1 * x.1, x.2) =
        (⟨divisionPhaseCap, if forward then divisionPhaseSine else -divisionPhaseSine⟩, 1) := by
    dsimp only
    rw [divisionProbeCode_neighbor_phase χ hfive, ← mul_assoc, hself, one_mul,
      divisionProbeCode_nonzero_snd χ (divisionPhaseNeighbor_ne hc forward).1]
  fin_cases j
  · exact hnear true
  · exact hnear false
  · change (star (divisionProbeCode χ correct).1 * (divisionProbeCode χ 0).1,
      (divisionProbeCode χ 0).2) = (0, 0)
    rw [divisionProbeCode_zero]
    simp

/-- The face coefficients stay nonnegative on each code, and the apex
coefficient at every noncorrect code is nonpositive. -/
theorem divisionCode_coordinate_bounds (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    {correct : Token} (hc : correct ≠ 0) (q : Token) :
    let u := (divisionProbeCode χ correct).1
    let x := divisionProbeCode χ q
    (q ≠ correct → divisionApexCoordinate u x ≤ 0) ∧
      ∀ j, 0 ≤ divisionFaceCoordinate u j x := by
  let u := (divisionProbeCode χ correct).1
  let x := divisionProbeCode χ q
  let c := divisionPhaseCap
  let s := divisionPhaseSine
  have hδ : 0 < 1 - c := sub_pos.mpr divisionPhaseCap_lt_one
  have hs : 0 < s := divisionPhaseSine_pos
  have hA : divisionApexCoordinate u x = ((star u * x.1).re - c * x.2) / (1 - c) :=
    divisionApexCoordinate_apply _ _
  obtain ⟨hP, hN, hZ⟩ := divisionFaceCoordinate_apply u x
  by_cases hq : q = 0
  · have hx : x = (0, 0) := by simpa only [x, hq] using divisionProbeCode_zero χ
    change (_ → divisionApexCoordinate u x ≤ 0) ∧ ∀ j, 0 ≤ divisionFaceCoordinate u j x
    rw [hx]
    rw [hx] at hA hP hN hZ
    simp only [mul_zero, Complex.zero_re, sub_zero, zero_div] at hA
    simp only [mul_zero, Complex.zero_im, zero_div, hA, sub_zero, add_zero] at hP hN hZ
    refine ⟨fun _ => hA.le, ?_⟩
    intro j
    fin_cases j <;> first | exact hP.ge | exact hN.ge | change 0 ≤ divisionFaceCoordinate u 2 (0, 0); rw [hZ]; norm_num
  have hm : x.2 = 1 := divisionProbeCode_nonzero_snd χ hq
  by_cases hqc : q = correct
  · have hx : star u * x.1 = 1 := by
      change star u * (divisionProbeCode χ q).1 = 1
      rw [hqc]
      change star u * u = 1
      rw [Complex.star_def, Complex.conj_mul', divisionProbeCode_nonzero_norm χ hc]
      norm_num
    rw [hx, hm, Complex.one_re, mul_one, div_self hδ.ne'] at hA
    simp only [hx, hm, hA, Complex.one_im, sub_self, zero_div, zero_add] at hP hN hZ
    refine ⟨fun h => (h hqc).elim, ?_⟩
    intro j
    fin_cases j <;> first | exact hP.ge | exact hN.ge | exact hZ.ge
  have hcap : (star u * x.1).re ≤ c :=
    divisionProbeCode_alignment_le_phaseCap χ hfive correct q hc hq hqc
  have hnorm : ‖star u * x.1‖ = 1 := by
    rw [norm_mul, Complex.star_def, Complex.norm_conj]
    change ‖(divisionProbeCode χ correct).1‖ * ‖(divisionProbeCode χ q).1‖ = 1
    rw [divisionProbeCode_nonzero_norm χ hc, divisionProbeCode_nonzero_norm χ hq, one_mul]
  have hdisk := Complex.sq_norm (star u * x.1)
  rw [hnorm, one_pow, Complex.normSq_apply] at hdisk
  have hW := unitDisk_wedge divisionPhaseCap_lt_one hs divisionPhaseCap_sq_add_sine_sq hcap
    (by simpa only [pow_two] using hdisk.ge)
  have hid : (1 - c) * (1 - divisionApexCoordinate u x) = 1 - (star u * x.1).re := by
    rw [hA, hm, mul_one]
    field_simp [hδ.ne']
    ring
  have habs : |(star u * x.1).im| / s ≤ 1 - divisionApexCoordinate u x := by
    apply (div_le_iff₀ hs).mpr
    apply le_of_mul_le_mul_left _ hδ
    rwa [← mul_assoc, hid]
  have hb : |(star u * x.1).im / s| ≤ 1 - divisionApexCoordinate u x := by
    rwa [abs_div, abs_of_pos hs]
  obtain ⟨hleft, hright⟩ := abs_le.mp hb
  have hAnon : divisionApexCoordinate u x ≤ 0 := by
    rw [hA, hm, mul_one]
    exact div_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hcap) hδ.le
  refine ⟨fun _ => hAnon, ?_⟩
  intro j
  fin_cases j
  · change 0 ≤ divisionFaceCoordinate u 0 x
    rw [hP, hm]
    linarith only [hleft]
  · change 0 ≤ divisionFaceCoordinate u 1 x
    rw [hN, hm]
    linarith only [hright]
  · change 0 ≤ divisionFaceCoordinate u 2 x
    rw [hZ, hm, sub_self]

example (χ : MulChar (ZMod 97) ℂ) (x : ℂ × ℝ) :=
  divisionFaceCoordinate_apply (χ 1) x

example (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) :=
  divisionCoordinateCompetitor_rotate χ hfive (correct := 1) (by decide) 0

example (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) :=
  divisionCode_coordinate_bounds χ hfive (correct := 1) (by decide) 5

end Transformer.Rotate90.CapriMicro
