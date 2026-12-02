module

public import Transformer.Rotate90.CapriMicro.DivisionPhaseCoordinates

/-!
# Representation in the division phase coordinates

Source: `review/flat_spectrum.md`, *Scalar recovery tests for nonzero answers*.
The signed coordinate combination of the four codes reconstructs the
phase and principal probes, and its weights sum to one.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

private noncomputable def rotate (u : ℂ) : (ℂ × ℝ) →ₗ[ℝ] (ℂ × ℝ) where
  toFun x := (star u * x.1, x.2)
  map_add' x y := Prod.ext (mul_add _ _ _) rfl
  map_smul' a x := by
    apply Prod.ext
    · change star u * (a • x.1) = a • (star u * x.1)
      simp only [Complex.real_smul, mul_left_comm (star u)]
    · rfl

private theorem rotate_injective {u : ℂ} (hu : u ≠ 0) : Function.Injective (rotate u) := by
  intro x y he
  exact Prod.ext (mul_left_cancel₀ (by simpa using hu : star u ≠ 0) (congrArg Prod.fst he))
    (show ((rotate u) x).2 = ((rotate u) y).2 from congrArg Prod.snd he)

private theorem rotate_correct (χ : MulChar (ZMod 97) ℂ) {correct : Token} (hc : correct ≠ 0) :
    rotate (divisionProbeCode χ correct).1 (divisionProbeCode χ correct) = (1, 1) := by
  apply Prod.ext
  · change star (divisionProbeCode χ correct).1 * (divisionProbeCode χ correct).1 = 1
    rw [Complex.star_def, Complex.conj_mul', divisionProbeCode_nonzero_norm χ hc]
    norm_num
  · exact divisionProbeCode_nonzero_snd χ hc

/-- The correct code has only its own weight in the four-code representation. -/
theorem divisionCoordinates_at_correct (χ : MulChar (ZMod 97) ℂ) {correct : Token}
    (hc : correct ≠ 0) :
    let u := (divisionProbeCode χ correct).1
    let x := divisionProbeCode χ correct
    divisionApexCoordinate u x = 1 ∧ ∀ j, divisionFaceCoordinate u j x = 0 := by
  let x := divisionProbeCode χ correct
  let u := x.1
  have hz : star u * x.1 = 1 := congrArg Prod.fst (rotate_correct χ hc)
  have hm : x.2 = 1 := divisionProbeCode_nonzero_snd χ hc
  have ha : divisionApexCoordinate u x = 1 := by
    rw [divisionApexCoordinate_apply, hz, hm, Complex.one_re, mul_one,
      div_self (sub_pos.mpr divisionPhaseCap_lt_one).ne']
  obtain ⟨hp, hn, hz'⟩ := divisionFaceCoordinate_apply u x
  simp only [hm, hz, ha, Complex.one_im, sub_self, zero_div, add_zero] at hp hn hz'
  refine ⟨ha, ?_⟩
  intro j
  fin_cases j <;> assumption

/-- Each comparison vertex has zero correct weight and unit weight at its own position. -/
theorem divisionCoordinates_at_competitor (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) {correct : Token}
    (hc : correct ≠ 0) (j : Fin 3) :
    let u := (divisionProbeCode χ correct).1
    let x := divisionProbeCode χ (divisionCoordinateCompetitor correct j)
    divisionApexCoordinate u x = 0 ∧ divisionFaceCoordinate u j x = 1 := by
  let u := (divisionProbeCode χ correct).1
  let x := divisionProbeCode χ (divisionCoordinateCompetitor correct j)
  have he := divisionCoordinateCompetitor_rotate χ hfive hc j
  have hx := congrArg Prod.fst he
  have hm := congrArg Prod.snd he
  change star u * x.1 = _ at hx
  change x.2 = _ at hm
  have ha : divisionApexCoordinate u x = 0 := by
    rw [divisionApexCoordinate_apply, hx, hm]
    fin_cases j <;> simp
  obtain ⟨hp, hn, hz⟩ := divisionFaceCoordinate_apply u x
  rw [ha, hx, hm] at hp hn
  rw [hm] at hz
  have hs := divisionPhaseSine_pos.ne'
  refine ⟨ha, ?_⟩
  change divisionFaceCoordinate u j x = 1
  fin_cases j
  · simpa [hs] using hp
  · simpa [hs, neg_div] using hn
  · simpa using hz

/-- The coefficients sum to one and reconstruct the probe pair. -/
theorem divisionProbe_coordinate_representation (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) {correct : Token}
    (hc : correct ≠ 0) (x : ℂ × ℝ) :
    let u := (divisionProbeCode χ correct).1
    divisionApexCoordinate u x + ∑ j, divisionFaceCoordinate u j x = 1 ∧
      x = divisionApexCoordinate u x • divisionProbeCode χ correct +
        ∑ j, divisionFaceCoordinate u j x • divisionProbeCode χ (divisionCoordinateCompetitor correct j) := by
  let u := (divisionProbeCode χ correct).1
  let A := divisionApexCoordinate u x
  let p := divisionFaceCoordinate u 0 x
  let n := divisionFaceCoordinate u 1 x
  let z := divisionFaceCoordinate u 2 x
  have hA := divisionApexCoordinate_apply u x
  obtain ⟨hp, hn, hz⟩ := divisionFaceCoordinate_apply u x
  change p = _ at hp
  change n = _ at hn
  change z = _ at hz
  have hPN : p + n = x.2 - A := by linarith only [hp, hn]
  have hPN' : p - n = (star u * x.1).im / divisionPhaseSine := by linarith only [hp, hn]
  have hR : A + divisionPhaseCap * (p + n) = (star u * x.1).re := by
    have hmul := (eq_div_iff (sub_pos.mpr divisionPhaseCap_lt_one).ne').mp hA
    rw [hPN]
    change divisionApexCoordinate u x + divisionPhaseCap * (x.2 - divisionApexCoordinate u x) = _
    linarith only [hmul]
  have hI : (p - n) * divisionPhaseSine = (star u * x.1).im :=
    (eq_div_iff divisionPhaseSine_pos.ne').mp hPN'
  have hu : u ≠ 0 := by
    intro h
    have hn := divisionProbeCode_nonzero_norm χ hc
    change ‖u‖ = 1 at hn
    rw [h, norm_zero] at hn
    norm_num at hn
  refine ⟨?_, ?_⟩
  · rw [Fin.sum_univ_three]
    change A + (p + n + z) = 1
    linarith only [hPN, hz]
  · apply rotate_injective hu
    rw [map_add, map_smul, Fin.sum_univ_three, map_add, map_add, map_smul, map_smul, map_smul,
      rotate_correct χ hc]
    have hComp (j : Fin 3) :
        rotate u (divisionProbeCode χ (divisionCoordinateCompetitor correct j)) =
          ((![⟨divisionPhaseCap, divisionPhaseSine⟩, ⟨divisionPhaseCap, -divisionPhaseSine⟩, 0] : Fin 3 → ℂ) j,
            (![1, 1, 0] : Fin 3 → ℝ) j) := divisionCoordinateCompetitor_rotate χ hfive hc j
    rw [hComp 0, hComp 1, hComp 2]
    apply Prod.ext
    · change star u * x.1 = A • (1 : ℂ) + (p • (⟨divisionPhaseCap, divisionPhaseSine⟩ : ℂ) +
        n • (⟨divisionPhaseCap, -divisionPhaseSine⟩ : ℂ) + z • (0 : ℂ))
      apply Complex.ext
      · simp only [Complex.add_re, Complex.smul_re, Complex.one_re, Complex.zero_re, smul_eq_mul]
        linarith only [hR]
      · simp only [Complex.add_im, Complex.smul_im, Complex.one_im, Complex.zero_im, smul_eq_mul]
        linarith only [hI]
    · change x.2 = A * 1 + (p * 1 + n * 1 + z * 0)
      linarith only [hPN]

example (χ : MulChar (ZMod 97) ℂ) :=
  divisionCoordinates_at_correct χ (correct := 1) (by decide)

example (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) :=
  divisionCoordinates_at_competitor χ hfive (correct := 1) (by decide) 2

example (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) (x : ℂ × ℝ) :=
  divisionProbe_coordinate_representation χ hfive (correct := 1) (by decide) x

end Transformer.Rotate90.CapriMicro
