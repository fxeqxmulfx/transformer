module

public import Transformer.Rotate90.CapriMicro.DivisionCenteredExample
public import Transformer.Rotate90.CapriMicro.DivisionCoordinateRecovery
public import Transformer.Rotate90.CapriMicro.DivisionSeedReadoutRectangle
public import Mathlib.Analysis.Real.Pi.Bounds
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds

/-!
# A correct argmax can miss signed recovery

Source: `review/flat_spectrum.md`, *A correct argmax can miss signed recovery*.
A fixed correct-label bonus preserves every argmax and gives a uniformly
attenuated phase table. On both exact splits the table is a minimum
nuclear-norm completion of its observed entries. Its phase and principal
probes still fail a held-out signed comparison.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Matrix Grokking.FlatSpectrum
open CapriMini (softmaxValue)

private theorem division_principal_sum :
    (∑ q : Token, (1 : MulChar (ZMod 97) ℂ) (q.val : ZMod 97)) = 96 := by
  let : Fact (Nat.Prime 97) := ⟨by decide⟩
  have h (q : Token) : (1 : MulChar (ZMod 97) ℂ) (q.val : ZMod 97) =
      1 - if q = 0 then 1 else 0 := by
    by_cases hq : q = 0
    · subst q
      simp [MulChar.map_zero]
    · rw [MulChar.one_apply (isUnit_iff_ne_zero.mpr (divisionProbeToken_cast_ne_zero hq)),
        ite_eq_right hq, sub_zero]
  simp only [h, sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul,
    Nat.cast_ofNat, mul_one, sum_ite_eq', mem_univ, ite_true]
  norm_num

private theorem divisionPhaseCap_lower : 399 / 400 ≤ divisionPhaseCap := by
  let θ := 2 * Real.pi / 96
  have ht : θ ≤ 7 / 100 := by dsimp [θ]; linarith only [Real.pi_lt_d2]
  have hn : 0 ≤ θ := by dsimp [θ]; positivity
  have hsq := pow_le_pow_left₀ hn ht 2
  exact (show 399 / 400 ≤ 1 - θ ^ 2 / 2 by linarith only [hsq]).trans
    (Real.one_sub_sq_div_two_le_cos (x := θ))

/-- For either exact split there are logits with training squared code
error at most `0.042`, zero nuclear excess, and a uniform positive margin
that fail signed recovery. These are score tables on the exact splits. -/
theorem divisionSeed_spectral_margin_does_not_force_signed {seed : UInt32}
    (hseed : seed = 11 ∨ seed = 17) {table : Vector (Fin 9312) 9312}
    (ht : Reference.splitOrder seed = some table)
    (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) :
    ∃ (z : Token → Fin 96 → Token → ℝ) (margin : ℝ), 0 < margin ∧
      let observed := divisionObserved table
      let X := divisionFeatureOfLogits χ z
      (∑ cell ∈ observed, ‖X cell.1 cell.2 - divisionTargetFeature χ cell.1 cell.2‖ ^ 2) ≤ 21 / 500 ∧
      (∀ Y : Matrix Token (Fin 96) ℂ,
        (∀ cell ∈ observed, Y cell.1 cell.2 = X cell.1 cell.2) → nuclearNorm X ≤ nuclearNorm Y) ∧
      (∀ a b q, q ≠ division97Label a (divisionDenominator b) →
        margin ≤ z a b (division97Label a (divisionDenominator b)) - z a b q) ∧
      ¬ HasDivisionAffineLogitRecovery χ observed z := by
  let observed := divisionObserved table
  let label (a : Token) (b : Fin 96) := division97Label a (divisionDenominator b)
  let z (a : Token) (b : Fin 96) := divisionLabelBonusLogits (96709 / 3) (label a b)
  let X := divisionFeatureOfLogits χ z
  let K := divisionTargetFeature χ
  have hX : X = (997 / 1000 : ℝ) • K := by
    ext a b
    change (∑ q, softmaxValue (divisionLabelBonusLogits (96709 / 3) (label a b)) q •
      χ (q.val : ZMod 97)) = (997 / 1000 : ℝ) • K a b
    rw [divisionLabelBonus_probe (by norm_num), division_character_sum_zero χ hχ, smul_zero, zero_add]
    norm_num
    rfl
  obtain ⟨a, _, ha, _, _, _⟩ := divisionSeed_heldout_opposite_square hseed ht
  obtain ⟨r, hr, _⟩ := divisionSeed_observed_six_matchings hseed ht
  refine ⟨z, Real.log (1 + 96709 / 3), Real.log_pos (by norm_num), ?_, ?_, ?_, ?_⟩
  · have hentry (p : Token × Fin 96) : ‖X p.1 p.2 - K p.1 p.2‖ ≤ 3 / 1000 := by
      rw [hX, Matrix.smul_apply, show (997 / 1000 : ℝ) = (1 - 3 / 1000) by norm_num,
        sub_smul, one_smul, sub_sub_cancel_left, norm_neg, norm_smul, Real.norm_eq_abs]
      have hn : ‖K p.1 p.2‖ ≤ 1 := DirichletCharacter.norm_le_one χ _
      norm_num
      linarith only [hn]
    change ∑ p ∈ observed, ‖X p.1 p.2 - K p.1 p.2‖ ^ 2 ≤ 21 / 500
    have hsum := sum_le_sum (s := observed) (fun p _ => pow_le_pow_left₀ (norm_nonneg _) (hentry p) 2)
    simp only [sum_const, nsmul_eq_mul] at hsum
    have hcard : (observed.card : ℝ) ≤ 4656 := by exact_mod_cast divisionObserved_card_le table
    linarith only [hsum, hcard]
  · intro Y hY
    change nuclearNorm X ≤ nuclearNorm Y
    rw [hX]
    exact division_scaled_target_nuclear_min χ observed (r 0)
      (fun b => (hr 0 b).1) (fun b => (hr 0 b).2) (by norm_num) Y
      (fun p hp => (hY p hp).trans (congrArg (fun A : Matrix Token (Fin 96) ℂ => A p.1 p.2) hX))
  · intro i j q hq
    have hne : q ≠ label i j := hq
    change Real.log (1 + 96709 / 3) ≤ z i j (label i j) - z i j q
    simp only [z, divisionLabelBonusLogits, ite_true, ite_eq_right hne, sub_zero, le_rfl]
  · intro h
    let cell : Token × Fin 96 := (a.succ, a)
    have hl : label cell.1 cell.2 = 1 := ha.2
    have hav := (division_affineLogitRecovery_iff_avoids_comparisonHulls χ observed z).mp h
      cell ha.1 0 (by change (0 : Token) ≠ label cell.1 cell.2; rw [hl]; decide)
    let p := divisionProbePairOfLogits χ z cell
    have hmass : p.2 = 96997 / 97000 := by
      change (∑ q, softmaxValue (divisionLabelBonusLogits (96709 / 3) (label cell.1 cell.2)) q •
        (1 : MulChar (ZMod 97) ℂ) (q.val : ZMod 97)).re = _
      have hcode : (1 : MulChar (ZMod 97) ℂ) ((1 : Token).val : ZMod 97) = 1 := map_one _
      rw [hl, divisionLabelBonus_probe (by norm_num), division_principal_sum, hcode]
      norm_num [Complex.real_smul, Complex.mul_re]
    have hphase : p.1 = (997 / 1000 : ℂ) := by
      change X cell.1 cell.2 = _
      rw [hX, Matrix.smul_apply]
      have hK : K cell.1 cell.2 = 1 := by
        change χ ((label cell.1 cell.2).val : ZMod 97) = _
        rw [hl]
        exact map_one χ
      rw [hK]
      norm_num [Complex.real_smul]
    have hv : p ∉ Grokking.FiniteRecovery.comparisonHull (divisionProbeCode χ) 1 0 := by
      change p ∉ Grokking.FiniteRecovery.comparisonHull (divisionProbeCode χ) (label cell.1 cell.2) 0 at hav
      rwa [hl] at hav
    have hcoord := (division_avoids_comparisonHull_iff_coordinate χ hfive
      (correct := 1) (by decide) (divisionProbePairOfLogits_mem_convexHull χ z cell) 2).mp hv
    have hu : (divisionProbeCode χ 1).1 = 1 := map_one χ
    change divisionFaceCoordinate (divisionProbeCode χ 1).1 2 p <
      divisionApexCoordinate (divisionProbeCode χ 1).1 p at hcoord
    rw [hu, (divisionFaceCoordinate_apply 1 p).2.2, divisionApexCoordinate_apply,
      star_one, one_mul, hphase, hmass] at hcoord
    have hn := (lt_div_iff₀ (sub_pos.mpr divisionPhaseCap_lt_one)).mp hcoord
    norm_num [Complex.div_re] at hn
    linarith only [hn, divisionPhaseCap_lower]

example {table : Vector (Fin 9312) 9312} (ht : Reference.splitOrder 11 = some table)
    (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) :=
  divisionSeed_spectral_margin_does_not_force_signed (Or.inl rfl) ht χ hχ hfive

end Transformer.Rotate90.CapriMicro
