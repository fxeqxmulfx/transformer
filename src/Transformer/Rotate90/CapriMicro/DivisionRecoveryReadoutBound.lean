module

public import Transformer.Rotate90.CapriMicro.DivisionRecoveryLogitGap
public import Transformer.Rotate90.CapriMicro.ForwardBounds

/-!
# Tied-row bound for the signed recovery contrast

Source: `review/flat_spectrum.md`, *Necessary logit contrasts for phase concentration*.
The phase-weighted logit contrast is a single readout direction. Its
value at the tied operand sum and the total residual displacement
bound its value after the four mask-675 blocks.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Landscape.Neural
open CapriNorm (rows hidden l2)

/-- The correct readout row minus the phase-weighted centroid of its
nonzero competitors. -/
noncomputable def divisionPhaseReadoutContrast (χ : MulChar (ZMod 97) ℂ)
    (w : Weights 8 16 4) (correct : Token) (i : Channel 8) : ℝ :=
  (∑ q, divisionPhaseCompetitionWeight χ correct q * (rows w correct i - rows w q i)) / 96

/-- With tied readout, the exact phase-weighted logit gap is a linear
functional of the final hidden state. -/
theorem division_phase_gap_eq_readout (χ : MulChar (ZMod 97) ℂ)
    (w : Weights 8 16 4) (a b correct : Token) :
    let z := CapriNorm.logits w a b
    (∑ q, divisionPhaseCompetitionWeight χ correct q * (z correct - z q)) / 96 =
      ∑ i, hidden w a b i * divisionPhaseReadoutContrast χ w correct i := by
  let h := hidden w a b
  let d := divisionPhaseCompetitionWeight χ correct
  let z := CapriNorm.logits w a b
  change (∑ q, d q * (z correct - z q)) / 96 =
    ∑ i, h i * divisionPhaseReadoutContrast χ w correct i
  have hlin (q : Token) : z correct - z q = ∑ i, h i * (rows w correct i - rows w q i) := by
    simp only [z, h, CapriNorm.logits, tiedReadout, mul_sub, sum_sub_distrib]
  calc
    _ = (∑ q, ∑ i, h i * (d q * (rows w correct i - rows w q i))) / 96 := by
      congr 1
      apply sum_congr rfl
      intro q _
      rw [hlin, mul_sum]
      apply sum_congr rfl
      intro i _
      ring
    _ = _ := by
      rw [sum_comm, sum_div]
      apply sum_congr rfl
      intro i _
      rw [← mul_sum, mul_div_assoc]
      rfl

/-- The operand sum and the maximum residual displacement must permit
a phase contrast above ten at each held-out nonzero answer. -/
theorem division_recovery_readout_bound (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4)
    (hrec : HasDivisionAffineRecovery χ observed w)
    (cell : Token × Fin 96) (hcell : cell ∉ observed)
    (hc : division97Label cell.1 (divisionDenominator cell.2) ≠ 0) :
    let b := divisionDenominator cell.2
    let correct := division97Label cell.1 b
    let base := tiedInput (rows w) cell.1 b
    let contrast := divisionPhaseReadoutContrast χ w correct
    10 < (∑ i, base i * contrast i) + (16 / Real.sqrt 8) * l2 contrast := by
  let b := divisionDenominator cell.2
  let correct := division97Label cell.1 b
  let base := tiedInput (rows w) cell.1 b
  let contrast := divisionPhaseReadoutContrast χ w correct
  let h := hidden w cell.1 b
  let residual := fun i => h i - base i
  have hg := division_recovery_phase_weighted_logit_gap χ hχ hfive observed w hrec cell hcell hc
  change _ < (∑ q, divisionPhaseCompetitionWeight χ correct q *
    (CapriNorm.logits w cell.1 b correct - CapriNorm.logits w cell.1 b q)) / 96 at hg
  rw [division_phase_gap_eq_readout] at hg
  change 10 < ∑ i, h i * contrast i at hg
  have hd := CapriNorm.hidden_displacement_l2_le w cell.1 b
  have hres : l2 residual ≤ 16 / Real.sqrt 8 := by
    refine hd.trans_eq ?_
    norm_num [CapriMini.residualGain, CapriMini.Paired.Channel, Channels,
      Fintype.card_prod, Fintype.card_fin, div_mul_eq_mul_div, mul_div_assoc]
    ring
  have hdot : (∑ i, residual i * contrast i) ≤ (16 / Real.sqrt 8) * l2 contrast :=
    (le_abs_self _).trans ((CapriNorm.abs_dot_le _ _).trans
      (mul_le_mul_of_nonneg_right hres (CapriNorm.l2_nonneg _)))
  have heq : (∑ i, h i * contrast i) =
      (∑ i, base i * contrast i) + ∑ i, residual i * contrast i := by
    rw [← sum_add_distrib]
    apply sum_congr rfl
    intro i _
    dsimp only [residual]
    ring
  rw [heq] at hg
  exact hg.trans_le (add_le_add_right hdot _)

example (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (w : Weights 8 16 4) (hrec : HasDivisionAffineRecovery χ ∅ w) :=
  division_recovery_readout_bound χ hχ hfive ∅ w hrec (1, 0)
    (notMem_empty _) (by
      let : Fact (Nat.Prime 97) := ⟨by decide⟩
      change (1 : ZMod 97) / 1 ≠ 0
      rw [div_one]
      decide)

end Transformer.Rotate90.CapriMicro
