module

public import Transformer.Rotate90.CapriMicro.DivisionZeroRecovery

/-!
# Relative logits for a zero division answer

Source: `review/flat_spectrum.md`, *Signed recovery in relative logits*.
Subtract the zero-class logit and sum the remaining exponentials. In
these coordinates the wrong phase translates the polygon by exactly one
unit and the exponential mass minus one gives its scale.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset
open CapriMini (softmaxValue)
open Landscape.Neural (sum_exp_pos)
open Grokking.FiniteRecovery (comparisonHull)
open scoped ComplexConjugate

/-- The sum of nonzero-class exponentials relative to the zero logit. -/
noncomputable def divisionZeroRelativeMass (z : Token → ℝ) : ℝ :=
  ∑ q ∈ univ.erase (0 : Token), Real.exp (z q - z 0)

/-- The nonzero-phase sum with the same relative exponential weights. -/
noncomputable def divisionZeroRelativePhase (χ : MulChar (ZMod 97) ℂ) (z : Token → ℝ) : ℂ :=
  ∑ q ∈ univ.erase (0 : Token), Real.exp (z q - z 0) • (divisionProbeCode χ q).1

private theorem divisionZeroProbe_eq_relative (χ : MulChar (ZMod 97) ℂ)
    (w : Weights 8 16 4) (cell : Token × Fin 96) :
    let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
    let p := softmaxValue z 0
    let x := divisionProbePair χ w cell
    x.1 = p • divisionZeroRelativePhase χ z ∧
      x.2 = p * divisionZeroRelativeMass z ∧ p * (1 + divisionZeroRelativeMass z) = 1 := by
  let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
  let p := softmaxValue z
  let r (q : Token) := Real.exp (z q - z 0)
  have hrel (q : Token) : p 0 * r q = p q := by
    dsimp only [p, r, softmaxValue]
    rw [Real.exp_sub]
    field_simp [Real.exp_ne_zero (z 0)]
  have hsum : ∑ q, p q = 1 := by
    simp only [p, softmaxValue, ← sum_div, div_self (sum_exp_pos z 0).ne']
  have hpair : divisionProbePair χ w cell = p 0 •
      (divisionZeroRelativePhase χ z, divisionZeroRelativeMass z) := by
    have hcode : (divisionZeroRelativePhase χ z, divisionZeroRelativeMass z) =
        ∑ q ∈ univ.erase (0 : Token), r q • divisionProbeCode χ q := by
      apply Prod.ext
      · rw [Prod.fst_sum]
        rfl
      · rw [Prod.snd_sum]
        change (∑ q ∈ univ.erase (0 : Token), r q) = _
        apply sum_congr rfl
        intro q hq
        change r q = r q * (divisionProbeCode χ q).2
        rw [divisionProbeCode_nonzero_snd χ (mem_erase.mp hq).1, mul_one]
    rw [divisionProbePair_eq_sum, ← sum_erase_add _ _ (mem_univ (0 : Token)),
      divisionProbeCode_zero, show ((0 : ℂ), (0 : ℝ)) = 0 from rfl,
      smul_zero, add_zero, hcode, smul_sum]
    exact sum_congr rfl fun q _ => by rw [smul_smul, hrel]
  have hmass : p 0 * (1 + divisionZeroRelativeMass z) = 1 := by
    unfold divisionZeroRelativeMass
    change p 0 * (1 + ∑ q ∈ univ.erase (0 : Token), r q) = 1
    rw [mul_add, mul_one, mul_sum]
    simp only [hrel]
    rw [add_comm, sum_erase_add _ _ (mem_univ (0 : Token))]
    exact hsum
  exact ⟨congrArg Prod.fst hpair, congrArg Prod.snd hpair, hmass⟩

/-- The zero-answer slice in relative logits. Its membership test is
one translation and dilation of the phase polygon. Source:
`review/flat_spectrum.md`, *Signed recovery in relative logits*. -/
theorem division_zero_comparisonHull_iff_relativeLogits (χ : MulChar (ZMod 97) ℂ)
    (w : Weights 8 16 4) (cell : Token × Fin 96) {wrong : Token} (hw : wrong ≠ 0) :
    let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
    let M := divisionZeroRelativeMass z
    divisionProbePair χ w cell ∈ comparisonHull (divisionProbeCode χ) 0 wrong ↔
      1 ≤ M ∧ ∃ t ∈ divisionNonzeroPhaseHull χ,
        divisionZeroRelativePhase χ z = (divisionProbeCode χ wrong).1 + (M - 1) • t := by
  let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
  let p := softmaxValue z 0
  let M := divisionZeroRelativeMass z
  let Z := divisionZeroRelativePhase χ z
  let x := divisionProbePair χ w cell
  let u := (divisionProbeCode χ wrong).1
  have hp : 0 < p := div_pos (Real.exp_pos _) (sum_exp_pos z 0)
  have hrel : x.1 = p • Z ∧ x.2 = p * M ∧ p * (1 + M) = 1 :=
    divisionZeroProbe_eq_relative χ w cell
  have hsum : p + p * M = 1 := by simpa only [mul_add, mul_one] using hrel.2.2
  have ha : 1 - x.2 = p := by rw [hrel.2.1]; linarith only [hsum]
  have hb : 2 * x.2 - 1 = p * (M - 1) := by
    rw [hrel.2.1, mul_sub, mul_one]
    linarith only [hsum]
  have hm : (1 / 2 : ℝ) ≤ x.2 ↔ 1 ≤ M := by
    calc
      _ ↔ 0 ≤ 2 * x.2 - 1 := by constructor <;> intro h <;> linarith only [h]
      _ ↔ _ := by rw [hb, mul_nonneg_iff_of_pos_left hp, sub_nonneg]
  have hm' : x.2 ≤ 1 := by linarith only [ha, hp]
  change x ∈ comparisonHull (divisionProbeCode χ) 0 wrong ↔
    (1 ≤ M ∧ ∃ t ∈ divisionNonzeroPhaseHull χ, Z = u + (M - 1) • t)
  rw [division_zero_comparisonHull_slice χ hw x, hm]
  have hf (t : ℂ) : x.1 = (1 - x.2) • u + (2 * x.2 - 1) • t ↔ Z = u + (M - 1) • t := by
    rw [hrel.1, ha, hb, ← smul_smul, ← smul_add]
    exact (smul_right_injective ℂ hp.ne').eq_iff
  constructor
  · rintro ⟨hM, _, t, ht, he⟩
    exact ⟨hM, t, ht, (hf t).mp he⟩
  · rintro ⟨hM, t, ht, he⟩
    exact ⟨hM, hm', t, ht, (hf t).mpr he⟩

/-- The most aligned rival can be found from the unnormalized phase
itself. The zero correct-answer test in `review/flat_spectrum.md`
therefore uses only exponentials of logits relative to the zero logit. -/
theorem division_zero_avoids_hulls_iff_relativeLogits (χ : MulChar (ZMod 97) ℂ)
    (w : Weights 8 16 4) (cell : Token × Fin 96) :
    let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
    let Z := divisionZeroRelativePhase χ z
    let M := divisionZeroRelativeMass z
    (∀ wrong : Token, wrong ≠ 0 → divisionProbePair χ w cell ∉
      comparisonHull (divisionProbeCode χ) 0 wrong) ↔
    ∃ wrong : Token, wrong ≠ 0 ∧
      (∀ other : Token, other ≠ 0 →
        (conj (divisionProbeCode χ other).1 * Z).re ≤ (conj (divisionProbeCode χ wrong).1 * Z).re) ∧
      ¬(1 ≤ M ∧ ∃ t ∈ divisionNonzeroPhaseHull χ,
        Z = (divisionProbeCode χ wrong).1 + (M - 1) • t) := by
  let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
  let p := softmaxValue z 0
  let Z := divisionZeroRelativePhase χ z
  let x := divisionProbePair χ w cell
  have hp : 0 < p := div_pos (Real.exp_pos _) (sum_exp_pos z 0)
  have hrel : x.1 = p • Z := (divisionZeroProbe_eq_relative χ w cell).1
  have halign (q : Token) : (conj (divisionProbeCode χ q).1 * x.1).re =
      p * (conj (divisionProbeCode χ q).1 * Z).re := by
    rw [hrel, Complex.real_smul, mul_left_comm, Complex.re_ofReal_mul]
  rw [division_zero_avoids_hulls_iff_aligned χ]
  apply exists_congr
  intro wrong
  apply and_congr_right
  intro hw
  apply and_congr _ (not_congr (division_zero_comparisonHull_iff_relativeLogits χ w cell hw))
  apply forall_congr'
  intro other
  apply imp_congr_right
  intro _
  rw [halign, halign, mul_le_mul_iff_right₀ hp]

example (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) (cell : Token × Fin 96) :=
  division_zero_comparisonHull_iff_relativeLogits χ w cell (wrong := 1) (by decide)

end Transformer.Rotate90.CapriMicro
