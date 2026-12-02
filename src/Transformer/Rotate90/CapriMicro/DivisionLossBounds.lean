module

public import Transformer.Rotate90.CapriMicro.DivisionAdamW
public import Transformer.Grokking.FiniteRecovery.ArgandPhase
public import Transformer.Grokking.FlatSpectrum.Training.SquaredLoss
public import Mathlib.NumberTheory.DirichletCharacter.Bounds

/-!
# Loss and reference-matrix bounds for the Capri Micro division criteria

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*,
and Theorem G. A row's ordinary loss bounds its multiplicative-character
feature error. A held-out row loss below `log 2` forces its correct logit
to beat all competitors. To bound the nuclear excess, compare with a
reference which minimizes the nuclear norm on its own observations.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Matrix
open Grokking.FiniteRecovery (phaseExpectation phaseError_le_wrongMass)
open Grokking.FlatSpectrum (nuclearNorm nuclearNorm_add_le)
open Grokking.FlatSpectrum.Training (mask)
open CapriMini (softmaxValue)
open Landscape.Neural (crossEntropy sum_exp_pos)

/-- The ideal full phase table from the labels of the division experiment. -/
def divisionTargetFeature (χ : MulChar (ZMod 97) ℂ) : Matrix Token (Fin 96) ℂ :=
  fun a b => χ ((division97Label a (divisionDenominator b)).val : ZMod 97)

/-- The multiplicative-character code splits the quotient table into
one factor per operand, including the zero numerator. -/
theorem divisionTargetFeature_eq_vecMulVec (χ : MulChar (ZMod 97) ℂ) :
    divisionTargetFeature χ = vecMulVec
      (fun a : Token => χ (a.val : ZMod 97))
      (fun b : Fin 96 => χ ((divisionDenominator b).val : ZMod 97)⁻¹) := by
  let : Fact (Nat.Prime 97) := ⟨by decide⟩
  ext a b
  change χ (((division97Label a (divisionDenominator b)).val : ℕ) : ZMod 97) =
    χ (a.val : ZMod 97) * χ ((divisionDenominator b).val : ZMod 97)⁻¹
  have hlabel : ((division97Label a (divisionDenominator b)).val : ZMod 97) =
      (a.val : ZMod 97) / ((divisionDenominator b).val : ZMod 97) := by
    let quotient := (a.val : ZMod 97) / ((divisionDenominator b).val : ZMod 97)
    change (quotient.val : ZMod 97) = quotient
    exact ZMod.natCast_zmod_val quotient
  rw [hlabel, div_eq_mul_inv, map_mul]

/-- The same cross-entropy used by the unaugmented division training run. -/
noncomputable def divisionRowLoss (w : Weights 8 16 4) (a : Token) (b : Fin 96) : ℝ :=
  crossEntropy (CapriNorm.logits w a (divisionDenominator b))
    (division97Label a (divisionDenominator b))

/-- The log of a native class probability is the negative row loss. -/
private theorem neg_log_softmaxValue {A : Type*} [Fintype A] (z : A → ℝ) (q : A) :
    -Real.log (softmaxValue z q) = crossEntropy z q := by
  rw [softmaxValue, Real.log_div (Real.exp_ne_zero _) (sum_exp_pos z q).ne',
    Real.log_exp, crossEntropy, neg_sub]

/-- The probe error on an observed or hidden division row is at most twice
its ordinary cross-entropy. The unit-disk argument covers label zero. -/
theorem divisionFeature_error_le_rowLoss (χ : MulChar (ZMod 97) ℂ)
    (w : Weights 8 16 4) (a : Token) (b : Fin 96) :
    ‖divisionFeature χ w a b - divisionTargetFeature χ a b‖ ≤ 2 * divisionRowLoss w a b := by
  let z := CapriNorm.logits w a (divisionDenominator b)
  let y := division97Label a (divisionDenominator b)
  let p := softmaxValue z
  let code (q : Token) := χ (q.val : ZMod 97)
  have hden := sum_exp_pos z y
  have hp (q : Token) : 0 < p q := div_pos (Real.exp_pos _) hden
  have hsum : ∑ q, p q = 1 := by
    simp only [p, softmaxValue, ← Finset.sum_div, div_self hden.ne']
  have hcode (q : Token) : ‖code q‖ ≤ 1 := DirichletCharacter.norm_le_one χ _
  have hphase : divisionFeature χ w a b = phaseExpectation code p := by
    simp only [divisionFeature, phaseExpectation, Complex.real_smul, code, p, z]
  have he := phaseError_le_wrongMass p code y (fun q => (hp q).le) hsum hcode
  rw [hphase]
  refine he.trans ?_
  change 2 * (1 - p y) ≤ 2 * crossEntropy z y
  linarith only [Real.log_le_sub_one_of_pos (hp y), neg_log_softmaxValue z y]

/-- Summing the row estimates bounds #259's squared code loss by four
times the sum of squared row losses on the training mask. -/
theorem divisionFeature_sqError_le_loss (observed : Finset (Token × Fin 96))
    (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) :
    (∑ cell ∈ observed,
      ‖divisionFeature χ w cell.1 cell.2 - divisionTargetFeature χ cell.1 cell.2‖ ^ 2) ≤
      4 * ∑ cell ∈ observed, divisionRowLoss w cell.1 cell.2 ^ 2 := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun cell _ => ?_
  calc
    _ ≤ (2 * divisionRowLoss w cell.1 cell.2) ^ 2 :=
      pow_le_pow_left₀ (norm_nonneg _) (divisionFeature_error_le_rowLoss χ w cell.1 cell.2) 2
    _ = _ := by ring

/-- The exponential of the row loss minus one bounds each competing logit
exponential after subtracting the correct logit. -/
theorem exp_competitor_le_of_divisionRowLoss (w : Weights 8 16 4) (a q : Token)
    (b : Fin 96) (hq : q ≠ division97Label a (divisionDenominator b)) :
    Real.exp (CapriNorm.logits w a (divisionDenominator b) q -
      CapriNorm.logits w a (divisionDenominator b) (division97Label a (divisionDenominator b))) ≤
      Real.exp (divisionRowLoss w a b) - 1 := by
  let z := CapriNorm.logits w a (divisionDenominator b)
  let y := division97Label a (divisionDenominator b)
  have hpair : Real.exp (z q) + Real.exp (z y) ≤ ∑ j, Real.exp (z j) := by
    classical
    have hqy : q ≠ y := hq
    simpa only [Finset.sum_pair hqy] using
      (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ ({q, y} : Finset Token))
        (f := fun j => Real.exp (z j)) (fun j _ _ => (Real.exp_pos (z j)).le))
  have hexp : Real.exp (divisionRowLoss w a b) = (∑ j, Real.exp (z j)) / Real.exp (z y) := by
    change Real.exp (Real.log (∑ j, Real.exp (z j)) - z y) = _
    rw [Real.exp_sub, Real.exp_log (sum_exp_pos z y)]
  change Real.exp (z q - z y) ≤ Real.exp (divisionRowLoss w a b) - 1
  have h := div_le_div_of_nonneg_right hpair (Real.exp_pos (z y)).le
  rw [add_div, div_self (Real.exp_ne_zero _)] at h
  rw [Real.exp_sub, hexp]
  linarith

example := divisionFeature_sqError_le_loss (∅ : Finset (Token × Fin 96)) 1 0

example :=
  exp_competitor_le_of_divisionRowLoss (0 : Weights 8 16 4) 0 1 0 (by
    have hlabel : division97Label 0 (divisionDenominator 0) = 0 := by
      let : Fact (Nat.Prime 97) := ⟨by decide⟩
      change (((0 : ZMod 97) / 1 : ZMod 97) : Fin 97) = 0
      rw [zero_div]
    rw [hlabel]
    decide)

/-- A uniform held-out loss cap below `log 2` supplies a positive
margin for every held-out logit contrast of the native model. -/
theorem division_heldoutMargin_of_loss_cap (observed : Finset (Token × Fin 96))
    (w : Weights 8 16 4) {cap : ℝ} (hcap : 0 < cap) (hsmall : cap < Real.log 2)
    (hloss : ∀ cell ∉ observed, divisionRowLoss w cell.1 cell.2 ≤ cap) :
    ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin := by
  have hp : 0 < Real.exp cap - 1 := sub_pos.mpr (Real.one_lt_exp_iff.mpr hcap)
  have hu : Real.exp cap - 1 < 1 := by
    have h := Real.exp_lt_exp.mpr hsmall
    rw [Real.exp_log (by norm_num : (0 : ℝ) < 2)] at h
    linarith
  refine ⟨-Real.log (Real.exp cap - 1), neg_pos.mpr (Real.log_neg hp hu), ?_⟩
  intro cell hc
  dsimp only
  intro q hq
  have h := (exp_competitor_le_of_divisionRowLoss w cell.1 q cell.2 hq).trans
    (sub_le_sub_right (Real.exp_le_exp.mpr (hloss cell hc)) 1)
  have hlog := Real.log_le_log (Real.exp_pos _) h
  rw [Real.log_exp] at hlog
  linarith

example (w : Weights 8 16 4) :
    ∃ margin > 0, HasDivisionHeldoutMarginOn Finset.univ w margin := by
  have hlog : 0 < Real.log 2 := Real.log_pos (by norm_num)
  apply division_heldoutMargin_of_loss_cap Finset.univ w (cap := Real.log 2 / 2)
    (by linarith) (by linarith)
  intro cell hc
  simp only [Finset.mem_univ, not_true_eq_false] at hc

/-- A nuclear minimum on its own observations gives a reference for a
perturbed feature table. Two nuclear norms of the residual control its
excess, one on the full table and one on the observed entries. Source:
the completion comparison in Theorem G and the native division criteria. -/
theorem nuclearGap_le_of_reference {m n : Type*} [Fintype m] [Fintype n] [DecidableEq n]
    (observed : Set (m × n)) (K X Y : Matrix m n ℂ)
    (hmin : ∀ Z : Matrix m n ℂ, (∀ cell ∈ observed, Z cell.1 cell.2 = K cell.1 cell.2) →
      nuclearNorm K ≤ nuclearNorm Z)
    (hY : ∀ cell ∈ observed, Y cell.1 cell.2 = X cell.1 cell.2) :
    nuclearNorm X ≤ nuclearNorm Y + (nuclearNorm (X - K) + nuclearNorm (mask observed (K - X))) := by
  let correction := mask observed (K - X)
  have hfit (cell : m × n) (hcell : cell ∈ observed) :
      (Y + correction) cell.1 cell.2 = K cell.1 cell.2 := by
    classical
    change Y cell.1 cell.2 + (if cell ∈ observed then (K - X) cell.1 cell.2 else 0) =
      K cell.1 cell.2
    rw [hY cell hcell, ite_eq_left hcell, Matrix.sub_apply]
    ring
  have hreference := hmin (Y + correction) hfit
  have hYcorrection := nuclearNorm_add_le Y correction
  have hX := nuclearNorm_add_le K (X - K)
  rw [add_sub_cancel] at hX
  change nuclearNorm X ≤ nuclearNorm Y + (nuclearNorm (X - K) + nuclearNorm correction)
  linarith

example (X Y : Matrix (Fin 1) (Fin 1) ℂ) (hY : Y = X) :=
  nuclearGap_le_of_reference Set.univ X X Y
    (fun Z hz => by
      have hZX : Z = X := by ext i j; exact hz (i, j) (Set.mem_univ _)
      rw [hZX])
    (fun _ _ => by rw [hY])

end Transformer.Rotate90.CapriMicro
