module

public import Transformer.Rotate90.CapriMicro.DivisionLossBounds
public import Transformer.Rotate90.CapriMicro.DivisionAdamWTrajectory

/-!
# Finite-window bounds for division cross-entropy

Source: the ordinary cross-entropy in `review/flat_spectrum.md`,
*Minibatch AdamW on the same split*, and its code-error estimate.
The loss difference between two actual states is the logarithm of
a softmax-weighted sum of relative logit changes. Applying
`log x ≤ x − 1` and summing gives a sufficient bound for the squared
training code error at the end of any window, including a window
of the native AdamW run with changes in ReLU activation.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Landscape.Neural (crossEntropy crossEntropy_nonneg sum_exp_pos)
open CapriMini (softmaxValue softmaxValue_shift)

/-- Weight the exponential of each change in score against the correct
class by its softmax probability at the old weights. -/
noncomputable def divisionLossChangeFactor (before after : Weights 8 16 4)
    (a : Token) (b : Fin 96) : ℝ :=
  let z := CapriNorm.logits before a (divisionDenominator b)
  let z' := CapriNorm.logits after a (divisionDenominator b)
  let y := division97Label a (divisionDenominator b)
  ∑ q, softmaxValue z q * Real.exp ((z' q - z' y) - (z q - z y))

private theorem sum_relative_exp_pos (z : Token → ℝ) (y : Token) :
    0 < ∑ q, Real.exp (z q - z y) :=
  sum_exp_pos (fun q => z q - z y) y

private theorem loss_eq_log_relative_exp (z : Token → ℝ) (y : Token) :
    crossEntropy z y = Real.log (∑ q, Real.exp (z q - z y)) := by
  simp only [crossEntropy, Real.exp_sub, ← Finset.sum_div,
    Real.log_div (sum_exp_pos z y).ne' (Real.exp_ne_zero _), Real.log_exp]

private theorem lossChangeFactor_eq_ratio (before after : Weights 8 16 4)
    (a : Token) (b : Fin 96) :
    let z := CapriNorm.logits before a (divisionDenominator b)
    let z' := CapriNorm.logits after a (divisionDenominator b)
    let y := division97Label a (divisionDenominator b)
    divisionLossChangeFactor before after a b =
      (∑ q, Real.exp (z' q - z' y)) / (∑ q, Real.exp (z q - z y)) := by
  dsimp only [divisionLossChangeFactor]
  let z := CapriNorm.logits before a (divisionDenominator b)
  let z' := CapriNorm.logits after a (divisionDenominator b)
  let y := division97Label a (divisionDenominator b)
  change (∑ q, softmaxValue z q * Real.exp ((z' q - z' y) - (z q - z y))) =
    (∑ q, Real.exp (z' q - z' y)) / (∑ q, Real.exp (z q - z y))
  rw [Finset.sum_div]
  apply Finset.sum_congr rfl
  intro q hq
  rw [← congrFun (softmaxValue_shift z (z y)) q]
  rw [softmaxValue, div_mul_eq_mul_div, ← Real.exp_add]
  rw [show z q - z y + ((z' q - z' y) - (z q - z y)) = z' q - z' y by ring]

/-- Exact cross-entropy change from the two sets of native logits.
This identity uses the outputs of the two forward passes and holds
across changes in the active ReLUs. -/
theorem divisionRowLoss_sub_eq_log_changeFactor (before after : Weights 8 16 4)
    (a : Token) (b : Fin 96) :
    divisionRowLoss after a b - divisionRowLoss before a b =
      Real.log (divisionLossChangeFactor before after a b) := by
  unfold divisionRowLoss
  rw [loss_eq_log_relative_exp, loss_eq_log_relative_exp, lossChangeFactor_eq_ratio]
  rw [Real.log_div (sum_relative_exp_pos _ _).ne' (sum_relative_exp_pos _ _).ne']

private theorem lossChangeFactor_pos (before after : Weights 8 16 4)
    (a : Token) (b : Fin 96) : 0 < divisionLossChangeFactor before after a b := by
  rw [lossChangeFactor_eq_ratio]
  exact div_pos (sum_relative_exp_pos _ _) (sum_relative_exp_pos _ _)

example (w : Weights 8 16 4) (a : Token) (b : Fin 96) :
    divisionLossChangeFactor w w a b = 1 := by
  rw [lossChangeFactor_eq_ratio, div_self (sum_relative_exp_pos _ _).ne']

/-- The probability-weighted exponential change minus one bounds the
increase in loss. A negative value gives a certified decrease. -/
theorem divisionRowLoss_sub_le_changeFactor_sub_one (before after : Weights 8 16 4)
    (a : Token) (b : Fin 96) :
    divisionRowLoss after a b - divisionRowLoss before a b ≤
      divisionLossChangeFactor before after a b - 1 := by
  rw [divisionRowLoss_sub_eq_log_changeFactor]
  exact Real.log_le_sub_one_of_pos (lossChangeFactor_pos before after a b)

/-- Use the same bound to control the squared losses required by the
training code-error estimate. Each loss is nonnegative. -/
theorem divisionRowLoss_sq_le_of_changeFactor (before after : Weights 8 16 4)
    (a : Token) (b : Fin 96) :
    let L := divisionRowLoss before a b
    let changeBound := divisionLossChangeFactor before after a b - 1
    divisionRowLoss after a b ^ 2 ≤ L ^ 2 + (2 * L * changeBound + changeBound ^ 2) := by
  dsimp only
  have h := divisionRowLoss_sub_le_changeFactor_sub_one before after a b
  have hle : divisionRowLoss after a b ≤
      divisionRowLoss before a b + (divisionLossChangeFactor before after a b - 1) := by linarith
  have hn : 0 ≤ divisionRowLoss after a b := crossEntropy_nonneg _ _
  have hs := pow_le_pow_left₀ hn hle 2
  nlinarith only [hs]

/-- Sum the squared-loss increments across the observed mask and a
finite window of actual weights. The estimate starts at the earlier
state and uses the intervening relative changes on the same rows. -/
theorem division_sqLoss_window_le (observed : Finset (Token × Fin 96))
    (weights : ℕ → Weights 8 16 4) (start count : ℕ) :
    (∑ cell ∈ observed, divisionRowLoss (weights (start + count)) cell.1 cell.2 ^ 2) ≤
      (∑ cell ∈ observed, divisionRowLoss (weights start) cell.1 cell.2 ^ 2) +
      ∑ j ∈ Finset.range count, ∑ cell ∈ observed,
        let L := divisionRowLoss (weights (start + j)) cell.1 cell.2
        let D := divisionLossChangeFactor (weights (start + j)) (weights (start + j + 1))
          cell.1 cell.2 - 1
        2 * L * D + D ^ 2 := by
  induction count with
  | zero => simp
  | succ count ih =>
    rw [← Nat.add_assoc, Finset.sum_range_succ]
    have hstep := Finset.sum_le_sum (s := observed) (fun cell _ =>
      divisionRowLoss_sq_le_of_changeFactor (weights (start + count)) (weights (start + count + 1))
        cell.1 cell.2)
    rw [Finset.sum_add_distrib] at hstep
    dsimp only at ih ⊢
    linarith only [hstep, ih]

/-- An upper estimate of the squared-loss sum at the start and of its
accumulated increments gives an upper estimate of the terminal
multiplicative-character code error on the training mask. -/
theorem division_codeError_sq_le_of_loss_window (observed : Finset (Token × Fin 96))
    (χ : MulChar (ZMod 97) ℂ) (weights : ℕ → Weights 8 16 4) (start count : ℕ) :
    (∑ cell ∈ observed,
      ‖divisionFeature χ (weights (start + count)) cell.1 cell.2 -
        divisionTargetFeature χ cell.1 cell.2‖ ^ 2) ≤
      4 * ((∑ cell ∈ observed, divisionRowLoss (weights start) cell.1 cell.2 ^ 2) +
        ∑ j ∈ Finset.range count, ∑ cell ∈ observed,
          let L := divisionRowLoss (weights (start + j)) cell.1 cell.2
          let D := divisionLossChangeFactor (weights (start + j)) (weights (start + j + 1))
            cell.1 cell.2 - 1
          2 * L * D + D ^ 2) :=
  (divisionFeature_sqError_le_loss observed χ _).trans
    (mul_le_mul_of_nonneg_left (division_sqLoss_window_le observed weights start count) (by norm_num))

/-- Specialize the finite-window estimate to the exact seed-17 trajectory
from the first reported perfect epoch to the 2,000-update endpoint.
The observed mask is that of the realized terminal state. -/
theorem divisionAdamW_codeError_after_epoch152_le (χ : MulChar (ZMod 97) ℂ) :
    ∃ state : ℕ → DivisionAdamWState,
      (∀ t ≤ 2000, divisionAdamWRun t = some (state t)) ∧
      let observed := divisionObserved (state 2000).table
      let w (t : ℕ) := (state t).weights
      (∑ cell ∈ observed,
        ‖divisionFeature χ (w 2000) cell.1 cell.2 -
          divisionTargetFeature χ cell.1 cell.2‖ ^ 2) ≤
        4 * ((∑ cell ∈ observed, divisionRowLoss (w 1520) cell.1 cell.2 ^ 2) +
          ∑ j ∈ Finset.range 480, ∑ cell ∈ observed,
            let L := divisionRowLoss (w (1520 + j)) cell.1 cell.2
            let D := divisionLossChangeFactor (w (1520 + j)) (w (1520 + j + 1))
              cell.1 cell.2 - 1
            2 * L * D + D ^ 2) := by
  obtain ⟨state, hs⟩ := divisionAdamW_prefix_total
  exact ⟨state, hs, division_codeError_sq_le_of_loss_window
    (divisionObserved (state 2000).table) χ (fun t => (state t).weights) 1520 480⟩

end Transformer.Rotate90.CapriMicro
