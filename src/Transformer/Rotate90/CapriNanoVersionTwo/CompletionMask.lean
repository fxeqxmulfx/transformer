module

public import Transformer.Rotate90.CapriNanoVersionTwo.CompletionFactors
public import Mathlib.Tactic.FinCases

/-!
# Controlling the centered factors from observed probability errors

Source: `experiments/capri_nano/probability_completion.md`, "How does the
training mask enter?". The lower envelope for the training mask is its
centered part plus a uniform shift. The spectral estimate can be supplied
directly as a bilinear inequality. Its right side uses centered factors
because the centered matrix annihilates constants on either side.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Finset

variable {Token Feature : Type*} [Fintype Token] [Fintype Feature]

/-- Pair the training mask with the matrix of wrong probability masses. -/
noncomputable def maskPairing (mask values : Token → Token → ℝ) : ℝ :=
  ∑ row, ∑ column, mask row column * values row column

/-- Write the correct probability matrix as a finite sum of real outer products. -/
noncomputable def factorMatrix (left right : Feature → Token → ℝ) (row column : Token) : ℝ :=
  ∑ feature, left feature row * right feature column

/-- A mask with zero row and column sums sees only the centered
components, as used for the mixing estimate in the completion note. -/
theorem centeredMaskPairing (matrix : Token → Token → ℝ)
    (rowZero : ∀ row, ∑ column, matrix row column = 0)
    (columnZero : ∀ column, ∑ row, matrix row column = 0)
    (left right : Token → ℝ) :
    factorPairing matrix left right =
      factorPairing matrix (centeredFactor left) (centeredFactor right) := by
  have removeRight (first : Token → ℝ) :
      factorPairing matrix first (centeredFactor right) = factorPairing matrix first right := by
    unfold factorPairing
    apply sum_congr rfl
    intro row _
    simp only [centeredFactor, mul_sub, sum_sub_distrib, ← sum_mul, rowZero, zero_mul]
    ring
  rw [removeRight]
  unfold factorPairing
  rw [sum_comm, sum_comm (f := fun row column =>
    matrix row column * (centeredFactor left row * right column))]
  apply sum_congr rfl
  intro column _
  simp only [centeredFactor, sub_mul, mul_sub, sum_sub_distrib, ← sum_mul, columnZero, zero_mul]
  ring

example := centeredMaskPairing (fun row column : Fin 2 => if row = column then 1 else -1)
  (by intro row; fin_cases row <;> norm_num [Fin.sum_univ_two])
  (by intro column; fin_cases column <;> norm_num [Fin.sum_univ_two])
  (fun index => index.val) (fun _ => 2)

/-- The contribution of a uniform shift to the pairing with an outer
product in "How does the training mask enter?". -/
theorem shiftedFactorPairing (centered : Token → Token → ℝ) (shift : ℝ)
    (left right : Token → ℝ) :
    factorPairing (fun row column => centered row column + shift) left right =
      factorPairing centered left right +
        shift * ((∑ row, left row) * ∑ column, right column) := by
  simp only [factorPairing, add_mul, sum_add_distrib, ← mul_sum, ← sum_mul]

example := shiftedFactorPairing (fun _ _ : Fin 2 => 0) 1 (fun _ => 1) (fun _ => 2)

/-- The pairing with a sum of factors is the sum of their pairings. -/
theorem maskPairingFactors (mask : Token → Token → ℝ) (left right : Feature → Token → ℝ) :
    maskPairing mask (factorMatrix left right) =
      ∑ feature, factorPairing mask (left feature) (right feature) := by
  unfold maskPairing factorMatrix factorPairing
  simp only [mul_sum]
  rw [sum_comm (s := univ (α := Feature))]
  apply sum_congr rfl
  intro row _
  rw [sum_comm]

example := maskPairingFactors (fun _ _ : Fin 2 => 1)
  (fun _ : Fin 1 => fun _ => 1) (fun _ _ => 2)

/-- A centered mask of norm at most the mixing parameter cannot extract
more than the constant cost and a fraction of the centered energy. -/
theorem factorMaskBound [Nonempty Token] (centered : Token → Token → ℝ)
    {shift mixing : ℝ} (positive : 0 ≤ shift)
    (spectral : ∀ left right, factorPairing centered left right ≤
      mixing * factorEnergy (centeredFactor left) (centeredFactor right))
    (left right : Token → ℝ) :
    factorPairing (fun row column => centered row column + shift) left right +
      (Fintype.card Token * shift - mixing) *
        factorEnergy (centeredFactor left) (centeredFactor right) ≤
      Fintype.card Token * shift * factorEnergy left right := by
  rw [shiftedFactorPairing]
  linarith only [spectral left right,
    mul_le_mul_of_nonneg_left (centeredFactorEnergy left right) positive]

example := factorMaskBound (fun _ _ : Fin 2 => 0) (shift := 1 / 2) (mixing := 0)
  (by norm_num) (fun _ _ => by simp [factorPairing]) (fun index => index.val) (fun _ => 1)

/-- Replacing the training mask by a centered part plus a pointwise
lower shift is valid on the nonnegative wrong mass. -/
theorem maskLowerEnvelope (mask centered wrong : Token → Token → ℝ) {shift : ℝ}
    (total : ∑ row, ∑ column, centered row column = 0)
    (lower : ∀ row column, centered row column + shift ≤ mask row column)
    (nonnegative : ∀ row column, 0 ≤ wrong row column) :
    (Fintype.card Token : ℝ) ^ 2 * shift ≤ maskPairing mask wrong +
      maskPairing (fun row column => centered row column + shift)
        (fun row column => 1 - wrong row column) := by
  have estimate : maskPairing (fun row column => centered row column + shift) wrong ≤
      maskPairing mask wrong := by
    apply sum_le_sum
    intro row _
    apply sum_le_sum
    intro column _
    exact mul_le_mul_of_nonneg_right (lower row column) (nonnegative row column)
  simp only [maskPairing, mul_sub, mul_one, sum_sub_distrib, sum_add_distrib, sum_const,
    card_univ, nsmul_eq_mul, total] at estimate ⊢
  linarith only [estimate]

example := maskLowerEnvelope (fun _ _ : Fin 2 => 1) (fun _ _ => 0) (fun _ _ => 1 / 4)
  (shift := 1) (by simp) (fun _ _ => by norm_num) (fun _ _ => by norm_num)

/-- Centered interaction bound from the probability completion note.
Here the balance coefficient is the alphabet size times the shift.
The factor energy can be replaced by any upper bound on its sum. -/
theorem observedInteraction [Nonempty Token]
    (mask centered wrong : Token → Token → ℝ) (left right : Feature → Token → ℝ)
    {shift mixing budget : ℝ} (positive : 0 ≤ shift)
    (total : ∑ row, ∑ column, centered row column = 0)
    (lower : ∀ row column, centered row column + shift ≤ mask row column)
    (nonnegative : ∀ row column, 0 ≤ wrong row column)
    (representation : ∀ row column, 1 - wrong row column = factorMatrix left right row column)
    (cost : ∑ feature, factorEnergy (left feature) (right feature) ≤ budget)
    (spectral : ∀ first second, factorPairing centered first second ≤
      mixing * factorEnergy (centeredFactor first) (centeredFactor second)) :
    (Fintype.card Token * shift - mixing) *
      (∑ feature, factorEnergy (centeredFactor (left feature)) (centeredFactor (right feature))) ≤
      Fintype.card Token * shift * (budget - Fintype.card Token) + maskPairing mask wrong := by
  have estimate := maskLowerEnvelope mask centered wrong total lower nonnegative
  simp_rw [representation] at estimate
  rw [maskPairingFactors] at estimate
  have combined := sum_le_sum (s := univ) (fun feature _ =>
    factorMaskBound centered positive spectral (left feature) (right feature))
  rw [sum_add_distrib, ← mul_sum, ← mul_sum] at combined
  have size : 0 ≤ (Fintype.card Token : ℝ) := by positivity
  linarith only [combined, estimate, mul_le_mul_of_nonneg_left cost (mul_nonneg size positive)]

example := observedInteraction (fun _ _ : Fin 2 => 1 / 2) (fun _ _ => 0)
  (fun _ _ => 1 / 4) (fun _ : Fin 1 => fun _ => 1) (fun _ _ => 3 / 4)
  (shift := 1 / 2) (mixing := 0) (budget := 25 / 16)
  (by norm_num) (by simp) (fun _ _ => by norm_num) (fun _ _ => by norm_num)
  (fun _ _ => by norm_num [factorMatrix]) (by norm_num [factorEnergy])
  (fun _ _ => by simp [factorPairing])

end Transformer.Rotate90.CapriNanoVersionTwo
