module

public import Transformer.Rotate90.CapriNanoVersionTwo.CompletionMask

/-!
# A uniform bound for individual probability errors

Source: `experiments/capri_nano/probability_completion.md`, "From centered
interactions to the worst row". Subtract a partner average in each operand.
The resulting double difference sees only the centered factors. Adding back
the two observed averages gives an upper bound since the wrong mass is
nonnegative, including at unobserved inputs.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Finset

variable {Token Feature : Type*} [Fintype Token] [Fintype Feature]

/-- The difference from an average commutes with finite sums. -/
theorem partnerDifferenceSum (token : Token) (partner : Token → ℝ) (values : Feature → Token → ℝ) :
    partnerDifference token partner (fun index => ∑ feature, values feature index) =
      ∑ feature, partnerDifference token partner (values feature) := by
  unfold partnerDifference
  rw [sum_sub_distrib]
  simp only [mul_sum]
  rw [sum_comm (s := univ (α := Feature)) (t := univ (α := Token))]

example := partnerDifferenceSum (0 : Fin 2) (fun _ => 1 / 2)
  (fun feature index => (feature : Fin 3).val + (index.val : ℝ))

/-- Apply the difference twice, once for each operand, to an arbitrary
matrix of probabilities or errors. -/
noncomputable def doubleDifference (first second : Token)
    (rows columns : Token → ℝ) (values : Token → Token → ℝ) : ℝ :=
  partnerDifference first rows (fun row => partnerDifference second columns (values row))

/-- The difference of a sum of outer products is the sum of the
products of their vector differences. -/
theorem doubleDifferenceFactors (first second : Token)
    (rows columns : Token → ℝ) (left right : Feature → Token → ℝ) :
    doubleDifference first second rows columns (factorMatrix left right) =
      ∑ feature, partnerDifference first rows (left feature) *
        partnerDifference second columns (right feature) := by
  have expand (row : Token) :
      partnerDifference second columns (factorMatrix left right row) =
        ∑ feature, left feature row * partnerDifference second columns (right feature) := by
    unfold factorMatrix
    rw [partnerDifferenceSum second columns
      (fun feature column => left feature row * right feature column)]
    apply sum_congr rfl
    intro feature _
    unfold partnerDifference
    rw [mul_sub, mul_sum]
    simp only [mul_left_comm (columns _) (left feature row)]
  unfold doubleDifference
  simp_rw [expand]
  rw [partnerDifferenceSum first rows
    (fun feature row => left feature row * partnerDifference second columns (right feature))]
  apply sum_congr rfl
  intro feature _
  simp only [partnerDifference, sub_mul, sum_mul, mul_assoc]

example := doubleDifferenceFactors (0 : Fin 2) 1 (fun _ => 1 / 2) (fun _ => 1 / 2)
  (fun _ : Fin 1 => fun index => index.val) (fun _ _ => 1)

/-- The double difference of correct mass bounds the wrong mass
after adding the two partner averages, as in the completion note. -/
theorem entryFromDifference (first second : Token)
    (rows columns : Token → ℝ) (wrong : Token → Token → ℝ)
    (nonnegative : ∀ row column, 0 ≤ wrong row column)
    (rowsSign : ∀ row, 0 ≤ rows row) (columnsSign : ∀ column, 0 ≤ columns column)
    (rowsUnit : ∑ row, rows row = 1) (columnsUnit : ∑ column, columns column = 1) :
    wrong first second ≤ (∑ column, columns column * wrong first column) +
      (∑ row, rows row * wrong row second) -
      doubleDifference first second rows columns (fun row column => 1 - wrong row column) := by
  have joint : 0 ≤ ∑ row, rows row * ∑ column, columns column * wrong row column :=
    sum_nonneg fun row _ => mul_nonneg (rowsSign row)
      (sum_nonneg fun column _ => mul_nonneg (columnsSign column) (nonnegative row column))
  simp only [doubleDifference, partnerDifference, mul_sub, mul_one, sum_sub_distrib,
    rowsUnit, columnsUnit]
  linarith only [joint]

example := entryFromDifference (0 : Fin 2) 1 (fun _ => 1 / 2) (fun _ => 1 / 2)
  (fun row column => if row = column then 0 else 1 / 4)
  (by intro row column; split <;> norm_num) (fun _ => by norm_num) (fun _ => by norm_num)
  (by norm_num [Fin.sum_univ_two]) (by norm_num [Fin.sum_univ_two])

/-- In the probability completion note the two partner distributions
are uniform on observed partners. The same bound works with arbitrary
distributions satisfying the given squared norm estimates. -/
theorem entryFromInteraction (first second : Token)
    (rows columns : Token → ℝ) (wrong : Token → Token → ℝ) (left right : Feature → Token → ℝ)
    (nonnegative : ∀ row column, 0 ≤ wrong row column)
    (representation : ∀ row column, 1 - wrong row column = factorMatrix left right row column)
    (rowsSign : ∀ row, 0 ≤ rows row) (columnsSign : ∀ column, 0 ≤ columns column)
    (rowsUnit : ∑ row, rows row = 1) (columnsUnit : ∑ column, columns column = 1)
    {bound : ℝ} (rowBudget : 1 + ∑ row, rows row ^ 2 ≤ bound)
    (columnBudget : 1 + ∑ column, columns column ^ 2 ≤ bound) :
    wrong first second ≤ (∑ column, columns column * wrong first column) +
      (∑ row, rows row * wrong row second) + bound *
        ∑ feature, factorEnergy (centeredFactor (left feature)) (centeredFactor (right feature)) := by
  have entry := entryFromDifference first second rows columns wrong nonnegative
    rowsSign columnsSign rowsUnit columnsUnit
  simp_rw [representation] at entry
  rw [doubleDifferenceFactors] at entry
  have combined := sum_le_sum (s := univ) (fun feature _ =>
    partnerDifferenceProduct first second rows columns (left feature) (right feature)
      (rowsSign first) (columnsSign second) rowsUnit columnsUnit rowBudget columnBudget)
  rw [sum_neg_distrib, ← mul_sum] at combined
  linarith only [entry, combined]

example := entryFromInteraction (0 : Fin 2) 1 (fun _ => 1 / 2) (fun _ => 1 / 2)
  (fun _ _ => 1 / 4) (fun _ : Fin 1 => fun _ => 1) (fun _ _ => 3 / 4)
  (fun _ _ => by norm_num) (fun _ _ => by norm_num [factorMatrix])
  (fun _ => by norm_num) (fun _ => by norm_num)
  (by norm_num [Fin.sum_univ_two]) (by norm_num [Fin.sum_univ_two])
  (bound := 3 / 2) (by norm_num [Fin.sum_univ_two]) (by norm_num [Fin.sum_univ_two])

/-- Entrywise probability completion, Equation (1) in the completion note,
in the real factor formulation. The two averages can use just the partners
observed in training. The interaction term needs only their squared norms. -/
theorem completionEntry [Nonempty Token] (first second : Token)
    (rows columns : Token → ℝ) (mask centered wrong : Token → Token → ℝ)
    (left right : Feature → Token → ℝ) {shift mixing budget bound : ℝ}
    (positive : 0 ≤ shift) (gap : mixing < Fintype.card Token * shift)
    (total : ∑ row, ∑ column, centered row column = 0)
    (lower : ∀ row column, centered row column + shift ≤ mask row column)
    (nonnegative : ∀ row column, 0 ≤ wrong row column)
    (representation : ∀ row column, 1 - wrong row column = factorMatrix left right row column)
    (cost : ∑ feature, factorEnergy (left feature) (right feature) ≤ budget)
    (spectral : ∀ firstFactor secondFactor, factorPairing centered firstFactor secondFactor ≤
      mixing * factorEnergy (centeredFactor firstFactor) (centeredFactor secondFactor))
    (rowsSign : ∀ row, 0 ≤ rows row) (columnsSign : ∀ column, 0 ≤ columns column)
    (rowsUnit : ∑ row, rows row = 1) (columnsUnit : ∑ column, columns column = 1)
    (rowBudget : 1 + ∑ row, rows row ^ 2 ≤ bound)
    (columnBudget : 1 + ∑ column, columns column ^ 2 ≤ bound) :
    wrong first second ≤ (∑ column, columns column * wrong first column) +
      (∑ row, rows row * wrong row second) + bound *
        ((Fintype.card Token * shift * (budget - Fintype.card Token) + maskPairing mask wrong) /
        (Fintype.card Token * shift - mixing)) := by
  have interaction := observedInteraction mask centered wrong left right positive total lower
    nonnegative representation cost spectral
  have divided := (le_div_iff₀ (sub_pos.mpr gap)).mpr
    (by rw [mul_comm]; exact interaction :
      (∑ feature, factorEnergy (centeredFactor (left feature)) (centeredFactor (right feature))) *
        (Fintype.card Token * shift - mixing) ≤
        Fintype.card Token * shift * (budget - Fintype.card Token) + maskPairing mask wrong)
  have sign : 0 ≤ bound := by
    linarith only [rowBudget, sum_nonneg (s := univ) (fun row _ => sq_nonneg (rows row))]
  exact le_trans (entryFromInteraction first second rows columns wrong left right
    nonnegative representation rowsSign columnsSign rowsUnit columnsUnit rowBudget columnBudget)
    (add_le_add_right (mul_le_mul_of_nonneg_left divided sign) _)

example := completionEntry (0 : Fin 2) 1 (fun _ => 1 / 2) (fun _ => 1 / 2)
  (fun _ _ => 1 / 2) (fun _ _ => 0) (fun _ _ => 1 / 4)
  (fun _ : Fin 1 => fun _ => 1) (fun _ _ => 3 / 4) (shift := 1 / 2)
  (mixing := 0) (budget := 25 / 16) (bound := 3 / 2)
  (by norm_num) (by norm_num) (by simp) (fun _ _ => by norm_num) (fun _ _ => by norm_num)
  (fun _ _ => by norm_num [factorMatrix]) (by norm_num [factorEnergy])
  (fun _ _ => by simp [factorPairing]) (fun _ => by norm_num) (fun _ => by norm_num)
  (by norm_num [Fin.sum_univ_two]) (by norm_num [Fin.sum_univ_two])
  (by norm_num [Fin.sum_univ_two]) (by norm_num [Fin.sum_univ_two])

end Transformer.Rotate90.CapriNanoVersionTwo
