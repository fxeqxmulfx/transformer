module

public import Transformer.Rotate90.CapriNanoVersionTwo.CompletionEntry

/-!
# Certifying strict predictions through probability completion

Source: `experiments/capri_nano/probability_completion.md`, Equation (1)
and the factor formulation. The input to the theorem is a bound on the
energy of a real factorization of the correct-class probabilities.
A spectral bound on the centered mask and partner means then suffice.
On a normalized probability vector each competitor is at most the
total wrong mass. Accordingly the conclusion compares the correct
mass with every number bounded above by that wrong mass. This also
allows the use of rational distributions rounded by the checker.
The example with three tokens leaves all three diagonal entries unobserved.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

variable {Token Feature : Type*} [Fintype Token] [Nonempty Token] [Fintype Feature]

/-- Probability completion, Equation (1) of the experiment note.
When the uniform right side lies below one half, every correct class
strictly beats every rival. Each partner distribution may be supported
on the corresponding training pairs alone. -/
theorem strictFromCompletion (mask centered wrong : Token → Token → ℝ)
    (left right : Feature → Token → ℝ)
    {shift mixing budget bound maximumLeft maximumRight : ℝ}
    (positive : 0 ≤ shift) (gap : mixing < Fintype.card Token * shift)
    (total : ∑ row, ∑ column, centered row column = 0)
    (lower : ∀ row column, centered row column + shift ≤ mask row column)
    (nonnegative : ∀ row column, 0 ≤ wrong row column)
    (representation : ∀ row column, 1 - wrong row column = factorMatrix left right row column)
    (cost : ∑ feature, factorEnergy (left feature) (right feature) ≤ budget)
    (spectral : ∀ firstFactor secondFactor, factorPairing centered firstFactor secondFactor ≤
      mixing * factorEnergy (centeredFactor firstFactor) (centeredFactor secondFactor))
    (leftMeans : ∀ first, ∃ columns : Token → ℝ,
      (∀ column, 0 ≤ columns column) ∧ (∑ column, columns column) = 1 ∧
      1 + ∑ column, columns column ^ 2 ≤ bound ∧
      ∑ column, columns column * wrong first column ≤ maximumLeft)
    (rightMeans : ∀ second, ∃ rows : Token → ℝ,
      (∀ row, 0 ≤ rows row) ∧ (∑ row, rows row) = 1 ∧
      1 + ∑ row, rows row ^ 2 ≤ bound ∧
      ∑ row, rows row * wrong row second ≤ maximumRight)
    (threshold : maximumLeft + maximumRight + bound *
      ((Fintype.card Token * shift * (budget - Fintype.card Token) + maskPairing mask wrong) /
      (Fintype.card Token * shift - mixing)) < 1 / 2) :
    ∀ first second rival, rival ≤ wrong first second → rival < 1 - wrong first second := by
  intro first second rival controlled
  obtain ⟨columns, columnSign, columnUnit, columnBudget, leftMean⟩ := leftMeans first
  obtain ⟨rows, rowSign, rowUnit, rowBudget, rightMean⟩ := rightMeans second
  have entry := completionEntry first second rows columns mask centered wrong left right positive
    gap total lower nonnegative representation cost spectral rowSign columnSign rowUnit columnUnit
    rowBudget columnBudget
  linarith only [entry, leftMean, rightMean, threshold, controlled]

/-! ## Three tokens with all diagonal pairs missing

Use one real outer product with factors 0.99, 0.98, 0.97 on both sides.
The mask is one off the diagonal and zero on the diagonal. Its centered
part is minus the projection onto vectors of sum zero.

Each of the six observed pairs contributes at most 0.06 wrong mass.
The sum of these six contributions is
`2 * (0.0298 + 0.0397 + 0.0494) = 0.2378`.
The factor energy is `0.9801 + 0.9604 + 0.9409 = 2.8814`.
With mask shift two thirds and mixing one, the interaction bound is
`(2 * (2.8814 - 3) + 0.2378) / (2 - 1) = 0.0006`.
Finally each partner distribution has squared norm one half,
so the resulting entry bound is `0.06 + 0.06 + 1.5 * 0.0006 = 0.1209`.
The last example checks the full implication including the threshold.
-/

private noncomputable def observedPair (row column : Fin 3) : ℝ :=
  if row = column then 0 else 1

private noncomputable def threeCentered (row column : Fin 3) : ℝ :=
  observedPair row column - 2 / 3

private noncomputable def confidenceFactor (token : Fin 3) : ℝ :=
  (99 - (token.val : ℝ)) / 100

private noncomputable def exampleError (row column : Fin 3) : ℝ :=
  1 - confidenceFactor row * confidenceFactor column

/-- The centered three-token mask is a contraction. The product with
two vectors is minus their inner product after centering. -/
private theorem exampleSpectrum (left right : Fin 3 → ℝ) :
    factorPairing threeCentered left right ≤
      1 * factorEnergy (centeredFactor left) (centeredFactor right) := by
  have identity : factorPairing threeCentered left right =
      -∑ token, centeredFactor left token * centeredFactor right token := by
    norm_num [factorPairing, Fin.sum_univ_three, threeCentered, observedPair, centeredFactor,
      factorMean]
    ring
  rw [identity, one_mul]
  have squares := Finset.sum_nonneg (s := Finset.univ) (fun token _ =>
    sq_nonneg (centeredFactor left token + centeredFactor right token))
  unfold factorEnergy
  simp only [Fin.sum_univ_three, add_sq] at squares ⊢
  linarith only [squares]

example := exampleSpectrum confidenceFactor confidenceFactor

/-- Only the six off-diagonal pairs are used in the averages of
the three-token example. Each partner receives weight one half. -/
private theorem examplePartners (first : Fin 3) :
    ∃ columns : Fin 3 → ℝ, (∀ column, 0 ≤ columns column) ∧
      (∑ column, columns column) = 1 ∧ 1 + ∑ column, columns column ^ 2 ≤ 3 / 2 ∧
      ∑ column, columns column * exampleError first column ≤ 6 / 100 := by
  refine ⟨fun column => observedPair first column / 2, ?_, ?_⟩
  · intro column
    dsimp only [observedPair]
    split <;> norm_num
  · fin_cases first <;> norm_num [Fin.sum_univ_three, observedPair, exampleError, confidenceFactor]

example := examplePartners 0

/-- The six observed probabilities and a factor cost of 2.8814 certify
all nine predictions by the strict completion bound. -/
example : ∀ first second rival, rival ≤ exampleError first second →
    rival < 1 - exampleError first second := by
  apply strictFromCompletion observedPair threeCentered exampleError
    (fun _ : Fin 1 => confidenceFactor) (fun _ => confidenceFactor)
    (shift := 2 / 3) (mixing := 1) (budget := 28814 / 10000) (bound := 3 / 2)
    (maximumLeft := 6 / 100) (maximumRight := 6 / 100)
  · norm_num
  · norm_num
  · norm_num [Fin.sum_univ_three, threeCentered, observedPair]
  · intro row column
    unfold threeCentered
    linarith
  · intro row column
    fin_cases row <;> fin_cases column <;> norm_num [exampleError, confidenceFactor]
  · intro row column
    simp [exampleError, factorMatrix]
  · norm_num [Fin.sum_univ_three, factorEnergy, confidenceFactor]
  · exact exampleSpectrum
  · exact examplePartners
  · intro second
    have symmetric (row : Fin 3) : exampleError row second = exampleError second row := by
      unfold exampleError
      rw [mul_comm]
    simp_rw [symmetric]
    exact examplePartners second
  · norm_num [Fin.sum_univ_three, maskPairing, observedPair, exampleError, confidenceFactor]

end Transformer.Rotate90.CapriNanoVersionTwo
