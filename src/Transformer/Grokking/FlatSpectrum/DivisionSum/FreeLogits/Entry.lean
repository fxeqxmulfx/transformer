module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.LimitRow
public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.SameCodes

/-!
# The second-order form in the direction of one question and one candidate

Source: `review/flat_spectrum.md`, item WD10, for the direction `(a zᵀ, b zᵀ)` of a unit vector `z` that
the codes send to zero; items WD17 and WD20 for the penalty. The statements are not there.

The code of one pair moves by `pairStep · z`, and the row of one candidate for one summand by
`answerStep · z`. This changes one logit of one question by `pairStep · answerStep`, for which the
loss pays the residual of that logit. The other changes are small: the moved code meets what the rows
of the readout send to `z`, which is at most `energy / ε` at a limit.

`residual_sq_le` is the result for the best two steps. The loss there is the sum over the seen
questions. At a second-order limit of AdamW the square of each residual is at most
`(summands · (energy / ε)² + cost) · cost` with
`cost = 4 ε decay (1 + decay energy / ε)² + margin`. For a fixed `ε` this goes to `0` with the decay.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits

open Transformer.Grokking.Protocol.AdamConvergence

variable {pair summand candidate width : Type*} [Fintype pair] [Fintype summand] [Fintype candidate]
  [Fintype width] [DecidableEq pair] [DecidableEq summand] [DecidableEq candidate]
  {seen : Finset (pair × summand)} {label : pair × summand → candidate}
  {weights : RowPlace pair summand candidate width → ℝ} {eps decay margin energy : ℝ}

/-- The code of one pair and the row of one candidate move along one vector. -/
def entryDirection (row : pair) (answer : summand × candidate) (pairStep answerStep : ℝ)
    (vector : width → ℝ) : RowPlace pair summand candidate width → ℝ :=
  rowDirection (.inl row) (fun unit => pairStep * vector unit) +
    rowDirection (.inr answer) fun unit => answerStep * vector unit

/-- A sum against the squares of the direction. -/
lemma sum_mul_entryDirection_sq (value : RowPlace pair summand candidate width → ℝ) (row : pair)
    (answer : summand × candidate) (pairStep answerStep : ℝ) (vector : width → ℝ) :
    ∑ place, value place * entryDirection row answer pairStep answerStep vector place ^ 2 =
      pairStep ^ 2 * ∑ unit, value (.inl row, unit) * vector unit ^ 2 +
        answerStep ^ 2 * ∑ unit, value (.inr answer, unit) * vector unit ^ 2 := by
  have square (place : RowPlace pair summand candidate width) :
      entryDirection row answer pairStep answerStep vector place ^ 2 =
        rowDirection (.inl row) (fun unit => pairStep ^ 2 * vector unit ^ 2) place +
          rowDirection (.inr answer) (fun unit => answerStep ^ 2 * vector unit ^ 2) place := by
    rcases place with ⟨other | other, unit⟩ <;> simp only [entryDirection, Pi.add_apply,
      rowDirection, reduceCtorEq, ite_false, add_zero, zero_add] <;> split_ifs <;> ring
  simp only [square, mul_add, Finset.sum_add_distrib, sum_mul_rowDirection, Finset.mul_sum]
  congr 1 <;> exact Finset.sum_congr rfl fun unit _ => by ring

omit [Fintype pair] [Fintype summand] [Fintype candidate] in
/-- The direction changes one logit to the second order. -/
lemma bilinearLogit_entryDirection {vector : width → ℝ} (length : ∑ unit, vector unit ^ 2 = 1)
    (row : pair) (answer : summand × candidate) (pairStep answerStep : ℝ) (question : pair × summand)
    (option : candidate) :
    bilinearLogit (entryDirection row answer pairStep answerStep vector) question option =
      if question.1 = row ∧ (question.2, option) = answer then pairStep * answerStep else 0 := by
  have each (unit : width) : entryDirection row answer pairStep answerStep vector
      (.inl question.1, unit) * entryDirection row answer pairStep answerStep vector
        (.inr (question.2, option), unit) = (if question.1 = row ∧ (question.2, option) = answer then
          pairStep * answerStep else 0) * vector unit ^ 2 := by
    simp only [entryDirection, Pi.add_apply, rowDirection, reduceCtorEq, ite_false, add_zero,
      zero_add, Sum.inl.injEq, Sum.inr.injEq, ite_and]
    split_ifs <;> ring
  simp only [bilinearLogit, each]
  rw [← Finset.mul_sum, length, mul_one]

omit [Fintype pair] [Fintype summand] [Fintype candidate] in
/-- The first change of the logits: the rows of the candidates that the moved code meets. -/
lemma firstChange_entryDirection {vector : width → ℝ}
    (kernel : ∀ row, ∑ unit, weights (.inl row, unit) * vector unit = 0) (row : pair)
    (answer : summand × candidate) (pairStep answerStep : ℝ) (question : pair × summand)
    (option : candidate) :
    firstChange weights (entryDirection row answer pairStep answerStep vector) question option =
      if question.1 = row then
        pairStep * ∑ unit, weights (.inr (question.2, option), unit) * vector unit else 0 := by
  have split : firstChange weights (entryDirection row answer pairStep answerStep vector) question
      option = firstChange weights (rowDirection (.inl row) fun unit => pairStep * vector unit)
        question option + firstChange weights (rowDirection (.inr answer)
          fun unit => answerStep * vector unit) question option := by
    simp only [firstChange, entryDirection, Pi.add_apply, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun unit _ => by ring
  have still : ∑ unit, weights (.inl question.1, unit) * (answerStep * vector unit) = 0 := by
    simp only [mul_left_comm _ answerStep]
    rw [← Finset.mul_sum, kernel, mul_zero]
  rw [split, firstChange_pair, firstChange_answer, still, ite_self, add_zero]
  refine ite_congr rfl (fun _ => ?_) fun _ => rfl
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun unit _ => by ring

/-- **At a second-order limit every residual is small.** Let the codes send a unit vector to zero,
and let `energy` be at least `log |candidates|` times the number of the pairs and times that of the
summands. Then the square of each residual of a seen question is at most the product on the right.

The loss is the sum over the seen questions: for the mean over `count` of them, `eps` is `count` times the
`ε` of AdamW.

Not promised: that the bound says something. A residual is never above `1` in size, and the bound is below
`1` only for a decay that is very small against `eps`. In the example of `Examples` it is about `1.27`. -/
theorem residual_sq_le (eps_pos : 0 < eps) (decay_pos : 0 < decay) (margin_nonneg : 0 ≤ margin)
    (limit : ∀ place, decay * weights place = -(lossField (bilinearLoss seen label) weights place /
      (|lossField (bilinearLoss seen label) weights place| + eps)))
    (curved : ∀ direction, -margin * ∑ place, direction place ^ 2 ≤
      penalizedCurvature (lossField (bilinearLoss seen label)) eps decay weights direction)
    {vector : width → ℝ} (length : ∑ unit, vector unit ^ 2 = 1)
    (kernel : ∀ row, ∑ unit, weights (.inl row, unit) * vector unit = 0)
    (pairs_le : Fintype.card pair * Real.log (Fintype.card candidate) ≤ energy)
    (summands_le : Fintype.card summand * Real.log (Fintype.card candidate) ≤ energy)
    {question : pair × summand} (member : question ∈ seen) (option : candidate) :
    residual label weights question option ^ 2 ≤
      (Fintype.card summand * (energy / eps) ^ 2 +
        (4 * (eps * decay) * (1 + decay * energy / eps) ^ 2 + margin)) *
          (4 * (eps * decay) * (1 + decay * energy / eps) ^ 2 + margin) := by
  set gradient := lossField (bilinearLoss seen label) weights with gradient_def
  set value := residual label weights question option with value_def
  set cost := 4 * (eps * decay) * (1 + decay * energy / eps) ^ 2 + margin with cost_def
  have energy_nonneg : 0 ≤ energy := le_trans (by positivity) pairs_le
  have cost_pos : 0 < cost := by
    have : 0 < 1 + decay * energy / eps := by positivity
    positivity
  have small (unit : width) : |vector unit| ≤ 1 := by
    rw [← sq_le_one_iff_abs_le_one, ← length]
    exact Finset.single_le_sum (f := fun unit => vector unit ^ 2) (fun _ _ => sq_nonneg _)
      (Finset.mem_univ unit)
  have answer_energy (other : summand × candidate) :
      -∑ unit, gradient (.inr other, unit) * weights (.inr other, unit) ≤ energy :=
    (answer_energy_le (fun other => by
      rw [← Finset.sum_neg_distrib]
      exact Finset.sum_nonneg fun unit _ => slope_mul_point_nonpos eps_pos decay_pos
        (fun unit => limit (.inr other, unit)) unit) other.1 other.2).trans pairs_le
  have pair_energy (row : pair) :
      -∑ unit, gradient (.inl row, unit) * weights (.inl row, unit) ≤ energy :=
    (pair_energy_le row).trans summands_le
  have sends (column : summand) (other : candidate) :
      |∑ unit, weights (.inr (column, other), unit) * vector unit| ≤ energy / eps :=
    abs_sum_point_mul_le eps_pos decay_pos (fun unit => limit (.inr (column, other), unit))
      (answer_energy (column, other)) small (by
        rw [gradient_def, sum_answerSlope_mul]
        simp [kernel])
  have form (pairStep answerStep : ℝ) : 0 ≤ 2 * (pairStep * answerStep * value) +
      pairStep ^ 2 * (Fintype.card summand * (energy / eps) ^ 2 + cost) + answerStep ^ 2 * cost := by
    have lower := curved (entryDirection question.1 (question.2, option) pairStep answerStep vector)
    have bend := sum_fderiv_bilinearLoss_le seen label weights
      (entryDirection question.1 (question.2, option) pairStep answerStep vector)
      (size := fun other => if other.1 = question.1 then |pairStep| * (energy / eps) else 0)
      fun other _ choice => by
        rw [firstChange_entryDirection kernel]
        split_ifs
        · rw [abs_mul]
          exact mul_le_mul_of_nonneg_left (sends _ _) (abs_nonneg _)
        · simp
    have loss : ∑ other ∈ seen, (∑ choice, residual label weights other choice * bilinearLogit
        (entryDirection question.1 (question.2, option) pairStep answerStep vector) other choice +
          (if other.1 = question.1 then |pairStep| * (energy / eps) else 0) ^ 2 / 2) ≤
        pairStep * answerStep * value +
          Fintype.card summand * (pairStep ^ 2 * (energy / eps) ^ 2 / 2) := by
      rw [Finset.sum_add_distrib]
      refine add_le_add (le_of_eq ?_) ?_
      · rw [Finset.sum_eq_single question (fun other _ different => ?_) (absurd member)]
        · simp [bilinearLogit_entryDirection length, value_def, mul_comm]
        · refine Finset.sum_eq_zero fun choice _ => ?_
          rw [bilinearLogit_entryDirection length, ite_eq_right, mul_zero]
          rintro ⟨first, second⟩
          exact different (Prod.ext first (Prod.mk.inj second).1)
      · refine (Finset.sum_le_univ_sum_of_nonneg fun other => by positivity).trans_eq ?_
        rw [Fintype.sum_prod_type, Finset.sum_eq_single question.1 (fun other _ different => by
          simp [different]) (by simp)]
        simp only [ite_true, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_pow, sq_abs]
    have unit_sum := sum_mul_entryDirection_sq (fun _ => 1) question.1 (question.2, option) pairStep
      answerStep vector
    simp only [one_mul, length, mul_one] at unit_sum
    rw [penalizedCurvature, sum_mul_entryDirection_sq, unit_sum] at lower
    have first := unit_cost_le eps_pos decay_pos (fun unit => limit (.inl question.1, unit))
      (pair_energy question.1) length
    have second := unit_cost_le eps_pos decay_pos
      (fun unit => limit (.inr (question.2, option), unit)) (answer_energy (question.2, option)) length
    have first' := mul_le_mul_of_nonneg_left first (sq_nonneg pairStep)
    have second' := mul_le_mul_of_nonneg_left second (sq_nonneg answerStep)
    have expand : pairStep ^ 2 * (Fintype.card summand * (energy / eps) ^ 2 + cost) +
        answerStep ^ 2 * cost = pairStep ^ 2 * (Fintype.card summand * (energy / eps) ^ 2) +
          pairStep ^ 2 * (4 * (eps * decay) * (1 + decay * energy / eps) ^ 2) +
            answerStep ^ 2 * (4 * (eps * decay) * (1 + decay * energy / eps) ^ 2) +
              margin * (pairStep ^ 2 + answerStep ^ 2) := by
      rw [cost_def]
      ring
    linarith
  have best := form cost (-value)
  have factored : 2 * (cost * -value * value) +
      cost ^ 2 * (Fintype.card summand * (energy / eps) ^ 2 + cost) + (-value) ^ 2 * cost =
        cost * ((Fintype.card summand * (energy / eps) ^ 2 + cost) * cost - value ^ 2) := by ring
  rw [factored] at best
  linarith [nonneg_of_mul_nonneg_right best cost_pos]

end Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits
