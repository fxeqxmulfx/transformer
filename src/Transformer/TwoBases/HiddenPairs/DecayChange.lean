module

public import Transformer.TwoBases.HiddenPairs.DecayDisturbed

/-!
# What the units read and write, with errors on the seen pairs

Source: the argument for the ordinary weight decay on the layers of
`experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for product units, carried from the
least layer to layers near it.

`exists_change`: with balanced weights and `scale` times the trade of a hidden pair, **what the units read
and write is `|G|` times the identity plus a `change`**. The norm of the change is at most `√2 |G|` times the
root of the misfit of the seen pairs plus `‖scale‖` times the norm of the errors at the hidden pair. Its
trace is `scale` times the error of one candidate there, and errors of seen pairs. This holds for every
layer whatever.

`DecayNear` puts this into `VolumeNear`.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.Grokking.FlatSpectrum
open Transformer.TwoBases.SelfFound
open scoped Matrix.Norms.Frobenius

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {weight trade : G → G → ℝ} {spread reach : ℝ} {k : Type*} [Fintype k] {pair : G × G}

/-- The errors at the hidden pair, in the row of one answer. -/
noncomputable def hiddenErrors (pair : G × G) (left right out : k → G → ℂ) (row : G) : Matrix G G ℂ :=
  Matrix.of fun answer candidate =>
    if answer = row then error left right out pair.1 pair.2 candidate else 0

lemma frobeniusSq_hiddenErrors (pair : G × G) (left right out : k → G → ℂ) (row : G) :
    frobeniusSq (hiddenErrors pair left right out row) =
      ∑ candidate, ‖error left right out pair.1 pair.2 candidate‖ ^ 2 := by
  rw [frobeniusSq, sum_eq_single row (fun answer _ other => by simp [hiddenErrors, other]) (by simp)]
  simp [hiddenErrors]

/-- The weighted part: `|G|` at the right answer, and errors of seen pairs. -/
lemma sum_weight_scores (balanced : Balanced seen weight) (left right out : k → G → ℂ)
    (answer candidate : G) :
    ∑ x, (weight x (answer - x) : ℂ) * unitScores left right out x (answer - x) candidate =
      (((Fintype.card G : ℝ) : ℂ) • (1 : Matrix G G ℂ)) answer candidate +
        lineErrors weight (seenError seen left right out) 0 answer candidate := by
  have total : ∑ x, (weight x (answer - x) : ℂ) = ((Fintype.card G : ℝ) : ℂ) := by
    exact_mod_cast balanced.answer answer
  rw [Matrix.smul_apply, Matrix.one_apply, smul_eq_mul, ← total, sum_mul, lineErrors, Matrix.of_apply,
    ← sum_add_distrib]
  refine sum_congr rfl fun x _ => ?_
  rw [sub_zero, ← mul_add]
  by_cases mem : (x, answer - x) ∈ seen
  · congr 1
    simp only [seenError, mem, ite_true, error, add_sub_cancel, eq_comm (a := candidate)]
  · rw [balanced.hidden _ _ mem, Complex.ofReal_zero, zero_mul, zero_mul]

/-- The traded part: the errors at the hidden pair, and errors of seen pairs. -/
lemma sum_trade_scores (traded : Trade seen pair trade) (outside : pair ∉ seen)
    (left right out : k → G → ℂ) (shift answer candidate : G) :
    ∑ x, (trade x (answer - shift - x) : ℂ) *
        unitScores left right out x (answer - shift - x) candidate =
      lineErrors trade (seenError seen left right out) shift answer candidate +
        hiddenErrors pair left right out (pair.1 + pair.2 + shift) answer candidate := by
  have none : ∑ x, (trade x (answer - shift - x) : ℂ) *
      (if candidate = answer - shift then 1 else 0) = 0 := by
    rw [← sum_mul]
    have zero : ∑ x, (trade x (answer - shift - x) : ℂ) = 0 := by
      exact_mod_cast traded.answer (answer - shift)
    rw [zero, zero_mul]
  have one : hiddenErrors pair left right out (pair.1 + pair.2 + shift) answer candidate =
      ∑ x, if x = pair.1 then (if answer - shift - x = pair.2 then
        error left right out pair.1 pair.2 candidate else 0) else 0 := by
    rw [sum_ite_eq' univ pair.1, ite_eq_left (mem_univ _), hiddenErrors, Matrix.of_apply]
    refine if_congr ?_ rfl rfl
    rw [sub_eq_iff_eq_add, sub_eq_iff_eq_add]
    exact iff_of_eq (congrArg (answer = ·) (by abel))
  rw [one, lineErrors, Matrix.of_apply, ← sum_add_distrib]
  refine Eq.trans ?_ ((congrArg (· + _) none).trans (zero_add _))
  rw [← sum_add_distrib]
  refine sum_congr rfl fun x _ => ?_
  have split : unitScores left right out x (answer - shift - x) candidate =
      (if candidate = answer - shift then 1 else 0) +
        error left right out x (answer - shift - x) candidate := by
    rw [error, add_sub_cancel]
    ring
  rw [split]
  by_cases mem : (x, answer - shift - x) ∈ seen
  · have other : ¬ (x = pair.1 ∧ answer - shift - x = pair.2) := fun same =>
      outside ((Prod.ext same.1 same.2 : (x, answer - shift - x) = pair) ▸ mem)
    simp only [seenError, mem, ite_true, ← ite_and, other, ite_false]
    ring
  · by_cases same : (x, answer - shift - x) = pair
    · have first : x = pair.1 := congrArg Prod.fst same
      have second : answer - shift - x = pair.2 := congrArg Prod.snd same
      have silent : seenError seen left right out x (answer - shift - x) candidate = 0 := ite_eq_right mem
      rw [silent, first] at *
      rw [second, ite_eq_left rfl, ite_eq_left rfl, traded.one, Complex.ofReal_one]
      ring
    · have other : ¬ (x = pair.1 ∧ answer - shift - x = pair.2) := fun both =>
        same (Prod.ext both.1 both.2)
      rw [traded.hidden _ _ mem same]
      simp only [seenError, mem, ite_false, ← ite_and, other, Complex.ofReal_zero]
      ring

/-- **What the units read and write is near `|G|` times the identity**, for any layer: the change is made
of the errors of the seen pairs and of those at the hidden pair. -/
theorem exists_change (balanced : Balanced seen weight) (traded : Trade seen pair trade)
    (outside : pair ∉ seen) (spread_nonneg : 0 ≤ spread) (reach_nonneg : 0 ≤ reach) {scale : ℂ}
    (small : (spread + ‖scale‖ * reach) ^ 2 + 2 * (spread + ‖scale‖ * reach) ≤ 1)
    (steady : SteadyTogether spread reach weight trade) (left right out : k → G → ℂ) (shift : G) :
    ∃ change : Matrix G G ℂ,
      readTable (fun j => disturbedMeeting weight trade scale shift (left j) (right j)) out =
        ((Fintype.card G : ℝ) : ℂ) • 1 + change ∧
      √(frobeniusSq change) ≤ √2 * Fintype.card G * √(misfit seen left right out) +
        ‖scale‖ * √(∑ candidate, ‖error left right out pair.1 pair.2 candidate‖ ^ 2) ∧
      change.trace = scale * error left right out pair.1 pair.2 (pair.1 + pair.2 + shift) +
        seenPart seen weight trade scale left right out shift := by
  have norm_eq (table : Matrix G G ℂ) : √(frobeniusSq table) = ‖table‖ := by
    rw [frobeniusSq_eq_norm_sq, Real.sqrt_sq (norm_nonneg _)]
  set change : Matrix G G ℂ := lineErrors weight (seenError seen left right out) 0 +
    scale • (lineErrors trade (seenError seen left right out) shift +
      hiddenErrors pair left right out (pair.1 + pair.2 + shift)) with change_eq
  have table : readTable (fun j => disturbedMeeting weight trade scale shift (left j) (right j)) out =
      ((Fintype.card G : ℝ) : ℂ) • 1 + change := by
    ext answer candidate
    simp only [readTable, Matrix.of_apply, disturbedMeeting, add_mul, mul_assoc, sum_add_distrib,
      ← mul_sum]
    rw [sum_weightedMeeting_mul, sum_weightedMeeting_mul, sum_weight_scores balanced,
      sum_trade_scores traded outside, change_eq]
    simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
    ring
  refine ⟨change, table, ?_, ?_⟩
  · obtain ⟨weights, trades⟩ := sum_sq_le_of_steadyTogether balanced steady
    have card_nonneg : (0 : ℝ) ≤ Fintype.card G := Nat.cast_nonneg _
    have lines {numbers : G → G → ℝ} {bound : ℝ} (bound_nonneg : 0 ≤ bound) (shift : G)
        (squares : ∑ index : G × G, numbers index.1 index.2 ^ 2 ≤ bound ^ 2) :
        ‖lineErrors numbers (seenError seen left right out) shift‖ ≤
          bound * √(misfit seen left right out) := by
      rw [← norm_eq]
      refine Real.sqrt_le_iff.mpr ⟨by positivity, (frobeniusSq_lineErrors_le _ _ _).trans ?_⟩
      rw [sum_seenError, mul_pow, Real.sq_sqrt (misfit_nonneg _ _ _ _)]
      exact mul_le_mul_of_nonneg_right squares (misfit_nonneg _ _ _ _)
    have first := lines (numbers := weight) (bound := (1 + spread) * Fintype.card G) (by positivity) 0
      (weights.trans (by
        rw [mul_pow]
        exact mul_le_mul_of_nonneg_right (by nlinarith) (sq_nonneg _)))
    have second := lines (numbers := trade) (bound := reach * Fintype.card G) (by positivity) shift
      (trades.trans_eq (mul_pow _ _ _).symm)
    have root : 1 + (spread + ‖scale‖ * reach) ≤ √2 := Real.le_sqrt_of_sq_le (by linarith)
    rw [norm_eq, ← frobeniusSq_hiddenErrors pair left right out (pair.1 + pair.2 + shift), norm_eq]
    refine (norm_add_le _ _).trans ?_
    rw [norm_smul]
    have inner := norm_add_le (lineErrors trade (seenError seen left right out) shift)
      (hiddenErrors pair left right out (pair.1 + pair.2 + shift))
    calc _ ≤ (1 + spread) * Fintype.card G * √(misfit seen left right out) + ‖scale‖ *
          (reach * Fintype.card G * √(misfit seen left right out) +
            ‖hiddenErrors pair left right out (pair.1 + pair.2 + shift)‖) := by
          gcongr
          exact inner.trans (by gcongr)
      _ = (1 + (spread + ‖scale‖ * reach)) * Fintype.card G * √(misfit seen left right out) +
          ‖scale‖ * ‖hiddenErrors pair left right out (pair.1 + pair.2 + shift)‖ := by ring
      _ ≤ _ := by gcongr
  · have traces := congrArg Matrix.trace table
    rw [Matrix.trace_add, Matrix.trace_smul, Matrix.trace_one, smul_eq_mul] at traces
    have units : (readTable (fun j => disturbedMeeting weight trade scale shift (left j) (right j))
        out).trace = ∑ j, (weightedPairing weight (left j) (right j) (out j) +
          scale * weightedPairing trade (left j) (right j) fun z => out j (z + shift)) := by
      simp only [← sum_disturbedMeeting, readTable, Matrix.trace, Matrix.diag_apply, Matrix.of_apply]
      exact sum_comm
    rw [units, sum_disturbed balanced traded outside, add_assoc] at traces
    refine (add_left_cancel (Eq.trans ?_ traces)).symm
    rw [sq, Complex.ofReal_natCast]

end Transformer.TwoBases.HiddenPairs
