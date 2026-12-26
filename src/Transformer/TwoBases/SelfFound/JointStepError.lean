module

public import Transformer.TwoBases.SelfFound.JointRateSeen

/-!
# How much larger the error can be after a change of the weights

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

After a change of the weights the scores are the old ones and `63` tables of mixed scores, one for
each choice of the tables that are exchanged for those of the change (`scoreGap_add`). The sizes of
these add up to what a product of six numbers gains when each of them grows (`prod_growth_le`).

* `sqrt_error_add_le`: so the root of twice the error grows by at most the size of the change times
  `√(6 * mean ^ 5)`, where `mean` is a sixth of the square of `seenSize weights + ‖change‖`.

`JointStepCost` uses this for steps of any kind.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open Transformer.Grokking.FlatSpectrum
open Transformer.Grokking.FlatSpectrum.DivisionSum

/-- A product of larger numbers is larger by at most the changes, each times the other larger
numbers. -/
lemma prod_add_le {index : Type*} [DecidableEq index] (some : Finset index)
    {sizes speeds : index → ℝ} (sizes_nonneg : ∀ i, 0 ≤ sizes i)
    (speeds_nonneg : ∀ i, 0 ≤ speeds i) :
    ∏ i ∈ some, (sizes i + speeds i) ≤ ∏ i ∈ some, sizes i +
      ∑ i ∈ some, speeds i * ∏ j ∈ some.erase i, (sizes j + speeds j) := by
  induction some using Finset.induction_on with
  | empty => simp
  | insert first rest new previous =>
    have others : ∑ i ∈ rest, speeds i * ∏ j ∈ (insert first rest).erase i, (sizes j + speeds j) =
        (sizes first + speeds first) * ∑ i ∈ rest, speeds i * ∏ j ∈ rest.erase i,
          (sizes j + speeds j) := by
      rw [mul_sum]
      refine sum_congr rfl fun i member => ?_
      rw [erase_insert_of_ne (by rintro rfl; exact new member),
        prod_insert (fun h => new (mem_of_mem_erase h))]
      ring
    rw [prod_insert new, prod_insert new, sum_insert new, erase_insert new, others]
    have rest_nonneg : 0 ≤ ∑ i ∈ rest, speeds i * ∏ j ∈ rest.erase i, (sizes j + speeds j) :=
      sum_nonneg fun i _ => mul_nonneg (speeds_nonneg i)
        (prod_nonneg fun j _ => add_nonneg (sizes_nonneg j) (speeds_nonneg j))
    nlinarith [mul_le_mul_of_nonneg_left previous (sizes_nonneg first),
      mul_nonneg (speeds_nonneg first) rest_nonneg]

/-- What six factors gain when each of them grows, in sizes. -/
lemma prod_growth_le {sizes speeds : Fin 6 → ℝ} (sizes_nonneg : ∀ slot, 0 ≤ sizes slot)
    (speeds_nonneg : ∀ slot, 0 ≤ speeds slot) :
    ∑ changed with changed.Nonempty, ∏ slot, mixedSizes sizes speeds changed slot ≤
      √(6 * ((∑ slot, (sizes slot + speeds slot) ^ 2) / 6) ^ 5) * √(∑ slot, speeds slot ^ 2) := by
  have all : ∑ changed with changed.Nonempty, ∏ slot, mixedSizes sizes speeds changed slot +
      ∏ slot, sizes slot = ∏ slot, (sizes slot + speeds slot) := by
    have expand := Fintype.prod_add speeds sizes
    have split := sum_filter_add_sum_filter_not (univ : Finset (Finset (Fin 6)))
      (fun changed => changed.Nonempty) fun changed => ∏ slot, mixedSizes sizes speeds changed slot
    have none : ({changed | ¬ changed.Nonempty} : Finset (Finset (Fin 6))) = {∅} := by
      ext changed
      simp [not_nonempty_iff_eq_empty]
    have whole : ∑ changed, ∏ slot, mixedSizes sizes speeds changed slot =
        ∏ slot, (sizes slot + speeds slot) := by
      simp only [add_comm (sizes _)]
      rw [expand]
      refine sum_congr rfl fun changed _ => ?_
      rw [← prod_mul_prod_compl changed]
      congr 1 <;> refine prod_congr rfl fun slot member => ?_
      · rw [mixedSizes, ite_eq_left member]
      · rw [mixedSizes, ite_eq_right (mem_compl.mp member)]
    rw [none, sum_singleton, whole] at split
    simpa [mixedSizes] using split
  have single : ∑ slot, speeds slot * ∏ other ∈ univ.erase slot, (sizes other + speeds other) =
      ∑ changed with #changed = 1,
        ∏ slot, mixedSizes (fun slot => sizes slot + speeds slot) speeds changed slot := by
    rw [sum_card_one, Fin.sum_univ_six]
    have one (slot : Fin 6) :
        ∏ other, mixedSizes (fun slot => sizes slot + speeds slot) speeds {slot} other =
          speeds slot * ∏ other ∈ univ.erase slot, (sizes other + speeds other) := by
      rw [← mul_prod_erase univ _ (mem_univ slot)]
      congr 1
      · rw [mixedSizes, ite_eq_left (mem_singleton_self slot)]
      · exact prod_congr rfl fun other member => by
          rw [mixedSizes, ite_eq_right (by simpa using ne_of_mem_erase member)]
    simp only [one]
  have grown := prod_add_le univ sizes_nonneg speeds_nonneg
  have first := first_order_le (fun slot => sizes slot + speeds slot) speeds
  rw [← Real.sqrt_mul (by positivity)]
  refine le_trans ?_ (Real.le_sqrt_of_sq_le first)
  linarith

variable {k l : Type*} [Fintype k] [Fintype l] [DecidableEq k] [DecidableEq l]

omit [DecidableEq k] [DecidableEq l] in
/-- After a change the scores have the scores with some tables exchanged besides. -/
lemma scoreGap_add (weights change : AllWeights k l) : scoreGap (weights + change) =
    scoreGap weights + ∑ changed with changed.Nonempty,
      mixedScores (exchange weights change changed) := by
  ext pair rest
  have line := jointScores_line weights change 1 (pair, rest.1) rest.2
  have none : ({changed | ¬ changed.Nonempty} : Finset (Finset (Fin 6))) = {∅} := by
    ext changed
    simp [not_nonempty_iff_eq_empty]
  have split := sum_filter_add_sum_filter_not (univ : Finset (Finset (Fin 6)))
    (fun changed => changed.Nonempty) fun changed =>
      mixedScores (exchange weights change changed) pair rest
  have own : exchange weights change ∅ = fun _ => weights := by
    funext slot
    simp [exchange]
  simp only [one_smul, Complex.ofReal_one, one_pow, one_mul] at line
  rw [none, sum_singleton, own] at split
  have before := mixedScores_same weights (pair, rest.1) rest.2
  have after := scoreGap_apply (weights + change) (pair, rest.1) rest.2
  have here := scoreGap_apply weights (pair, rest.1) rest.2
  rw [Matrix.add_apply, Matrix.sum_apply]
  simp only at before after here line
  rw [after, here, line, ← split, before]
  ring

/-- **How much larger the error can be after a change**: the root of twice the error grows by at
most the size of the change times `√(6 * mean ^ 5)`, where `mean` is a sixth of the square of the
seen size and the size of the change together. -/
theorem sqrt_error_add_le (weights change : AllWeights k l) :
    √(2 * jointError (weights + change)) ≤ √(2 * jointError weights) +
      √(6 * ((seenSize weights + ‖change‖) ^ 2 / 6) ^ 5) * ‖change‖ := by
  have mixed (changed : Finset (Fin 6)) (some : changed.Nonempty) :
      frobeniusSq (mixedScores (exchange weights change changed)) ≤
        (∏ slot, mixedSizes (seenStretches weights) (tableSizes change) changed slot) ^ 2 := by
    have inputs := isWithin_pairProducts_seen (numerators weights) (numerators change)
      (denominators weights) (denominators change) (0 ∈ changed) (1 ∈ changed)
    have answers := (isWithin_pairProducts_seen (summands weights) (summands change)
      (outs weights) (outs change) (4 ∈ changed) (5 ∈ changed)).transpose
    refine (frobeniusSq_mixedScores_le_of weights change some inputs answers).trans_eq ?_
    simp only [Fin.prod_univ_six, mixedSizes, seenStretches, tableSizes, Matrix.cons_val_zero,
      Matrix.cons_val_one, Matrix.cons_val]
    ring
  have moved := frobeniusSq_sum_le ({changed | changed.Nonempty} : Finset (Finset (Fin 6)))
    (fun changed _ => mixedSizes_nonneg (seenStretches_nonneg weights) change changed)
    fun changed member => mixed changed (mem_filter.mp member).2
  have growth := prod_growth_le (seenStretches_nonneg weights) (tableSizes_nonneg change)
  have total := Real.sqrt_nonneg (∑ slot, (seenStretches weights slot + tableSizes change slot) ^ 2)
  have sizes : ∑ slot, (seenStretches weights slot + tableSizes change slot) ^ 2 ≤
      (seenSize weights + ‖change‖) ^ 2 := by
    have h := norm_add_le (WithLp.toLp 2 (seenStretches weights) : EuclideanSpace ℝ (Fin 6))
      (WithLp.toLp 2 (tableSizes change))
    rw [norm_tableSizes] at h
    have square := pow_le_pow_left₀ (norm_nonneg _) h 2
    rw [EuclideanSpace.norm_sq_eq] at square
    simpa only [PiLp.add_apply, Real.norm_eq_abs, sq_abs, seenSize] using square
  rw [sum_tableSizes_sq, Real.sqrt_sq (norm_nonneg _)] at growth
  set far := √(6 * ((seenSize weights + ‖change‖) ^ 2 / 6) ^ 5) * ‖change‖ with far_eq
  have far_nonneg : 0 ≤ far := by positivity
  have moved_le : frobeniusSq (∑ changed with changed.Nonempty,
      mixedScores (exchange weights change changed)) ≤ far ^ 2 := by
    refine moved.trans (pow_le_pow_left₀ (sum_nonneg fun changed _ =>
      mixedSizes_nonneg (seenStretches_nonneg weights) change changed) (growth.trans ?_) 2)
    rw [far_eq]
    gcongr
  have pair := frobeniusSq_sum_le (univ : Finset (Fin 2))
    (table := ![scoreGap weights, ∑ changed with changed.Nonempty,
      mixedScores (exchange weights change changed)])
    (bound := ![√(2 * jointError weights), far]) (fun i _ => by
      fin_cases i
      exacts [Real.sqrt_nonneg _, far_nonneg]) (fun i _ => by
      fin_cases i
      · simp only [Fin.zero_eta, Matrix.cons_val_zero]
        rw [Real.sq_sqrt (by rw [two_mul_jointError]; unfold frobeniusSq; positivity),
          two_mul_jointError]
      · exact moved_le)
  rw [Fin.sum_univ_two, Fin.sum_univ_two] at pair
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one] at pair
  rw [← scoreGap_add, ← two_mul_jointError] at pair
  exact Real.sqrt_le_iff.mpr ⟨by positivity, pair⟩

/-- The network whose weights are all `1`, and a change of all of them by `1 / 10`. -/
example := sqrt_error_add_le (k := Fin 97) (l := Fin 97) (WithLp.toLp 2 fun _ => 1)
  (WithLp.toLp 2 fun _ => 1 / 10)

example := prod_growth_le (sizes := fun _ => 2) (speeds := fun slot => slot) (fun _ => by norm_num)
  fun slot => by positivity

end Transformer.TwoBases.SelfFound
