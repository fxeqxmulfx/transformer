module

public import Transformer.TwoBases.SelfFound.JointLiving
public import Transformer.TwoBases.SelfFound.JointRateMean
public import Transformer.TwoBases.SelfFound.JointRateProducts

/-!
# The scores with some of the six tables exchanged

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

A score is linear in each of the six tables of the network: numerators, denominators, writes, reads,
summands and outs. So along a line in the space of all weights it is a polynomial of degree six, and
its coefficients are scores with some tables taken from the direction.

* `mixedScores`: the scores when each table comes from weights of its own.
* `stretches`: how much the six tables stretch, and `tableSizes`: how large they are. The squares of
  the sizes add up to those of all weights (`sum_tableSizes_sq`), and no stretch is above its size
  (`sum_stretches_sq_le`).
* `frobeniusSq_mixedScores_le`: the scores with at least one table exchanged for one of the
  direction are at most the product of the sizes of these and of the stretches of the others.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open Transformer.Grokking.FlatSpectrum
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l]

/-- The scores of a network whose six tables come from six networks. -/
def mixedScores (parts : Fin 6 → AllWeights k l) : Matrix Pair (ZMod 97 × ZMod 97) ℂ :=
  pairProducts (numerators (parts 0)) (denominators (parts 1)) *
    (Matrix.of (writes (parts 2)) * ((Matrix.of (reads (parts 3)))ᵀ *
      (pairProducts (summands (parts 4)) (outs (parts 5)))ᵀ))

/-- Six networks, of which those in `changed` are the direction. -/
def exchange (weights direction : AllWeights k l) (changed : Finset (Fin 6)) (slot : Fin 6) :
    AllWeights k l :=
  if slot ∈ changed then direction else weights

/-- The six weights that one unit of each layer and one channel give to one score. -/
def termFactors (weights : AllWeights k l) (question : Question) (candidate : ZMod 97)
    (path : k × ZMod 97 × l) : Fin 6 → ℂ :=
  ![numerators weights path.1 question.1.1, denominators weights path.1 question.1.2,
    writes weights path.1 path.2.1, reads weights path.2.2 path.2.1,
    summands weights path.2.2 question.2, outs weights path.2.2 candidate]

lemma mixedScores_apply (parts : Fin 6 → AllWeights k l) (question : Question)
    (candidate : ZMod 97) : mixedScores parts question.1 (question.2, candidate) =
      ∑ path, ∏ slot, termFactors (parts slot) question candidate path slot := by
  simp only [mixedScores, Matrix.mul_apply, pairProducts, transpose_apply, of_apply,
    Fintype.sum_prod_type, Finset.mul_sum, Fin.prod_univ_six, termFactors]
  refine sum_congr rfl fun j _ => sum_congr rfl fun i _ => sum_congr rfl fun u _ => ?_
  simp
  ring

lemma mixedScores_same (weights : AllWeights k l) (question : Question) (candidate : ZMod 97) :
    mixedScores (fun _ => weights) question.1 (question.2, candidate) =
      jointScores weights question candidate := by
  rw [mixedScores_apply]
  simp only [jointScores, twoLayerScores, Finset.sum_mul, Finset.mul_sum, Fintype.sum_prod_type]
  rw [sum_comm]
  refine Eq.trans (sum_congr rfl fun i _ => sum_comm) (sum_comm.trans ?_)
  refine sum_congr rfl fun u _ => sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  simp only [Fin.prod_univ_six, termFactors, numerators, denominators, writes, reads, summands,
    outs, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
  ring

/-- **Along a line the scores are a polynomial of degree six**, with the mixed scores as
coefficients. -/
lemma jointScores_line (weights direction : AllWeights k l) (time : ℝ) (question : Question)
    (candidate : ZMod 97) : jointScores (weights + time • direction) question candidate =
      ∑ changed, (time : ℂ) ^ #changed *
        mixedScores (exchange weights direction changed) question.1 (question.2, candidate) := by
  have factor (path : k × ZMod 97 × l) (slot : Fin 6) :
      termFactors (weights + time • direction) question candidate path slot =
        time * termFactors direction question candidate path slot +
          termFactors weights question candidate path slot := by
    fin_cases slot <;> simp [termFactors, numerators, denominators, writes, reads, summands, outs,
      add_comm]
  rw [← mixedScores_same, mixedScores_apply]
  simp only [factor, Fintype.prod_add, mixedScores_apply, Finset.mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun changed _ => sum_congr rfl fun path _ => ?_
  rw [prod_mul_distrib, prod_const, mul_assoc]
  congr 1
  rw [← prod_mul_prod_compl changed]
  congr 1 <;> refine prod_congr rfl fun slot member => ?_
  · rw [exchange, ite_eq_left member]
  · rw [exchange, ite_eq_right (mem_compl.mp member)]

/-- The sizes of the six tables. -/
noncomputable def tableSizes (weights : AllWeights k l) : Fin 6 → ℝ :=
  ![tableSize (numerators weights), tableSize (denominators weights), tableSize (writes weights),
    tableSize (reads weights), tableSize (summands weights), tableSize (outs weights)]

/-- The squares of the six sizes are the squares of all weights. -/
lemma sum_tableSizes_sq (weights : AllWeights k l) :
    ∑ slot, tableSizes weights slot ^ 2 = ‖weights‖ ^ 2 := by
  rw [norm_sq_weights]
  simp only [Fin.sum_univ_six, tableSizes, firstSquares, secondSquares, sum_add_distrib]
  simp only [← tableSize_sq]
  simp
  ring

variable [DecidableEq k] [DecidableEq l]

/-- How much the six tables stretch. The two functions of the inputs of a layer come as the sizes of
the first ones and as their products without these sizes. -/
noncomputable def stretches (weights : AllWeights k l) : Fin 6 → ℝ :=
  ![stretch (unitSizes (numerators weights)),
    stretch (steered (numerators weights) (denominators weights)),
    stretch (Matrix.of (writes weights)), stretch (Matrix.of (reads weights)),
    stretch (unitSizes (summands weights)), stretch (steered (summands weights) (outs weights))]

/-- No table stretches more than its size. -/
lemma sum_stretches_sq_le (weights : AllWeights k l) :
    ∑ slot, stretches weights slot ^ 2 ≤ ‖weights‖ ^ 2 := by
  rw [← sum_tableSizes_sq]
  refine sum_le_sum fun slot _ => ?_
  fin_cases slot
  exacts [(stretch_sq_le _).trans_eq (frobeniusSq_unitSizes _),
    (stretch_sq_le _).trans_eq (frobeniusSq_steered _ _),
    (stretch_sq_le _).trans_eq (frobeniusSq_of _), (stretch_sq_le _).trans_eq (frobeniusSq_of _),
    (stretch_sq_le _).trans_eq (frobeniusSq_unitSizes _),
    (stretch_sq_le _).trans_eq (frobeniusSq_steered _ _)]

/-- A table, or that of a direction in its place. -/
lemma isWithin_table {A units : Type*} [Fintype A] [DecidableEq A] [Fintype units]
    (own other : units → A → ℂ) (changed : Prop) [Decidable changed] :
    IsWithin (Matrix.of (if changed then other else own))
      (if changed then tableSize other else stretch (Matrix.of own)) changed := by
  split_ifs with member
  · exact IsWithin.of_size (tableSize_nonneg _) (frobeniusSq_of _).le _
  · exact ⟨le_rfl, fun h => absurd h member⟩

omit [DecidableEq k] in
/-- The scores with some tables exchanged, from bounds of the products at both ends. -/
lemma frobeniusSq_mixedScores_le_of [DecidableEq k] (weights direction : AllWeights k l)
    {changed : Finset (Fin 6)} (some : changed.Nonempty) {one two three four : ℝ}
    (inputs : IsWithin (pairProducts
        (if 0 ∈ changed then numerators direction else numerators weights)
        (if 1 ∈ changed then denominators direction else denominators weights))
      (one * two) (0 ∈ changed ∨ 1 ∈ changed))
    (answers : IsWithin (pairProducts
        (if 4 ∈ changed then summands direction else summands weights)
        (if 5 ∈ changed then outs direction else outs weights))ᵀ
      (three * four) (4 ∈ changed ∨ 5 ∈ changed)) :
    frobeniusSq (mixedScores (exchange weights direction changed)) ≤
      (one * two * ((if 2 ∈ changed then tableSize (writes direction) else
        stretch (Matrix.of (writes weights))) * ((if 3 ∈ changed then tableSize (reads direction)
          else stretch (Matrix.of (reads weights))) * (three * four)))) ^ 2 := by
  have all := inputs.mul ((isWithin_table (writes weights) (writes direction) (2 ∈ changed)).mul
    ((isWithin_table (reads weights) (reads direction) (3 ∈ changed)).transpose.mul answers))
  refine le_trans (le_of_eq ?_) (all.size_le (by
    obtain ⟨slot, member⟩ := some
    fin_cases slot
    exacts [.inl (.inl member), .inl (.inr member), .inr (.inl member), .inr (.inr (.inl member)),
      .inr (.inr (.inr (.inl member))), .inr (.inr (.inr (.inr member)))]))
  simp only [mixedScores, exchange, apply_ite numerators, apply_ite denominators,
    apply_ite writes, apply_ite reads, apply_ite summands, apply_ite outs]

/-- **The scores with some tables exchanged for those of a direction** are at most the product of
the sizes of the exchanged tables and the stretches of the others. -/
theorem frobeniusSq_mixedScores_le (weights direction : AllWeights k l) {changed : Finset (Fin 6)}
    (some : changed.Nonempty) : frobeniusSq (mixedScores (exchange weights direction changed)) ≤
      (∏ slot, mixedSizes (stretches weights) (tableSizes direction) changed slot) ^ 2 := by
  refine (frobeniusSq_mixedScores_le_of weights direction some
    (isWithin_pairProducts (numerators weights) (numerators direction)
      (denominators weights) (denominators direction) (0 ∈ changed) (1 ∈ changed))
    (isWithin_pairProducts (summands weights) (summands direction)
      (outs weights) (outs direction) (4 ∈ changed) (5 ∈ changed)).transpose).trans_eq ?_
  simp only [Fin.prod_univ_six, mixedSizes, stretches, tableSizes, Matrix.cons_val_zero,
    Matrix.cons_val_one, Matrix.cons_val]
  ring

/-- The table of the numerators changes, and all weights are `1`. -/
example := frobeniusSq_mixedScores_le (k := Fin 97) (l := Fin 97) (WithLp.toLp 2 fun _ => 1)
  (WithLp.toLp 2 fun _ => 1) (Finset.singleton_nonempty 0)

end Transformer.TwoBases.SelfFound
