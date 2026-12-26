module

public import Transformer.CapriMilli.V3.BlindGuessAnswers

/-!
# At a standstill of Capri-Milli v3 the second derivative feels the right answers

Source: `experiments/capri_milli_convergence/task.md`, *The standstill* and hypothesis A, for the
network of `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, at the recorded
shape.

At a checkpoint whose attentions read only whether a number is `0`, the first derivative of the loss
is that of the loss with labels drawn from the guess of the standstill (`BlindLoss`). The checkpoint
of `BlindGuess` is one that answers as the standstill does. Here its loss is followed along
`guessDirection`, in which the attention of block `0` begins to copy whether a number is `1`.

* `signal_guessWeights`: the scores hold something of the right answers exactly by what two numbers
  `1` in the place of `a` and `b` write beyond twice what one writes.
* `tendsto_carriedWrite`: what is written grows with the square of the move, by the bend of the
  activation at `0`.
* `exists_guessedMeanLoss_sub_meanLoss`: so the loss on the true labels falls below the loss with
  labels drawn from the guess by `gain · size ^ 2`, with `gain > 0`.

So the order of six of the product network (`Standstill.Standing`) is no property of Capri-Milli v3:
a unit that already reads `c` needs only one new reading, of `a` and `b` together.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Finset Topology
open Capri (rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open TwoBases.Standstill

attribute [local instance] fact97

variable {activationBound : ℝ}

/-- All of `a`, `b` and the candidate are `1`, and `c` is `0`. -/
def atOne (question : Question) (candidate : ZMod 97) : ℝ :=
  isOne question.1.1 * (isOne (question.1.2 : ZMod 97) * ((if question.2 = 0 then 1 else 0) *
    isOne candidate))

/-- What the guess misses at this one place. -/
lemma signal_atOne : signal atOne = 95 / 96 := by
  have regroup (first : ZMod 97) (second : (ZMod 97)ˣ) (third candidate : ZMod 97) :
      missed ((first, second), third) candidate * atOne ((first, second), third) candidate =
        if first = 1 then if second = 1 then if third = 0 then if candidate = 1 then
          missed ((1, 1), 0) 1 else 0 else 0 else 0 else 0 := by
    simp only [atOne, isOne, Units.val_eq_one]
    split_ifs <;> simp_all
  rw [signal, sum_question]
  simp only [regroup]
  have one_ne : (1 : ZMod 97) ≠ 0 := by decide
  norm_num [missed, label, guess, answer, one_ne]

lemma carriedWrite_closed (activationBound load : ℝ) :
    carriedWrite activationBound 0 load = 0 := by
  rw [carriedWrite, bend_gate_zero, squash_zero]

/-- **What the scores hold of the right answers after a move of `size`.** -/
theorem signal_guessWeights (activationBound size : ℝ) :
    signal (residueScores (shape := trainedShape) activationBound
        (guessWeights activationBound size)) =
      writeScale trainedShape / 100 * (95 / 96) * (carriedWrite activationBound 2 (size * 2) -
        2 * carriedWrite activationBound 2 size) := by
  set once := carriedWrite activationBound 2 size with once_eq
  set twice := carriedWrite activationBound 2 (size * 2) with twice_eq
  set factor := writeScale trainedShape / 100 with factor_eq
  set apart : Question → ZMod 97 → ℝ := fun question candidate => 0 +
    (baseScore activationBound question.1.1 question.2 candidate + factor * once *
      (isOne question.1.1 * ((if question.2 = 0 then 1 else 0) * isOne candidate))) +
    factor * once * (isOne (question.1.2 : ZMod 97) * ((if question.2 = 0 then 1 else 0) *
      isOne candidate)) with apart_eq
  have lacks : LacksJointUse apart :=
    ⟨fun _ _ _ => 0, fun first third candidate => baseScore activationBound first third candidate +
        factor * once * (isOne first * ((if third = 0 then 1 else 0) * isOne candidate)),
      fun _ second third candidate => factor * once * (isOne (second : ZMod 97) *
        ((if third = 0 then 1 else 0) * isOne candidate)), fun _ _ => rfl⟩
  have split : residueScores (shape := trainedShape) activationBound
      (guessWeights activationBound size) = fun question candidate => apart question candidate +
        factor * (twice - 2 * once) * atOne question candidate := by
    funext question candidate
    rw [residueScores_guess]
    have own : guessRow candidate (.inr .one) = isOne candidate / 100 := by
      simp only [guessRow, isOne]
      split_ifs <;> norm_num
    have none : isOne 0 = 0 := by
      rw [isOne, ite_eq_right (by decide)]
    rw [own, apart_eq, atOne]
    by_cases zero : question.2 = 0
    · simp only [zero, ite_true, none, add_zero]
      by_cases first : question.1.1 = 1 <;> by_cases second : (question.1.2 : ZMod 97) = 1 <;>
        simp only [isOne, first, second, ite_true, ite_false, add_zero, zero_add, mul_one,
          mul_zero, carriedWrite_zero, one_add_one_eq_two, ← once_eq, ← twice_eq] <;>
        ring
    · simp only [zero, ite_false, carriedWrite_closed]
      ring
  rw [split, signal_add, signal_eq_zero lacks, signal_const_mul, signal_atOne]
  ring

/-- **What block `0` writes grows with the square of the move.** -/
theorem tendsto_carriedWrite (bound_pos : 0 < activationBound) : ∃ rate > 0,
    Tendsto (fun size => carriedWrite activationBound 2 size / size ^ 2) (𝓝[≠] 0) (𝓝 rate) := by
  obtain ⟨curvature, curvature_pos, bends⟩ := exists_tendsto_bend bound_pos two_pos
  have scale := writeScale_pos trainedShape
  set shrink : ℝ → ℝ := fun value => 1 / √(rowEps + value ^ 2 / 128) with shrink_eq
  have radicand (value : ℝ) : 0 < rowEps + value ^ 2 / 128 := by
    have positive : (0 : ℝ) < rowEps := rowEps_pos
    positivity
  have shrink_pos (value : ℝ) : 0 < shrink value :=
    div_pos one_pos (Real.sqrt_pos.2 (radicand value))
  have squash_eq (value : ℝ) : squash rowEps 128 value = value * shrink value := by
    rw [squash, shrink_eq]
    ring
  have smooth : Continuous shrink := by
    refine Continuous.div (by fun_prop) (by fun_prop) fun value => ?_
    exact (Real.sqrt_pos.2 (radicand value)).ne'
  set carried : ℝ → ℝ := fun size => writeScale trainedShape * (size * shrink size) with carried_eq
  have carried_ne {size : ℝ} (other : size ≠ 0) : carried size ≠ 0 :=
    mul_ne_zero scale.ne' (mul_ne_zero other (shrink_pos size).ne')
  have goes : Tendsto carried (𝓝[≠] 0) (𝓝[≠] 0) := by
    refine tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩
    · have whole : Continuous carried := by fun_prop
      have limit := whole.tendsto 0
      rw [show carried 0 = 0 by simp [carried_eq]] at limit
      exact limit.mono_left nhdsWithin_le_nhds
    · filter_upwards [self_mem_nhdsWithin] with size other
      exact carried_ne other
  have outer : Tendsto (fun size => shrink (bend activationBound 2 (carried size))) (𝓝[≠] 0)
      (𝓝 (shrink 0)) := by
    have limit := (smooth.comp (continuous_bend bound_pos 2)).tendsto 0
    rw [Function.comp_apply, bend_zero] at limit
    exact (limit.mono_left nhdsWithin_le_nhds).comp goes
  have inner : Tendsto (fun size => (writeScale trainedShape * shrink size) ^ 2) (𝓝[≠] 0)
      (𝓝 ((writeScale trainedShape * shrink 0) ^ 2)) := by
    have whole : Continuous fun size => (writeScale trainedShape * shrink size) ^ 2 := by fun_prop
    exact (whole.tendsto 0).mono_left nhdsWithin_le_nhds
  refine ⟨curvature * (writeScale trainedShape * shrink 0) ^ 2 * shrink 0,
    mul_pos (mul_pos curvature_pos (pow_pos (mul_pos scale (shrink_pos 0)) 2)) (shrink_pos 0),
      (((bends.comp goes).mul inner).mul outer).congr' ?_⟩
  filter_upwards [self_mem_nhdsWithin] with size other
  have size_ne : size ≠ 0 := other
  have shrink_ne := (shrink_pos size).ne'
  rw [carriedWrite, squash_eq size, squash_eq (bend _ _ _)]
  simp only [Function.comp_apply, carried_eq]
  field_simp

/-- The same for a load of `count` times the move. -/
lemma tendsto_carriedWrite_mul {rate : ℝ} (grows : Tendsto (fun size =>
    carriedWrite activationBound 2 size / size ^ 2) (𝓝[≠] 0) (𝓝 rate)) (count : ℝ) :
    Tendsto (fun size => carriedWrite activationBound 2 (size * count) / size ^ 2) (𝓝[≠] 0)
      (𝓝 (rate * count ^ 2)) := by
  by_cases zero : count = 0
  · simp [zero, carriedWrite_zero]
  have goes : Tendsto (fun size : ℝ => size * count) (𝓝[≠] 0) (𝓝[≠] 0) := by
    refine tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩
    · have whole : Continuous fun size : ℝ => size * count := by fun_prop
      simpa using (whole.tendsto 0).mono_left (nhdsWithin_le_nhds (s := {0}ᶜ))
    · filter_upwards [self_mem_nhdsWithin] with size other
      exact mul_ne_zero other zero
  refine ((grows.comp goes).mul_const (count ^ 2)).congr' ?_
  filter_upwards [self_mem_nhdsWithin] with size other
  have size_ne : size ≠ 0 := other
  simp only [Function.comp_apply]
  field_simp

/-- **The second derivative feels the right answers at the checkpoint.** Along `guessDirection` the
loss on the true labels falls below the loss with labels drawn from the guess of the standstill by
`gain · size ^ 2`, up to smaller terms, with `gain > 0`. -/
theorem exists_guessedMeanLoss_sub_meanLoss (bound_pos : 0 < activationBound) : ∃ gain > 0,
    Tendsto (fun size : ℝ => (guessedMeanLoss (shape := trainedShape) activationBound
        (guessPoint activationBound + size • guessDirection) -
      meanLoss (shape := trainedShape) activationBound univ
        (guessPoint activationBound + size • guessDirection)) / size ^ 2) (𝓝[≠] 0) (𝓝 gain) := by
  obtain ⟨rate, rate_pos, grows⟩ := tendsto_carriedWrite bound_pos
  have scale := writeScale_pos trainedShape
  refine ⟨writeScale trainedShape / 100 * (95 / 96) * (rate * 2 ^ 2 - 2 * rate) / 903264,
    div_pos (mul_pos (by positivity) (by linarith)) (by norm_num), ?_⟩
  refine ((((tendsto_carriedWrite_mul grows 2).sub (grows.const_mul 2)).const_mul
    (writeScale trainedShape / 100 * (95 / 96))).div_const 903264).congr fun size => ?_
  have held := signal_guessWeights activationBound size
  rw [guessWeights] at held
  rw [meanLoss_univ_eq, taskLoss_eq, guessedMeanLoss, held]
  ring

example := tendsto_carriedWrite (activationBound := 6) (by norm_num)

example := exists_guessedMeanLoss_sub_meanLoss (activationBound := 6) (by norm_num)

end Transformer.CapriMilli.V3
