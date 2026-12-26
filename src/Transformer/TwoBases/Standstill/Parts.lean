module

public import Transformer.TwoBases.SelfFound.TrainingJoint
public import Transformer.TwoBases.Standstill.Lift
public import Transformer.TwoBases.Standstill.Size

/-!
# The signal in two layers of product units is a sixth power of their size

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*; the model is the two layers
of product units of `SelfFound.TrainingJoint`, with all their weights (`AllWeights`, `jointScores`).

A way through the network multiplies six parts: a function of `a`, one of `b`, a write into the
channels, a read from them, a function of `c` and one of the candidate. The size here is
`√(‖weights‖ ^ 2 / 6)`, the length of all weights over `√6`: the root mean square of the sizes of
the six kinds of part, each taken over all units together.

`norm_sum_missed_mul_jointScores_le`: the scores hold a signal of at most `√97` times the sixth
power of this size. The number of units does not enter but through the size, which grows with its
root. `Way` bounds the Euclidean size of the scores in the same way.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Transformer.TwoBases.SelfFound (AllWeights jointScores twoLayerScores)

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l]

/-- The six parts of all units, as functions. -/
def numeratorPart (weights : AllWeights k l) (unit : k) (number : ZMod 97) : ℂ :=
  weights (.inl (unit, .inl number))

/-- The first layer's functions of `b`. -/
def denominatorPart (weights : AllWeights k l) (unit : k) (number : (ZMod 97)ˣ) : ℂ :=
  weights (.inl (unit, .inr (.inl number)))

/-- What the first layer writes. -/
def writePart (weights : AllWeights k l) (unit : k) (channel : ZMod 97) : ℂ :=
  weights (.inl (unit, .inr (.inr channel)))

/-- What the second layer reads. -/
def readPart (weights : AllWeights k l) (unit : l) (channel : ZMod 97) : ℂ :=
  weights (.inr (unit, .inl channel))

/-- The second layer's functions of `c`. -/
def summandPart (weights : AllWeights k l) (unit : l) (number : ZMod 97) : ℂ :=
  weights (.inr (unit, .inr (.inl number)))

/-- The second layer's functions of the candidate. -/
def outPart (weights : AllWeights k l) (unit : l) (number : ZMod 97) : ℂ :=
  weights (.inr (unit, .inr (.inr number)))

/-- The scores are a sum over the ways through the network, each a product of six parts. -/
lemma jointScores_eq (weights : AllWeights k l) (question : Question) (candidate : ZMod 97) :
    jointScores weights question candidate = ∑ second, ∑ first,
      (∑ channel, readPart weights second channel * writePart weights first channel) *
        ((numeratorPart weights first question.1.1 * outPart weights second candidate) *
          (denominatorPart weights first question.1.2 * summandPart weights second
            question.2)) := by
  unfold jointScores twoLayerScores
  refine sum_congr rfl fun second _ => ?_
  simp only [mul_sum, sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun first _ => sum_congr rfl fun channel _ => ?_
  simp only [readPart, writePart, numeratorPart, denominatorPart, summandPart, outPart]
  ring

/-- The square of the size of all weights, by the parts. -/
lemma norm_sq_eq_parts (weights : AllWeights k l) : ‖weights‖ ^ 2 =
    ∑ unit, (partSize (numeratorPart weights unit) ^ 2 +
      partSize (denominatorPart weights unit) ^ 2 + partSize (writePart weights unit) ^ 2) +
    ∑ unit, (partSize (readPart weights unit) ^ 2 + partSize (summandPart weights unit) ^ 2 +
      partSize (outPart weights unit) ^ 2) := by
  simp only [EuclideanSpace.norm_sq_eq, Fintype.sum_sum_type, Fintype.sum_prod_type, sq_partSize,
    ← add_assoc]
  rfl

/-- The products of the parts, summed over all ways through the network, are at most the sixth power
of `√(‖weights‖ ^ 2 / 6)`. -/
lemma sum_ways_le (weights : AllWeights k l) :
    ∑ second, ∑ first, partSize (readPart weights second) * partSize (writePart weights first) *
        ((partSize (numeratorPart weights first) * partSize (outPart weights second)) *
          (partSize (denominatorPart weights first) * partSize (summandPart weights second))) ≤
      (‖weights‖ ^ 2 / 6) ^ 3 := by
  set front := ∑ unit, (partSize (numeratorPart weights unit) ^ 2 +
    partSize (denominatorPart weights unit) ^ 2 + partSize (writePart weights unit) ^ 2) / 3
  set back := ∑ unit, (partSize (readPart weights unit) ^ 2 +
    partSize (summandPart weights unit) ^ 2 + partSize (outPart weights unit) ^ 2) / 3
  have front_nonneg : 0 ≤ front := sum_nonneg fun _ _ => by positivity
  have back_nonneg : 0 ≤ back := sum_nonneg fun _ _ => by positivity
  have total : ‖weights‖ ^ 2 / 6 = (front + back) / 2 := by
    rw [norm_sq_eq_parts]
    simp only [front, back, ← sum_div]
    ring
  have split : ∑ second, ∑ first, partSize (readPart weights second) *
      partSize (writePart weights first) *
        ((partSize (numeratorPart weights first) * partSize (outPart weights second)) *
          (partSize (denominatorPart weights first) * partSize (summandPart weights second))) =
      (∑ first, partSize (numeratorPart weights first) * partSize (denominatorPart weights first) *
        partSize (writePart weights first)) *
      ∑ second, partSize (readPart weights second) * partSize (summandPart weights second) *
        partSize (outPart weights second) := by
    rw [sum_mul_sum, sum_comm]
    exact sum_congr rfl fun first _ => sum_congr rfl fun second _ => by ring
  rw [split, total]
  calc _ ≤ √front ^ 3 * √back ^ 3 := mul_le_mul
        (sum_mul_three_le (fun _ => partSize_nonneg _) (fun _ => partSize_nonneg _)
          fun _ => partSize_nonneg _)
        (sum_mul_three_le (fun _ => partSize_nonneg _) (fun _ => partSize_nonneg _)
          fun _ => partSize_nonneg _)
        (sum_nonneg fun _ _ => mul_nonneg (mul_nonneg (partSize_nonneg _) (partSize_nonneg _))
          (partSize_nonneg _)) (by positivity)
    _ = (√front * √back) ^ 3 := (mul_pow _ _ _).symm
    _ ≤ _ := pow_le_pow_left₀ (by positivity) (by
      nlinarith [sq_nonneg (√front - √back), Real.sq_sqrt front_nonneg, Real.sq_sqrt back_nonneg]) _

/-- **The scores of the two layers hold a signal of at most `√97` times the sixth power of the
size `√(‖weights‖ ^ 2 / 6)`**, for any widths. -/
theorem norm_sum_missed_mul_jointScores_le (weights : AllWeights k l) :
    ‖∑ question, ∑ candidate, (missed question candidate : ℂ) *
        jointScores weights question candidate‖ ≤ √97 * (‖weights‖ ^ 2 / 6) ^ 3 := by
  have ways : ∑ question, ∑ candidate, (missed question candidate : ℂ) *
      jointScores weights question candidate = ∑ second, ∑ first,
        (∑ channel, readPart weights second channel * writePart weights first channel) *
          ∑ question : Question, ∑ candidate, (missed question candidate : ℂ) *
            ((numeratorPart weights first question.1.1 * outPart weights second candidate) *
              (denominatorPart weights first question.1.2 *
                summandPart weights second question.2)) := by
    simp only [jointScores_eq, mul_sum]
    rw [sum_congr rfl fun question _ => sum_comm, sum_comm]
    refine sum_congr rfl fun second _ => ?_
    rw [sum_congr rfl fun question _ => sum_comm, sum_comm]
    exact sum_congr rfl fun first _ => sum_congr rfl fun question _ => sum_congr rfl
      fun candidate _ =>
      mul_left_comm _ _ _
  rw [ways]
  refine le_trans (norm_sum_le _ _) (le_trans (sum_le_sum fun second _ => norm_sum_le _ _) ?_)
  refine le_trans ?_ (mul_le_mul_of_nonneg_left (sum_ways_le weights) (Real.sqrt_nonneg 97))
  rw [mul_sum]
  refine sum_le_sum fun second _ => ?_
  rw [mul_sum]
  refine sum_le_sum fun first _ => ?_
  have held := norm_sum_missed_mul_le
    (fun number candidate => numeratorPart weights first number * outPart weights second candidate)
    fun number other => denominatorPart weights first number * summandPart weights second other
  rw [partSize_mul, partSize_mul] at held
  rw [norm_mul]
  calc _ ≤ partSize (readPart weights second) * partSize (writePart weights first) * _ :=
        mul_le_mul (norm_sum_mul_le_partSize _ _) held (norm_nonneg _)
          (mul_nonneg (partSize_nonneg _) (partSize_nonneg _))
    _ = _ := by ring

end Transformer.TwoBases.Standstill
