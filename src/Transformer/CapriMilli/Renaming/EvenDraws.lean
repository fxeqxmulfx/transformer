module

public import Transformer.CapriMilli.Renaming.FullTable

/-!
# Capri-Milli v3: over the draws every window has every triple as often

Source: `experiments/capri_milli_mixed/src/data.rs`, `Divide::new`, `Divide::hiding` and `drawn`.
The theorems are not in the source.

Take one place of the seen half and let the two shuffles run through all their orders, which are as
likely as each other. Then the place has every triple as often (`sum_draws_seenAt`), with hidden
pairs too. The reason is a symmetry of the data that has nothing to do with the task: the triples
can be moved so that pairs `(a / b, c)` go to pairs, and such moves carry any triple to any other.

So the mean of the loss of a batch over the draws is the loss on the full table
(`sum_draws_batchLoss`), and the same holds for the gradient (`sum_draws_gradient`). It is not said
of the step of AdamW, which is no linear function of the gradient; `SmallRate` goes around that.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Grokking.FlatSpectrum.DivisionSum (Question answer card_question)
open Landscape.Neural (crossEntropy)
open TwoBases (questionEquiv)

variable {shape : Shape} {position : Type*} [Fintype position]

/-- The triple whose quotient and summand are larger by `step.1` and whose `b` is multiplied by
`step.2`. -/
noncomputable def shiftedQuestion (step : (ZMod 97 × ZMod 97) × (ZMod 97)ˣ) : Equiv.Perm Question :=
  Equiv.equivCongr questionEquiv questionEquiv
    ((Equiv.addLeft step.1).prodCongr (Equiv.mulLeft step.2))

/-- Pairs go to pairs. -/
theorem pairOf_shifted (step : (ZMod 97 × ZMod 97) × (ZMod 97)ˣ) (question : Question) :
    pairOf (shiftedQuestion step question) = Equiv.addLeft step.1 (pairOf question) := by
  have pair (one : Question) : pairOf one = (questionEquiv.symm one).1 := rfl
  rw [pair, pair]
  exact congrArg Prod.fst (questionEquiv.symm_apply_apply _)

/-- The shifts take a triple to every triple once. -/
theorem sum_shiftedQuestion (question : Question) (value : Question → ℝ) :
    ∑ step, value (shiftedQuestion step question) = ∑ other, value other := by
  rw [← Equiv.sum_comp (((Equiv.addRight (questionEquiv.symm question).1).prodCongr
    (Equiv.mulRight (questionEquiv.symm question).2)).trans questionEquiv)]
  exact Finset.sum_congr rfl fun step _ => rfl

/-- The triple at a place of the seen half, as `trainingBatches` reads it. -/
def seenAt (count place : ℕ) (draw : Shuffle × PairShuffle) : Question :=
  (seenHalf count draw).getD place (draw.1 0)

/-- The triple at a place moves with the draw. -/
theorem seenAt_movedDraw {move : Equiv.Perm Question} {pairMove : Equiv.Perm (ZMod 97 × ZMod 97)}
    (pairs : ∀ question, pairOf (move question) = pairMove (pairOf question)) (count place : ℕ)
    (draw : Shuffle × PairShuffle) :
    seenAt count place (movedDraw move pairMove draw) = move (seenAt count place draw) := by
  rw [seenAt, seenHalf_movedDraw pairs]
  exact List.getD_map _ (draw.1 0) move

/-- **Over all draws a place of the seen half has every triple as often**, with hidden pairs or
without. -/
theorem sum_draws_seenAt (count place : ℕ) (value : Question → ℝ) :
    Fintype.card Question * ∑ draw, value (seenAt count place draw) =
      Fintype.card (Shuffle × PairShuffle) * ∑ question, value question := by
  have shifted (step : (ZMod 97 × ZMod 97) × (ZMod 97)ˣ) :
      ∑ draw, value (seenAt count place draw) =
        ∑ draw, value (shiftedQuestion step (seenAt count place draw)) := by
    rw [← Equiv.sum_comp (movedDraw (shiftedQuestion step) (Equiv.addLeft step.1))]
    exact Finset.sum_congr rfl fun draw _ =>
      congrArg value (seenAt_movedDraw (pairOf_shifted step) count place draw)
  have steps : Fintype.card Question = Fintype.card ((ZMod 97 × ZMod 97) × (ZMod 97)ˣ) :=
    (Fintype.card_congr questionEquiv).symm
  calc (Fintype.card Question : ℝ) * ∑ draw, value (seenAt count place draw)
      = ∑ step : (ZMod 97 × ZMod 97) × (ZMod 97)ˣ,
          ∑ draw, value (shiftedQuestion step (seenAt count place draw)) := by
        rw [← Finset.sum_congr rfl fun step _ => shifted step, Finset.sum_const, nsmul_eq_mul,
          Finset.card_univ, steps]
    _ = ∑ draw : Shuffle × PairShuffle, ∑ question, value question := by
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun draw _ => sum_shiftedQuestion _ value
    _ = _ := by rw [Finset.sum_const, nsmul_eq_mul, Finset.card_univ]

/-- **Over all draws the mean loss of a batch is the loss on the full table.** The windows may stand
at any places. -/
theorem sum_draws_batchLoss [Nonempty position] (activation : ℝ → ℝ) (target : Question → ZMod 97)
    (count : ℕ) (places : ℕ → position → ℕ) (step : ℕ)
    (parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :
    ∑ draw, batchLoss activation (trainingBatches (questionLesson target) count places draw step)
        parameters =
      Fintype.card (Shuffle × PairShuffle) * batchLoss activation (fullTable target)
        parameters := by
  set value : Question → ℝ := fun question => crossEntropy (lessonLogits activation
    (WithLp.ofLp parameters) (questionLesson target question)) (residueToken (target question))
  have batch (draw : Shuffle × PairShuffle) : batchLoss activation
      (trainingBatches (questionLesson target) count places draw step) parameters =
        (∑ place, value (seenAt count (places step place) draw)) / Fintype.card position := rfl
  have full : batchLoss activation (fullTable target) parameters =
      (∑ question, value question) / Fintype.card Question := rfl
  have windows : (0 : ℝ) < Fintype.card position := Nat.cast_pos.2 Fintype.card_pos
  have triples : (0 : ℝ) < Fintype.card Question := Nat.cast_pos.2 Fintype.card_pos
  have each (place : position) : ∑ draw, value (seenAt count (places step place) draw) =
      Fintype.card (Shuffle × PairShuffle) * (∑ question, value question) /
        Fintype.card Question :=
    eq_div_of_mul_eq triples.ne' ((mul_comm _ _).trans (sum_draws_seenAt count _ value))
  simp only [batch, full]
  rw [← Finset.sum_div, Finset.sum_comm, Finset.sum_congr rfl fun place _ => each place,
    Finset.sum_const, nsmul_eq_mul, Finset.card_univ, mul_div_cancel_left₀ _ windows.ne',
    mul_div_assoc]

/-- **Over all draws the mean gradient of a batch is that of the full table.** -/
theorem sum_draws_gradient [Nonempty position] {activation : ℝ → ℝ}
    (smooth : ∀ value, AnalyticAt ℝ activation value) (target : Question → ZMod 97) (count : ℕ)
    (places : ℕ → position → ℕ) (step : ℕ) (weights : Weights (divisionShape shape))
    (coordinate : Coordinate (divisionShape shape)) :
    ∑ draw, gradient (batchLoss activation (trainingBatches (questionLesson target) count places
        draw step)) (WithLp.toLp 2 weights) coordinate =
      Fintype.card (Shuffle × PairShuffle) * gradient (batchLoss activation (fullTable target))
        (WithLp.toLp 2 weights) coordinate := by
  have parts := HasDerivAt.fun_sum fun (draw : Shuffle × PairShuffle) (_ : draw ∈ Finset.univ) =>
    hasDerivAt_one_number (analyticAt_batchLoss smooth (trainingBatches
      (questionLesson (shape := shape) target) count places draw step)
        (WithLp.toLp 2 weights)).differentiableAt coordinate
  have whole := (hasDerivAt_one_number (analyticAt_batchLoss smooth
    (fullTable (shape := shape) target) (WithLp.toLp 2 weights)).differentiableAt
      coordinate).const_mul (Fintype.card (Shuffle × PairShuffle) : ℝ)
  simp only [sum_draws_batchLoss] at parts
  exact parts.unique whole

/-- There are draws. -/
theorem card_draws_pos : 0 < Fintype.card (Shuffle × PairShuffle) := Fintype.card_pos

/-! The witness: a batch of `2048` windows at any places, with `500` hidden pairs, for SiLU. -/

example (places : ℕ → Fin 2048 → ℕ) (weights : Weights trainedShape)
    (coordinate : Coordinate trainedShape) := sum_draws_gradient (shape := trainedShape)
  Landscape.Neural.analyticAt_silu answer 500 places 1 weights coordinate

example (draw : Shuffle × PairShuffle) :=
  seenAt_movedDraw (pairOf_shifted ((1, 2), -1)) 500 7 draw

end Transformer.CapriMilli.Renaming
