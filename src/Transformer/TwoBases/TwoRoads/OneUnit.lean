module

public import Transformer.TwoBases.TwoRoads.Products

/-!
# A road with one unit at work

Source: `experiments/capri_milli_convergence/tracks/roads.md`; a tool of `Legendre` and `Sine`.

`oneUnit here one two three` sets the parts of the unit `here` and leaves all others at `0`. Its
scores are one product (`roadScores_oneUnit`), and the square of its size is the sum of the squares
of the three parts (`norm_sq_oneUnit`).
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace

variable {unit place first second third : Type*} [DecidableEq unit]

/-- **The weights with one unit at work**, given by its three parts. All else is `0`. -/
def oneUnit (here : unit) (one : first → ℝ) (two : second → ℝ) (three : third → ℝ) :
    RoadWeights unit first second third :=
  WithLp.toLp 2 fun
    | (which, .inl spot) => if which = here then one spot else 0
    | (which, .inr (.inl spot)) => if which = here then two spot else 0
    | (which, .inr (.inr spot)) => if which = here then three spot else 0

variable (here : unit) (one : first → ℝ) (two : second → ℝ) (three : third → ℝ)

lemma firstPart_oneUnit (which : unit) :
    firstPart (oneUnit here one two three) which = if which = here then one else 0 := by
  funext spot
  change (if which = here then one spot else 0) = _
  split_ifs <;> rfl

lemma secondPart_oneUnit (which : unit) :
    secondPart (oneUnit here one two three) which = if which = here then two else 0 := by
  funext spot
  change (if which = here then two spot else 0) = _
  split_ifs <;> rfl

lemma thirdPart_oneUnit (which : unit) :
    thirdPart (oneUnit here one two three) which = if which = here then three else 0 := by
  funext spot
  change (if which = here then three spot else 0) = _
  split_ifs <;> rfl

variable [Fintype unit]

/-- Its scores are one product. -/
lemma roadScores_oneUnit (cut : place ≃ first × second × third) :
    roadScores cut (oneUnit here one two three) = product cut one two three := by
  rw [roadScores_eq_sum, sum_eq_single here (fun which _ other => ?_)
    fun absent => (absent (mem_univ _)).elim]
  · simp [firstPart_oneUnit, secondPart_oneUnit, thirdPart_oneUnit]
  · ext spot
    simp [firstPart_oneUnit, other, product]

variable [Fintype first] [Fintype second] [Fintype third]

lemma realSize_ite {index : Type*} [Fintype index] (chosen : Prop) [Decidable chosen]
    (part : index → ℝ) :
    realSize (if chosen then part else 0) ^ 2 = if chosen then realSize part ^ 2 else 0 := by
  split_ifs
  · rfl
  · simp [realSize]

/-- The square of its size is that of its three parts. -/
lemma norm_sq_oneUnit : ‖oneUnit here one two three‖ ^ 2 =
    realSize one ^ 2 + realSize two ^ 2 + realSize three ^ 2 := by
  rw [norm_sq_weights]
  simp only [firstPart_oneUnit, secondPart_oneUnit, thirdPart_oneUnit, realSize_ite,
    sum_add_distrib, sum_ite_eq', mem_univ, ite_true]

/-- A function over the root of the sum of its squares has the size `1`. -/
lemma realSize_div {index : Type*} [Fintype index] {part : index → ℝ} {square : ℝ}
    (square_pos : 0 < square) (total : ∑ place, part place ^ 2 = square) :
    realSize (fun place => part place / √square) = 1 := by
  simp only [realSize, div_pow, ← sum_div, total, Real.sq_sqrt square_pos.le]
  rw [div_self square_pos.ne', Real.sqrt_one]

end Transformer.TwoBases.TwoRoads
