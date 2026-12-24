module

public import Transformer.CapriMilli.Wide.JointBlocksAnswers

/-!
# A much wider Capri-Milli, all weights trained together: how many blocks

`released_training_answers` in `JointBlocksAnswers.lean` leaves out the draws whose table is one of
those for which nearly best writes are not enough. Here the number of blocks makes them few.

* `all_weights_training_answers`: with the variance `1 / width` of the table, as in the program, and
  enough blocks, every question is answered right with a probability as near to `1` as one likes.
  The number of blocks serves all widths.
* `twenty_seven_blocks_released_answers`: `27` blocks at the recorded `128` channels, with
  the probability `449 / 450` at least.

What is chosen by hand is listed at the head of `JointBlocksAnswers.lean`: which matrices are `0` at
the beginning, that the matrix `Down` of a block takes its drawn value at the beginning of its
stage, the slow paces of the other weights, the weight decay of each stage, `903264` units or more,
and plain gradient descent on all questions. The number of units is far from the recorded `128`.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3`; the start is `initial` in `experiments/capri_milli_v2/capri_milli_v2.cu`, which
v3 shares.
-/

@[expose] public section

open MeasureTheory
open Transformer.CapriMilli.V3
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw isProbabilityMeasure_initialLaw
  undecayedStart)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- **With enough blocks: with a probability as near to `1` as one likes.** The table has the
variance `1 / width`, as in the program, and the matrices any positive variances. One number of
blocks serves every width. -/
theorem all_weights_training_answers {chance : ENNReal} (chance_pos : 0 < chance) :
    ∃ least : ℕ, ∀ shape : Shape, shape.passes = 1 → least ≤ shape.layers → 97 < shape.width →
      903264 ≤ shape.projectedWidth → ∀ activationBound > (0 : ℝ), ∃ rateBound > (0 : ℝ),
      ∀ rate, 0 < rate → rate < rateBound → ∀ variance : Coordinate (divisionShape shape) → NNReal,
      (∀ coordinate, decays coordinate → 0 < variance coordinate) →
      (∀ token channel, variance (.table token channel) = 1 / shape.width) →
      ∃ decay : ℕ → ℝ, (∀ stage, 0 < decay stage) ∧ ∃ steps : ℕ → ℕ, ∃ paceBound > (0 : ℝ),
      initialLaw decays variance (undecayedStart (divisionShape shape)) {draw |
          ∀ pace, SlowOthers paceBound pace → ∀ question, LargestLogit activationBound
            (releasedRun activationBound ⟨rate, decay, steps⟩ pace draw shape.layers) question}ᶜ ≤
        chance := by
  have half_pos := ENNReal.half_pos chance_pos.ne'
  obtain ⟨least, enough⟩ := exists_blocks_enoughStages_everyWidth half_pos.ne'
  refine ⟨least, fun shape one_pass many room units activationBound bound_pos => ?_⟩
  obtain ⟨rateBound, rateBound_pos, rates⟩ :=
    released_training_answers one_pass room units bound_pos
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt variance variance_pos table => ?_⟩
  obtain ⟨decay, decay_pos, steps, paceBound, paceBound_pos, right⟩ :=
    rates rate rate_pos rate_lt variance variance_pos _ half_pos
  exact ⟨decay, decay_pos, steps, paceBound, paceBound_pos, right.trans
    ((add_le_add_left (enough shape room.le one_pass many variance _ table) _).trans
      (ENNReal.add_halves chance).le)⟩

/-- **`27` blocks at the recorded `128` channels**: all weights may train at every step, those
other than one matrix `Down` slowly, and every question is answered right with the probability
`449 / 450` at least. The recorded network has `4` blocks and `128` units, not `903264`. -/
theorem twenty_seven_blocks_released_answers (width : shape.width = 128)
    (one_pass : shape.passes = 1) (many : 27 ≤ (shape.layers : ℕ))
    (units : 903264 ≤ shape.projectedWidth) {activationBound : ℝ}
    (bound_pos : 0 < activationBound) :
    ∃ rateBound > (0 : ℝ), ∀ rate, 0 < rate → rate < rateBound →
      ∀ variance : Coordinate (divisionShape shape) → NNReal,
      (∀ coordinate, decays coordinate → 0 < variance coordinate) →
      (∀ token channel, variance (.table token channel) = 1 / 128) →
      ∃ decay : ℕ → ℝ, (∀ stage, 0 < decay stage) ∧ ∃ steps : ℕ → ℕ, ∃ paceBound > (0 : ℝ),
      initialLaw decays variance (undecayedStart (divisionShape shape)) {draw |
          ∀ pace, SlowOthers paceBound pace → ∀ question, LargestLogit activationBound
            (releasedRun activationBound ⟨rate, decay, steps⟩ pace draw shape.layers) question}ᶜ ≤
        1 / 450 := by
  obtain ⟨rateBound, rateBound_pos, rates⟩ :=
    released_training_answers one_pass (by omega) units bound_pos
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt variance variance_pos table => ?_⟩
  obtain ⟨decay, decay_pos, steps, paceBound, paceBound_pos, right⟩ :=
    rates rate rate_pos rate_lt variance variance_pos (1 / 900) (by simp)
  refine ⟨decay, decay_pos, steps, paceBound, paceBound_pos, right.trans
    ((add_le_add_left (twenty_seven_enoughStages width one_pass many table _) _).trans
      (le_of_eq ?_))⟩
  rw [← ENNReal.add_div, ENNReal.div_eq_div_iff] <;> norm_num

/-! The witnesses: the probability `1 / 100` for the first theorem, whose conditions on the network
are met in `MainOneDraw.lean`; and `27` blocks of `4` heads and `16` bands with one unit for each
question, the bound `6` of the activation and the variances of the program. -/

example := all_weights_training_answers (chance := 1 / 100) (by simp)

example : ∃ rate > (0 : ℝ), ∃ decay : ℕ → ℝ, ∃ steps : ℕ → ℕ, ∃ paceBound > (0 : ℝ), ∃ draw,
    ∀ pace, SlowOthers paceBound pace → ∀ question, LargestLogit 6
      (releasedRun (shape := wideShape) 6 ⟨rate, decay, steps⟩ pace draw 27) question := by
  have units : 0 < wideShape.projectedWidth := show 0 < 903264 by norm_num
  obtain ⟨rateBound, rateBound_pos, rates⟩ := twenty_seven_blocks_released_answers
    (shape := wideShape) rfl rfl le_rfl le_rfl (activationBound := 6) (by norm_num)
  obtain ⟨decay, -, steps, paceBound, paceBound_pos, right⟩ := rates _ (half_pos rateBound_pos)
    (half_lt_self rateBound_pos) (programVariance _)
    (fun coordinate _ => programVariance_pos units coordinate)
      fun _ _ => rfl
  have := isProbabilityMeasure_initialLaw decays (programVariance (divisionShape wideShape))
    (undecayedStart (divisionShape wideShape))
  exact ⟨_, half_pos rateBound_pos, decay, steps, paceBound, paceBound_pos,
    exists_of_measure_compl_lt_one
      (right.trans_lt (ENNReal.div_lt_of_lt_mul (by norm_num)))⟩

end Transformer.CapriMilli.Wide
