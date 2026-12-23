module

public import Transformer.CapriMilli.V3.Clock
public import Transformer.CapriMilli.V3.SpreadExists
public import Transformer.CapriMilli.V3.StaysRight
public import Transformer.Grokking.Protocol.AdamConvergence.RegionNetwork

/-!
# Capri-Milli v3: two conditions on weights that make every answer right

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference` and `train_division`; the
README of v3, *Pairs never met in training*, for the pairs `(a / b, c)`;
`experiments/capri_milli_mixed/README.md`, § *Reading a trained model*, for the clock. The
conditions are not in those files; they join `SpreadCells` and `TwoBases.ConditionClock`.

`rightWeights` is the set of the weights that answer all `903264` triples right, seen or not. Each
of these conditions on given weights puts them in it:

* `SeenSpread`: every triple shares its cell `(a / b, c)` with a seen triple whose margin over each
  wrong residue is more than the distance of the two rows that the readout sees, times the length of
  the gap in the table (`mem_rightWeights_of_seenSpread`);
* `ClockBeatsRest`: the clock, the mean score at each distance from the answer, puts the answer
  above every other distance by more than the rest ever gives a candidate over the answer
  (`mem_rightWeights_of_clockBeatsRest`).

A region of weights in which every point has one of the two is therefore a region of right weights
(`subset_rightWeights`), as `RightAnswers` asks for.

**What is known.** Both can be computed for given weights, but only from the scores of all triples,
which is the price of the answers themselves. Both hold for some hand-written weights of the trained
shape with offsets `0` and gains `1` (`exists_trained_seenSpread` here, `exists_trained_clock` in
`RightClock`). Neither is necessary. No theorem says that training reaches weights with either one.
The measurement in `experiments/capri_milli_conditions` found the spread condition in no file, and
the clock condition in six files at the end of one run, all of them after every answer was right;
see `RightAnswers`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.FlatSpectrum.DivisionSum (Question answer card_question)
open Grokking.Protocol.AdamConvergence (rightWeights)
open TwoBases

variable {shape : Shape} {activationBound : ℝ}

/-- **The spread condition**: every triple has a seen triple in its cell whose margins exceed the
distance of the two rows times the gaps of the table. A seen triple serves itself when its margins
are positive. -/
def SeenSpread (activationBound : ℝ) (seen : Finset Question)
    (weights : Weights (divisionShape shape)) : Prop :=
  ∀ question, ∃ known ∈ seen, cell known = cell question ∧ ∀ wrong, wrong ≠ answer known →
    ‖readoutRow activationBound weights known - readoutRow activationBound weights question‖ *
      ‖answerGap weights known wrong‖ < margin activationBound weights known wrong

/-- **The clock condition**: at every distance from the answer the clock's gap is more than some
`spread`, and the rest gives no candidate of any triple more than `spread` over the answer. -/
def ClockBeatsRest (activationBound : ℝ) (weights : Weights (divisionShape shape)) : Prop :=
  ∃ spread, (∀ question candidate,
    clockRest answer (questionScores activationBound weights) question candidate -
      clockRest answer (questionScores activationBound weights) question (answer question) ≤
        spread) ∧ ∀ distance, distance ≠ 0 →
    spread < clockMean answer (questionScores activationBound weights) 0 -
      clockMean answer (questionScores activationBound weights) distance

/-- The three ways to say that a triple is answered right are one. -/
theorem answersRight_iff_rightAt {weights : Weights (divisionShape shape)} {question : Question} :
    AnswersRight activationBound weights question ↔
      RightAt answer (questionScores activationBound weights) question :=
  (answersRight_iff activationBound weights question).trans rightAt_questionScores.symm

/-- **The spread condition answers all `903264` triples right.** -/
theorem mem_rightWeights_of_seenSpread {seen : Finset Question}
    {point : EuclideanSpace ℝ (Coordinate (divisionShape shape))}
    (spread : SeenSpread activationBound seen (WithLp.ofLp point)) :
    point ∈ rightWeights shape activationBound := fun question =>
  answersRight_of_cells (seen := (seen : Set Question)) (questions := Set.univ)
    (fun other _ => spread other) question trivial

/-- **The clock condition answers all `903264` triples right.** -/
theorem mem_rightWeights_of_clockBeatsRest
    {point : EuclideanSpace ℝ (Coordinate (divisionShape shape))}
    (clock : ClockBeatsRest activationBound (WithLp.ofLp point)) :
    point ∈ rightWeights shape activationBound := fun question =>
  let ⟨_, below, gap⟩ := clock
  answersRight_iff_rightAt.2 (right_of_rest_sub_lt (below question) gap)

/-- **A region whose points have the spread condition or the clock condition is a region of right
weights.** -/
theorem subset_rightWeights {seen : Finset Question}
    {region : Set (EuclideanSpace ℝ (Coordinate (divisionShape shape)))}
    (conditions : ∀ point ∈ region, SeenSpread activationBound seen (WithLp.ofLp point) ∨
      ClockBeatsRest activationBound (WithLp.ofLp point)) :
    region ⊆ rightWeights shape activationBound := fun point member =>
  (conditions point member).elim mem_rightWeights_of_seenSpread mem_rightWeights_of_clockBeatsRest

/-- **When all triples are seen, the spread condition says no more than right answers**: each triple
is its own seen triple. The condition adds something only for unseen triples. -/
theorem seenSpread_univ_iff {weights : Weights (divisionShape shape)} :
    SeenSpread activationBound Finset.univ weights ↔
      ∀ question, AnswersRight activationBound weights question := by
  refine ⟨fun spread => mem_rightWeights_of_seenSpread (point := WithLp.toLp 2 weights) spread,
    fun right question => ⟨question, by simp, rfl, fun wrong different => ?_⟩⟩
  rw [sub_self, norm_zero, zero_mul]
  exact right question wrong different

/-- **Weights with the spread condition exist at the trained shape**, with offsets `0` and gains
`1`, for all sets of seen triples with one in every cell at once. They are written by hand and not
those of a run. -/
theorem exists_trained_seenSpread (bound_pos : 0 < activationBound) :
    ∃ weights : Weights trainedShape, (∀ band, weights (.offset band) = 0) ∧
      (∀ block head, weights (.gain block head) = 1) ∧ ∀ seen : Finset Question,
        (∀ place, ∃ known ∈ seen, cell known = place) →
          SeenSpread (shape := trainedShape) activationBound seen weights := by
  obtain ⟨weights, offsets, gains, small⟩ := exists_trained_smallSpread bound_pos
  refine ⟨weights, offsets, gains, fun seen covers question => ?_⟩
  obtain ⟨known, known_mem, same⟩ := covers (cell question)
  exact ⟨known, known_mem, same, small known question same⟩

/-! The witnesses, at the trained shape with the bound `6` of the activation. The clock condition is
satisfied in `RightClock.lean`. -/

example := exists_trained_seenSpread (activationBound := 6) (by norm_num)

/-- All triples have one in every cell. -/
theorem exists_mem_univ_cell (place : ZMod 97 × ZMod 97) :
    ∃ known ∈ (Finset.univ : Finset Question), cell known = place :=
  ⟨unitTriple place, by simp, cell_unitTriple place⟩

example : ∃ point : EuclideanSpace ℝ (Coordinate trainedShape),
    point ∈ rightWeights trainedShape 6 ∧ {point} ⊆ rightWeights trainedShape 6 := by
  obtain ⟨weights, -, -, spread⟩ := exists_trained_seenSpread (activationBound := 6) (by norm_num)
  have holds := spread Finset.univ exists_mem_univ_cell
  refine ⟨WithLp.toLp 2 weights, mem_rightWeights_of_seenSpread (shape := trainedShape) holds,
    subset_rightWeights (shape := trainedShape) (seen := Finset.univ) fun point member => .inl ?_⟩
  rwa [Set.mem_singleton_iff.1 member]

end Transformer.CapriMilli.V3
