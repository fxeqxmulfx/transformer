module

public import Transformer.CapriMilli.V3.ExistsBlocks

/-!
# Weights that answer: the logits in the limit

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, at one pass, on the
checkpoint of `ExistsWeights.lean`. After all blocks the third row holds the letter of the
answer, the slots of the table's row of `c`, and two slots that no row of the table uses. Its
products with the table's rows are the limits of the logits (`tendsto_questionLogits`): `1` and a
term of size `small²` for every class, and `letter · push` times the product of the letters of the
class and of the answer, which is `1` for the answer and at most `0` for the others.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Capri (Row Token)
open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Landscape.Neural (tiedReadout)

/-- A property that holds before the first block and passes through each block holds after all. -/
theorem foldl_finRange_induction {state : Type*} (count : ℕ) (step : state → Fin count → state)
    (motive : ℕ → state → Prop) {initial : state} (base : motive 0 initial)
    (next : ∀ (block : Fin count) current, motive block current →
      motive (block + 1) (step current block)) :
    motive count ((List.finRange count).foldl step initial) := by
  induction count with
  | zero => simpa using base
  | succ count induct =>
    rw [List.finRange_succ_last, List.foldl_append, List.foldl_map]
    exact next (Fin.last count) _ (induct (fun current block => step current block.castSucc)
      fun block current holds => next block.castSucc current holds)

/-- Running a family of steps on a family of states, one parameter at a time. -/
theorem foldl_family {parameter state index : Type*} (step : parameter → state → index → state)
    (list : List index) (initial : parameter → state) :
    (fun point => list.foldl (step point) (initial point)) =
      list.foldl (fun current block point => step point (current point) block) initial := by
  induction list generalizing initial with
  | nil => rfl
  | cons block list induct => exact induct fun point => step point (initial point) block

namespace Plan

variable {shape : Shape} {plan : Plan shape} {activationBound : ℝ} (question : Question)

/-- **The third row after the whole pass.** -/
theorem tendsto_hidden (one_pass : shape.passes = 1) (fits : plan.Fits)
    (bound_pos : 0 < activationBound) :
    Tendsto (fun scale => hidden activationBound (plan.weights activationBound scale)
      (questionTokens question) 2) atTop
      (𝓝 (spread plan.channels (plan.limitRow question (shape.layers : ℕ)))) := by
  have start (scale : ℝ) := tableRow_weights plan activationBound scale question.2
    (fits.rowValues_below question.2)
  have folded := foldl_finRange_induction (shape.layers : ℕ)
    (step := fun (current : ℝ → Fin 3 → Row (divisionShape shape).toShape ℝ) block scale =>
      visit activationBound (plan.weights activationBound scale) block (current scale))
    (initial := fun scale position =>
      tableRow (plan.weights activationBound scale) (questionTokens question position))
    (motive := fun block current =>
      Tendsto (fun scale => current scale 2) atTop
        (𝓝 (spread plan.channels (plan.limitRow question block))) ∧
      (∀ scale position, current scale position (plan.channels (.inr .constant)) = 1) ∧
      (block = 0 → ∀ scale position, current scale position =
        tableRow (plan.weights activationBound scale) (questionTokens question position)))
    ⟨tendsto_const_nhds.congr fun scale => (start scale).symm, fun scale position => by
      obtain ⟨residue, token⟩ : ∃ residue, questionTokens (shape := shape) question position =
          residueToken residue := by fin_cases position <;> exact ⟨_, rfl⟩
      rw [token, tableRow_weights _ _ _ _ (fits.rowValues_below residue), spread_apply, rowValues],
      fun _ _ _ => rfl⟩
    fun block current holds =>
      ⟨tendsto_visit question fits bound_pos holds.1 holds.2.1 holds.2.2, fun scale position =>
        (visit_constant scale block (current scale) position).trans (holds.2.1 scale position),
        fun absurd => by omega⟩
  refine folded.1.congr fun scale => ?_
  rw [← foldl_family (fun scale current block =>
    visit activationBound (plan.weights activationBound scale) block current)]
  have passes : ((divisionShape shape).passes : ℕ) = 1 := by
    rw [show (divisionShape shape).passes = 1 from one_pass, PNat.one_coe]
  rw [hidden, passes, Function.iterate_one]
  rfl

/-- The product of the third row after the whole pass and the row of a class. -/
theorem sum_limitRow_mul (blocks : 4 ≤ (shape.layers : ℕ)) (candidate : ZMod 97) :
    ∑ channel, spread plan.channels (plan.limitRow question (shape.layers : ℕ)) channel *
      spread plan.channels (plan.rowValues candidate) channel =
      plan.letter * plan.push * ∑ index, code (answer question) index * code candidate index + 1 +
        plan.small ^ 2 * (plan.logarithm question.2 * plan.logarithm candidate +
          question.2.val * candidate.val) := by
  obtain ⟨rest, layers⟩ := Nat.exists_eq_add_of_le' blocks
  have slot {name : Slot} (first : name ≠ .difference) (second : name ≠ .quotient) :=
    limitRow_slot (plan := plan) question first second (rest + 4)
  have spelled : ∑ index, plan.push * code (answer question) index *
      (plan.letter * code candidate index) = plan.letter * plan.push *
        ∑ index, code (answer question) index * code candidate index := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun index _ => by ring
  rw [sum_spread_mul, layers]
  simp only [spread_apply, sum_place, limitRow_letter,
    slot (by decide : Slot.constant ≠ .difference) (by decide),
    slot (by decide : Slot.exponent ≠ .difference) (by decide),
    slot (by decide : Slot.summand ≠ .difference) (by decide), rowValues, spelled]
  ring

/-- **The limits of the logits.** -/
theorem tendsto_questionLogits (one_pass : shape.passes = 1) (blocks : 4 ≤ (shape.layers : ℕ))
    (fits : plan.Fits) (bound_pos : 0 < activationBound) (candidate : ZMod 97) :
    Tendsto (fun scale => questionLogits activationBound (plan.weights activationBound scale)
      question (residueToken candidate)) atTop
      (𝓝 (plan.letter * plan.push *
          ∑ index, code (answer question) index * code candidate index + 1 +
        plan.small ^ 2 * (plan.logarithm question.2 * plan.logarithm candidate +
          question.2.val * candidate.val))) := by
  have stream := tendsto_hidden question one_pass fits bound_pos
  have product := tendsto_finsetSum (Finset.univ (α := Capri.Channel (divisionShape shape).toShape))
    fun channel _ => (tendsto_pi_nhds.1 stream channel).mul_const
      (spread plan.channels (plan.rowValues candidate) channel)
  rw [← sum_limitRow_mul question blocks]
  refine product.congr fun scale => ?_
  rw [questionLogits, logits, tiedReadout,
    tableRow_weights plan activationBound scale candidate (fits.rowValues_below candidate)]

end Plan

end Transformer.CapriMilli.V3
