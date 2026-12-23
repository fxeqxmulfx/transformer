module

public import Transformer.CapriMilli.V3.ExistsBlocks

/-!
# Weights that answer: the logits in the limit

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, at one pass, on the
checkpoint of `ExistsWeights.lean`. After all blocks the third row holds the letter of `c`, the
letter of the answer, the slots of the table's row of `c`, and two slots that no row of the table
uses. Its products with the table's rows are the limits of the logits (`tendsto_questionLogits`):
`letter · push` for the answer, `letter²` for the class `c`, and for every class a constant `1` and
a term of size `small²`.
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
      (block = 0 → ∀ scale position, current scale position =
        tableRow (plan.weights activationBound scale) (questionTokens question position)))
    ⟨tendsto_const_nhds.congr fun scale => (start scale).symm, fun _ _ _ => rfl⟩
    fun block current holds =>
      ⟨tendsto_visit question fits bound_pos holds.1 holds.2, fun absurd => by omega⟩
  refine folded.1.congr fun scale => ?_
  rw [← foldl_family (fun scale current block =>
    visit activationBound (plan.weights activationBound scale) block current)]
  have passes : ((divisionShape shape).passes : ℕ) = 1 := by
    rw [show (divisionShape shape).passes = 1 from one_pass, PNat.one_coe]
  rw [hidden, passes, Function.iterate_one]
  rfl

theorem limitRow_exponent (block : ℕ) : plan.limitRow question block (.inr .exponent) =
    plan.small * plan.logarithm question.2 := by
  induction block with
  | zero => rfl
  | succ block step =>
    have attention : (if block = 0 then plan.attended question else 0) (.inr .exponent) = 0 := by
      split_ifs <;> simp [attended]
    simp only [limitRow, Pi.add_apply, step, attention, Pi.smul_apply,
      stage_slot (by decide : Slot.exponent ≠ .quotient), smul_zero, add_zero]

attribute [local instance] fact97 in
/-- After block `3` the row holds the letters of `c` and of the answer. -/
theorem limitRow_letter (block : ℕ) (residue : ZMod 97) :
    plan.limitRow question (block + 4) (.inl residue) =
      (if residue = question.2 then plan.letter else 0) +
        if residue = answer question then plan.push else 0 := by
  have scale_ne := (writeScale_pos (divisionShape shape)).ne'
  have same : plan.read question 3 = plan.read question 2 := rfl
  have reduced : ((plan.read question 2 : ℕ) : ZMod 97) = answer question := by
    simp [read, answer, quotientOf]
  induction block with
  | zero =>
    have letter : ((plan.push / writeScale (divisionShape shape) : ℝ)) *
        writeScale (divisionShape shape) = plan.push := div_mul_cancel₀ _ scale_ne
    by_cases low : plan.read question 2 < 127 <;>
      by_cases first : plan.read question 0 < 127 <;>
      by_cases second : plan.read question 1 < 127 <;>
      simp [limitRow, stage, same, low, first, second, reduced, rowValues, attended,
        Pi.single_apply, mul_comm (writeScale (divisionShape shape)), letter]
  | succ block step =>
    rw [show block + 1 + 4 = (block + 4) + 1 from rfl, limitRow, Pi.add_apply, Pi.add_apply, step]
    simp [stage]

/-- **The limits of the logits**: `letter · push` for the answer, `letter²` for the class `c`, and
for every class `1` and a term of size `small²`. -/
theorem tendsto_questionLogits (one_pass : shape.passes = 1) (blocks : 4 ≤ (shape.layers : ℕ))
    (fits : plan.Fits) (bound_pos : 0 < activationBound) (candidate : ZMod 97) :
    Tendsto (fun scale => questionLogits activationBound (plan.weights activationBound scale)
      question (residueToken candidate)) atTop
      (𝓝 ((if candidate = question.2 then plan.letter ^ 2 else 0) +
        (if candidate = answer question then plan.letter * plan.push else 0) + 1 +
        plan.small ^ 2 * (plan.logarithm question.2 * plan.logarithm candidate +
          question.2.val * candidate.val))) := by
  obtain ⟨rest, layers⟩ := Nat.exists_eq_add_of_le' blocks
  have stream := tendsto_hidden question one_pass fits bound_pos
  have product := tendsto_finsetSum (Finset.univ (α := Capri.Channel (divisionShape shape).toShape))
    fun channel _ => (tendsto_pi_nhds.1 stream channel).mul_const
      (spread plan.channels (plan.rowValues candidate) channel)
  have value : ∑ channel, spread plan.channels (plan.limitRow question (shape.layers : ℕ)) channel *
      spread plan.channels (plan.rowValues candidate) channel =
      (if candidate = question.2 then plan.letter ^ 2 else 0) +
        (if candidate = answer question then plan.letter * plan.push else 0) + 1 +
        plan.small ^ 2 * (plan.logarithm question.2 * plan.logarithm candidate +
          question.2.val * candidate.val) := by
    have summand := limitMiddle_summand (plan := plan) question (rest + 4)
    have constant := limitMiddle_constant (plan := plan) question (rest + 4)
    simp only [limitMiddle, Nat.add_eq_zero_iff, OfNat.ofNat_ne_zero, and_false, ite_false,
      add_zero] at summand constant
    rw [sum_spread_mul, layers]
    simp only [spread_apply, sum_place, rowValues, limitRow_letter, limitRow_exponent, summand,
      constant, mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    split_ifs <;> ring
  rw [← value]
  refine product.congr fun scale => ?_
  rw [questionLogits, logits, tiedReadout,
    tableRow_weights plan activationBound scale candidate (fits.rowValues_below candidate)]

end Plan

end Transformer.CapriMilli.V3
