module

public import Transformer.CapriMilli.V3.SpreadLimit

/-!
# Weights with a small spread in every cell exist at the shape of the recorded runs

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference` and `train_division`. The
theorems are not in the source.

The condition of `SpreadCells.lean`, in the form by norms and asked of all cells (`SmallSpread`), is
not empty: at the shape of the recorded runs, 4 blocks, 128 channels, 4 heads, 128 units and one
pass, there are weights that satisfy it (`exists_trained_smallSpread`). So they answer all `903264`
triples right as soon as one triple is seen in every cell
(`exists_trained_card_answersRight`).

What this does not say. The weights are written by hand (`ExistsWeights.lean`), with a limit at the
end, so their size is not bounded, and nothing here says that training comes near them. Whether the
weights at the end of a run satisfy the condition is a question for a measurement.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Capri (rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open scoped RealInnerProductSpace

variable {shape : Shape} {activationBound : ℝ}

open Plan in
/-- **Weights with a small spread in every cell exist** at every shape with room enough: at least 4
blocks, 4 heads of 25 channels, 128 units and one pass. -/
theorem exists_smallSpread (one_pass : shape.passes = 1) (blocks : 4 ≤ (shape.layers : ℕ))
    (heads : 4 ≤ (shape.heads : ℕ)) (headWidth : 25 ≤ shape.headWidth)
    (units : 128 ≤ shape.projectedWidth) (bound_pos : 0 < activationBound) :
    ∃ weights : Weights (divisionShape shape), (∀ band, weights (.offset band) = 0) ∧
      (∀ block head, weights (.gain block head) = 1) ∧ SmallSpread activationBound weights := by
  have layers_ge : (4 : ℝ) ≤ (shape.layers : ℕ) := by exact_mod_cast blocks
  have width_ge : (100 : ℝ) ≤ shape.width := by exact_mod_cast Nat.mul_le_mul heads headWidth
  have root : (1 / √(shape.layers : ℕ) : ℝ) ^ 2 = 1 / (shape.layers : ℕ) := by
    rw [div_pow, one_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
  have share_le : 1 / (shape.layers : ℝ) ≤ 1 / 4 := one_div_le_one_div_of_le (by norm_num) layers_ge
  have share_pos : 0 < 1 / ((shape.layers : ℕ) : ℝ) := by positivity
  have cancel : ((shape.layers : ℕ) : ℝ) * (1 / (shape.layers : ℕ)) = 1 := by field_simp
  set constant := writeScale (divisionShape shape) * (400 / √rowEps) *
    (2 * √(divisionShape shape).width) + 49216 with constant_eq
  have constant_pos : 0 < constant := by
    have := writeScale_pos (divisionShape shape)
    positivity
  obtain ⟨plan, fits, letter, push, small_lt⟩ := exists_plan heads headWidth units
    (letter := 1 / √(shape.layers : ℕ)) (push := 1 / √(shape.layers : ℕ)) (by rw [root]; linarith)
    (by rw [one_pass, root, PNat.one_coe, Nat.cast_one, mul_one, cancel]; linarith)
    (by rw [one_pass, root, PNat.one_coe, Nat.cast_one, mul_one, mul_assoc, cancel]; linarith)
    (limit := min 1 (1 / (shape.layers : ℕ) / constant)) (by positivity)
  have small_pos := fits.small_pos
  have small_lt_one := small_lt.trans_le (min_le_left _ _)
  have small_mul := (lt_div_iff₀ constant_pos).1 (small_lt.trans_le (min_le_right _ _))
  have product : plan.letter * plan.push = 1 / (shape.layers : ℕ) := by
    rw [letter, push, ← pow_two, root]
  have strict (known question : Question) (same : cell known = cell question) (wrong : ZMod 97)
      (different : wrong ≠ answer known) : ‖plan.limitPoint known - plan.limitPoint question‖ *
        ‖plan.tablePoint (answer known) - plan.tablePoint wrong‖ <
          ⟪plan.limitPoint known, plan.tablePoint (answer known) - plan.tablePoint wrong⟫ := by
    have distance := norm_limitPoint_sub_le blocks small_pos.le same
    have margins := le_inner_limitPoint one_pass blocks fits (product ▸ share_pos.le) known
      different
    have gap := (norm_answerGap_lt (plan.weights activationBound 0) known wrong).le
    rw [answerGap, answerRow_weights fits, answerRow_weights fits] at gap
    have bound := mul_le_mul distance gap (norm_nonneg _) ((norm_nonneg _).trans distance)
    refine (bound.trans_lt ?_).trans_le margins
    rw [product]
    have square : plan.small ^ 2 ≤ plan.small := by nlinarith
    have expand : plan.small * constant = writeScale (divisionShape shape) *
        (400 * plan.small / √rowEps) * (2 * √(divisionShape shape).width) +
          plan.small * 49216 := by
      rw [constant_eq]
      ring
    linarith
  obtain ⟨scale, small⟩ := (eventually_smallSpread (tendsto_readoutRow one_pass fits bound_pos)
    (fun scale residue => answerRow_weights fits scale residue) strict).exists
  exact ⟨plan.weights activationBound scale, fun _ => rfl, fun _ _ => rfl, small⟩

/-- **At the shape of the recorded runs some weights have a small spread in every cell**, for every
positive bound of the activation, with offsets `0` and gains `1`. The weights are not those of a
run. -/
theorem exists_trained_smallSpread (bound_pos : 0 < activationBound) :
    ∃ weights : Weights trainedShape, (∀ band, weights (.offset band) = 0) ∧
      (∀ block head, weights (.gain block head) = 1) ∧
        SmallSpread (shape := trainedShape) activationBound weights :=
  exists_smallSpread (shape := trainedShape) rfl (by decide) (by decide) (by decide) (by decide)
    bound_pos

open scoped Classical in
/-- The condition at work: these weights answer all `903264` triples right, by
`card_answersRight_of_spread` from the triples `(x, 1, c)` alone. -/
theorem exists_trained_card_answersRight (bound_pos : 0 < activationBound) :
    ∃ weights : Weights trainedShape, Fintype.card {question //
      AnswersRight (shape := trainedShape) activationBound weights question} = 903264 := by
  obtain ⟨weights, _, _, small⟩ := exists_trained_smallSpread bound_pos
  exact ⟨weights, card_answersRight_of_spread (seen := Set.range unitTriple) fun question =>
    ⟨unitTriple (cell question), ⟨_, rfl⟩, cell_unitTriple _,
      small _ question (cell_unitTriple _)⟩⟩

example := exists_trained_smallSpread (activationBound := 6) (by norm_num)

example := exists_trained_card_answersRight (activationBound := 6) (by norm_num)

end Transformer.CapriMilli.V3
