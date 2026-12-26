module

public import Transformer.CapriMilli.V3.ExistsPass

/-!
# Weights that answer every question

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference` and `train_division`: the
network Capri-Milli v3 on the task `(a / b + c) mod 97`.

`exists_weights_logits_code`: each residue has a letter, a signed unit vector, and for every shape
with room enough some weights give each class the logit `1 + letter · push · product`, up to any
tolerance, where `product` is that of the letters of the class and of the answer: `1` for the answer
and `0` or `-1` for another class.

`exists_weights_logits_near`: so for every shape with at least 4 blocks, 4 heads of 25 channels, 128
units and one pass, some weights give the answer of every one of the `903264` questions the logit
`1 + letter · push` and every other class at most `1`, up to any tolerance. The shape of the
recorded runs is among these shapes (`ExistsTrained.lean`). The offsets of LeRoPE are `0` and the
gains of the heads `1`, the values from which training starts, so the right point lies in the
support of the initial law on these coordinates. The network is that of the program with every part
in place: the tied normalized table, RMSNorm on every write, the turned queries and keys, the
softmax over the visible positions and bounded-silu.

What this does not say. The weights are written by hand (`ExistsWeights.lean`) and are not what
training finds; nothing here says that a run comes near them. They exist by a limit of large `Up`,
so there is no bound on their size: they may lie outside the box `decay · |weight| < 1` that
weight decay keeps a run in, unless the decay is small. The arithmetic is real, not that of the
program.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Capri (Channel HeadChannel)
open Grokking.FlatSpectrum.DivisionSum (Question answer)

variable {shape : Shape}

/-- Sizes that fit exist, with the small factor as small as desired. -/
theorem exists_plan (heads : 4 ≤ (shape.heads : ℕ)) (headWidth : 25 ≤ shape.headWidth)
    (units : 128 ≤ shape.projectedWidth) {letter push : ℝ}
    (letter_lt : letter ^ 2 + 1 < shape.width)
    (erased_lt : (shape.layers : ℕ) * (shape.passes : ℕ) * letter ^ 2 < 2 * shape.width)
    (push_lt : 2 * (shape.layers : ℕ) * (shape.passes : ℕ) * push ^ 2 < shape.width)
    {limit : ℝ} (limit_pos : 0 < limit) :
    ∃ plan : Plan shape, plan.Fits ∧ plan.letter = letter ∧ plan.push = push ∧
      plan.small < limit := by
  have card : Fintype.card (Channel (divisionShape shape).toShape) = shape.width :=
    card_channel (divisionShape shape)
  have pair : Fintype.card (Fin 2 × HeadChannel (divisionShape shape).toShape) =
      2 * shape.headWidth := by
    rw [Fintype.card_prod, Fintype.card_prod, Fintype.card_fin, Fintype.card_fin]
    rfl
  have wide : 100 ≤ shape.width := Nat.mul_le_mul heads headWidth
  obtain ⟨line⟩ := exists_quotientLine
  obtain ⟨channels⟩ : Nonempty (Place ↪ Channel (divisionShape shape).toShape) :=
    Function.Embedding.nonempty_of_card_le (by rw [card_place, card]; omega)
  obtain ⟨site⟩ : Nonempty (Fin 49 ↪ Fin 2 × HeadChannel (divisionShape shape).toShape) :=
    Function.Embedding.nonempty_of_card_le (by rw [pair, Fintype.card_fin]; omega)
  obtain ⟨differenceMix, difference_mixes⟩ :=
    exists_difference_mix (sharpness_pos (divisionShape shape) 2)
  obtain ⟨lastMix, last_mixes⟩ := exists_last_mix (sharpness_pos (divisionShape shape) 2)
  have scale_pos := writeScale_pos (divisionShape shape)
  have scale_sq : 2 * (shape.layers : ℕ) * (shape.passes : ℕ) *
      writeScale (divisionShape shape) ^ 2 = 1 := writeScale_sq (divisionShape shape)
  have width_pos : (0 : ℝ) < shape.width := by exact_mod_cast (by omega : 0 < shape.width)
  have fit {size : ℝ} (size_lt : 2 * (shape.layers : ℕ) * (shape.passes : ℕ) * size ^ 2 <
      shape.width) : (size / writeScale (divisionShape shape)) ^ 2 < shape.width := by
    rw [div_pow, div_lt_iff₀ (by positivity)]
    calc size ^ 2 = 2 * (shape.layers : ℕ) * (shape.passes : ℕ) * size ^ 2 *
          writeScale (divisionShape shape) ^ 2 := by linear_combination -size ^ 2 * scale_sq
      _ < shape.width * writeScale (divisionShape shape) ^ 2 := by gcongr
  have rows : ∀ᶠ small in 𝓝 (0 : ℝ),
      letter ^ 2 + 1 + (200 * small) ^ 2 + (96 * small) ^ 2 < shape.width :=
    (Continuous.tendsto (by fun_prop) 0).eventually_lt_const (by simpa using letter_lt)
  have quotients : ∀ᶠ small in 𝓝 (0 : ℝ),
      (96 * small / writeScale (divisionShape shape)) ^ 2 < shape.width :=
    (Continuous.tendsto (by fun_prop) 0).eventually_lt_const (by simpa using width_pos)
  obtain ⟨small, ⟨⟨row, quotient⟩, below⟩, positive⟩ :=
    (((((rows.and quotients).and (gt_mem_nhds limit_pos)).filter_mono nhdsWithin_le_nhds).and
      self_mem_nhdsWithin : ∀ᶠ small in 𝓝[>] (0 : ℝ), _)).exists
  refine ⟨⟨line, channels, site, differenceMix, lastMix, letter, push, small⟩,
    ⟨positive, heads, units, ?_, ?_, ?_, ?_, difference_mixes, last_mixes⟩,
    rfl, rfl, below⟩ <;> rw [card]
  · exact row
  · exact quotient
  · exact fit (by linarith)
  · exact fit push_lt

/-- With a small enough factor and a large enough scale the logits are near their limits, for all
questions and classes at once. -/
theorem Plan.exists_scale_near {plan : Plan shape} (small_pos : 0 < plan.small) {tolerance : ℝ}
    (small_lt : plan.small < min 1 (tolerance / 100000)) {logit : ℝ → Question → ZMod 97 → ℝ}
    (tends : ∀ question candidate, Tendsto (fun scale => logit scale question candidate) atTop
      (𝓝 (plan.letter * plan.push *
          ∑ index, code (answer question) index * code candidate index + 1 +
        plan.small ^ 2 * (plan.logarithm question.2 * plan.logarithm candidate +
          question.2.val * candidate.val)))) :
    ∃ scale, ∀ question candidate, |logit scale question candidate - (plan.letter * plan.push *
      ∑ index, code (answer question) index * code candidate index + 1)| < tolerance := by
  have near (question : Question) (candidate : ZMod 97) : ∀ᶠ scale in atTop,
      |logit scale question candidate - (plan.letter * plan.push *
        ∑ index, code (answer question) index * code candidate index + 1)| < tolerance := by
    refine ((tends question candidate).sub_const _).abs.eventually_lt_const ?_
    rw [add_sub_cancel_left]
    have first : (plan.logarithm question.2 * plan.logarithm candidate : ℝ) ≤ 200 * 200 := by
      exact_mod_cast Nat.mul_le_mul (plan.logarithm_le _) (plan.logarithm_le _)
    have second : (question.2.val * candidate.val : ℝ) ≤ 96 * 96 := by
      exact_mod_cast Nat.mul_le_mul (Nat.le_of_lt_succ (ZMod.val_lt _))
        (Nat.le_of_lt_succ (ZMod.val_lt _))
    rw [abs_of_nonneg (by positivity)]
    have small_lt_one := small_lt.trans_le (min_le_left _ _)
    have small_lt_tolerance := small_lt.trans_le (min_le_right _ _)
    calc plan.small ^ 2 * (plan.logarithm question.2 * plan.logarithm candidate +
          question.2.val * candidate.val : ℝ)
        ≤ plan.small * (200 * 200 + 96 * 96) := by
          gcongr
          nlinarith
      _ < tolerance := by linarith
  exact (eventually_all.2 fun question => eventually_all.2 (near question)).exists

/-- **Weights with prescribed logits.** For every shape with at least 4 blocks, 4 heads of 25
channels, 128 units and one pass, and all positive `letter` and `push` within the three bounds
below, some weights with offsets `0` and gains `1` give, on every question `(a, b, c)`, each class
the logit `1 + letter · push · product` with the product of its letter and the letter of the answer
`a / b + c`, up to any tolerance. -/
theorem exists_weights_logits_code (one_pass : shape.passes = 1)
    (blocks : 4 ≤ (shape.layers : ℕ)) (heads : 4 ≤ (shape.heads : ℕ))
    (headWidth : 25 ≤ shape.headWidth) (units : 128 ≤ shape.projectedWidth) {activationBound : ℝ}
    (bound_pos : 0 < activationBound) {letter push : ℝ} (letter_lt : letter ^ 2 + 1 < shape.width)
    (erased_lt : (shape.layers : ℕ) * letter ^ 2 < 2 * shape.width)
    (push_lt : 2 * (shape.layers : ℕ) * push ^ 2 < shape.width) {tolerance : ℝ}
    (tolerance_pos : 0 < tolerance) :
    ∃ weights : Weights (divisionShape shape), (∀ band, weights (.offset band) = 0) ∧
      (∀ block head, weights (.gain block head) = 1) ∧
        ∀ (question : Question) (candidate : ZMod 97),
        |questionLogits activationBound weights question (residueToken candidate) -
          (letter * push * ∑ index, code (answer question) index * code candidate index + 1)| <
            tolerance := by
  obtain ⟨plan, fits, rfl, rfl, small_lt⟩ := exists_plan heads headWidth units letter_lt
    (by rw [one_pass]; simpa using erased_lt) (by rw [one_pass]; simpa using push_lt)
    (limit := min 1 (tolerance / 100000)) (by positivity)
  obtain ⟨scale, close⟩ := plan.exists_scale_near fits.small_pos small_lt fun question candidate =>
    plan.tendsto_questionLogits question one_pass blocks fits bound_pos candidate
  exact ⟨plan.weights activationBound scale, fun _ => rfl, fun _ _ => rfl, close⟩

/-- **Weights with a gap between the answer and the rest.** At the shapes and sizes of
`exists_weights_logits_code`, some weights with offsets `0` and gains `1` give, on every question
`(a, b, c)`, the logit `1 + letter · push` to the answer `a / b + c` and at most `1` to every other
class, up to any tolerance. -/
theorem exists_weights_logits_near (one_pass : shape.passes = 1)
    (blocks : 4 ≤ (shape.layers : ℕ)) (heads : 4 ≤ (shape.heads : ℕ))
    (headWidth : 25 ≤ shape.headWidth) (units : 128 ≤ shape.projectedWidth) {activationBound : ℝ}
    (bound_pos : 0 < activationBound) {letter push : ℝ} (letter_pos : 0 < letter)
    (push_pos : 0 < push) (letter_lt : letter ^ 2 + 1 < shape.width)
    (erased_lt : (shape.layers : ℕ) * letter ^ 2 < 2 * shape.width)
    (push_lt : 2 * (shape.layers : ℕ) * push ^ 2 < shape.width) {tolerance : ℝ}
    (tolerance_pos : 0 < tolerance) :
    ∃ weights : Weights (divisionShape shape), (∀ band, weights (.offset band) = 0) ∧
      (∀ block head, weights (.gain block head) = 1) ∧ ∀ question : Question,
        |questionLogits activationBound weights question (residueToken (answer question)) -
          (1 + letter * push)| < tolerance ∧ ∀ candidate ≠ answer question,
            questionLogits activationBound weights question (residueToken candidate) <
              1 + tolerance := by
  obtain ⟨weights, offsets, gains, close⟩ := exists_weights_logits_code one_pass blocks heads
    headWidth units bound_pos letter_lt erased_lt push_lt tolerance_pos
  refine ⟨weights, offsets, gains, fun question => ⟨?_, fun candidate wrong => ?_⟩⟩
  · have right := close question (answer question)
    rwa [sum_code_mul_self, mul_one, add_comm (letter * push)] at right
  · have product := mul_nonpos_of_nonneg_of_nonpos (mul_pos letter_pos push_pos).le
      (sum_code_mul_le wrong.symm)
    linarith [(abs_lt.1 (close question candidate)).2]

end Transformer.CapriMilli.V3
