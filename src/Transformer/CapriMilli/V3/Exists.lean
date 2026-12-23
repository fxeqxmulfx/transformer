module

public import Transformer.CapriMilli.V3.ExistsPass

/-!
# Weights that answer every question

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference` and `train_division`: the
network Capri-Milli v3 on the task `(a / b + c) mod 97`.

**The network class contains right networks at the shape of the recorded runs**: with 4 blocks, 128
channels, 4 heads, 128 units and one pass there are weights that answer all `903264` questions, with
every margin below `4` (`exists_trained_weights_margin`) and with a loss below `1 / 16` on each
question (`exists_trained_weights_loss`). The offsets of LeRoPE are `0` and the gains of the heads
`1`, the values from which training starts, so the right point lies in the support of the initial
law on these coordinates. The general statement is `exists_weights_logits_near`: it holds for every
shape with at least 4 blocks, 3 heads, 102 channels and 128 units, and gives the logits up to any
tolerance.

What this does not say. The weights are written by hand (`ExistsWeights.lean`) and are not what
training finds; nothing here says that a run comes near them. They exist by a limit, so there is no
bound on their size: in particular they may lie outside the box `decay · |weight| < 1` that weight
decay keeps a run in, unless the decay is small. The arithmetic is real, not that of the program.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Capri (Channel)
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Landscape.Neural (crossEntropy)

variable {shape : Shape}

/-- Sizes that fit exist, with the small factor as small as desired. -/
theorem exists_plan (heads : 3 ≤ (shape.heads : ℕ)) (width : 102 ≤ shape.width)
    (units : 128 ≤ shape.projectedWidth) {letter push : ℝ}
    (letter_lt : letter ^ 2 + 1 < shape.width)
    (push_lt : 2 * (shape.layers : ℕ) * (shape.passes : ℕ) * push ^ 2 < shape.width)
    {limit : ℝ} (limit_pos : 0 < limit) :
    ∃ plan : Plan shape, plan.Fits ∧ plan.letter = letter ∧ plan.push = push ∧
      plan.small < limit := by
  have card : Fintype.card (Channel (divisionShape shape).toShape) = shape.width :=
    card_channel (divisionShape shape)
  obtain ⟨line⟩ := exists_quotientLine
  obtain ⟨channels⟩ : Nonempty (Place ↪ Channel (divisionShape shape).toShape) :=
    Function.Embedding.nonempty_of_card_le (by rw [card_place, card]; exact width)
  obtain ⟨mix, mixes⟩ := exists_mix (sharpness_pos (divisionShape shape) 2)
  have scale_pos := writeScale_pos (divisionShape shape)
  have scale_sq : 2 * (shape.layers : ℕ) * (shape.passes : ℕ) *
      writeScale (divisionShape shape) ^ 2 = 1 := writeScale_sq (divisionShape shape)
  have width_pos : (0 : ℝ) < shape.width := by exact_mod_cast (by omega : 0 < shape.width)
  have rows : ∀ᶠ small in 𝓝 (0 : ℝ),
      letter ^ 2 + 1 + (200 * small) ^ 2 + (96 * small) ^ 2 < shape.width :=
    (Continuous.tendsto (by fun_prop) 0).eventually_lt_const (by simpa using letter_lt)
  have quotients : ∀ᶠ small in 𝓝 (0 : ℝ),
      (96 * small / writeScale (divisionShape shape)) ^ 2 < shape.width :=
    (Continuous.tendsto (by fun_prop) 0).eventually_lt_const (by simpa using width_pos)
  obtain ⟨small, ⟨⟨row, quotient⟩, below⟩, positive⟩ :=
    (((((rows.and quotients).and (gt_mem_nhds limit_pos)).filter_mono nhdsWithin_le_nhds).and
      self_mem_nhdsWithin : ∀ᶠ small in 𝓝[>] (0 : ℝ), _)).exists
  refine ⟨⟨line, channels, mix, letter, push, small⟩, ⟨positive, heads, units, ?_, ?_, ?_, mixes⟩,
    rfl, rfl, below⟩
  · rw [card]
    exact row
  · rw [card]
    exact quotient
  · rw [card, div_pow, div_lt_iff₀ (by positivity)]
    calc push ^ 2 = 2 * (shape.layers : ℕ) * (shape.passes : ℕ) * push ^ 2 *
          writeScale (divisionShape shape) ^ 2 := by linear_combination -push ^ 2 * scale_sq
      _ < shape.width * writeScale (divisionShape shape) ^ 2 := by gcongr

/-- **Weights with prescribed logits.** For every shape with at least 4 blocks, 3 heads, 102
channels, 128 units and one pass, and all sizes `letter` and `push` within the bounds below, some
weights with offsets `0` and gains `1` give, on every question `(a, b, c)`, the logit
`1 + letter · push` to the answer `a / b + c` and `1` to the other classes, up to any tolerance,
apart from an extra `letter²` for the class `c`, whose own row is in the stream. -/
theorem exists_weights_logits_near (one_pass : shape.passes = 1)
    (blocks : 4 ≤ (shape.layers : ℕ)) (heads : 3 ≤ (shape.heads : ℕ)) (width : 102 ≤ shape.width)
    (units : 128 ≤ shape.projectedWidth) {activationBound : ℝ} (bound_pos : 0 < activationBound)
    {letter push : ℝ} (letter_lt : letter ^ 2 + 1 < shape.width)
    (push_lt : 2 * (shape.layers : ℕ) * push ^ 2 < shape.width) {tolerance : ℝ}
    (tolerance_pos : 0 < tolerance) :
    ∃ weights : Weights (divisionShape shape), (∀ band, weights (.offset band) = 0) ∧
      (∀ block head, weights (.gain block head) = 1) ∧ ∀ (question : Question) (candidate : ZMod 97),
        |questionLogits activationBound weights question (residueToken candidate) -
          ((if candidate = question.2 then letter ^ 2 else 0) +
            (if candidate = answer question then letter * push else 0) + 1)| < tolerance := by
  obtain ⟨plan, fits, rfl, rfl, small_lt⟩ := exists_plan heads width units letter_lt
    (by rw [one_pass]; simpa using push_lt)
    (limit := min 1 (tolerance / 100000)) (by positivity)
  have small_pos := fits.small_pos
  have near (question : Question) (candidate : ZMod 97) : ∀ᶠ scale in atTop,
      |questionLogits activationBound (plan.weights activationBound scale) question
          (residueToken candidate) - ((if candidate = question.2 then plan.letter ^ 2 else 0) +
            (if candidate = answer question then plan.letter * plan.push else 0) + 1)| <
        tolerance := by
    refine ((plan.tendsto_questionLogits question one_pass blocks fits bound_pos
      candidate).sub_const _).abs.eventually_lt_const ?_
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
  obtain ⟨scale, close⟩ := (eventually_all.2 fun question => eventually_all.2 (near question)).exists
  exact ⟨plan.weights activationBound scale, fun _ => rfl, fun _ _ => rfl, close⟩

end Transformer.CapriMilli.V3
