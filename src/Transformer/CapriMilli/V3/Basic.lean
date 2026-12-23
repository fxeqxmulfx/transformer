module

public import Transformer.CapriMilli.V3.Defs

/-!
# Capri-Milli v3: the size of the writes, and causality

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, its opening comment and `struct Reference`.
A normalized vector has mean square below `1` (`meanSquare_rmsNorm_lt`), so each of the two writes
of a block has mean square below `γ²` (`attention_step_meanSquare_lt`,
`feedForward_step_meanSquare_lt`), where `2 L R γ² = 1` (`writeScale_sq`).

The attention is causal: the logits at a position are determined by the tokens up to it, whatever
follows them and however long the window is (`logits_congr`). The division task asks at the last of
its three tokens, so its window may be embedded in any longer one.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Layer Row Token rowEps)
open Landscape.Neural (meanSquare meanSquare_nonneg rmsNorm rmsNorm_radicand_pos)

/-- RMSNorm with a positive `ε` leaves a mean square below `1`. -/
theorem meanSquare_rmsNorm_lt {index : Type*} [Fintype index] {epsilon : ℝ}
    (epsilon_pos : 0 < epsilon) (vector : index → ℝ) :
    meanSquare (rmsNorm epsilon vector) < 1 := by
  have radicand := rmsNorm_radicand_pos epsilon_pos vector
  have value : meanSquare (rmsNorm epsilon vector) =
      meanSquare vector / (epsilon + meanSquare vector) := by
    simp only [meanSquare, rmsNorm, div_pow, ← Finset.sum_div]
    rw [Real.sq_sqrt (by simpa only [meanSquare] using radicand.le), div_right_comm]
  rw [value, div_lt_one radicand]
  linarith

/-- `Config::row_eps` is positive. -/
theorem rowEps_pos : 0 < rowEps := by norm_num [rowEps]

theorem writeScale_pos (shape : Shape) : 0 < writeScale shape := by
  have layers_pos : (0 : ℝ) < (shape.layers : ℕ) := by exact_mod_cast shape.layers.pos
  have passes_pos : (0 : ℝ) < (shape.passes : ℕ) := by exact_mod_cast shape.passes.pos
  unfold writeScale
  positivity

/-- The `2 L R` writes of a run through the blocks add `2 L R γ² = 1` to the mean square if they are
orthogonal: the opening comment of the program. -/
theorem writeScale_sq (shape : Shape) :
    2 * (shape.layers : ℕ) * (shape.passes : ℕ) * writeScale shape ^ 2 = 1 := by
  have layers_pos : (0 : ℝ) < (shape.layers : ℕ) := by exact_mod_cast shape.layers.pos
  have passes_pos : (0 : ℝ) < (shape.passes : ℕ) := by exact_mod_cast shape.passes.pos
  rw [writeScale, div_pow, Real.sq_sqrt (by positivity), one_pow,
    mul_one_div_cancel (by positivity)]

variable {shape : Shape} {length longer : ℕ} (activationBound : ℝ) (weights : Weights shape)

/-- `γ` times a normalized vector has mean square below `γ²`. -/
theorem meanSquare_addScaled_sub_lt (row vector : Row shape.toShape ℝ) :
    meanSquare (fun channel => addScaled shape row (rmsNorm rowEps vector) channel - row channel) <
      writeScale shape ^ 2 := by
  have value : meanSquare (fun channel =>
      addScaled shape row (rmsNorm rowEps vector) channel - row channel) =
      writeScale shape ^ 2 * meanSquare (rmsNorm rowEps vector) := by
    simp only [meanSquare, addScaled, add_sub_cancel_left, mul_pow, ← Finset.mul_sum, mul_div_assoc]
  rw [value]
  exact mul_lt_of_lt_one_right (pow_pos (writeScale_pos shape) 2)
    (meanSquare_rmsNorm_lt rowEps_pos vector)

/-- **The attention of a block moves a row by a mean square below `γ²`**, for every checkpoint and
every stream. -/
theorem attention_step_meanSquare_lt (block : Layer shape.toShape)
    (rows : Fin length → Row shape.toShape ℝ) (position : Fin length) :
    meanSquare (fun channel =>
      afterAttention weights block rows position channel - rows position channel) <
        writeScale shape ^ 2 :=
  meanSquare_addScaled_sub_lt _ _

/-- **The feed-forward network of a block moves a row by a mean square below `γ²`.** -/
theorem feedForward_step_meanSquare_lt (block : Layer shape.toShape)
    (rows : Fin length → Row shape.toShape ℝ) (position : Fin length) :
    meanSquare (fun channel => visit activationBound weights block rows position channel -
      afterAttention weights block rows position channel) < writeScale shape ^ 2 :=
  meanSquare_addScaled_sub_lt _ _

/-- Two streams that agree at the positions up to `last`. -/
def AgreeUpTo (last : ℕ) (first : Fin length → Row shape.toShape ℝ)
    (second : Fin longer → Row shape.toShape ℝ) : Prop :=
  ∀ position (inFirst : position < length) (inSecond : position < longer), position ≤ last →
    first ⟨position, inFirst⟩ = second ⟨position, inSecond⟩

variable {last : ℕ} {first : Fin length → Row shape.toShape ℝ}
  {second : Fin longer → Row shape.toShape ℝ}

/-- A block keeps the agreement of two streams up to a position. -/
theorem AgreeUpTo.visit (agree : AgreeUpTo last first second) (block : Layer shape.toShape) :
    AgreeUpTo last (visit activationBound weights block first)
      (V3.visit activationBound weights block second) := by
  intro position inFirst inSecond le_last
  have visible : (fun key : Fin (position + 1) => first (key.castLE inFirst)) =
      fun key : Fin (position + 1) => second (key.castLE inSecond) := by
    funext key
    have key_lt := key.isLt
    exact agree key.val (by omega) (by omega) (by omega)
  have attention : afterAttention weights block first ⟨position, inFirst⟩ =
      afterAttention weights block second ⟨position, inSecond⟩ := by
    unfold afterAttention
    rw [agree position inFirst inSecond le_last]
    exact congrArg (fun rows => addScaled shape _ (attentionWrite weights block position rows))
      visible
  unfold V3.visit
  rw [attention]

/-- A pass keeps the agreement. -/
theorem AgreeUpTo.pass (agree : AgreeUpTo last first second) :
    AgreeUpTo last (pass activationBound weights first)
      (V3.pass activationBound weights second) := by
  unfold V3.pass
  generalize List.finRange (shape.layers : ℕ) = blocks
  induction blocks generalizing first second with
  | nil => exact agree
  | cons block blocks step => exact step (agree.visit activationBound weights block)

/-- **The logits depend only on the prefix.** Two windows, of any two lengths, whose tokens agree up
to a position have the same logits there. -/
theorem logits_congr {tokens : Fin length → Token shape.toShape}
    {others : Fin longer → Token shape.toShape} {position : ℕ} (inFirst : position < length)
    (inSecond : position < longer)
    (same : ∀ earlier (le : earlier ≤ position),
      tokens ⟨earlier, le.trans_lt inFirst⟩ = others ⟨earlier, le.trans_lt inSecond⟩) :
    logits activationBound weights tokens ⟨position, inFirst⟩ =
      logits activationBound weights others ⟨position, inSecond⟩ := by
  have agree : ∀ passes : ℕ, AgreeUpTo position
      ((V3.pass activationBound weights)^[passes] fun place => tableRow weights (tokens place))
      ((V3.pass activationBound weights)^[passes] fun place =>
        tableRow weights (others place)) := by
    intro passes
    induction passes with
    | zero => exact fun place _ _ le => congrArg (tableRow weights) (same place le)
    | succ passes step =>
      rw [Function.iterate_succ_apply', Function.iterate_succ_apply']
      exact step.pass activationBound weights
  funext answer
  exact congrArg (fun row => Landscape.Neural.tiedReadout (tableRow weights) row answer)
    (agree shape.passes position inFirst inSecond le_rfl)

/-! The witnesses: two tokens, one head with one band, two blocks run three times. -/

example := meanSquare_rmsNorm_lt (epsilon := 1) one_pos (0 : Fin 2 → ℝ)

/-- A smallest shape with a loop, for the witnesses. -/
private def small : Shape := ⟨⟨2, 1, 1, 2, 3, some 5⟩, 3⟩

private theorem small_agree : AgreeUpTo (shape := small) (length := 2) (longer := 3) 0
    (fun position _ => (position : ℕ)) fun _ _ => 0 := by
  intro position _ _ le
  obtain rfl : position = 0 := Nat.le_zero.1 le
  simp

example (weights : Weights small) := small_agree.visit 6 weights 1

example (weights : Weights small) := small_agree.pass 6 weights

example (weights : Weights small) :
    logits 6 weights (![0, 1] : Fin 2 → Token small.toShape) 0 =
      logits 6 weights (![0, 0, 1] : Fin 3 → Token small.toShape) 0 :=
  logits_congr 6 weights (by decide) (by decide) fun earlier le => by
    obtain rfl : earlier = 0 := Nat.le_zero.1 le
    rfl

end Transformer.CapriMilli.V3
