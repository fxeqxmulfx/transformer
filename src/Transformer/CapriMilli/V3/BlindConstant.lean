module

public import Transformer.CapriMilli.V3.Basic

/-!
# Blocks of Capri-Milli v3 that can be computed by hand

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`.

* `visit_idle`: a block whose output matrices are `0` changes nothing.
* `mixedValues_mean`: with queries and keys `0` an attention takes the plain mean of its values.
* `rmsNorm_const`: RMSNorm of a constant row, a number divided by the root of its square and
  `rowEps` (`constantNorm`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Finset
open Capri (Layer Row rowEps)
open Landscape.Neural (dense rmsNorm)

/-- A number divided by the root of its square and `rowEps`: RMSNorm of a constant row. -/
noncomputable def constantNorm (value : ℝ) : ℝ := value / √(rowEps + value ^ 2)

lemma rmsNorm_const {W : Type*} [Fintype W] [Nonempty W] (value : ℝ) :
    rmsNorm rowEps (fun _ : W => value) = fun _ => constantNorm value := by
  funext place
  have count : (Fintype.card W : ℝ) ≠ 0 := Nat.cast_ne_zero.2 Fintype.card_ne_zero
  simp [rmsNorm, constantNorm, Landscape.Neural.meanSquare, mul_div_cancel_left₀ _ count]

section Blocks

variable {shape : Shape} {weights : Weights shape} {block : Layer shape.toShape}

/-- A block whose output matrices are `0` changes nothing. -/
lemma visit_idle (activationBound : ℝ) {length : ℕ}
    (out_zero : ∀ input output, weights (.out block input output) = 0)
    (down_zero : ∀ input output, weights (.down block input output) = 0)
    (rows : Fin length → Row shape.toShape ℝ) :
    visit activationBound weights block rows = rows := by
  have silent (values : Row shape.toShape ℝ) :
      rmsNorm rowEps (dense (fun input output => weights (.out block input output)) values) =
        0 := by
    funext channel
    simp [rmsNorm, dense, out_zero]
  funext position channel
  simp only [visit, afterAttention, addScaled, attentionWrite, silent, feedForwardWrite]
  simp [rmsNorm, dense, down_zero]

/-- With queries and keys `0` an attention takes the mean of its values. -/
lemma mixedValues_mean
    (silent : ∀ role : Fin 3, role ≠ 2 → ∀ input output,
      weights (.projection block role input output) = 0) (position : ℕ)
    (visible : Fin (position + 1) → Row shape.toShape ℝ) :
    mixedValues weights block position visible = fun channel =>
      (∑ key, projected weights block 2 (visible key) channel) / (position + 1) := by
  have level (key : Fin (position + 1)) (head : Capri.Head shape.toShape) :
      score weights block head position visible key = 0 := by
    have nothing (channel : Capri.HeadChannel shape.toShape) : turnedHead weights block 0 head
        position (visible (Fin.last position)) channel = 0 := by
      simp [turnedHead, projected, dense, rmsNorm, silent 0 (by decide)]
    simp [score, nothing]
  funext channel
  simp only [mixedValues, attentionWeight, level, Real.exp_zero, sum_const, card_univ,
    Fintype.card_fin, nsmul_eq_mul, mul_one, ← mul_sum]
  push_cast
  ring

end Blocks

end Transformer.CapriMilli.V3
