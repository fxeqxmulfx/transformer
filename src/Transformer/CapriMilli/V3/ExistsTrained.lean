module

public import Transformer.CapriMilli.V3.Exists

/-!
# Right weights at the shape of the recorded runs

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`, at `trainedShape`:
4 blocks, 128 channels, 4 heads, 128 units, one pass. From `exists_weights_logits_near`:

* for every shape with room enough, weights that answer all questions with any margin below
  `width / (8 · blocks)` (`exists_weights_margin`);
* at the trained shape, any margin below `4` (`exists_trained_weights_margin`).

The offsets are `0` and the gains `1`. The weights are written by hand and their size is not
bounded; that training reaches such weights is not claimed.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Token)
open Grokking.FlatSpectrum.DivisionSum (Question answer)

variable {shape : Shape}

/-- Every class is a residue. -/
theorem residueToken_natCast (token : Token (divisionShape shape).toShape) :
    residueToken (shape := shape) (token.val : ZMod 97) = token :=
  Fin.ext (ZMod.val_cast_of_lt token.isLt)

/-- **Right networks exist at every shape with room enough**: with at least 4 blocks, 3 heads, 102
channels, 128 units and one pass, some weights with offsets `0` and gains `1` answer every question
`(a, b, c)` with `a / b + c`, by any margin below `width / (8 · blocks)`. -/
theorem exists_weights_margin (one_pass : shape.passes = 1) (blocks : 4 ≤ (shape.layers : ℕ))
    (heads : 3 ≤ (shape.heads : ℕ)) (width : 102 ≤ shape.width)
    (units : 128 ≤ shape.projectedWidth) {activationBound : ℝ} (bound_pos : 0 < activationBound)
    {margin : ℝ} (margin_lt : 8 * (shape.layers : ℕ) * margin < shape.width) :
    ∃ weights : Weights (divisionShape shape), (∀ band, weights (.offset band) = 0) ∧
      (∀ block head, weights (.gain block head) = 1) ∧
      ∀ (question : Question) (token : Token (divisionShape shape).toShape),
        token ≠ residueToken (answer question) →
          questionLogits activationBound weights question token + margin <
            questionLogits activationBound weights question (residueToken (answer question)) := by
  have layers_ge : (4 : ℝ) ≤ (shape.layers : ℕ) := by exact_mod_cast blocks
  have width_ge : (102 : ℝ) ≤ shape.width := by exact_mod_cast width
  have room : max margin 0 < shape.width / (8 * (shape.layers : ℕ)) := by
    refine max_lt ?_ (by positivity)
    rw [lt_div_iff₀ (by positivity)]
    linarith
  obtain ⟨square, above, below⟩ := exists_between room
  have square_pos : 0 < square := (le_max_right _ _).trans_lt above
  have margin_square : margin < square := (le_max_left _ _).trans_lt above
  rw [lt_div_iff₀ (by positivity)] at below
  have root : √square ^ 2 = square := Real.sq_sqrt square_pos.le
  obtain ⟨weights, offsets, gains, near⟩ := exists_weights_logits_near one_pass blocks heads width
    units bound_pos (letter := √square) (push := 2 * √square) (by rw [root]; nlinarith)
    (by rw [mul_pow, root]; linarith) (tolerance := (square - margin) / 2) (by linarith)
  refine ⟨weights, offsets, gains, fun question token wrong => ?_⟩
  have distinct : (token.val : ZMod 97) ≠ answer question := fun same =>
    wrong (by rw [← same, residueToken_natCast])
  have right_near := (abs_lt.1 (near question (answer question))).1
  have wrong_near := (abs_lt.1 (near question (token.val : ZMod 97))).2
  rw [residueToken_natCast, ite_eq_right distinct] at wrong_near
  rw [ite_eq_left rfl] at right_near
  have product : √square * (2 * √square) = 2 * square := by linear_combination 2 * root
  rw [product] at right_near
  rw [root] at right_near wrong_near
  split_ifs at right_near wrong_near <;> linarith

/-- **Capri-Milli v3 at its trained shape can answer all `903264` questions**, by any margin below
`4`: with 4 blocks, 128 channels, 4 heads, 128 units, one pass, bounded-silu with any positive
bound, offsets `0` and gains `1`. The weights are not those of a run. -/
theorem exists_trained_weights_margin {activationBound : ℝ} (bound_pos : 0 < activationBound)
    {margin : ℝ} (margin_lt : margin < 4) :
    ∃ weights : Weights trainedShape, (∀ band, weights (.offset band) = 0) ∧
      (∀ block head, weights (.gain block head) = 1) ∧
      ∀ (question : Question) (token : Token trainedShape.toShape),
        token ≠ residueToken (shape := trainedShape) (answer question) →
          questionLogits (shape := trainedShape) activationBound weights question token + margin <
            questionLogits (shape := trainedShape) activationBound weights question
              (residueToken (answer question)) :=
  exists_weights_margin (shape := trainedShape) rfl (by decide) (by decide) (by decide) (by decide)
    bound_pos (by
      rw [width_trainedShape, show ((trainedShape.layers : ℕ+) : ℕ) = 4 from rfl]
      norm_num
      linarith)

/-! The witnesses, at the trained shape. -/

example := exists_trained_weights_margin (activationBound := 6) (by norm_num) (margin := 3) (by norm_num)

end Transformer.CapriMilli.V3
