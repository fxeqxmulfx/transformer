module

public import Transformer.CapriMilli.V3.ActivationTraining
public import Transformer.CapriMilli.V3.ExistsHingeBlocks
public import Transformer.CapriMilli.V3.ExistsTrained

/-!
# With SiLU too some weights answer every question

Source: `experiments/capri_milli_mixed/src/model.rs`, the network of the ten seeds of
`experiments/capri_milli_convergence/task.md`, on the task `(a / b + c) mod 97`.

* For every shape with room enough some weights with SiLU answer all questions with any margin below
  `width / blocks` (`exists_silu_weights_margin`), as with the bounded SiLU (`ExistsTrained`).
* At the shape of the seeds this is any margin below `32` (`exists_seed_weights_margin`), and a mean
  loss below any number above `96 exp (-32)`, about `1.2 · 10⁻¹²`, over any triples
  (`exists_seed_weights_loss`).

The weights are written by hand, and nothing here says that a training comes near them. They exist
by a limit of large `Up`, so no bound of their size comes with this. In particular they may lie
outside of the box `|x| < 100`, in which the decay `0.01` of the seeds keeps a run.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Token)
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Landscape.Neural (crossEntropy silu)

variable {shape : Shape}

/-- **Right networks with SiLU exist at every shape with room enough**: with at least 4 blocks, 4
heads of 25 channels, 128 units and one pass, some weights with offsets `0` and gains `1` answer
every question `(a, b, c)` with `a / b + c`, by any margin below `width / blocks`. -/
theorem exists_silu_weights_margin (one_pass : shape.passes = 1)
    (blocks : 4 ≤ (shape.layers : ℕ)) (heads : 4 ≤ (shape.heads : ℕ))
    (headWidth : 25 ≤ shape.headWidth) (units : 128 ≤ shape.projectedWidth) {margin : ℝ}
    (margin_lt : (shape.layers : ℕ) * margin < shape.width) :
    ∃ weights : Weights (divisionShape shape), (∀ band, weights (.offset band) = 0) ∧
      (∀ block head, weights (.gain block head) = 1) ∧
      ∀ (question : Question) (token : Token (divisionShape shape).toShape),
        token ≠ residueToken (answer question) →
          questionLogitsWith silu weights question token + margin <
            questionLogitsWith silu weights question (residueToken (answer question)) := by
  have layers_ge : (4 : ℝ) ≤ (shape.layers : ℕ) := by exact_mod_cast blocks
  have width_ge : (100 : ℝ) ≤ shape.width := by
    exact_mod_cast (Nat.mul_le_mul heads headWidth : 100 ≤ shape.width)
  have room : max (margin / 2) 0 < shape.width / (2 * (shape.layers : ℕ)) := by
    refine max_lt ?_ (by positivity)
    rw [lt_div_iff₀ (by positivity)]
    linarith
  obtain ⟨square, above, below⟩ := exists_between room
  have square_pos : 0 < square := (le_max_right _ _).trans_lt above
  have margin_square : margin / 2 < square := (le_max_left _ _).trans_lt above
  rw [lt_div_iff₀ (by positivity)] at below
  have root : √square ^ 2 = square := Real.sq_sqrt square_pos.le
  have passes : ((shape.passes : ℕ) : ℝ) = 1 := by rw [one_pass, PNat.one_coe, Nat.cast_one]
  have tolerance_pos : 0 < (2 * square - margin) / 2 := by linarith
  obtain ⟨plan, fits, letter_eq, push_eq, small_lt⟩ := exists_plan heads headWidth units
    (letter := 2 * √square) (push := √square) (by rw [mul_pow, root]; nlinarith)
    (by rw [mul_pow, root, passes]; linarith) (by rw [root, passes]; linarith)
    (limit := min 1 ((2 * square - margin) / 2 / 100000)) (by positivity)
  obtain ⟨step, writes⟩ := Plan.exists_writes fits
  obtain ⟨scale, near⟩ := plan.exists_scale_near fits.small_pos small_lt fun question candidate =>
    Plan.tendsto_questionLogitsWith_silu question one_pass blocks fits writes candidate
  refine ⟨plan.hingeWeights step scale, fun _ => rfl, fun _ _ => rfl,
    fun question token wrong => ?_⟩
  have distinct : answer question ≠ (token.val : ZMod 97) := fun same =>
    wrong (by rw [same, residueToken_natCast])
  have right_near := (abs_lt.1 (near question (answer question))).1
  have wrong_near := (abs_lt.1 (near question (token.val : ZMod 97))).2
  have product := mul_nonpos_of_nonneg_of_nonpos square_pos.le (sum_code_mul_le distinct)
  rw [residueToken_natCast] at wrong_near
  have size : plan.letter * plan.push = 2 * square := by
    rw [letter_eq, push_eq]
    linear_combination 2 * root
  rw [sum_code_mul_self, size] at right_near
  rw [size] at wrong_near
  linarith

/-- **The network of the ten seeds can answer all `903264` questions**, by any margin below `32`.
The weights are written by hand; no bound of their size comes with this. -/
theorem exists_seed_weights_margin {margin : ℝ} (margin_lt : margin < 32) :
    ∃ weights : Weights trainedShape, (∀ band, weights (.offset band) = 0) ∧
      (∀ block head, weights (.gain block head) = 1) ∧
      ∀ (question : Question) (token : Token trainedShape.toShape),
        token ≠ residueToken (shape := trainedShape) (answer question) →
          questionLogitsWith (shape := trainedShape) silu weights question token + margin <
            questionLogitsWith (shape := trainedShape) silu weights question
              (residueToken (answer question)) :=
  exists_silu_weights_margin (shape := trainedShape) rfl (by decide) (by decide) (by decide)
    (by decide) (by
      rw [width_trainedShape, show ((trainedShape.layers : ℕ+) : ℕ) = 4 from rfl]
      norm_num
      linarith)

/-- **A mean loss below any number above `96 exp (-32)`** for the network of the ten seeds, with one
checkpoint for every set of triples, offsets `0` and gains `1`. -/
theorem exists_seed_weights_loss {loss : ℝ} (loss_gt : 96 * Real.exp (-32) < loss) :
    ∃ weights : Weights trainedShape, (∀ band, weights (.offset band) = 0) ∧
      (∀ block head, weights (.gain block head) = 1) ∧ ∀ seen : Finset Question,
        meanLossWith (shape := trainedShape) silu seen (WithLp.toLp 2 weights) ≤ loss := by
  obtain ⟨margin, near, margin_lt⟩ := (((Continuous.tendsto (f := fun margin : ℝ =>
    96 * Real.exp (-margin)) (by fun_prop) 32).eventually_lt_const loss_gt).filter_mono
      nhdsWithin_le_nhds |>.and self_mem_nhdsWithin : ∀ᶠ margin in nhdsWithin (32 : ℝ)
        (Set.Iio 32), _).exists
  obtain ⟨weights, offsets, gains, right⟩ := exists_seed_weights_margin margin_lt
  have loss_pos : 0 < loss := (by positivity : (0 : ℝ) < 96 * Real.exp (-32)).trans loss_gt
  refine ⟨weights, offsets, gains, fun seen => div_le_of_le_mul₀ (Nat.cast_nonneg _) loss_pos.le ?_⟩
  refine (Finset.sum_le_card_nsmul seen _ loss fun question _ => ?_).trans_eq
    (by rw [nsmul_eq_mul, mul_comm])
  have small := crossEntropy_le_of_margin fun token wrong => (right question token wrong).le
  have classes : (Fintype.card (Token trainedShape.toShape) : ℝ) = 97 := by
    exact_mod_cast Fintype.card_fin 97
  rw [classes] at small
  norm_num at small
  exact (small.trans_lt near).le

/-! The witnesses, at the shape of the seeds. -/

example := exists_silu_weights_margin (shape := trainedShape) rfl (by decide) (by decide)
  (by decide) (by decide) (margin := 0) (by
    rw [mul_zero, width_trainedShape]
    norm_num)

example := exists_seed_weights_margin (margin := 31) (by norm_num)

example := exists_seed_weights_loss (loss := 97)
  (by linarith [Real.exp_le_one_iff.2 (by norm_num : (-32 : ℝ) ≤ 0)])

/-- The construction fits at the shape of the seeds, so the hypotheses of `ExistsHingeWeights` and
`ExistsHingeBlocks` can be met. -/
example : ∃ (plan : Plan trainedShape) (step : _), plan.Fits ∧ plan.Writes step := by
  obtain ⟨plan, fits, -⟩ := exists_plan (shape := trainedShape) (by decide) (by decide) (by decide)
    (letter := 1) (push := 1) (by rw [width_trainedShape]; norm_num)
    (by rw [width_trainedShape, show ((trainedShape.layers : ℕ+) : ℕ) = 4 from rfl,
      show ((trainedShape.passes : ℕ+) : ℕ) = 1 from rfl]; norm_num)
    (by rw [width_trainedShape, show ((trainedShape.layers : ℕ+) : ℕ) = 4 from rfl,
      show ((trainedShape.passes : ℕ+) : ℕ) = 1 from rfl]; norm_num) one_pos
  obtain ⟨step, writes⟩ := Plan.exists_writes fits
  exact ⟨plan, step, fits, writes⟩

end Transformer.CapriMilli.V3
