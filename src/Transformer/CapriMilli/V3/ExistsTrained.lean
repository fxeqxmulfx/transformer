module

public import Transformer.CapriMilli.V3.Exists

/-!
# Right weights at the shape of the recorded runs

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`, at `trainedShape`:
4 blocks, 128 channels, 4 heads, 128 units, one pass. From `exists_weights_logits_near`:

* for every shape with room enough, weights that answer all questions with any margin below
  `width / blocks` (`exists_weights_margin`);
* at the trained shape, any margin below `32` (`exists_trained_weights_margin`), and a
  cross-entropy below any number above `96 exp (-32)`, about `1.2 · 10⁻¹²`, on each of the
  `903264` questions (`exists_trained_weights_loss`).

The offsets are `0` and the gains `1`. The weights are written by hand and their size is not
bounded; that training reaches such weights is not claimed. The number `32` belongs to this
construction, and no upper bound on the margin is claimed.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Token)
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Landscape.Neural (crossEntropy)

variable {shape : Shape}

/-- Every class is a residue. -/
theorem residueToken_natCast (token : Token (divisionShape shape).toShape) :
    residueToken (shape := shape) (token.val : ZMod 97) = token :=
  Fin.ext (ZMod.val_cast_of_lt token.isLt)

/-- **Right networks exist at every shape with room enough**: with at least 4 blocks, 4 heads of
25 channels, 128 units and one pass, some weights with offsets `0` and gains `1` answer every
question `(a, b, c)` with `a / b + c`, by any margin below `width / blocks`. -/
theorem exists_weights_margin (one_pass : shape.passes = 1) (blocks : 4 ≤ (shape.layers : ℕ))
    (heads : 4 ≤ (shape.heads : ℕ)) (headWidth : 25 ≤ shape.headWidth)
    (units : 128 ≤ shape.projectedWidth) {activationBound : ℝ} (bound_pos : 0 < activationBound)
    {margin : ℝ} (margin_lt : (shape.layers : ℕ) * margin < shape.width) :
    ∃ weights : Weights (divisionShape shape), (∀ band, weights (.offset band) = 0) ∧
      (∀ block head, weights (.gain block head) = 1) ∧
      ∀ (question : Question) (token : Token (divisionShape shape).toShape),
        token ≠ residueToken (answer question) →
          questionLogits activationBound weights question token + margin <
            questionLogits activationBound weights question (residueToken (answer question)) := by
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
  have root_pos : 0 < √square := Real.sqrt_pos.2 square_pos
  obtain ⟨weights, offsets, gains, near⟩ := exists_weights_logits_near one_pass blocks heads
    headWidth units bound_pos (letter := 2 * √square) (push := √square) (by linarith) root_pos
    (by rw [mul_pow, root]; nlinarith) (by rw [mul_pow, root]; linarith) (by rw [root]; linarith)
    (tolerance := (2 * square - margin) / 2) (by linarith)
  refine ⟨weights, offsets, gains, fun question token wrong => ?_⟩
  have distinct : (token.val : ZMod 97) ≠ answer question := fun same =>
    wrong (by rw [← same, residueToken_natCast])
  have right_near := (abs_lt.1 (near question).1).1
  have wrong_near := (near question).2 _ distinct
  rw [residueToken_natCast] at wrong_near
  linear_combination wrong_near + right_near - 2 * root

/-- **Capri-Milli v3 at its trained shape can answer all `903264` questions**, by any margin below
`32`: with 4 blocks, 128 channels, 4 heads, 128 units, one pass, bounded-silu with any positive
bound, offsets `0` and gains `1`. The weights are not those of a run. -/
theorem exists_trained_weights_margin {activationBound : ℝ} (bound_pos : 0 < activationBound)
    {margin : ℝ} (margin_lt : margin < 32) :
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

/-- The cross-entropy is at most the number of wrong classes times the odds that a margin leaves
them. -/
theorem crossEntropy_le_of_margin {category : Type*} [Fintype category] {scores : category → ℝ}
    {target : category} {margin : ℝ}
    (gap : ∀ other, other ≠ target → scores other + margin ≤ scores target) :
    crossEntropy scores target ≤ (Fintype.card category - 1) * Real.exp (-margin) := by
  classical
  have total : ∑ other, Real.exp (scores other) ≤ Real.exp (scores target) *
      (1 + (Fintype.card category - 1) * Real.exp (-margin)) := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ target), mul_add, mul_one]
    refine add_le_add_right ?_ _
    have count : ((Finset.univ.erase target).card : ℝ) = Fintype.card category - 1 := by
      rw [Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ,
        Nat.cast_sub (Fintype.card_pos_iff.2 ⟨target⟩), Nat.cast_one]
    calc ∑ other ∈ Finset.univ.erase target, Real.exp (scores other)
        ≤ ∑ _other ∈ Finset.univ.erase target, Real.exp (scores target + -margin) :=
          Finset.sum_le_sum fun other inside => Real.exp_le_exp.2 (by
            linarith [gap other (Finset.ne_of_mem_erase inside)])
      _ = _ := by rw [Finset.sum_const, nsmul_eq_mul, count, Real.exp_add]; ring
  have positive : 0 < ∑ other, Real.exp (scores other) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨target, Finset.mem_univ _⟩
  rw [crossEntropy, sub_le_iff_le_add, Real.log_le_iff_le_exp positive, Real.exp_add, mul_comm]
  refine total.trans (mul_le_mul_of_nonneg_left ?_ (Real.exp_pos _).le)
  linarith [Real.add_one_le_exp ((Fintype.card category - 1) * Real.exp (-margin))]

/-- **At the trained shape every question can have a cross-entropy below any `loss` above
`96 exp (-32)`**, with one checkpoint for all questions, offsets `0` and gains `1`. -/
theorem exists_trained_weights_loss {activationBound : ℝ} (bound_pos : 0 < activationBound)
    {loss : ℝ} (loss_gt : 96 * Real.exp (-32) < loss) :
    ∃ weights : Weights trainedShape, (∀ band, weights (.offset band) = 0) ∧
      (∀ block head, weights (.gain block head) = 1) ∧
      ∀ question, questionLoss (shape := trainedShape) activationBound weights question < loss := by
  obtain ⟨margin, near, margin_lt⟩ := (((Continuous.tendsto (f := fun margin : ℝ =>
    96 * Real.exp (-margin)) (by fun_prop) 32).eventually_lt_const loss_gt).filter_mono
      nhdsWithin_le_nhds |>.and self_mem_nhdsWithin : ∀ᶠ margin in nhdsWithin (32 : ℝ)
        (Set.Iio 32), _).exists
  obtain ⟨weights, offsets, gains, right⟩ := exists_trained_weights_margin bound_pos margin_lt
  refine ⟨weights, offsets, gains, fun question => ?_⟩
  have small := crossEntropy_le_of_margin fun token wrong => (right question token wrong).le
  have classes : (Fintype.card (Token trainedShape.toShape) : ℝ) = 97 := by
    exact_mod_cast Fintype.card_fin 97
  rw [classes] at small
  norm_num at small
  exact small.trans_lt near

/-! The witnesses, at the trained shape. -/

example := exists_weights_margin (shape := trainedShape) rfl (by decide) (by decide) (by decide)
  (by decide) (activationBound := 6) (by norm_num) (margin := 0) (by
    rw [mul_zero, width_trainedShape]
    norm_num)

example := exists_trained_weights_margin (activationBound := 6) (by norm_num) (margin := 31)
  (by norm_num)

example := crossEntropy_le_of_margin (scores := ![(0 : ℝ), 5]) (target := 1) (margin := 5)
  fun other wrong => by fin_cases other <;> simp_all

example := exists_trained_weights_loss (activationBound := 6) (by norm_num) (loss := 97)
  (by linarith [Real.exp_le_one_iff.2 (by norm_num : (-32 : ℝ) ≤ 0)])

end Transformer.CapriMilli.V3
