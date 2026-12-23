module

public import Transformer.CapriMilli.V3.Exists
public import Transformer.CapriMilli.V3.SpreadAll

/-!
# The spread of the right weights of `Exists.lean` in the limit

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`; the weights are those of
`ExistsWeights.lean`, written down by hand, and no run ends at them.

When the scale of their matrices `Up` grows, the row that the readout sees tends to a limit
(`tendsto_readoutRow`). It holds the letter of the answer, the slots of the table's row of `c`, the
quotient `a / b`, and in one more slot what the attention of block `0` wrote about
`log a - log b`. The first three are the same for all triples of a cell; the last is not, since two
triples of a cell may have different logarithms, but it is of the order of the factor `small` of
the construction. So in the limit the rows of a cell are at most `γ · 400 · small / √ε` apart
(`norm_limitPoint_sub_le`), while the margins stay near `letter · push` (`le_inner_limitPoint`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Capri (Channel rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open scoped RealInnerProductSpace

variable {shape : Shape} {activationBound : ℝ}

/-- RMSNorm makes a single entry at most `1 / √ε` times as large. -/
theorem abs_squash_le {epsilon width : ℝ} (epsilon_pos : 0 < epsilon) (width_pos : 0 < width)
    (value : ℝ) : |squash epsilon width value| ≤ |value| / √epsilon := by
  rw [squash, abs_div, abs_of_nonneg (Real.sqrt_nonneg _)]
  exact div_le_div_of_nonneg_left (abs_nonneg _) (Real.sqrt_pos.2 epsilon_pos)
    (Real.sqrt_le_sqrt (le_add_of_nonneg_right (by positivity)))

namespace Plan

variable {plan : Plan shape}

/-- The limit of the row that the readout sees, as a point of the Euclidean space. -/
noncomputable def limitPoint (plan : Plan shape) (question : Question) :
    EuclideanSpace ℝ (Channel (divisionShape shape).toShape) :=
  WithLp.toLp 2 (spread plan.channels (plan.limitRow question (shape.layers : ℕ)))

/-- The normalized row of a residue, as a point of the Euclidean space. -/
noncomputable def tablePoint (plan : Plan shape) (residue : ZMod 97) :
    EuclideanSpace ℝ (Channel (divisionShape shape).toShape) :=
  WithLp.toLp 2 (spread plan.channels (plan.rowValues residue))

theorem tendsto_readoutRow (one_pass : shape.passes = 1) (fits : plan.Fits)
    (bound_pos : 0 < activationBound) (question : Question) :
    Tendsto (fun scale => readoutRow activationBound (plan.weights activationBound scale) question)
      atTop (𝓝 (plan.limitPoint question)) :=
  ((PiLp.continuous_toLp 2 _).tendsto _).comp (tendsto_hidden question one_pass fits bound_pos)

theorem answerRow_weights (fits : plan.Fits) (scale : ℝ) (residue : ZMod 97) :
    answerRow (plan.weights activationBound scale) (residueToken residue) =
      plan.tablePoint residue :=
  congrArg (WithLp.toLp 2)
    (tableRow_weights plan activationBound scale residue (fits.rowValues_below residue))

/-- What the attention of block `0` leaves in the slot of the difference is small. -/
theorem abs_attended_difference_le (small_nonneg : 0 ≤ plan.small) (question : Question) :
    |plan.attended question 0 (.inr .difference)| ≤
      writeScale (divisionShape shape) * (200 * plan.small / √rowEps) := by
  have scale_pos := writeScale_pos (divisionShape shape)
  have width_pos : (0 : ℝ) < Fintype.card (Channel (divisionShape shape).toShape) := by
    rw [card_channel]
    exact_mod_cast Nat.mul_pos shape.heads.pos (Nat.mul_pos two_pos shape.bands.pos)
  have first_le : (plan.logarithm question.1.1 : ℝ) ≤ 200 := by
    exact_mod_cast plan.logarithm_le _
  have second_le : (plan.logarithm (question.1.2 : ZMod 97) : ℝ) ≤ 200 := by
    exact_mod_cast plan.logarithm_le _
  have first_nonneg : (0 : ℝ) ≤ plan.logarithm question.1.1 := Nat.cast_nonneg _
  have second_nonneg : (0 : ℝ) ≤ plan.logarithm (question.1.2 : ZMod 97) := Nat.cast_nonneg _
  have size : |plan.small * plan.logarithm question.1.1 -
      plan.small * plan.logarithm (question.1.2 : ZMod 97)| ≤ 200 * plan.small := by
    rw [abs_le]
    constructor <;> nlinarith
  rw [attended, ite_eq_left rfl, Pi.smul_apply, Pi.single_eq_same, smul_eq_mul, abs_mul,
    abs_of_pos scale_pos]
  exact mul_le_mul_of_nonneg_left ((abs_squash_le rowEps_pos width_pos _).trans
    (div_le_div_of_nonneg_right size (Real.sqrt_nonneg _))) scale_pos.le

/-- **In the limit two triples of a cell differ only in the slot of the difference of logarithms**,
by at most `γ · 400 · small / √ε`. -/
theorem norm_limitPoint_sub_le (blocks : 4 ≤ (shape.layers : ℕ)) (small_nonneg : 0 ≤ plan.small)
    {first second : Question} (same : cell first = cell second) :
    ‖plan.limitPoint first - plan.limitPoint second‖ ≤
      writeScale (divisionShape shape) * (400 * plan.small / √rowEps) := by
  classical
  obtain ⟨rest, layers⟩ := Nat.exists_eq_add_of_le' blocks
  obtain ⟨quotients, summands⟩ := Prod.ext_iff.1 ((cell_eq first).symm.trans (same.trans
    (cell_eq second)))
  have quotients : quotientOf first = quotientOf second := quotients
  have summands : first.2 = second.2 := summands
  have last (question : Question) : plan.limitRow question (rest + 4) (.inr .difference) =
      plan.attended question 0 (.inr .difference) := by
    rw [← limitMiddle_difference question (rest + 4), limitMiddle, Pi.add_apply]
    simp [attended, show ¬ rest + 4 < 3 by omega]
  have single : plan.limitPoint first - plan.limitPoint second =
      EuclideanSpace.single (plan.channels (.inr .difference))
        (plan.attended first 0 (.inr .difference) - plan.attended second 0 (.inr .difference)) := by
    ext channel
    rw [limitPoint, limitPoint, layers, PiLp.sub_apply, PiLp.single_apply]
    by_cases named : ∃ name, plan.channels name = channel
    · obtain ⟨name, rfl⟩ := named
      simp only [spread_apply, plan.channels.injective.eq_iff]
      rcases name with index | slot
      · simp [limitRow_letter, answer_eq_of_cell_eq same]
      · cases slot with
        | difference => simp [last]
        | quotient =>
          rw [show rest + 4 = rest + 2 + 2 from rfl, limitRow_quotient, limitRow_quotient,
            quotients, sub_self, ite_eq_right (by simp)]
        | constant | exponent | summand =>
          rw [limitRow_slot _ (by decide) (by decide), limitRow_slot _ (by decide) (by decide),
            summands, sub_self, ite_eq_right (by simp)]
    · have silent (values : Place → ℝ) : spread plan.channels values channel = 0 :=
        Function.extend_apply' _ _ _ named
      change spread plan.channels _ channel - spread plan.channels _ channel = _
      rw [silent, silent, sub_self, ite_eq_right fun same => named ⟨_, same.symm⟩]
  rw [single, PiLp.norm_single, Real.norm_eq_abs]
  refine (abs_sub _ _).trans ((add_le_add (abs_attended_difference_le small_nonneg first)
    (abs_attended_difference_le small_nonneg second)).trans_eq ?_)
  ring

/-- The margins in the limit are at least `letter · push - small² · 49216`. -/
theorem le_inner_limitPoint (one_pass : shape.passes = 1) (blocks : 4 ≤ (shape.layers : ℕ))
    (fits : plan.Fits) (positive : 0 ≤ plan.letter * plan.push) (question : Question)
    {wrong : ZMod 97} (different : wrong ≠ answer question) :
    plan.letter * plan.push - plan.small ^ 2 * 49216 ≤
      ⟪plan.limitPoint question, plan.tablePoint (answer question) - plan.tablePoint wrong⟫ := by
  have points := (tendsto_readoutRow one_pass fits (activationBound := 1) one_pos question).inner
    (𝕜 := ℝ) (tendsto_const_nhds (x := plan.tablePoint (answer question) - plan.tablePoint wrong))
  have scores := (tendsto_questionLogits question one_pass blocks fits (activationBound := 1)
    one_pos (answer question)).sub (tendsto_questionLogits question one_pass blocks fits
      (activationBound := 1) one_pos wrong)
  have limits := tendsto_nhds_unique (scores.congr fun scale => ?_) points
  · rw [← limits, sum_code_mul_self]
    have codes := mul_nonpos_of_nonneg_of_nonpos positive (sum_code_mul_le different.symm)
    have logarithms : (plan.logarithm question.2 * plan.logarithm wrong : ℝ) ≤ 200 * 200 := by
      exact_mod_cast Nat.mul_le_mul (plan.logarithm_le _) (plan.logarithm_le _)
    have numbers : (question.2.val * wrong.val : ℝ) ≤ 96 * 96 := by
      exact_mod_cast Nat.mul_le_mul (Nat.le_of_lt_succ (ZMod.val_lt _))
        (Nat.le_of_lt_succ (ZMod.val_lt _))
    have wrong_le := mul_le_mul_of_nonneg_left (add_le_add logarithms numbers)
      (sq_nonneg plan.small)
    have right_nonneg : 0 ≤ plan.small ^ 2 * (plan.logarithm question.2 *
        plan.logarithm (answer question) + question.2.val * (answer question).val : ℝ) := by
      positivity
    linarith
  · have gap := margin_eq_inner 1 (plan.weights 1 scale) question wrong
    rw [answerGap, answerRow_weights fits, answerRow_weights fits] at gap
    exact gap

end Plan

/-! The witness: sizes that fit the shape of the recorded runs. -/

example := abs_squash_le (epsilon := 1) (width := 1) one_pos one_pos 2

theorem exists_trained_plan : ∃ plan : Plan trainedShape, plan.Fits ∧ plan.letter = 1 / 2 ∧
    plan.push = 1 / 2 := by
  have width : ((trainedShape.width : ℕ) : ℝ) = 128 := by exact_mod_cast width_trainedShape
  have layers : ((trainedShape.layers : ℕ) : ℝ) = 4 := by exact_mod_cast rfl
  have passes : ((trainedShape.passes : ℕ) : ℝ) = 1 := by exact_mod_cast rfl
  obtain ⟨plan, fits, letter, push, _⟩ := exists_plan (shape := trainedShape) (by decide)
    (by decide) (by decide) (letter := 1 / 2) (push := 1 / 2) (by rw [width]; norm_num)
    (by rw [width, layers, passes]; norm_num) (by rw [width, layers, passes]; norm_num) one_pos
  exact ⟨plan, fits, letter, push⟩

example : ∃ plan : Plan trainedShape, (∀ question, Tendsto (fun scale =>
      readoutRow 6 (plan.weights 6 scale) question) atTop (𝓝 (plan.limitPoint question))) ∧
    (∀ scale residue, answerRow (plan.weights 6 scale) (residueToken residue) =
      plan.tablePoint residue) ∧
    ‖plan.limitPoint ((0, 1), 5) - plan.limitPoint ((0, -1), 5)‖ ≤
      writeScale trainedShape * (400 * plan.small / √rowEps) ∧
    1 / 4 - plan.small ^ 2 * 49216 ≤
      ⟪plan.limitPoint ((0, 1), 5), plan.tablePoint (answer ((0, 1), 5)) - plan.tablePoint 3⟫ := by
  obtain ⟨plan, fits, letter, push⟩ := exists_trained_plan
  have product : plan.letter * plan.push = 1 / 4 := by rw [letter, push]; norm_num
  refine ⟨plan, Plan.tendsto_readoutRow rfl fits (by norm_num), Plan.answerRow_weights fits,
    Plan.norm_limitPoint_sub_le (by decide) fits.small_pos.le (cell_zero_eq 5 1 (-1)), ?_⟩
  rw [← product]
  exact Plan.le_inner_limitPoint rfl (by decide) fits (by rw [product]; norm_num) _
    (by rw [answer_of_numerator_eq_zero rfl]; decide)

end Transformer.CapriMilli.V3
