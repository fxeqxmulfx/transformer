module

public import Transformer.CapriMilli.Wide.JointQuiet
public import Transformer.Grokking.FlatSpectrum.Training.Logits

/-!
# A much wider Capri-Milli, all weights trained together: the loss near the zero weights

On the full table every class is the answer equally often for each `c` (`sum_answer`): for fixed `b`
and `c` the answer `a / b + c` runs through all classes with `a`. At weights whose table and
matrices are `0` the logits near them are products of the row of `c` with the row of the class
(`JointQuiet.lean`), so the second-order terms of the mean cross-entropy cancel. The mean loss is

`log 97 + o(‖step‖²)` (`Silent.meanLoss_isLittleO`).

So the loss alone gives gradient descent no first- or second-order reason to leave such a point, and
any weight decay decides (`JointTrap.lean`). This holds for every shape.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference` and `train_division`, in
the real arithmetic of `CapriMilli.V3`, on the full table.
-/

@[expose] public section

open Asymptotics Filter Topology
open Transformer.Capri (Channel Token)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer card_question fact97)
open Transformer.Landscape.Neural (crossEntropy)

namespace Transformer.CapriMilli.Wide

attribute [local instance] fact97 in
/-- **For each `c` every class is the answer equally often.** -/
theorem sum_answer (value : ZMod 97 → ZMod 97 → ℝ) :
    ∑ question : Question, value question.2 (answer question) =
      ∑ question : Question, (∑ residue, value question.2 residue) / 97 := by
  simp only [Fintype.sum_prod_type]
  rw [Finset.sum_comm]
  conv_rhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun denominator _ => ?_
  rw [Finset.sum_comm]
  conv_rhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun summand _ => ?_
  rw [Fintype.sum_equiv ((Equiv.divRight₀ (denominator : ZMod 97) denominator.ne_zero).trans
    (Equiv.addRight summand)) (fun numerator => value summand
      (answer ((numerator, denominator), summand))) (value summand) fun _ => rfl, Finset.sum_const,
    Finset.card_univ, ZMod.card, nsmul_eq_mul]
  norm_num
  ring

/-- **Near equal logits the cross-entropy is linear** up to half the square of their size. -/
theorem abs_crossEntropy_sub_linear_le {category : Type*} [Fintype category]
    (scores : category → ℝ) (target : category) {size : ℝ}
    (small : ∀ entry, |scores entry| ≤ size) :
    |crossEntropy scores target - Real.log (Fintype.card category) -
      ((∑ entry, scores entry) / Fintype.card category - scores target)| ≤ size ^ 2 / 2 := by
  have lower := Grokking.FlatSpectrum.Training.crossEntropy_first_order (fun _ => 0) scores target
  have upper := Grokking.FlatSpectrum.Training.crossEntropy_le_add (fun _ => 0) scores target
    (r := size) (by simpa using small)
  have mean : ∑ entry, Grokking.Geometry.probability (fun _ : category => (0 : ℝ)) entry *
      (scores entry - 0) = (∑ entry, scores entry) / Fintype.card category := by
    simp [Grokking.Geometry.probability, div_eq_inv_mul, Finset.mul_sum]
  rw [mean, Grokking.FlatSpectrum.Training.crossEntropy_zero, sub_zero] at lower upper
  rw [abs_le]
  constructor <;> linarith [sq_nonneg size]

variable {shape : Shape} {point : EuclideanSpace ℝ (Coordinate (divisionShape shape))}

theorem residueToken_bijective : Function.Bijective
    (residueToken : ZMod 97 → Token (divisionShape shape).toShape) :=
  (Fintype.bijective_iff_injective_and_card _).2 ⟨residueToken_injective, by
    rw [ZMod.card]
    exact (Fintype.card_fin 97).symm⟩

/-- The logits are of second order in the step from silent weights. -/
theorem Silent.logit_isBigO (silent : Silent point) (activationBound : ℝ) (question : Question)
    (token : Token (divisionShape shape).toShape) :
    (fun other : EuclideanSpace ℝ (Coordinate (divisionShape shape)) =>
      questionLogits activationBound (WithLp.ofLp other) question token)
      =O[𝓝 point] fun other => ‖other - point‖ ^ 2 := by
  have product : (fun other : EuclideanSpace ℝ (Coordinate (divisionShape shape)) =>
      ∑ channel, tableRow (WithLp.ofLp other) (questionTokens question 2) channel *
        tableRow (WithLp.ofLp other) token channel) =O[𝓝 point]
          fun other => ‖other - point‖ ^ 2 := by
    refine IsBigO.fun_sum fun channel _ => ?_
    simpa only [sq] using
      (silent.tableRow_isBigO _ channel).mul (silent.tableRow_isBigO token channel)
  exact ((silent.logit_isLittleO activationBound (questionTokens question) 2 token).isBigO.add
    product).congr_left fun other => sub_add_cancel _ _

/-- The curvature of the cross-entropy is of fourth order. -/
theorem Silent.crossEntropy_isLittleO (silent : Silent point) (activationBound : ℝ)
    (question : Question) (token : Token (divisionShape shape).toShape) :
    (fun other : EuclideanSpace ℝ (Coordinate (divisionShape shape)) =>
      crossEntropy (questionLogits activationBound (WithLp.ofLp other) question) token -
        Real.log 97 -
          ((∑ entry, questionLogits activationBound (WithLp.ofLp other) question entry) / 97 -
            questionLogits activationBound (WithLp.ofLp other) question token))
      =o[𝓝 point] fun other => ‖other - point‖ ^ 2 := by
  set size : EuclideanSpace ℝ (Coordinate (divisionShape shape)) → ℝ := fun other =>
    ∑ entry, |questionLogits activationBound (WithLp.ofLp other) question entry| with size_eq
  have order : size =O[𝓝 point] fun other => ‖other - point‖ ^ 2 :=
    IsBigO.fun_sum fun entry _ => (silent.logit_isBigO activationBound question entry).abs_left
  have vanishes : (fun other : EuclideanSpace ℝ (Coordinate (divisionShape shape)) =>
      ‖other - point‖ ^ 2) =o[𝓝 point] fun _ => (1 : ℝ) := by
    rw [isLittleO_one_iff]
    have continuous : Continuous fun other : EuclideanSpace ℝ (Coordinate (divisionShape shape)) =>
        ‖other - point‖ ^ 2 := by fun_prop
    simpa using continuous.tendsto point
  have square : (fun other => size other ^ 2 / 2) =o[𝓝 point]
      fun other => ‖other - point‖ ^ 2 := by
    have product := (order.trans_isLittleO vanishes).mul_isBigO order
    simpa only [one_mul, sq, div_eq_inv_mul] using product.const_mul_left (2⁻¹ : ℝ)
  refine (IsBigO.of_bound 1 (Eventually.of_forall fun other => ?_)).trans_isLittleO square
  have bound := abs_crossEntropy_sub_linear_le
    (questionLogits activationBound (WithLp.ofLp other) question) token (size := size other)
      fun entry => Finset.single_le_sum (f := fun entry =>
        |questionLogits activationBound (WithLp.ofLp other) question entry|)
          (fun _ _ => abs_nonneg _) (Finset.mem_univ entry)
  have classes : (Fintype.card (Token (divisionShape shape).toShape) : ℝ) = 97 := by
    exact_mod_cast Fintype.card_fin 97
  rw [classes] at bound
  rw [Real.norm_eq_abs, Real.norm_eq_abs, one_mul]
  exact bound.trans (le_abs_self _)

/-- **The loss of the full table near silent weights** is `log 97 + o(‖step‖²)`. -/
theorem Silent.meanLoss_isLittleO (silent : Silent point) (activationBound : ℝ) :
    (fun other : EuclideanSpace ℝ (Coordinate (divisionShape shape)) =>
      meanLoss activationBound Finset.univ other - Real.log 97) =o[𝓝 point]
        fun other => ‖other - point‖ ^ 2 := by
  let rest (other : EuclideanSpace ℝ (Coordinate (divisionShape shape))) (question : Question)
      (token : Token (divisionShape shape).toShape) : ℝ :=
    questionLogits activationBound (WithLp.ofLp other) question token -
      tableRow (WithLp.ofLp other) (residueToken question.2) ⬝ᵥ tableRow (WithLp.ofLp other) token
  have small (question : Question) (token : Token (divisionShape shape).toShape) :
      (fun other => rest other question token) =o[𝓝 point] fun other => ‖other - point‖ ^ 2 :=
    silent.logit_isLittleO activationBound (questionTokens question) 2 token
  have total := (IsLittleO.fun_sum fun question (_ : question ∈ (Finset.univ : Finset Question)) =>
    (silent.crossEntropy_isLittleO activationBound question (residueToken (answer question))).add
      (((IsLittleO.fun_sum fun token (_ : token ∈ Finset.univ) =>
        small question token).const_mul_left (97⁻¹ : ℝ)).sub
          (small question (residueToken (answer question))))).const_mul_left (903264⁻¹ : ℝ)
  refine total.congr_left fun other => ?_
  have balance := sum_answer fun summand residue =>
    tableRow (WithLp.ofLp other) (residueToken (shape := shape) summand) ⬝ᵥ
      tableRow (WithLp.ofLp other) (residueToken residue)
  have tokens (summand : ZMod 97) : ∑ residue, tableRow (WithLp.ofLp other)
      (residueToken (shape := shape) summand) ⬝ᵥ
        tableRow (WithLp.ofLp other) (residueToken residue) =
      ∑ token, tableRow (WithLp.ofLp other) (residueToken (shape := shape) summand) ⬝ᵥ
        tableRow (WithLp.ofLp other) token :=
    residueToken_bijective.sum_comp fun token => tableRow (WithLp.ofLp other)
      (residueToken (shape := shape) summand) ⬝ᵥ tableRow (WithLp.ofLp other) token
  simp only [tokens] at balance
  have count : ((Finset.univ : Finset Question).card : ℝ) = 903264 := by
    rw [Finset.card_univ, card_question]
    norm_num
  rw [meanLoss_eq, count, eq_sub_iff_add_eq, eq_div_iff (by norm_num), add_mul, mul_comm _⁻¹,
    mul_assoc, inv_mul_cancel₀ (by norm_num), mul_one]
  have constant : Real.log 97 * 903264 = ∑ _question : Question, Real.log 97 := by
    rw [Finset.sum_const, nsmul_eq_mul, count, mul_comm]
  have zero : ∑ question : Question, ((∑ token, tableRow (WithLp.ofLp other)
      (residueToken (shape := shape) question.2) ⬝ᵥ tableRow (WithLp.ofLp other) token) / 97 -
        tableRow (WithLp.ofLp other) (residueToken (shape := shape) question.2) ⬝ᵥ
          tableRow (WithLp.ofLp other) (residueToken (answer question))) = 0 := by
    rw [Finset.sum_sub_distrib, balance, sub_self]
  rw [constant, ← Finset.sum_add_distrib, ← add_zero (∑ _question, _), ← zero,
    ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun question _ => ?_
  simp only [rest, questionLoss, Finset.sum_sub_distrib]
  ring

/-! The witnesses: two scores, and the zero weights of the trained shape. -/

example := abs_crossEntropy_sub_linear_le ![(1 : ℝ), -1] 0 (size := 1) fun entry => by
  fin_cases entry <;> simp

example (question : Question) :=
  (silent_zero (divisionShape trainedShape)).logit_isBigO (shape := trainedShape) 6 question 0

example (question : Question) := (silent_zero (divisionShape trainedShape)).crossEntropy_isLittleO
  (shape := trainedShape) 6 question 0

example := (silent_zero (divisionShape trainedShape)).meanLoss_isLittleO (shape := trainedShape) 6

end Transformer.CapriMilli.Wide
