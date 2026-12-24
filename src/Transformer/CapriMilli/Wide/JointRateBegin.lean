module

public import Transformer.CapriMilli.Wide.JointRateNetwork

/-!
# A much wider Capri-Milli at one learning rate: the loss at the start

If the rows of the table are nearly orthogonal, the stream pairs little with them (`EvenNetwork`)
and the matrix `Down` starts small enough, the mean loss at the start is at most `6 size + 6`
(`meanLoss_start_le`): `log 97` for no answer at all, `6 size` for the stream before the last write
and `1` for this write.

How small `Down` has to start is a condition on the number of units times the sum of its squares.
The program starts `Down` like all other matrices; the small start is chosen by hand here.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3`.
-/

@[expose] public section

open Transformer.Capri (Channel Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer)
open Transformer.Landscape.Neural (crossEntropy rmsNorm)

namespace Transformer.CapriMilli.Wide

/-- A class that no other class leaves behind by more than `behind` costs at most this. -/
theorem crossEntropy_le_of_behind {category : Type*} [Fintype category] {scores : category → ℝ}
    {target : category} {behind : ℝ} (near : ∀ other, scores other ≤ scores target + behind) :
    crossEntropy scores target ≤ Real.log (Fintype.card category) + behind := by
  have positive : (0 : ℝ) < Fintype.card category := by
    exact_mod_cast Fintype.card_pos_iff.2 ⟨target⟩
  have total : ∑ other, Real.exp (scores other) ≤
      Fintype.card category * Real.exp (scores target + behind) :=
    (Finset.sum_le_sum fun other _ => Real.exp_le_exp.2 (near other)).trans_eq (by
      rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul])
  have logs := Real.log_le_log (Landscape.Neural.sum_exp_pos scores target) total
  rw [Real.log_mul positive.ne' (Real.exp_pos _).ne', Real.log_exp] at logs
  rw [crossEntropy]
  linarith

theorem log_classes_lt : Real.log 97 < 5 := by
  rw [Real.log_lt_iff_lt_exp (by norm_num)]
  have := Real.exp_one_gt_d9
  have power : Real.exp 5 = Real.exp 1 ^ 5 := by
    rw [← Real.exp_natCast_mul]
    norm_num
  rw [power]
  calc (97 : ℝ) < (27 / 10) ^ 5 := by norm_num
    _ ≤ Real.exp 1 ^ 5 := by gcongr; linarith

variable {shape : Shape}

/-- **At a start with a small last matrix the logits of a question are nearly equal.** -/
theorem abs_logits_sub_le (one_pass : shape.passes = 1) {activationBound : ℝ}
    (bound_pos : 0 < activationBound) {size : ℝ} (size_pos : 0 < size)
    {parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))}
    (even : EvenNetwork size activationBound (WithLp.ofLp parameters))
    (small : 25 * size * (activationBound ^ 2 * ((divisionShape shape).projectedWidth *
      ‖lastDown (WithLp.ofLp parameters)‖ ^ 2)) ≤ 4 * rowEps)
    (question : Question) (other target : Token (divisionShape shape).toShape) :
    |questionLogits activationBound (WithLp.ofLp parameters) question other -
      questionLogits activationBound (WithLp.ofLp parameters) question target| ≤ 6 * size + 1 := by
  have eps_pos := rowEps_pos
  set width := activationBound ^ 2 * ((divisionShape shape).projectedWidth *
    ‖lastDown (WithLp.ofLp parameters)‖ ^ 2) with width_eq
  have width_nonneg : 0 ≤ width := by positivity
  rw [questionLogits_eq_scoresAfter one_pass]
  set vector := product (lastFeatures activationBound (WithLp.ofLp parameters))
    (lastDown (WithLp.ofLp parameters)) question with vector_eq
  set write := written rowEps (lastFeatures activationBound (WithLp.ofLp parameters))
    (lastDown (WithLp.ofLp parameters)) question with write_eq
  have vector_le : vector ⬝ᵥ vector ≤ width := by
    refine (product_square_le _ _ question).trans ((mul_le_mul_of_nonneg_right
      (lastFeatures_dotProduct_self_le bound_pos _ question) (sq_nonneg _)).trans_eq ?_)
    rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg _), width_eq]
    ring
  have write_le : write ⬝ᵥ write ≤ width / rowEps := by
    have root_pos := rootSize_pos vector eps_pos
    have root_ge : rowEps ≤ rootSize rowEps vector ^ 2 := by
      rw [sq_rootSize vector eps_pos]
      linarith [Landscape.Neural.meanSquare_nonneg vector]
    have value : write = (rootSize rowEps vector)⁻¹ • vector := rmsNorm_eq_smul vector rowEps
    rw [value, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, ← sq,
      inv_pow, inv_mul_eq_div]
    exact div_le_div₀ width_nonneg vector_le eps_pos root_ge
  have scale_sq : writeScale (divisionShape shape) ^ 2 ≤ 1 := by
    have square := writeScale_sq (divisionShape shape)
    have layers : (1 : ℝ) ≤ ((divisionShape shape).layers : ℕ) := by
      exact_mod_cast (divisionShape shape).layers.pos
    have passes : (1 : ℝ) ≤ ((divisionShape shape).passes : ℕ) := by
      exact_mod_cast (divisionShape shape).passes.pos
    nlinarith [sq_nonneg (writeScale (divisionShape shape)), mul_le_mul layers passes zero_le_one
      (zero_le_one.trans layers)]
  have moved :
      |writeScale (divisionShape shape) * (write ⬝ᵥ (tableRow (WithLp.ofLp parameters) other -
        tableRow (WithLp.ofLp parameters) target))| ≤ 1 := by
    refine abs_le_of_sq_le_sq ?_ zero_le_one
    by_cases same : other = target
    · simp [same]
    · have length := even.rows.difference_le size_pos (target := other) (other := target)
        fun equal => same equal.symm
      set difference := tableRow (WithLp.ofLp parameters) other -
        tableRow (WithLp.ofLp parameters) target
      have squares := pow_le_pow_left₀ (Real.sqrt_nonneg _) length 2
      rw [Real.sq_sqrt (dotProduct_self_nonneg _), mul_pow, Real.sq_sqrt size_pos.le] at squares
      have cauchy := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ write difference
      simp only [sq (write _), sq (difference _)] at cauchy
      change (write ⬝ᵥ difference) ^ 2 ≤ (write ⬝ᵥ write) * (difference ⬝ᵥ difference) at cauchy
      rw [mul_pow, one_pow]
      calc _ ≤ 1 * (width / rowEps * ((5 / 2) ^ 2 * size)) := by
            refine mul_le_mul scale_sq (cauchy.trans (mul_le_mul write_le squares
              (dotProduct_self_nonneg _) (by positivity))) (sq_nonneg _) zero_le_one
        _ ≤ 1 := by
            rw [one_mul, div_mul_eq_mul_div, div_le_one eps_pos]
            linarith
  rw [dotProduct_sub, dotProduct_comm write, dotProduct_comm write, mul_sub] at moved
  have first := abs_le.1 (even.lead question other)
  have second := abs_le.1 (even.lead question target)
  rw [scoresAfter_eq, scoresAfter_eq, abs_le]
  constructor <;> linarith [first.1, first.2, second.1, second.2, (abs_le.1 moved).1,
    (abs_le.1 moved).2]

/-- **The mean loss at a start with a small last matrix.** -/
theorem meanLoss_start_le (one_pass : shape.passes = 1) {activationBound : ℝ}
    (bound_pos : 0 < activationBound) {size : ℝ} (size_pos : 0 < size)
    {parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))}
    (even : EvenNetwork size activationBound (WithLp.ofLp parameters))
    (small : 25 * size * (activationBound ^ 2 * ((divisionShape shape).projectedWidth *
      ‖lastDown (WithLp.ofLp parameters)‖ ^ 2)) ≤ 4 * rowEps) :
    meanLoss activationBound Finset.univ parameters ≤ 6 * size + 6 := by
  refine (meanLoss_lt_of_questionLoss_lt (fun question => ?_) ⟨((0, 1), 0), by simp⟩).le
  have cost := crossEntropy_le_of_behind (target := residueToken (shape := shape) (answer question))
    (behind := 6 * size + 1) (scores := questionLogits activationBound (WithLp.ofLp parameters)
      question) fun other => by
    linarith [(abs_le.1 (abs_logits_sub_le one_pass bound_pos size_pos even small question other
      (residueToken (answer question)))).2]
  have classes : (Fintype.card (Token (divisionShape shape).toShape) : ℝ) = 97 := by
    exact_mod_cast Fintype.card_fin 97
  rw [classes] at cost
  rw [questionLoss]
  linarith [log_classes_lt]

/-! The witness for two classes. `JointRateWitness.lean` has starts for the two bounds. -/

example := crossEntropy_le_of_behind (scores := fun _ : Fin 2 => 0) (target := 0) (behind := 0)
  fun _ => by norm_num

end Transformer.CapriMilli.Wide
