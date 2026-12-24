module

public import Transformer.CapriMilli.Wide.JointGap
public import Transformer.CapriMilli.Wide.JointRateMargin
public import Transformer.CapriMilli.Wide.StageDual

/-!
# A much wider Capri-Milli at one learning rate: the slope of a stage

If the features of a stage have a gap and some question has a loss of middle size, the gradient of
the loss of the stage in the matrix `Down` is not small (`norm_gradient_stageLoss_ge`): its length
is at least the gap times a number that does not depend on the units, over the divisor of the
normalized write of this question. The weight decay is subtracted.

The matrix can change the product of one question alone, by a change of length at most `1 / gap`
(`HasGap.exists_readsOff`). If the gradient were smaller, the question would nearly rest by itself,
and `EvenRows.loss_small_or_large` gives it a very small or a very large loss.
-/

@[expose] public section

open Transformer.Landscape.Neural (crossEntropy)

namespace Transformer.CapriMilli.Wide

variable {question unit channel category : Type*} [Fintype question] [Fintype unit]
  [Fintype channel] [Fintype category] [Nonempty channel] [Nontrivial category]
  {features : question → unit → ℝ} {eps scale decay size gap loss : ℝ}
  {base : question → channel → ℝ} {rows : category → channel → ℝ} {target : question → category}
  {down : EuclideanSpace ℝ (unit × channel)}

/-- How strongly a question with at least the loss `loss` pulls at its normalized write. -/
noncomputable def pullOf (scale size loss : ℝ) : ℝ := scale * (1 - Real.exp (-loss)) * √size / 10

theorem pullOf_pos (scale_pos : 0 < scale) (size_pos : 0 < size) (loss_pos : 0 < loss) :
    0 < pullOf scale size loss := by
  have : Real.exp (-loss) < 1 := by
    rw [← Real.exp_zero]
    exact Real.exp_lt_exp.2 (neg_neg_iff_pos.2 loss_pos)
  have := sub_pos.2 this
  unfold pullOf
  positivity

/-- **A question with a loss of middle size gives the matrix a slope.** -/
theorem norm_gradient_stageLoss_ge (even : EvenRows size rows) (size_pos : 0 < size)
    (eps_pos : 0 < eps) (scale_pos : 0 < scale) (decay_nonneg : 0 ≤ decay)
    (has : HasGap gap features) (gap_pos : 0 < gap) {item : question}
    (lead : ∀ row, |base item ⬝ᵥ rows row| ≤ 3 * size) (loss_pos : 0 < loss)
    (large : loss ≤ crossEntropy (scoresAfter scale rows (base item)
      (written eps features down item)) (target item))
    (above : (Fintype.card category - 1) *
      Real.exp (-restMargin scale size (Fintype.card channel)) < loss)
    (below : crossEntropy (scoresAfter scale rows (base item) (written eps features down item))
      (target item) < restMargin scale size (Fintype.card channel)) :
    gap * pullOf scale size loss /
        (Fintype.card question * rootSize eps (product features down item)) ≤
      ‖gradient (stageLoss eps scale decay features base rows target) down‖ + decay * ‖down‖ := by
  have questions : (0 : ℝ) < Fintype.card question := by
    exact_mod_cast Fintype.card_pos_iff.2 ⟨item⟩
  have root_pos := rootSize_pos (product features down item) eps_pos
  have pull_pos := pullOf_pos scale_pos size_pos loss_pos
  have wrong := wrongPart_ge scale (base item) (target item) (written eps features down item) large
  by_contra flat
  rw [not_le, lt_div_iff₀ (by positivity)] at flat
  choose dual reads short using fun other => has.exists_readsOff gap_pos other
  have nearly (direction : channel → ℝ) :
      |costSlope scale rows (base item) (target item) (written eps features down item) ⬝ᵥ
        normalizedChange eps (product features down item) direction| ≤
          pullOf scale size loss / rootSize eps (product features down item) *
            √(direction ⬝ᵥ direction) := by
    have split := inner_gradient_singleChange (scale := scale) (decay := decay) (base := base)
      (rows := rows) (target := target) (down := down) eps_pos
      (dual := dual) (fun other => ⟨(dotProduct_comm _ _).trans (reads other).1,
        fun another different => (dotProduct_comm _ _).trans ((reads other).2 another different)⟩)
      item direction
    set change := singleChange (dual item) direction with change_eq
    have length : ‖change‖ ≤ 1 / gap * √(direction ⬝ᵥ direction) := by
      rw [change_eq, norm_singleChange]
      gcongr
      exact Real.sqrt_le_iff.2 ⟨by positivity, short item⟩
    have first := abs_real_inner_le_norm
      (gradient (stageLoss eps scale decay features base rows target) down) change
    have second := abs_real_inner_le_norm down change
    set pairing := costSlope scale rows (base item) (target item)
      (written eps features down item) ⬝ᵥ
        normalizedChange eps (product features down item) direction with pairing_eq
    change |pairing| ≤ _
    have value : pairing / Fintype.card question = inner ℝ
        (gradient (stageLoss eps scale decay features base rows target) down) change -
          decay * inner ℝ down change := by linarith
    have bound : |pairing| / Fintype.card question ≤
        (‖gradient (stageLoss eps scale decay features base rows target) down‖ + decay * ‖down‖) *
          ‖change‖ := by
      rw [← abs_of_pos questions, ← abs_div, value]
      refine (abs_sub _ _).trans ?_
      rw [abs_mul, abs_of_nonneg decay_nonneg, add_mul, mul_assoc]
      exact add_le_add first (mul_le_mul_of_nonneg_left second decay_nonneg)
    rw [div_le_iff₀ questions] at bound
    refine bound.trans ?_
    set total := ‖gradient (stageLoss eps scale decay features base rows target) down‖ +
      decay * ‖down‖ with total_eq
    have total_nonneg : 0 ≤ total := by positivity
    calc total * ‖change‖ * Fintype.card question ≤
          total * (1 / gap * √(direction ⬝ᵥ direction)) * Fintype.card question := by gcongr
      _ = total * (Fintype.card question * rootSize eps (product features down item)) /
            (gap * rootSize eps (product features down item)) * √(direction ⬝ᵥ direction) := by
          field_simp
      _ ≤ gap * pullOf scale size loss / (gap * rootSize eps (product features down item)) *
            √(direction ⬝ᵥ direction) := by gcongr
      _ = _ := by field_simp
  rcases even.loss_small_or_large (vector := product features down item) (target := target item)
    size_pos eps_pos scale_pos lead
    (error := pullOf scale size loss / rootSize eps (product features down item))
    (wrongPart_pos _ _ _ _) (by
      rw [mul_div_cancel₀ _ root_pos.ne', pullOf]
      gcongr
      exact wrong) nearly with small | extreme
  · exact absurd (large.trans small) (not_le.2 above)
  · exact absurd extreme (not_le.2 below)

/-! The witness: two questions with the features of `hasGap_one`, two unit rows of two channels and
any matrix that gives the first question a loss of middle size. -/

theorem witness_cost : crossEntropy (scoresAfter 100 (fun row index : Fin 2 => if row = index then
    (1 : ℝ) else 0) ((0 : Fin 2 → Fin 2 → ℝ) 0) (written 1 (fun item unit : Fin 2 => if item = unit
      then (1 : ℝ) else 0) (0 : EuclideanSpace ℝ (Fin 2 × Fin 2)) 0)) (id 0) = Real.log 2 := by
  have flat : scoresAfter 100 (fun row index : Fin 2 => if row = index then (1 : ℝ) else 0)
      ((0 : Fin 2 → Fin 2 → ℝ) 0) (written 1 (fun item unit : Fin 2 => if item = unit then (1 : ℝ)
        else 0) (0 : EuclideanSpace ℝ (Fin 2 × Fin 2)) 0) = 0 := by
    funext row
    simp [scoresAfter, written, Landscape.Neural.rmsNorm, Landscape.Neural.dense]
  rw [flat, crossEntropy]
  simp

theorem witness_margin : 2 < restMargin 100 1 2 := by
  have root : 1 ≤ √(2 : ℝ) := Real.le_sqrt_of_sq_le (by norm_num)
  rw [restMargin, Real.sqrt_one]
  linarith

example := norm_gradient_stageLoss_ge (down := (0 : EuclideanSpace ℝ (Fin 2 × Fin 2)))
  (scale := 100) (decay := 1) (loss := 1 / 2) (base := 0) (target := id) evenRows_unit one_pos
  one_pos (by norm_num) zero_le_one hasGap_one one_pos (item := 0) (by simp) (by norm_num) (by
    rw [witness_cost]
    linarith [Real.log_two_gt_d9]) (by
    rw [Fintype.card_fin]
    have far := Real.add_one_le_exp (restMargin 100 1 (2 : ℕ))
    rw [Real.exp_neg, mul_inv_lt_iff₀ (Real.exp_pos _)]
    push_cast at far ⊢
    linarith [witness_margin]) (by
    rw [witness_cost, Fintype.card_fin]
    push_cast
    linarith [Real.log_two_lt_d9, witness_margin])

end Transformer.CapriMilli.Wide
