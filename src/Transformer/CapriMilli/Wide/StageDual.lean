module

public import Transformer.CapriMilli.Wide.StageLoss

/-!
# A stage of the much wider Capri-Milli: one question can be moved alone

Target T9b, the part that uses the independence of the features. Independent features have a dual
family (`exists_dual`): rows `dual item` that pair to `1` with the features of `item` and to `0`
with those of every other question. Adding `singleChange (dual item) direction` to the matrix moves
the product of `item` alone, by `direction` (`product_singleChange`).

At a critical point of the loss this gives, for each question by itself,

* a pairing of its `costSlope` with the change of its write that is as small as
  `questions · decay · ‖down‖ · ‖dual item‖` (`abs_costSlope_normalizedChange_le`);
* for the matrix itself as the change, the balance of the weight decay against all questions
  (`decay_mul_sq_eq`).
-/

@[expose] public section

open Transformer.Landscape.Neural (dense)

namespace Transformer.CapriMilli.Wide

variable {question unit channel category : Type*} [Fintype question] [Fintype unit]
  [Fintype channel] [Fintype category]

/-- **Independent features have a dual family.** -/
theorem exists_dual {features : question → unit → ℝ} (independent : LinearIndependent ℝ features) :
    ∃ dual : question → unit → ℝ, ∀ item, features item ⬝ᵥ dual item = 1 ∧
      ∀ other ≠ item, features other ⬝ᵥ dual item = 0 := by
  classical
  obtain ⟨inverse, inverts⟩ := LinearMap.exists_leftInverse_of_injective
    (Fintype.linearCombination ℝ features)
    (LinearMap.ker_eq_bot.2
      (linearIndependent_iff_injective_fintypeLinearCombination.1 independent))
  have value (other item : question) : features other ⬝ᵥ (fun input =>
      inverse (Pi.single input 1) item) = (Pi.single other 1 : question → ℝ) item := by
    have applied := congrFun (LinearMap.congr_fun inverts (Pi.single other 1)) item
    rw [LinearMap.comp_apply, Fintype.linearCombination_apply_single, one_smul,
      LinearMap.id_apply] at applied
    rw [← applied]
    conv_rhs => rw [pi_eq_sum_univ' (features other)]
    simp [dotProduct, Finset.sum_apply]
  exact ⟨fun item input => inverse (Pi.single input 1) item, fun item =>
    ⟨by rw [value, Pi.single_eq_same], fun other different => by
      rw [value, Pi.single_eq_of_ne different.symm]⟩⟩

/-- The change of the matrix with the entries `dual input * direction output`. -/
noncomputable def singleChange (dual : unit → ℝ) (direction : channel → ℝ) :
    EuclideanSpace ℝ (unit × channel) :=
  WithLp.toLp 2 fun entry => dual entry.1 * direction entry.2

omit [Fintype question] [Fintype channel] in
theorem product_singleChange (features : question → unit → ℝ) (dual : unit → ℝ)
    (direction : channel → ℝ) (item : question) :
    product features (singleChange dual direction) item = (features item ⬝ᵥ dual) • direction := by
  funext index
  simp only [product, dense, singleChange, Pi.smul_apply, smul_eq_mul, dotProduct, Finset.sum_mul]
  exact Finset.sum_congr rfl fun input _ => by ring

theorem norm_singleChange (dual : unit → ℝ) (direction : channel → ℝ) :
    ‖singleChange dual direction‖ = √(dual ⬝ᵥ dual) * √(direction ⬝ᵥ direction) := by
  rw [← Real.sqrt_mul (dotProduct_self_nonneg dual), EuclideanSpace.norm_eq]
  congr 1
  simp only [singleChange, Real.norm_eq_abs, sq_abs, dotProduct, Finset.sum_mul_sum,
    Fintype.sum_prod_type]
  exact Finset.sum_congr rfl fun input _ => Finset.sum_congr rfl fun output _ => by ring

omit [Fintype question] in
/-- The product is bounded by the matrix. -/
theorem product_square_le (features : question → unit → ℝ)
    (down : EuclideanSpace ℝ (unit × channel)) (item : question) :
    product features down item ⬝ᵥ product features down item ≤
      features item ⬝ᵥ features item * ‖down‖ ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq, Fintype.sum_prod_type_right, Finset.mul_sum]
  refine Finset.sum_le_sum fun output _ => ?_
  rw [← sq, product, dense]
  simpa only [dotProduct, ← sq, Real.norm_eq_abs, sq_abs] using
    Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (features item) fun input => down (input, output)

theorem normalizedChange_zero (eps : ℝ) (vector : channel → ℝ) :
    normalizedChange eps vector 0 = 0 := by simp [normalizedChange]

variable {features : question → unit → ℝ} {eps scale decay : ℝ} {base : question → channel → ℝ}
  {rows : category → channel → ℝ} {target : question → category}
  {down : EuclideanSpace ℝ (unit × channel)}

/-- **One question by itself at any matrix**: the gradient pairs with the change that moves the
product of `item` alone through the slope of that question only. -/
theorem inner_gradient_singleChange (eps_pos : 0 < eps) {dual : question → unit → ℝ}
    (dual_eq : ∀ item, features item ⬝ᵥ dual item = 1 ∧
      ∀ other ≠ item, features other ⬝ᵥ dual item = 0) (item : question) (direction : channel → ℝ) :
    inner ℝ (gradient (stageLoss eps scale decay features base rows target) down)
        (singleChange (dual item) direction) =
      costSlope scale rows (base item) (target item) (written eps features down item) ⬝ᵥ
          normalizedChange eps (product features down item) direction / Fintype.card question +
        decay * inner ℝ down (singleChange (dual item) direction) := by
  rw [inner_gradient_stageLoss features down _ scale decay base rows target eps_pos,
    Finset.sum_eq_single_of_mem item (Finset.mem_univ item) fun other _ different => ?_,
    product_singleChange, (dual_eq item).1, one_smul]
  rw [product_singleChange, (dual_eq item).2 other different, zero_smul, normalizedChange_zero,
    dotProduct_zero]

/-- **At a critical point each question nearly rests by itself.** -/
theorem abs_costSlope_normalizedChange_le (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {dual : question → unit → ℝ} (dual_eq : ∀ item, features item ⬝ᵥ dual item = 1 ∧
      ∀ other ≠ item, features other ⬝ᵥ dual item = 0)
    (rests : gradient (stageLoss eps scale decay features base rows target) down = 0)
    (item : question) (direction : channel → ℝ) :
    |costSlope scale rows (base item) (target item) (written eps features down item) ⬝ᵥ
        normalizedChange eps (product features down item) direction| ≤
      Fintype.card question * decay * ‖down‖ * √(dual item ⬝ᵥ dual item) *
        √(direction ⬝ᵥ direction) := by
  have questions : (0 : ℝ) < Fintype.card question := by
    exact_mod_cast Fintype.card_pos_iff.2 ⟨item⟩
  have balance := inner_gradient_singleChange (scale := scale) (decay := decay) (base := base)
    (rows := rows) (target := target) (down := down) eps_pos dual_eq item direction
  rw [rests, inner_zero_left] at balance
  have value : costSlope scale rows (base item) (target item) (written eps features down item) ⬝ᵥ
      normalizedChange eps (product features down item) direction =
        -(Fintype.card question * decay * inner ℝ down (singleChange (dual item) direction)) := by
    field_simp at balance
    linarith
  rw [value, abs_neg, abs_mul, abs_of_pos (mul_pos questions decay_pos), mul_assoc _ ‖down‖,
    mul_assoc _ (‖down‖ * _), mul_assoc ‖down‖, ← norm_singleChange]
  exact mul_le_mul_of_nonneg_left (abs_real_inner_le_norm _ _) (by positivity)

/-- **At a critical point the weight decay balances the questions.** -/
theorem decay_mul_sq_eq (eps_pos : 0 < eps)
    (rests : gradient (stageLoss eps scale decay features base rows target) down = 0) :
    decay * ‖down‖ ^ 2 =
      -(∑ item, costSlope scale rows (base item) (target item) (written eps features down item) ⬝ᵥ
        normalizedChange eps (product features down item) (product features down item)) /
          Fintype.card question := by
  have balance := inner_gradient_stageLoss features down down scale decay base rows target eps_pos
  rw [rests, inner_zero_left, real_inner_self_eq_norm_sq] at balance
  rw [neg_div]
  linarith

/-! The witnesses: two questions with the features `(1, 0)` and `(0, 1)`, three channels, two
classes. The matrix `0` is a critical point there, because all class rows are `0`. -/

section

variable (item : Fin 2) (direction : Fin 3 → ℝ)

/-- The features `(1, 0)` and `(0, 1)` of the witnesses are independent. -/
theorem witness_independent : LinearIndependent ℝ (fun item input : Fin 2 =>
    (if item = input then 1 else 0 : ℝ)) := by
  refine Fintype.linearIndependent_iff.2 fun weights vanishes item => ?_
  simpa using congrFun vanishes item

/-- With class rows `0` the matrix `0` is a critical point of the witnesses' loss. -/
theorem witness_rests : gradient (stageLoss (unit := Fin 2) 1e-5 1 0.01
    (fun item input : Fin 2 => (if item = input then 1 else 0 : ℝ)) 0
    (0 : Fin 2 → Fin 3 → ℝ) id) 0 = 0 := by
  refine ext_inner_right ℝ fun change => ?_
  rw [inner_gradient_stageLoss _ _ _ _ _ _ _ _ (by norm_num), inner_zero_left]
  simp [costSlope]

/-- The features of the witnesses are their own dual family. -/
theorem witness_dual (item : Fin 2) :
    (fun input : Fin 2 => (if item = input then 1 else 0 : ℝ)) ⬝ᵥ
        (fun input => if item = input then 1 else 0) = 1 ∧
      ∀ other ≠ item, (fun input : Fin 2 => (if other = input then 1 else 0 : ℝ)) ⬝ᵥ
        (fun input => if item = input then 1 else 0) = 0 := by
  simp +contextual [dotProduct, eq_comm]

/-- The rows of the witnesses have squared length at most `1`. -/
theorem witness_dual_le (item : Fin 2) :
    (fun input : Fin 2 => (if item = input then 1 else 0 : ℝ)) ⬝ᵥ
      (fun input => if item = input then 1 else 0) ≤ 1 :=
  (witness_dual item).1.le

example := exists_dual witness_independent

example := inner_gradient_singleChange (scale := 1) (decay := 0.01) (base := 0)
  (rows := ![![1, 0, 0], ![0, 1, 0]]) (target := id) (down := 0) (eps := 1e-5) (by norm_num)
  witness_dual item direction

example := abs_costSlope_normalizedChange_le (by norm_num) (by norm_num) witness_dual witness_rests
  item direction

example := decay_mul_sq_eq (by norm_num) witness_rests

end

end Transformer.CapriMilli.Wide
