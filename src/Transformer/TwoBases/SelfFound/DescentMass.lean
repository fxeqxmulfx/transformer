module

public import Transformer.TwoBases.SelfFound.DescentData

/-!
# Descent on the data and descent against the gathered table

Source: the question whether product units find the two bases of `a / b + c` by themselves, for
`dataDescend` of `DescentData`.

Let the features be orthogonal and all of the square size `mass`. In the first layer of `a / b + c`
the mass is `1`, for every numerator has a channel of its own. In the second it is `96`, for `96`
pairs share each quotient.

* `dataGradient_eq`: the gradient on the data is that of `descend`, except that each function
  shrinks `mass` times as fast. So `descend` itself is the gradient step on the data only for the
  mass `1`.
* `smul_dataDescend`: the two are the same up to a change of scale. When `scale ^ 3 = mass`, a step
  of `dataDescend` with the rate `rate` from a unit is a step of `descend` with the rate
  `rate / scale` from `scale` times the unit. What is proved about `descend` for every table and
  small rates therefore holds for the descent on the data (`iterate_dataDescend_eq`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate

variable {A B C D : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D]
  {features : D → A → ℂ} {mass : ℝ}

section Pulls

private lemma sum_turn {X Y Z : Type*} [Fintype X] [Fintype Y] [Fintype Z] (term : X → Y → Z → ℂ) :
    ∑ x, ∑ y, ∑ z, term x y z = ∑ z, ∑ y, ∑ x, term x y z := by
  rw [sum_comm]
  refine Eq.trans ?_ sum_comm
  exact sum_congr rfl fun y _ => sum_comm

variable (features) (residual : D → B → C → ℂ) (left : A → ℂ) (right : B → ℂ) (out : C → ℂ)

omit [Fintype A] in
/-- The pull of the residual on the first function is that of the gathered table. -/
lemma gather_pullLeft : gather features (pullLeft residual right out) =
    pullLeft (seen features residual) right out := by
  funext i
  simp only [gather, pullLeft, seen, mul_sum, sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun b _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun c _ => sum_congr rfl fun d _ => by ring

omit [Fintype B] in
/-- The pull of the residual on the second function is that of the gathered table. -/
lemma pullRight_readThrough : pullRight residual (readThrough features left) out =
    pullRight (seen features residual) left out := by
  funext b
  simp only [readThrough, pullRight, seen, map_sum, map_mul, sum_mul, mul_sum]
  refine (sum_turn _).trans ?_
  exact sum_congr rfl fun i _ => sum_congr rfl fun c _ => sum_congr rfl fun d _ => by ring

omit [Fintype C] in
/-- The pull of the residual on the function of the answer is that of the gathered table. -/
lemma pullAnswer_readThrough : pullAnswer residual (readThrough features left) right =
    pullAnswer (seen features residual) left right := by
  funext c
  simp only [readThrough, pullAnswer, seen, map_sum, map_mul, sum_mul, mul_sum]
  refine (sum_turn _).trans ?_
  exact sum_congr rfl fun i _ => sum_congr rfl fun b _ => sum_congr rfl fun d _ => by ring

variable (scale : ℝ) (table : A → B → C → ℂ)

omit [Fintype A] in
lemma pullLeft_smul : pullLeft table (scale • right) (scale • out) =
    scale ^ 2 • pullLeft table right out := by
  funext i
  simp only [pullLeft, Pi.smul_apply, Complex.real_smul, map_mul, Complex.conj_ofReal, mul_sum]
  exact sum_congr rfl fun b _ => sum_congr rfl fun c _ => by push_cast; ring

omit [Fintype B] in
lemma pullRight_smul : pullRight table (scale • left) (scale • out) =
    scale ^ 2 • pullRight table left out := by
  funext b
  simp only [pullRight, Pi.smul_apply, Complex.real_smul, map_mul, Complex.conj_ofReal, mul_sum]
  exact sum_congr rfl fun i _ => sum_congr rfl fun c _ => by push_cast; ring

omit [Fintype C] in
lemma pullAnswer_smul : pullAnswer table (scale • left) (scale • right) =
    scale ^ 2 • pullAnswer table left right := by
  funext c
  simp only [pullAnswer, Pi.smul_apply, Complex.real_smul, map_mul, Complex.conj_ofReal, mul_sum]
  exact sum_congr rfl fun i _ => sum_congr rfl fun b _ => by push_cast; ring

end Pulls

section Orthogonal

variable [DecidableEq A] (orthogonal : IsOrthogonal (fun i d => features d i) mass)

include orthogonal

/-- Orthogonal features give a function back, `mass` times. -/
lemma gather_readThrough (left : A → ℂ) :
    gather features (readThrough features left) = (mass : ℂ) • left := by
  funext i
  simp only [gather, readThrough, mul_sum]
  rw [sum_comm]
  have entry (j : A) : ∑ d, conj (features d i) * (left j * features d j) =
      left j * if i = j then (mass : ℂ) else 0 := by
    rw [← orthogonal.inner i j, mul_sum]
    exact sum_congr rfl fun d _ => by ring
  simp only [entry, mul_ite, mul_zero, sum_ite_eq, mem_univ, ite_true]
  exact mul_comm _ _

/-- The squared size of what a unit reads on the data. -/
lemma size_readThrough (left : A → ℂ) :
    size (readThrough features left) ^ 2 = mass * size left ^ 2 := by
  have read := sum_read orthogonal left
  rw [star_dotProduct_self] at read
  have total := star_dotProduct_self (readThrough features left)
  simp only [dotProduct, Pi.star_apply, RCLike.star_def] at total
  exact_mod_cast total.symm.trans read

/-- **The gradient on the data for orthogonal features of one size.** Each function shrinks `mass`
times as fast as in `unitGradient`, and the pulls are those of the gathered table. -/
theorem dataGradient_eq (residual : D → B → C → ℂ) (unit : ProductUnit A B C) :
    dataGradient features residual unit =
      (((mass * (size unit.2.1 ^ 2 * size unit.2.2 ^ 2) : ℝ) : ℂ) • unit.1 -
          pullLeft (seen features residual) unit.2.1 unit.2.2,
        ((mass * (size unit.1 ^ 2 * size unit.2.2 ^ 2) : ℝ) : ℂ) • unit.2.1 -
          pullRight (seen features residual) unit.1 unit.2.2,
        ((mass * (size unit.1 ^ 2 * size unit.2.1 ^ 2) : ℝ) : ℂ) • unit.2.2 -
          pullAnswer (seen features residual) unit.1 unit.2.1) := by
  have linear (scale : ℂ) (first second : D → ℂ) :
      gather features (scale • first - second) =
        scale • gather features first - gather features second := by
    funext i
    simp only [gather, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, mul_sub, sum_sub_distrib, mul_sum]
    exact congrArg₂ _ (sum_congr rfl fun d _ => by ring) rfl
  refine Prod.ext ?_ (Prod.ext ?_ ?_)
  · simp only [dataGradient, unitGradient, linear, gather_readThrough orthogonal, gather_pullLeft,
      smul_smul]
    push_cast
    rw [mul_comm (mass : ℂ)]
  · simp only [dataGradient, unitGradient, size_readThrough orthogonal, pullRight_readThrough,
      mul_assoc]
  · simp only [dataGradient, unitGradient, size_readThrough orthogonal, pullAnswer_readThrough,
      mul_assoc]

/-- **A step on the data is a step of `descend` after a change of scale.** -/
theorem smul_dataDescend {scale : ℝ} (scale_ne : scale ≠ 0) (cube : scale ^ 3 = mass) (rate : ℝ)
    (residual : D → B → C → ℂ) (unit : ProductUnit A B C) :
    scale • dataDescend rate features residual unit =
      descend (rate / scale) (seen features residual) (scale • unit) := by
  subst cube
  have scale_ne' : (scale : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr scale_ne
  rw [dataDescend, dataGradient_eq orthogonal]
  refine Prod.ext ?_ (Prod.ext ?_ ?_) <;> funext place <;>
    simp only [descend, Prod.smul_fst, Prod.smul_snd, Prod.fst_sub, Prod.snd_sub, Pi.sub_apply,
      Pi.smul_apply, smul_eq_mul, Complex.real_smul, size_sq_time_smul, pullLeft_smul,
      pullRight_smul, pullAnswer_smul] <;>
    push_cast <;> field_simp

/-- **A run on the data is a run of `descend` after a change of scale.** -/
theorem iterate_dataDescend_eq {scale : ℝ} (scale_ne : scale ≠ 0) (cube : scale ^ 3 = mass)
    (rate : ℝ) (residual : D → B → C → ℂ) (round : ℕ) (unit : ProductUnit A B C) :
    (dataDescend rate features residual)^[round] unit = scale⁻¹ •
      (descend (rate / scale) (seen features residual))^[round] (scale • unit) := by
  rw [eq_inv_smul_iff₀ scale_ne]
  exact Function.Semiconj.iterate_right (f := fun unit : ProductUnit A B C => scale • unit)
    (smul_dataDescend orthogonal scale_ne cube rate residual) round unit

end Orthogonal

/-- Eight data that share one channel: the mass is `8`, and the scale is `2`. -/
lemma isOrthogonal_shared : IsOrthogonal (fun (_ : Fin 1) (_ : Fin 8) => (1 : ℂ)) 8 where
  mass_pos := by norm_num
  inner i j := by simp [Subsingleton.elim i j]

example := dataGradient_eq (features := fun (_ : Fin 8) (_ : Fin 1) => 1) isOrthogonal_shared
  (fun _ (_ _ : Fin 1) => 1) (1, 1, 1)

example := smul_dataDescend (features := fun (_ : Fin 8) (_ : Fin 1) => 1) isOrthogonal_shared
  two_ne_zero (by norm_num) 1 (fun _ (_ _ : Fin 1) => 1) (1, 1, 1)

example := iterate_dataDescend_eq (features := fun (_ : Fin 8) (_ : Fin 1) => 1) isOrthogonal_shared
  two_ne_zero (by norm_num) 1 (fun _ (_ _ : Fin 1) => 1) 5 (1, 1, 1)

end Transformer.TwoBases.SelfFound
