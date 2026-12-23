module

public import Transformer.TwoBases.SelfFound.DynamicsGradient

/-!
# The balance at a critical point of one unit

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of one unit; the loss is `modeLoss` of `DynamicsModes`.

`modeProduct` is what the unit writes at one place, the product of its three functions there. Where
the gradient vanishes, `rateᵢ · |zᵢ(k)|² = gain · z₀(k) z₁(k) z₂(k)` for every role `i`
(`critical_product`). So the product at every place is a real number `≥ 0`, and it holds the three
sizes there. `critical_even_pair` is the running example of a critical point with two places.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate

variable {mode : Type*} [Fintype mode]

/-- What the unit writes at one place: the product of its three functions there. -/
noncomputable def modeProduct (weights : RoleWeights mode) (place : mode) : ℂ :=
  weights (0, place) * weights (1, place) * weights (2, place)

omit [Fintype mode] in
/-- The product reads the same from every role. -/
lemma modeProduct_eq (weights : RoleWeights mode) (role : Fin 3) (place : mode) :
    modeProduct weights place =
      weights (role, place) * (weights (role + 1, place) * weights (role + 2, place)) := by
  have h12 : (1 : Fin 3) + 1 = 2 := rfl
  have h13 : (1 : Fin 3) + 2 = 0 := rfl
  have h21 : (2 : Fin 3) + 1 = 0 := rfl
  have h22 : (2 : Fin 3) + 2 = 1 := rfl
  unfold modeProduct
  fin_cases role <;> simp only [Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk, zero_add, h12, h13, h21,
    h22] <;> ring

/-- The squared size of all weights is the sum over the three roles. -/
lemma norm_sq_eq_roleSquare (weights : RoleWeights mode) :
    ‖weights‖ ^ 2 = roleSquare weights 0 + roleSquare weights 1 + roleSquare weights 2 := by
  rw [EuclideanSpace.norm_sq_eq, Fintype.sum_prod_type, Fin.sum_univ_three]
  rfl

/-- A squared size is not negative. -/
lemma roleSquare_nonneg (weights : RoleWeights mode) (role : Fin 3) :
    0 ≤ roleSquare weights role := Finset.sum_nonneg fun _ _ => sq_nonneg _

/-- One weight is at most the whole function. -/
lemma sq_norm_le_roleSquare (weights : RoleWeights mode) (role : Fin 3) (place : mode) :
    ‖weights (role, place)‖ ^ 2 ≤ roleSquare weights role :=
  Finset.single_le_sum (f := fun place => ‖weights (role, place)‖ ^ 2) (fun _ _ => sq_nonneg _)
    (mem_univ place)

/-- A function of size zero is zero. -/
lemma roleSquare_eq_zero_iff (weights : RoleWeights mode) (role : Fin 3) :
    roleSquare weights role = 0 ↔ ∀ place, weights (role, place) = 0 := by
  simp [roleSquare, Finset.sum_eq_zero_iff_of_nonneg]

/-- The rate of a role is not negative. -/
lemma roleRate_nonneg {decay : ℝ} (decay_nonneg : 0 ≤ decay) (weights : RoleWeights mode)
    (role : Fin 3) : 0 ≤ roleRate decay weights role :=
  add_nonneg (mul_nonneg (roleSquare_nonneg _ _) (roleSquare_nonneg _ _)) decay_nonneg

section Critical

variable [DecidableEq mode] {gain decay : ℝ} {weights : RoleWeights mode}

/-- The balance at a critical point: the pull of the other two weights holds each weight. -/
lemma critical_balance (critical : gradient (modeLoss gain decay) weights = 0) (role : Fin 3)
    (place : mode) :
    (roleRate decay weights role : ℂ) * weights (role, place) =
      gain * conj (weights (role + 1, place) * weights (role + 2, place)) := by
  have h := gradient_modeLoss_apply gain decay weights role place
  rw [critical] at h
  exact (sub_eq_zero.1 (by simpa using h.symm))

/-- At a critical point the product at a place is a real number `≥ 0`, and it holds the three sizes
there. -/
lemma critical_product (gain_pos : 0 < gain)
    (critical : gradient (modeLoss gain decay) weights = 0) (role : Fin 3) (place : mode) :
    (modeProduct weights place).im = 0 ∧
      roleRate decay weights role * ‖weights (role, place)‖ ^ 2 =
        gain * (modeProduct weights place).re := by
  have h := congrArg (fun value => value * conj (weights (role, place)))
    (critical_balance critical role place)
  have h' : ((roleRate decay weights role * ‖weights (role, place)‖ ^ 2 : ℝ) : ℂ) =
      gain * conj (modeProduct weights place) := by
    rw [modeProduct_eq weights role place]
    push_cast
    rw [← Complex.mul_conj']
    simp only [map_mul] at h ⊢
    linear_combination h
  have hre := congrArg Complex.re h'
  have him := congrArg Complex.im h'
  simp only [Complex.ofReal_re, Complex.ofReal_im, Complex.re_ofReal_mul, Complex.im_ofReal_mul,
    Complex.conj_re, Complex.conj_im] at hre him
  refine ⟨?_, hre⟩
  have := (mul_eq_zero.1 him.symm).resolve_left gain_pos.ne'
  linarith

end Critical

/-- The unit with the value `1` at both of two places is a critical point for the gain `4`: each
squared size is `2`, so each rate is `4`. -/
lemma critical_even_pair :
    gradient (modeLoss 4 0) (WithLp.toLp 2 fun _ => 1 : RoleWeights (Fin 2)) = 0 := by
  ext ⟨role, place⟩
  rw [gradient_modeLoss_apply]
  simp [roleRate, roleSquare]
  norm_num

example := critical_product (by norm_num : (0 : ℝ) < 4) critical_even_pair 0 1

end Transformer.TwoBases.SelfFound
