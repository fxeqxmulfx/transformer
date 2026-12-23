module

public import Transformer.Landscape.SaddleAvoidance

/-!
# One product unit, place by place

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of one unit. A unit is three complex functions, one for each role: it multiplies a function
of the first input by a function of the second and writes a function of the answer.

`DynamicsCoordinates` rewrites the squared loss of one unit against the plain labels in the amounts
of the characters. Up to a constant it is `modeLoss`,
`½ S₀ S₁ S₂ - gain · Re Σₖ z₀(k) z₁(k) z₂(k) + decay / 2 · (S₀ + S₁ + S₂)`,
where `Sᵢ = Σₖ |zᵢ(k)|²` is the squared size of the function in role `i` (`roleSquare`) and
`gain = √|G|`. The middle term is the correlation of the unit with the labels. The first term is
the squared size of what the unit writes: the squared loss itself keeps the weights bounded, and no
other penalty is added. The last term is plain weight decay, and `decay = 0` is allowed.

Here the places `k` are any finite set. That they are characters is a fact about the labels, which
this file does not use.

* `modeLoss_add_single`: along one weight the loss is a parabola.
* The gradient is in `DynamicsGradient`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset InnerProductSpace
open scoped ComplexConjugate

/-- The weights of one product unit: three complex functions of `index`, one for each role. -/
abbrev RoleWeights (index : Type*) := EuclideanSpace ℂ (Fin 3 × index)

variable {mode : Type*} [Fintype mode]

/-- The squared size of the function in one role. -/
noncomputable def roleSquare (weights : RoleWeights mode) (role : Fin 3) : ℝ :=
  ∑ k, ‖weights (role, k)‖ ^ 2

/-- The rate at which the function in one role shrinks: the product of the squared sizes of the
other two, and the weight decay. The roles are counted around the circle `0, 1, 2`. -/
noncomputable def roleRate (decay : ℝ) (weights : RoleWeights mode) (role : Fin 3) : ℝ :=
  roleSquare weights (role + 1) * roleSquare weights (role + 2) + decay

/-- **The loss of one unit in coordinates**: half the squared size of what the unit writes, minus
its gain on the labels, plus weight decay. -/
noncomputable def modeLoss (gain decay : ℝ) (weights : RoleWeights mode) : ℝ :=
  1 / 2 * (roleSquare weights 0 * roleSquare weights 1 * roleSquare weights 2) -
    gain * (∑ k, weights (0, k) * weights (1, k) * weights (2, k)).re +
    decay / 2 * (roleSquare weights 0 + roleSquare weights 1 + roleSquare weights 2)

/-- The loss reads the same from every role. -/
lemma modeLoss_eq (gain decay : ℝ) (weights : RoleWeights mode) (role : Fin 3) :
    modeLoss gain decay weights =
      1 / 2 * (roleSquare weights role * roleSquare weights (role + 1) *
        roleSquare weights (role + 2)) -
      gain * (∑ k, weights (role, k) * (weights (role + 1, k) * weights (role + 2, k))).re +
      decay / 2 * (roleSquare weights role + roleSquare weights (role + 1) +
        roleSquare weights (role + 2)) := by
  have h12 : (1 : Fin 3) + 1 = 2 := rfl
  have h13 : (1 : Fin 3) + 2 = 0 := rfl
  have h21 : (2 : Fin 3) + 1 = 0 := rfl
  have h22 : (2 : Fin 3) + 2 = 1 := rfl
  unfold modeLoss
  fin_cases role <;> simp only [Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk, zero_add, h12, h13, h21,
    h22]
  · simp only [mul_assoc]
  · have : ∀ k, weights (0, k) * weights (1, k) * weights (2, k) =
      weights (1, k) * (weights (2, k) * weights (0, k)) := fun k => by ring
    simp only [this]
    ring
  · have : ∀ k, weights (0, k) * weights (1, k) * weights (2, k) =
      weights (2, k) * (weights (0, k) * weights (1, k)) := fun k => by ring
    simp only [this]
    ring

/-- The real inner product of two units. -/
lemma inner_eq (first second : RoleWeights mode) :
    inner ℝ first second = ∑ place, (conj (first place) * second place).re := by
  simp [PiLp.inner_apply, mul_comm]

variable [DecidableEq mode]

/-- The inner product with a single weight. -/
lemma inner_single (weights : RoleWeights mode) (role : Fin 3) (k : mode) (value : ℂ) :
    inner ℝ weights (EuclideanSpace.single (role, k) value) =
      (conj (weights (role, k)) * value).re := by
  rw [inner_eq, Finset.sum_eq_single (role, k)] <;> simp +contextual

/-- A step along one weight changes the size of its role and no other. -/
lemma roleSquare_add_single (weights : RoleWeights mode) (role : Fin 3) (k : mode) (value : ℂ)
    (time : ℝ) :
    roleSquare (weights + time • EuclideanSpace.single (role, k) value) role =
      roleSquare weights role + 2 * time * (conj (weights (role, k)) * value).re +
        time ^ 2 * ‖value‖ ^ 2 := by
  unfold roleSquare
  rw [← Finset.add_sum_erase _ _ (mem_univ k), ← Finset.add_sum_erase univ
    (fun j => ‖weights (role, j)‖ ^ 2) (mem_univ k)]
  have hrest : ∀ j ∈ univ.erase k,
      ‖(weights + time • EuclideanSpace.single (role, k) value) (role, j)‖ ^ 2 =
        ‖weights (role, j)‖ ^ 2 := fun j hj => by
    simp [(Finset.mem_erase.1 hj).1]
  have hplace : (weights + time • EuclideanSpace.single (role, k) value) (role, k) =
      weights (role, k) + time * value := by simp
  rw [Finset.sum_congr rfl hrest, hplace]
  simp only [Complex.sq_norm, Complex.normSq_apply, Complex.add_re, Complex.add_im,
    Complex.mul_re, Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im, Complex.conj_re,
    Complex.conj_im]
  ring

omit [Fintype mode] in
/-- A change of one weight leaves the other two functions alone. -/
lemma add_single_of_ne (weights : RoleWeights mode) {role other : Fin 3} (hne : other ≠ role)
    (k j : mode) (value : ℂ) (time : ℝ) :
    (weights + time • EuclideanSpace.single (role, k) value) (other, j) = weights (other, j) := by
  simp [hne]

/-- A change of one weight leaves the sizes of the other two functions alone. -/
lemma roleSquare_add_single_of_ne (weights : RoleWeights mode) {role other : Fin 3}
    (hne : other ≠ role) (k : mode) (value : ℂ) (time : ℝ) :
    roleSquare (weights + time • EuclideanSpace.single (role, k) value) other =
      roleSquare weights other := by
  simp only [roleSquare, add_single_of_ne weights hne]

/-- The loss along one weight is a parabola. -/
lemma modeLoss_add_single (gain decay : ℝ) (weights : RoleWeights mode) (role : Fin 3) (k : mode)
    (value : ℂ) (time : ℝ) :
    modeLoss gain decay (weights + time • EuclideanSpace.single (role, k) value) =
      modeLoss gain decay weights +
        time * ((roleRate decay weights role * conj (weights (role, k)) -
          gain * (weights (role + 1, k) * weights (role + 2, k))) * value).re +
        time ^ 2 * (roleRate decay weights role / 2 * ‖value‖ ^ 2) := by
  have h1 : role + 1 ≠ role := by fin_cases role <;> decide
  have h2 : role + 2 ≠ role := by fin_cases role <;> decide
  rw [modeLoss_eq gain decay _ role, modeLoss_eq gain decay weights role, roleSquare_add_single,
    roleSquare_add_single_of_ne weights h1, roleSquare_add_single_of_ne weights h2]
  simp only [add_single_of_ne weights h1, add_single_of_ne weights h2]
  have hsum : ∑ j, (weights + time • EuclideanSpace.single (role, k) value) (role, j) *
      (weights (role + 1, j) * weights (role + 2, j)) =
      ∑ j, weights (role, j) * (weights (role + 1, j) * weights (role + 2, j)) +
        time * value * (weights (role + 1, k) * weights (role + 2, k)) := by
    simp only [PiLp.add_apply, PiLp.smul_apply, add_mul, Finset.sum_add_distrib]
    congr 1
    rw [Finset.sum_eq_single k] <;> simp +contextual
  rw [hsum]
  simp only [roleRate, Complex.add_re, Complex.sub_re, Complex.mul_re, Complex.ofReal_re,
    Complex.ofReal_im, Complex.sub_im, Complex.mul_im, Complex.conj_re, Complex.conj_im]
  ring

end Transformer.TwoBases.SelfFound
