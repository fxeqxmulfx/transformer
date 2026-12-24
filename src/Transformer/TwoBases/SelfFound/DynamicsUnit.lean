module

public import Transformer.TwoBases.SelfFound.Defs
public import Transformer.TwoBases.SelfFound.DynamicsCritical

/-!
# One product unit and the plain labels

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself. `G` is any finite commutative group, written with `+`. The labels are `1` at the answer
`first + turn second` and `0` elsewhere, where `turn` is a symmetry of the group: `turn x = x` gives
sums and `turn x = -x` differences. A quotient of nonzero remainders is a difference in the group
of nonzero remainders (`DynamicsDirichlet`).

`unitLoss` is the training loss of one unit: half the squared error on all questions and all
candidate answers, plus weight decay. It names no character. This file only defines the amounts of
the characters in the three functions (`amounts`) and shows that they rebuild the functions
(`eq_sum_amounts`) and keep their sizes (`roleSquare_amounts`).

What is built in, chosen by hand and not found by the training:

* The task. `a / b + c` is split into two operations, and the unit is given the labels of one of
  them. A network that learns `a / b + c` sees only the final answer. The labels of `a / b` are
  the answers of its questions with `c = 0`, but nothing tells it to learn these first. Training one
  layer through another is not treated.
* The model. There is one unit, its weights are complex, and it multiplies its two inputs.
* The training. The error is squared, the training set is the whole table of questions with nothing
  held out, every step uses the full gradient, and plain weight decay is the only other term. The
  start is drawn from a law with a density.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- **The training loss of one product unit** on the plain labels: half the squared error of the
scores of a layer with this one unit, on all questions and all candidate answers, plus weight decay.
The weights of the unit are three functions on the group, and no character is given to it. -/
noncomputable def unitLoss (turn : G ≃+ G) (decay : ℝ) (weights : RoleWeights G) : ℝ :=
  1 / 2 * ∑ first, ∑ second, ∑ answer,
      ‖unitScores (fun (_ : Fin 1) element => weights (0, element))
          (fun _ element => weights (1, element))
          (fun _ element => weights (2, element)) first second answer -
        if answer = first + turn second then 1 else 0‖ ^ 2 +
    decay / 2 * ‖weights‖ ^ 2

/-- How each role reads its place: the first input as it is, the second turned by the task, the
answer turned back. -/
def roleTurn (turn : G ≃+ G) : Fin 3 → G ≃+ G := ![AddEquiv.refl G, turn, AddEquiv.neg G]

section Orthogonality

omit [DecidableEq G] in
/-- The gain `√|G|` is positive. -/
lemma sqrt_card_pos : 0 < √(Fintype.card G : ℝ) :=
  Real.sqrt_pos.2 (Nat.cast_pos.2 Fintype.card_pos)

omit [AddCommGroup G] [DecidableEq G] in
/-- The square of the gain is the size of the group. -/
lemma sqrt_card_mul_self : ((√(Fintype.card G : ℝ) : ℝ) : ℂ) * (√(Fintype.card G : ℝ) : ℝ) =
    Fintype.card G := by
  rw [← Complex.ofReal_mul, Real.mul_self_sqrt (Nat.cast_nonneg _), Complex.ofReal_natCast]

/-- The characters at two places are orthogonal. -/
lemma sum_character_mul_conj (first second : G) :
    ∑ character : AddChar G ℂ, character first * conj (character second) =
      if first = second then (Fintype.card G : ℂ) else 0 := by
  simp_rw [← AddChar.map_neg_eq_conj, ← AddChar.map_add_eq_mul, ← sub_eq_add_neg]
  rw [AddChar.sum_apply_eq_ite]
  simp only [sub_eq_zero]

omit [DecidableEq G] in
/-- Two characters are orthogonal over the places. -/
lemma sum_place_mul_conj (first second : AddChar G ℂ) (move : G ≃+ G) :
    ∑ place, first (move place) * conj (second (move place)) =
      if first = second then (Fintype.card G : ℂ) else 0 := by
  refine (move.toEquiv.sum_comp (fun place => first place * conj (second place))).trans ?_
  have h : ∀ place, first place * conj (second place) = (first - second) place := fun place => by
    rw [AddChar.sub_apply', ← AddChar.map_neg_eq_conj, AddChar.map_neg_eq_inv, div_eq_mul_inv]
  simp_rw [h]
  rw [AddChar.sum_eq_ite]
  simp only [sub_eq_zero]

end Orthogonality

/-- **The amounts of the characters in the three functions of a unit**: the components along the
characters, each divided by `√|G|` so that they have size `1`, read by each role as the unit reads
its place. -/
noncomputable def amounts (turn : G ≃+ G) (weights : RoleWeights G) : RoleWeights (AddChar G ℂ) :=
  WithLp.toLp 2 fun place => (√(Fintype.card G : ℝ) : ℂ)⁻¹ *
    ∑ element, conj (place.2 (roleTurn turn place.1 element)) * weights (place.1, element)

/-- **Every function is the sum of its characters**, in their amounts. -/
lemma eq_sum_amounts (turn : G ≃+ G) (weights : RoleWeights G) (role : Fin 3) (element : G) :
    weights (role, element) = (√(Fintype.card G : ℝ) : ℂ)⁻¹ *
      ∑ character : AddChar G ℂ, character (roleTurn turn role element) *
        amounts turn weights (role, character) := by
  have hroot : ((√(Fintype.card G : ℝ) : ℝ) : ℂ) ≠ 0 := by
    exact_mod_cast (sqrt_card_pos (G := G)).ne'
  simp only [amounts, Finset.mul_sum]
  rw [Finset.sum_comm]
  have h : ∀ another, ∑ character : AddChar G ℂ, (√(Fintype.card G : ℝ) : ℂ)⁻¹ *
      (character (roleTurn turn role element) * ((√(Fintype.card G : ℝ) : ℂ)⁻¹ *
        (conj (character (roleTurn turn role another)) * weights (role, another)))) =
      if element = another then weights (role, another) else 0 := fun another => by
    have h1 := sum_character_mul_conj (roleTurn turn role element) (roleTurn turn role another)
    simp only [(roleTurn turn role).injective.eq_iff] at h1
    calc _ = (√(Fintype.card G : ℝ) : ℂ)⁻¹ * (√(Fintype.card G : ℝ) : ℂ)⁻¹ *
          weights (role, another) *
          ∑ character : AddChar G ℂ, character (roleTurn turn role element) *
            conj (character (roleTurn turn role another)) := by
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl fun _ _ => by ring
      _ = _ := by
          rw [h1, ← sqrt_card_mul_self]
          split_ifs
          · field_simp
          · simp
  simp_rw [h]
  simp

/-- The amounts have the sizes of the functions, role by role. -/
lemma roleSquare_amounts (turn : G ≃+ G) (weights : RoleWeights G) (role : Fin 3) :
    roleSquare (amounts turn weights) role = roleSquare weights role := by
  have hroot : ((√(Fintype.card G : ℝ) : ℝ) : ℂ) ≠ 0 := by
    exact_mod_cast (sqrt_card_pos (G := G)).ne'
  have hcomplex : ∀ (index : Type _) [Fintype index] (unit : RoleWeights index),
      ((roleSquare unit role : ℝ) : ℂ) = ∑ place, conj (unit (role, place)) * unit (role, place) :=
      fun _ _ unit => by
    simp only [roleSquare, Complex.ofReal_sum, Complex.ofReal_pow, Complex.conj_mul']
  have h : ((roleSquare (amounts turn weights) role : ℝ) : ℂ) = (roleSquare weights role : ℝ) := by
    rw [hcomplex]
    have h1 : ∀ character : AddChar G ℂ, conj (amounts turn weights (role, character)) =
        (√(Fintype.card G : ℝ) : ℂ)⁻¹ * ∑ element, character (roleTurn turn role element) *
          conj (weights (role, element)) := fun character => by
      simp [amounts, map_sum]
    simp only [h1, Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm, hcomplex]
    refine Finset.sum_congr rfl fun element _ => ?_
    calc _ = conj (weights (role, element)) * ((√(Fintype.card G : ℝ) : ℂ)⁻¹ *
          ∑ character : AddChar G ℂ, character (roleTurn turn role element) *
            amounts turn weights (role, character)) := by
          rw [Finset.mul_sum, Finset.mul_sum]
          exact Finset.sum_congr rfl fun _ _ => by ring
      _ = _ := by rw [← eq_sum_amounts]
  exact_mod_cast h

end Transformer.TwoBases.SelfFound
