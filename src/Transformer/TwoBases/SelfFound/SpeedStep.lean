module

public import Transformer.TwoBases.SelfFound.SpeedBend

/-!
# One step of gradient descent on the error of a product of three vectors

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast, for the forms of `SpeedForm`. The rate is small when it is at most `1 / bend`.

* `tripleError_move_le`: a step along any `move` lowers the error by half the rate times the squared
  length of the gradient, up to half the rate times the squared distance between the two. With
  `move` the gradient itself this is `tripleError_step_le`. The other moves are for a training that
  reads slightly wrong inputs.
* `lengths_step`: a step along the gradient takes the same amount from the three squared lengths, up
  to second order in the rate. So their differences hardly move.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open scoped RealInnerProductSpace

variable {X Y Z H : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X] [NormedAddCommGroup Y]
  [InnerProductSpace ℝ Y] [NormedAddCommGroup Z] [InnerProductSpace ℝ Z] [NormedAddCommGroup H]
  [InnerProductSpace ℝ H] {form : X → Y → Z → H} {target : H} {point slope move : X × Y × Z}
  {bound strength reach rate : ℝ}

/-- The three squared lengths. -/
noncomputable def lengths (point : X × Y × Z) : Fin 3 → ℝ :=
  ![‖point.1‖ ^ 2, ‖point.2.1‖ ^ 2, ‖point.2.2‖ ^ 2]

omit [InnerProductSpace ℝ X] [InnerProductSpace ℝ Y] [InnerProductSpace ℝ Z] in
lemma lengths_nonneg (point : X × Y × Z) (role : Fin 3) : 0 ≤ lengths point role := by
  fin_cases role <;> exact sq_nonneg _

omit [InnerProductSpace ℝ X] [InnerProductSpace ℝ Y] [InnerProductSpace ℝ Z] in
lemma lengths_le_lengthSq (point : X × Y × Z) (role : Fin 3) :
    lengths point role ≤ lengthSq point := by
  have one := sq_nonneg ‖point.1‖
  have two := sq_nonneg ‖point.2.1‖
  have three := sq_nonneg ‖point.2.2‖
  fin_cases role <;> simp only [lengths, lengthSq, Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk,
    Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val] <;> linarith

omit [InnerProductSpace ℝ X] [InnerProductSpace ℝ Y] [InnerProductSpace ℝ Z] in
lemma within_iff_lengths (reach_nonneg : 0 ≤ reach) :
    Within reach point ↔ ∀ role, lengths point role ≤ reach ^ 2 := by
  constructor
  · rintro ⟨first, second, third⟩ role
    fin_cases role
    · exact pow_le_pow_left₀ (norm_nonneg _) first 2
    · exact pow_le_pow_left₀ (norm_nonneg _) second 2
    · exact pow_le_pow_left₀ (norm_nonneg _) third 2
  · exact fun all => ⟨(pow_le_pow_iff_left₀ (norm_nonneg _) reach_nonneg two_ne_zero).mp (all 0),
      (pow_le_pow_iff_left₀ (norm_nonneg _) reach_nonneg two_ne_zero).mp (all 1),
      (pow_le_pow_iff_left₀ (norm_nonneg _) reach_nonneg two_ne_zero).mp (all 2)⟩

lemma norm_le_of_pairing {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] {vector : V}
    {size : ℝ} (size_nonneg : 0 ≤ size) (le : ⟪vector, vector⟫ ≤ size * ‖vector‖) :
    ‖vector‖ ≤ size := by
  rw [real_inner_self_eq_norm_sq] at le
  by_contra large
  push Not at large
  nlinarith [norm_nonneg vector]

/-- The gradient is bounded among bounded vectors. -/
lemma IsSlope.within (slopes : IsSlope form target point slope) (triple : IsTriple form bound)
    (strength_nonneg : 0 ≤ strength) (strong : HasStrength form target strength)
    (inside : Within reach point) :
    Within (bound ^ 2 * reach ^ 5 + strength * reach ^ 2) slope := by
  have reach_nonneg := inside.reach_nonneg
  have bound_nonneg := triple.bound_nonneg
  have value := triple.norm_le_of_le inside.first inside.second inside.third
  have total_nonneg : 0 ≤ bound ^ 2 * reach ^ 5 + strength * reach ^ 2 := by positivity
  have paired {other : H} {size : ℝ} (size_nonneg : 0 ≤ size)
      (length : ‖other‖ ≤ bound * (reach ^ 2 * size))
      (common : |⟪target, other⟫| ≤ strength * (reach ^ 2 * size)) :
      ⟪form point.1 point.2.1 point.2.2 - target, other⟫ ≤
        (bound ^ 2 * reach ^ 5 + strength * reach ^ 2) * size := by
    rw [inner_sub_left]
    have one := (real_inner_le_norm (form point.1 point.2.1 point.2.2) other).trans
      (mul_le_mul value length (norm_nonneg _) (by positivity))
    have two := neg_le_of_abs_le common
    nlinarith
  have rearrange {one two size : ℝ} (one_nonneg : 0 ≤ one) (two_nonneg : 0 ≤ two)
      (size_nonneg : 0 ≤ size) (one_le : one ≤ reach) (two_le : two ≤ reach) :
      size * one * two ≤ reach ^ 2 * size := by
    have h := mul_le_mul one_le two_le two_nonneg reach_nonneg
    nlinarith
  refine ⟨norm_le_of_pairing total_nonneg ?_, norm_le_of_pairing total_nonneg ?_,
    norm_le_of_pairing total_nonneg ?_⟩
  · have h := rearrange (norm_nonneg _) (norm_nonneg _) (norm_nonneg slope.1) inside.second
      inside.third
    rw [slopes.first]
    exact paired (norm_nonneg _)
      ((triple.norm_le _ _ _).trans (mul_le_mul_of_nonneg_left h bound_nonneg))
      ((strong _ _ _).trans (mul_le_mul_of_nonneg_left h strength_nonneg))
  · have h := rearrange (norm_nonneg _) (norm_nonneg _) (norm_nonneg slope.2.1) inside.first
      inside.third
    rw [← mul_rotate, mul_comm ‖point.2.2‖] at h
    rw [slopes.second]
    exact paired (norm_nonneg _)
      ((triple.norm_le _ _ _).trans (mul_le_mul_of_nonneg_left (by linarith) bound_nonneg))
      ((strong _ _ _).trans (mul_le_mul_of_nonneg_left (by linarith) strength_nonneg))
  · have h := rearrange (norm_nonneg _) (norm_nonneg _) (norm_nonneg slope.2.2) inside.first
      inside.second
    rw [slopes.third]
    exact paired (norm_nonneg _)
      ((triple.norm_le _ _ _).trans (mul_le_mul_of_nonneg_left (by linarith) bound_nonneg))
      ((strong _ _ _).trans (mul_le_mul_of_nonneg_left (by linarith) strength_nonneg))

private lemma norm_smul_le_of_le {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    {vector : V} {small : ℝ} (rate_nonneg : 0 ≤ rate) (le : rate * reach ≤ small)
    (vector_le : ‖vector‖ ≤ reach) : ‖rate • vector‖ ≤ small := by
  rw [norm_smul, Real.norm_of_nonneg rate_nonneg]
  exact (mul_le_mul_of_nonneg_left vector_le rate_nonneg).trans le

/-- A step with a small rate is short. -/
lemma Within.smul (inside : Within reach point) (rate_nonneg : 0 ≤ rate) {small : ℝ}
    (le : rate * reach ≤ small) : Within small (rate • point) :=
  ⟨norm_smul_le_of_le rate_nonneg le inside.first, norm_smul_le_of_le rate_nonneg le inside.second,
    norm_smul_le_of_le rate_nonneg le inside.third⟩

/-- A step along the gradient with a small rate is short. -/
lemma IsSlope.short (slopes : IsSlope form target point slope) (triple : IsTriple form bound)
    (strength_nonneg : 0 ≤ strength) (strong : HasStrength form target strength)
    (inside : Within reach point) (rate_pos : 0 < rate)
    (rate_small : rate * bend bound strength reach ≤ 1) : Within (reach / 4) (rate • slope) := by
  have reach_nonneg := inside.reach_nonneg
  refine (slopes.within triple strength_nonneg strong inside).smul rate_pos.le ?_
  have := mul_le_mul_of_nonneg_right rate_small reach_nonneg
  rw [bend] at this
  have one : 0 ≤ rate * (bound ^ 2 * reach ^ 5) := by
    have := rate_pos.le
    positivity
  nlinarith

/-- **A step along any move** lowers the error as a step along the gradient does, up to half the
rate times the squared distance of the move from the gradient. -/
lemma tripleError_move_le (slopes : IsSlope form target point slope)
    (triple : IsTriple form bound) (strength_nonneg : 0 ≤ strength)
    (strong : HasStrength form target strength) (inside : Within reach point) (rate_pos : 0 < rate)
    (rate_small : rate * bend bound strength reach ≤ 1) (short : Within (reach / 4) (rate • move)) :
    tripleError form target (point - rate • move) ≤ tripleError form target point -
      rate / 2 * lengthSq slope + rate / 2 * lengthSq (slope - move) := by
  have short' : Within (reach / 4) (-(rate • move)) :=
    ⟨by simpa using short.first, by simpa using short.second, by simpa using short.third⟩
  have h := tripleError_add_le triple strength_nonneg strong inside short'
  rw [← slopes.pairing_eq, ← sub_eq_add_neg] at h
  have pair : pairing slope (-(rate • move)) = -(rate * pairing slope move) := by
    simp only [pairing, Prod.fst_neg, Prod.snd_neg, Prod.smul_fst, Prod.smul_snd, inner_neg_right,
      real_inner_smul_right]
    ring
  have length : lengthSq (-(rate • move)) = rate ^ 2 * lengthSq move := by
    rw [← lengthSq_smul]
    simp [lengthSq]
  rw [pair, length] at h
  rw [lengthSq_sub]
  have := mul_le_mul_of_nonneg_right rate_small
    (mul_nonneg rate_pos.le (lengthSq_nonneg move))
  nlinarith

/-- **One step of gradient descent** lowers the error by half the rate times the squared length of
the gradient. -/
lemma tripleError_step_le (slopes : IsSlope form target point slope)
    (triple : IsTriple form bound) (strength_nonneg : 0 ≤ strength)
    (strong : HasStrength form target strength) (inside : Within reach point) (rate_pos : 0 < rate)
    (rate_small : rate * bend bound strength reach ≤ 1) :
    tripleError form target (point - rate • slope) ≤ tripleError form target point -
      rate / 2 * lengthSq slope := by
  have h := tripleError_move_le slopes triple strength_nonneg strong inside rate_pos rate_small
    (slopes.short triple strength_nonneg strong inside rate_pos rate_small)
  simpa [lengthSq] using h

private lemma norm_sub_smul_sq {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    {vector pull : V} {force : ℝ} (rate : ℝ) (h : ⟪pull, vector⟫ = force) :
    ‖vector - rate • pull‖ ^ 2 = ‖vector‖ ^ 2 - 2 * rate * force + rate ^ 2 * ‖pull‖ ^ 2 := by
  rw [norm_sub_sq_real, real_inner_smul_right, real_inner_comm, h, norm_smul, mul_pow,
    Real.norm_eq_abs, sq_abs]
  ring

/-- **A step takes the same amount from the three squared lengths**, up to second order. -/
lemma lengths_step (slopes : IsSlope form target point slope) (rate : ℝ) (role : Fin 3) :
    lengths (point - rate • slope) role = lengths point role -
      2 * rate * ⟪form point.1 point.2.1 point.2.2 - target, form point.1 point.2.1 point.2.2⟫ +
        rate ^ 2 * lengths slope role := by
  fin_cases role
  · exact norm_sub_smul_sq rate (slopes.first point.1)
  · exact norm_sub_smul_sq rate (slopes.second point.2.1)
  · exact norm_sub_smul_sq rate (slopes.third point.2.2)

end Transformer.TwoBases.SelfFound
