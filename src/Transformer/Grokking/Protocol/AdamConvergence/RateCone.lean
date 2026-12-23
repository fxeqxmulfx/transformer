module

public import Transformer.Grokking.Protocol.AdamConvergence.RateForm

/-!
# Sequences near an unstable linear map leave its cone

Source: arXiv:1710.07406 (Lee et al.), §4, whose center-stable manifold theorem is replaced here
by a cone estimate, as in `Landscape.SaddleAvoidance.Cone`. There the map is symmetric; here the
cone is that of the growing form `B` of `RateForm`, and it exists for every linear map with a real
eigenvalue of modulus above one.

The inequality `B (A v) (A v) ≥ growth · B v v + ‖v‖²` survives small errors, and a coupling to a
part `side` that fades by itself but is not linear, as the roots of the second moments of AdamW
are not where the gradient vanishes. So `B v v - weight · side²` grows by the factor `growth` at
every step (`exists_cone_step`), and a bounded sequence that follows `A` up to such errors starts
with `B v v ≤ weight · side²` (`exists_cone_bound`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The form at a vector near `A v`: an error of `tolerance · size` costs at most
`cost · tolerance · size²`. -/
lemma form_ge_of_close (form : E →L[ℝ] E →L[ℝ] ℝ) {image exact : E} {bound tolerance size : ℝ}
    (size_nonneg : 0 ≤ size) (tolerance_nonneg : 0 ≤ tolerance) (tolerance_le : tolerance ≤ 1)
    (bound_nonneg : 0 ≤ bound) (exact_le : ‖exact‖ ≤ bound * size)
    (close : ‖image - exact‖ ≤ tolerance * size) :
    form exact exact - ‖form‖ * (2 * bound + 1) * tolerance * size ^ 2 ≤ form image image := by
  have expand : form image image = form exact exact + (form exact (image - exact) +
      (form (image - exact) exact + form (image - exact) (image - exact))) := by
    simp only [map_sub, FunLike.coe_sub, Pi.sub_apply]
    ring
  have first := form.le_opNorm₂ exact (image - exact)
  have second := form.le_opNorm₂ (image - exact) exact
  have third := form.le_opNorm₂ (image - exact) (image - exact)
  rw [Real.norm_eq_abs] at first second third
  have cross : ‖form‖ * ‖exact‖ * ‖image - exact‖ ≤
      ‖form‖ * (bound * size) * (tolerance * size) := by
    gcongr
  have last : ‖form‖ * ‖image - exact‖ * ‖image - exact‖ ≤
      ‖form‖ * (tolerance * size) * (1 * size) := by
    gcongr
    exact close.trans (by gcongr)
  rw [expand]
  nlinarith [neg_abs_le (form exact (image - exact)), neg_abs_le (form (image - exact) exact),
    neg_abs_le (form (image - exact) (image - exact))]

/-- **One step near `A`**: with a small enough error and a small enough weight on the fading part,
`B v v - weight · side²` grows by the factor `growth`. -/
theorem exists_cone_step {A : E →L[ℝ] E} {form : E →L[ℝ] E →L[ℝ] ℝ} {growth : ℝ}
    (growth_gt : 1 < growth)
    (grows : ∀ vector, growth * form vector vector + ‖vector‖ ^ 2 ≤ form (A vector) (A vector))
    (leak : ℝ) {fade : ℝ} (fade_nonneg : 0 ≤ fade) (fade_lt : fade < 1) :
    ∃ weight > 0, ∃ tolerance > 0, ∀ (vector image : E) (side next : ℝ), 0 ≤ side → 0 ≤ next →
      ‖image - A vector‖ ≤ tolerance * (‖vector‖ + side) → next ≤ leak * ‖vector‖ + fade * side →
      growth * (form vector vector - weight * side ^ 2) ≤ form image image - weight * next ^ 2 := by
  have room : 0 < 1 - fade ^ 2 := by nlinarith
  set bound := ‖A‖ with bound_eq
  set cost := ‖form‖ * (2 * bound + 1) with cost_eq
  have cost_nonneg : 0 ≤ cost := by positivity
  set weight := (1 - fade ^ 2) / (2 * (leak ^ 2 + 1)) with weight_eq
  have weight_pos : 0 < weight := by positivity
  have growth_pos : 0 < growth - 1 := by linarith
  refine ⟨weight, weight_pos, min 1 (min (1 / (4 * (cost + 1)))
    ((growth - 1) * weight / (2 * (cost + 1)))), by positivity,
    fun vector image side next side_nonneg next_nonneg close fades => ?_⟩
  set tolerance := min 1 (min (1 / (4 * (cost + 1))) ((growth - 1) * weight / (2 * (cost + 1))))
  have tolerance_pos : 0 < tolerance := by positivity
  have small1 : tolerance * (4 * (cost + 1)) ≤ 1 :=
    (le_div_iff₀ (by positivity)).1 ((min_le_right _ _).trans (min_le_left _ _))
  have small2 : tolerance * (2 * (cost + 1)) ≤ (growth - 1) * weight :=
    (le_div_iff₀ (by positivity)).1 ((min_le_right _ _).trans (min_le_right _ _))
  have exact_le : ‖A vector‖ ≤ bound * (‖vector‖ + side) := by
    refine (A.le_opNorm vector).trans ?_
    gcongr
    linarith
  have near := form_ge_of_close form (add_nonneg (norm_nonneg vector) side_nonneg)
    tolerance_pos.le (min_le_left _ _) (norm_nonneg _) exact_le close
  rw [← cost_eq] at near
  have square : (‖vector‖ + side) ^ 2 ≤ 2 * (‖vector‖ ^ 2 + side ^ 2) := by
    nlinarith [sq_nonneg (‖vector‖ - side)]
  have spent : cost * tolerance * (‖vector‖ + side) ^ 2 ≤
      1 / 2 * ‖vector‖ ^ 2 + (growth - 1) * weight * side ^ 2 := by
    have product : cost * tolerance * (‖vector‖ + side) ^ 2 ≤
        cost * tolerance * (2 * (‖vector‖ ^ 2 + side ^ 2)) := by gcongr
    have half : 2 * (cost * tolerance) ≤ 1 / 2 := by nlinarith
    have other : 2 * (cost * tolerance) ≤ (growth - 1) * weight := by nlinarith
    nlinarith [mul_le_mul_of_nonneg_right half (sq_nonneg ‖vector‖),
      mul_le_mul_of_nonneg_right other (sq_nonneg side)]
  have next_sq : weight * next ^ 2 ≤ weight * side ^ 2 + 1 / 2 * ‖vector‖ ^ 2 := by
    have split : (1 - fade ^ 2) * (leak * ‖vector‖ + fade * side) ^ 2 ≤
        (1 - fade ^ 2) * side ^ 2 + leak ^ 2 * ‖vector‖ ^ 2 := by
      nlinarith [sq_nonneg ((1 - fade ^ 2) * side - fade * (leak * ‖vector‖))]
    have power : next ^ 2 ≤ (leak * ‖vector‖ + fade * side) ^ 2 := by gcongr
    rw [weight_eq, div_mul_eq_mul_div, div_mul_eq_mul_div, div_add' _ _ _ (by positivity),
      div_le_div_iff_of_pos_right (by positivity)]
    nlinarith [mul_le_mul_of_nonneg_left power room.le, sq_nonneg ‖vector‖]
  nlinarith [grows vector]

/-- **Bounded sequences near `A` avoid the growing cone**: if `vector` follows `A` up to a small
relative error and `side` fades up to a multiple of `‖vector‖`, both for ever, and `vector` is
bounded, then at the start `B v v ≤ weight · side²`. The weight and the tolerance depend only on
`A`, `B`, `growth`, `leak` and `fade`. -/
theorem exists_cone_bound {A : E →L[ℝ] E} {form : E →L[ℝ] E →L[ℝ] ℝ} {growth : ℝ}
    (growth_gt : 1 < growth)
    (grows : ∀ vector, growth * form vector vector + ‖vector‖ ^ 2 ≤ form (A vector) (A vector))
    (leak : ℝ) {fade : ℝ} (fade_nonneg : 0 ≤ fade) (fade_lt : fade < 1) :
    ∃ weight > 0, ∃ tolerance > 0, ∀ (vector : ℕ → E) (side : ℕ → ℝ) (bound : ℝ),
      (∀ step, 0 ≤ side step) →
      (∀ step, ‖vector (step + 1) - A (vector step)‖ ≤ tolerance * (‖vector step‖ + side step)) →
      (∀ step, side (step + 1) ≤ leak * ‖vector step‖ + fade * side step) →
      (∀ step, ‖vector step‖ ≤ bound) → form (vector 0) (vector 0) ≤ weight * side 0 ^ 2 := by
  obtain ⟨weight, weight_pos, tolerance, tolerance_pos, one_step⟩ :=
    exists_cone_step growth_gt grows leak fade_nonneg fade_lt
  refine ⟨weight, weight_pos, tolerance, tolerance_pos,
    fun vector side bound side_nonneg close fades bounded => ?_⟩
  have iterate (step : ℕ) : growth ^ step * (form (vector 0) (vector 0) - weight * side 0 ^ 2) ≤
      form (vector step) (vector step) - weight * side step ^ 2 := by
    induction step with
    | zero => simp
    | succ step previous =>
      refine le_trans ?_ (one_step _ _ _ _ (side_nonneg step) (side_nonneg _) (close step)
        (fades step))
      rw [pow_succ', mul_assoc]
      exact mul_le_mul_of_nonneg_left previous (by linarith)
  have above (step : ℕ) : form (vector step) (vector step) ≤ ‖form‖ * bound * bound := by
    have bound_nonneg := (norm_nonneg _).trans (bounded step)
    refine (le_abs_self _).trans ((form.le_opNorm₂ _ _).trans ?_)
    gcongr <;> exact bounded step
  by_contra! inside
  obtain ⟨step, large⟩ := pow_unbounded_of_one_lt
    (‖form‖ * bound * bound / (form (vector 0) (vector 0) - weight * side 0 ^ 2)) growth_gt
  rw [div_lt_iff₀ (by linarith)] at large
  linarith [iterate step, above step, mul_nonneg weight_pos.le (sq_nonneg (side step))]

/-! The witnesses: the map `x ↦ -2 x` of the line, whose mode `1` flips and doubles. With the form
`B v w = v w` the growth is `3`: `(-2 v)² = 3 v² + v²`. -/
example := form_ge_of_close (ContinuousLinearMap.mul ℝ ℝ) (image := 1) (exact := 1) (bound := 1)
  (tolerance := 1) (size := 1) zero_le_one zero_le_one le_rfl zero_le_one (by simp) (by simp)

example := exists_cone_step (E := ℝ) (A := (-2 : ℝ) • .id ℝ ℝ)
  (form := ContinuousLinearMap.mul ℝ ℝ) (growth := 3) (by norm_num)
  (fun vector => le_of_eq (by simp; ring)) 1 (fade := 1 / 2) (by norm_num) (by norm_num)

example := exists_cone_bound (E := ℝ) (A := (-2 : ℝ) • .id ℝ ℝ)
  (form := ContinuousLinearMap.mul ℝ ℝ) (growth := 3) (by norm_num)
  (fun vector => le_of_eq (by simp; ring)) 1 (fade := 1 / 2) (by norm_num) (by norm_num)

end Transformer.Grokking.Protocol.AdamConvergence
