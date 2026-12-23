module

public import Transformer.TwoBases.SelfFound.DynamicsOnePlace

/-!
# Critical units that write nothing, and all critical units

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of one unit; the loss is `modeLoss` of `DynamicsModes`.

* `eq_zero_of_silent`: with weight decay a critical unit that writes nothing is empty.
* `isStrictSaddle_of_silent`: without decay there are others, with one function zero and the other
  two on disjoint places. They are strict saddles: at a place where one function is alive, let the
  other two grow together.
* `critical_cases`: every critical unit is empty, settled on one place, or a strict saddle. The one
  decay `256 decay³ = 27 gain⁴`, at which the two solutions for one place meet, is left out.

The empty unit is a case of its own. With decay it is a local minimum, and without decay its Hessian
is zero, so it is no strict saddle in either case.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset InnerProductSpace
open scoped ComplexConjugate
open Transformer.Landscape.SaddleAvoidance

variable {mode : Type*} [Fintype mode] [DecidableEq mode] {gain decay : ℝ}
  {weights : RoleWeights mode}

/-- With weight decay a critical unit that writes nothing is empty. -/
theorem eq_zero_of_silent (gain_pos : 0 < gain) (decay_pos : 0 < decay)
    (critical : gradient (modeLoss gain decay) weights = 0)
    (silent : ∀ k, modeProduct weights k = 0) : weights = 0 := by
  ext ⟨role, k⟩
  have h := (critical_product gain_pos critical role k).2
  have hrate : 0 < roleRate decay weights role :=
    add_pos_of_nonneg_of_pos (mul_nonneg (roleSquare_nonneg _ _) (roleSquare_nonneg _ _)) decay_pos
  rw [silent k, Complex.zero_re, mul_zero] at h
  simpa [hrate.ne'] using h

example : (0 : RoleWeights (Fin 2)) = 0 :=
  eq_zero_of_silent one_pos one_pos (by
    ext ⟨role, k⟩
    rw [gradient_modeLoss_apply]
    simp) fun k => by simp [modeProduct]

/-- The loss with no decay along a step that fills an empty role and a second one at a place where
the third is not zero. -/
lemma isStrictSaddle_of_empty_role (gain_pos : 0 < gain)
    (critical : gradient (modeLoss gain 0) weights = 0) {empty other filled : Fin 3}
    (hother : other ≠ empty) (hfilled : filled ≠ empty) (hdifferent : filled ≠ other)
    (form : ∀ w : RoleWeights mode, modeLoss gain 0 w =
      1 / 2 * (roleSquare w empty * roleSquare w other * roleSquare w filled) -
        gain * (∑ k, w (empty, k) * (w (other, k) * w (filled, k))).re)
    {k : mode} (hempty : ∀ j, weights (empty, j) = 0) (hzero : weights (other, k) = 0)
    (hfull : weights (filled, k) ≠ 0) :
    IsStrictSaddle (modeLoss gain 0) weights := by
  set height := ‖weights (filled, k)‖ ^ 2 with hheight
  have hpos : 0 < height := pow_pos (norm_pos_iff.2 hfull) 2
  set load := roleSquare weights filled * roleSquare weights other with hload
  have hload0 : 0 ≤ load := mul_nonneg (roleSquare_nonneg _ _) (roleSquare_nonneg _ _)
  set step := gain * height / (load + 1) with hstep
  have hsteppos : 0 < step := by positivity
  have hstepload : step * load ≤ gain * height := by
    rw [hstep, div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
    nlinarith [mul_pos gain_pos hpos]
  refine isStrictSaddle_of_line ((analyticOnNhd_modeLoss gain 0).contDiff) critical
    (direction := EuclideanSpace.single (empty, k) (step : ℂ) +
      EuclideanSpace.single (other, k) (conj (weights (filled, k))))
    (second := step * (1 / 2 * (step * load) - gain * height)) (third := 0)
    (fourth := 1 / 2 * (step ^ 2 * roleSquare weights filled * height)) (fifth := 0) (sixth := 0)
    ?_ fun time => ?_
  · exact mul_neg_of_pos_of_neg hsteppos (by nlinarith [mul_pos gain_pos hpos])
  · set moved := weights + time • (EuclideanSpace.single (empty, k) (step : ℂ) +
      EuclideanSpace.single (other, k) (conj (weights (filled, k)))) with hmoved
    have h1 : ∀ j, moved (empty, j) = if j = k then ((time * step : ℝ) : ℂ) else 0 := fun j => by
      by_cases hj : j = k <;> simp [hmoved, hempty, hj, hother.symm]
    have h2 : ∀ j, moved (other, j) =
        if j = k then time * conj (weights (filled, k)) else weights (other, j) := fun j => by
      by_cases hj : j = k
      · subst hj
        simp [hmoved, hzero, hother]
      · simp [hmoved, hj]
    have h3 : ∀ j, moved (filled, j) = weights (filled, j) := fun j => by
      simp [hmoved, hfilled, hdifferent]
    have s1 : roleSquare moved empty = time ^ 2 * step ^ 2 := by
      unfold roleSquare
      rw [Finset.sum_eq_single k (fun j _ hj => by simp [h1, hj]) (by simp), h1, ite_eq_left rfl,
        Complex.norm_real, Real.norm_eq_abs, sq_abs]
      ring
    have s2 : roleSquare moved other = roleSquare weights other + time ^ 2 * height := by
      unfold roleSquare
      rw [← Finset.add_sum_erase _ _ (mem_univ k), ← Finset.add_sum_erase univ
        (fun j => ‖weights (other, j)‖ ^ 2) (mem_univ k)]
      rw [Finset.sum_congr rfl (g := fun j => ‖weights (other, j)‖ ^ 2) fun j hj => by
        rw [h2, ite_eq_right (Finset.mem_erase.1 hj).1], h2, ite_eq_left rfl]
      simp only [norm_mul, Complex.norm_real, Real.norm_eq_abs, mul_pow, sq_abs, hzero, norm_zero,
        RCLike.norm_conj, hheight]
      ring
    have s3 : roleSquare moved filled = roleSquare weights filled := by simp only [roleSquare, h3]
    have hproduct : (∑ j, moved (empty, j) * (moved (other, j) * moved (filled, j))).re =
        time ^ 2 * (step * height) := by
      rw [Finset.sum_eq_single k (fun j _ hj => by simp [h1, hj]) (by simp), h1, h2, h3,
        ite_eq_left rfl, ite_eq_left rfl, show ((time * step : ℝ) : ℂ) *
          ((time : ℂ) * conj (weights (filled, k)) * weights (filled, k)) =
          ((time ^ 2 * (step * height) : ℝ) : ℂ) by
          rw [hheight]
          push_cast
          rw [← Complex.conj_mul']
          ring, Complex.ofReal_re]
    have hstart : modeLoss gain 0 weights = 0 := by
      rw [form weights, (roleSquare_eq_zero_iff weights empty).2 hempty]
      simp [hempty]
    rw [hstart, form moved, s1, s2, s3, hproduct, hload]
    ring

/-- **Without decay, a unit that writes nothing but has weights left is a strict saddle.** -/
theorem isStrictSaddle_of_silent (gain_pos : 0 < gain)
    (critical : gradient (modeLoss gain 0) weights = 0)
    (silent : ∀ k, modeProduct weights k = 0) (nonzero : weights ≠ 0) :
    IsStrictSaddle (modeLoss gain 0) weights := by
  obtain ⟨⟨role, k⟩, hfull⟩ : ∃ place, weights place ≠ 0 := by
    by_contra h
    push Not at h
    exact nonzero (PiLp.ext h)
  have h1 : role + 1 ≠ role := by fin_cases role <;> decide
  have h2 : role + 2 ≠ role := by fin_cases role <;> decide
  have h12 : role + 2 ≠ role + 1 := by fin_cases role <;> decide
  have hrate : roleSquare weights (role + 1) * roleSquare weights (role + 2) = 0 := by
    have h := (critical_product gain_pos critical role k).2
    rw [silent k, Complex.zero_re, mul_zero, roleRate, add_zero] at h
    exact (mul_eq_zero.1 h).resolve_right (pow_ne_zero 2 (norm_ne_zero_iff.2 hfull))
  have hcycle1 : role + 1 + 1 = role + 2 := by fin_cases role <;> decide
  have hcycle2 : role + 1 + 2 = role := by fin_cases role <;> decide
  have hcycle3 : role + 2 + 1 = role := by fin_cases role <;> decide
  have hcycle4 : role + 2 + 2 = role + 1 := by fin_cases role <;> decide
  rcases mul_eq_zero.1 hrate with hempty | hempty
  · have hempty' := (roleSquare_eq_zero_iff weights (role + 1)).1 hempty
    have hzero : weights (role + 2, k) = 0 := by
      have h := critical_balance critical (role + 1) k
      rw [hempty', mul_zero, hcycle1, hcycle2] at h
      simpa [gain_pos.ne', hfull] using h.symm
    refine isStrictSaddle_of_empty_role gain_pos critical h12 h1.symm h2.symm (fun w => ?_) hempty'
      hzero hfull
    rw [modeLoss_eq gain 0 w (role + 1), hcycle1, hcycle2]
    ring
  · have hempty' := (roleSquare_eq_zero_iff weights (role + 2)).1 hempty
    have hzero : weights (role + 1, k) = 0 := by
      have h := critical_balance critical (role + 2) k
      rw [hempty', mul_zero, hcycle3, hcycle4] at h
      simpa [gain_pos.ne', hfull] using h.symm
    refine isStrictSaddle_of_empty_role gain_pos critical h12.symm h2.symm h1.symm (fun w => ?_)
      hempty' hzero hfull
    rw [modeLoss_eq gain 0 w (role + 2), hcycle3, hcycle4]
    simp only [mul_comm (w (role, _))]
    ring

/-- One function alone, at one place: a critical unit that writes nothing. -/
example : IsStrictSaddle (modeLoss 1 0)
    (EuclideanSpace.single (1, 0) 1 : RoleWeights (Fin 2)) := by
  refine isStrictSaddle_of_silent one_pos ?_ (fun k => by simp [modeProduct]) (by simp)
  ext ⟨role, k⟩
  rw [gradient_modeLoss_apply]
  fin_cases role <;> simp [roleRate, roleSquare]

/-- **Every critical unit is empty, settled on one place, or a strict saddle.** -/

theorem critical_cases (gain_pos : 0 < gain) (decay_nonneg : 0 ≤ decay)
    (generic : 256 * decay ^ 3 ≠ 27 * gain ^ 4)
    (critical : gradient (modeLoss gain decay) weights = 0) :
    weights = 0 ∨ (∃ k amount, SettledOn gain decay weights k amount) ∨
      IsStrictSaddle (modeLoss gain decay) weights := by
  by_cases silent : ∀ k, modeProduct weights k = 0
  · rcases decay_nonneg.eq_or_lt with h | h
    · subst h
      by_cases hzero : weights = 0
      · exact Or.inl hzero
      · exact Or.inr (Or.inr (isStrictSaddle_of_silent gain_pos critical silent hzero))
    · exact Or.inl (eq_zero_of_silent gain_pos h critical silent)
  · push Not at silent
    obtain ⟨k, hk⟩ := silent
    by_cases alone : ∀ j ≠ k, modeProduct weights j = 0
    · exact Or.inr ((settled_or_isStrictSaddle_of_one gain_pos decay_nonneg generic critical hk
        alone).imp_left fun h => ⟨k, h⟩)
    · push Not at alone
      obtain ⟨j, hjk, hj⟩ := alone
      exact Or.inr (Or.inr (isStrictSaddle_of_two gain_pos decay_nonneg critical hjk hj hk))

example := critical_cases one_pos le_rfl (by norm_num) critical_first

end Transformer.TwoBases.SelfFound
