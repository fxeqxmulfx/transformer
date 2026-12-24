module

public import Transformer.TwoBases.SelfFound.DynamicsScaling

/-!
# A critical unit spreads evenly over its places

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of one unit; the loss is `modeLoss` of `DynamicsModes`.

* `critical_spread`: at a critical point that writes something, there are three heights and one
  amount. At every place either the three functions have these heights and their product is the
  amount, or all three vanish.
* `isStrictSaddle_of_two`: if this happens at two places or more, the point is a strict saddle. Let
  one place grow and another shrink at the same rate: the sizes of the functions stay, and the loss
  falls by `3 · gain · amount · time²`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset InnerProductSpace
open scoped ComplexConjugate
open Transformer.Landscape.SaddleAvoidance

variable {mode : Type*} [Fintype mode] {gain decay : ℝ} {weights : RoleWeights mode}

omit [Fintype mode] in
/-- The size of the product at a place. -/
lemma norm_sq_modeProduct (weights : RoleWeights mode) (place : mode) :
    ‖modeProduct weights place‖ ^ 2 =
      ‖weights (0, place)‖ ^ 2 * ‖weights (1, place)‖ ^ 2 * ‖weights (2, place)‖ ^ 2 := by
  rw [modeProduct, norm_mul, norm_mul]
  ring

omit [Fintype mode] in
/-- Where the unit writes, none of its three functions vanishes. -/
lemma weight_ne_zero_of_product {place : mode} (alive : modeProduct weights place ≠ 0)
    (role : Fin 3) : weights (role, place) ≠ 0 := by
  rw [modeProduct_eq weights role place] at alive
  exact left_ne_zero_of_mul alive

/-- A unit that writes something has positive rates, even without decay. -/
lemma roleRate_pos (decay_nonneg : 0 ≤ decay) {place : mode} (alive : modeProduct weights place ≠ 0)
    (role : Fin 3) : 0 < roleRate decay weights role := by
  have h : ∀ other, 0 < roleSquare weights other := fun other =>
    (pow_pos (norm_pos_iff.2 (weight_ne_zero_of_product alive other)) 2).trans_le
      (sq_norm_le_roleSquare weights other place)
  exact add_pos_of_pos_of_nonneg (mul_pos (h _) (h _)) decay_nonneg

variable [DecidableEq mode]

/-- **A critical unit that writes something spreads evenly**: at each place its three functions have
the same three heights and the same positive product, or all of them vanish. -/
theorem critical_spread (gain_pos : 0 < gain) (decay_nonneg : 0 ≤ decay)
    (critical : gradient (modeLoss gain decay) weights = 0)
    (alive : ∃ place, modeProduct weights place ≠ 0) :
    ∃ amount : ℝ, 0 < amount ∧ ∃ height : Fin 3 → ℝ, (∀ role, 0 < height role) ∧
      ∀ place,
        (modeProduct weights place = amount ∧ ∀ role, ‖weights (role, place)‖ = height role) ∨
        ∀ role, weights (role, place) = 0 := by
  obtain ⟨start, hstart⟩ := alive
  have hrate := roleRate_pos decay_nonneg hstart
  set rates := roleRate decay weights 0 * roleRate decay weights 1 * roleRate decay weights 2
    with hrates
  have hratespos : 0 < rates := mul_pos (mul_pos (hrate 0) (hrate 1)) (hrate 2)
  have hproduct : ∀ place, modeProduct weights place ≠ 0 →
      modeProduct weights place = ((rates / gain ^ 3 : ℝ) : ℂ) := fun place hplace => by
    obtain ⟨him, h0⟩ := critical_product gain_pos critical 0 place
    have h1 := (critical_product gain_pos critical 1 place).2
    have h2 := (critical_product gain_pos critical 2 place).2
    have hsq := norm_sq_modeProduct weights place
    rw [Complex.sq_norm, Complex.normSq_apply, him] at hsq
    have hre : (modeProduct weights place).re ≠ 0 := fun hre => hplace (Complex.ext hre him)
    have hmain : rates * (modeProduct weights place).re ^ 2 =
        gain ^ 3 * (modeProduct weights place).re ^ 3 := by
      calc rates * (modeProduct weights place).re ^ 2 =
          (roleRate decay weights 0 * ‖weights (0, place)‖ ^ 2) *
            (roleRate decay weights 1 * ‖weights (1, place)‖ ^ 2) *
            (roleRate decay weights 2 * ‖weights (2, place)‖ ^ 2) := by
              rw [hrates]
              linear_combination rates * hsq
        _ = _ := by rw [h0, h1, h2]; ring
    have hvalue : (modeProduct weights place).re = rates / gain ^ 3 := by
      rw [eq_div_iff (by positivity)]
      have := mul_right_cancel₀ (pow_ne_zero 2 hre)
        (show (modeProduct weights place).re * gain ^ 3 * (modeProduct weights place).re ^ 2 =
          rates * (modeProduct weights place).re ^ 2 by rw [hmain]; ring)
      exact this
    exact Complex.ext (by rw [Complex.ofReal_re, hvalue]) (by rw [Complex.ofReal_im, him])
  refine ⟨rates / gain ^ 3, by positivity, fun role =>
    √(gain * (rates / gain ^ 3) / roleRate decay weights role),
    fun role => Real.sqrt_pos.2 (div_pos (by positivity) (hrate role)), fun place => ?_⟩
  by_cases hplace : modeProduct weights place = 0
  · right
    intro role
    have h := (critical_product gain_pos critical role place).2
    rw [hplace, Complex.zero_re, mul_zero] at h
    simpa [(hrate role).ne'] using h
  · refine Or.inl ⟨hproduct place hplace, fun role => ?_⟩
    have h := (critical_product gain_pos critical role place).2
    rw [hproduct place hplace, Complex.ofReal_re] at h
    show _ = √(_ / _)
    rw [← h, mul_div_cancel_left₀ _ (hrate role).ne', Real.sqrt_sq (norm_nonneg _)]

example := critical_spread (by norm_num : (0 : ℝ) < 4) le_rfl critical_even_pair
  ⟨0, by simp [modeProduct]⟩

/-- **A critical unit that writes at two places is a strict saddle.** -/
theorem isStrictSaddle_of_two (gain_pos : 0 < gain) (decay_nonneg : 0 ≤ decay)
    (critical : gradient (modeLoss gain decay) weights = 0) {grown shrunk : mode}
    (different : grown ≠ shrunk) (first : modeProduct weights grown ≠ 0)
    (second : modeProduct weights shrunk ≠ 0) :
    IsStrictSaddle (modeLoss gain decay) weights := by
  obtain ⟨amount, hamount, height, -, hall⟩ :=
    critical_spread gain_pos decay_nonneg critical ⟨grown, first⟩
  have hgrown := (hall grown).resolve_right fun h => first (by simp [modeProduct, h])
  have hshrunk := (hall shrunk).resolve_right fun h => second (by simp [modeProduct, h])
  refine isStrictSaddle_of_scaleCurvature gain_pos critical
    (fun place => if place = grown then 1 else if place = shrunk then -1 else 0) ?_
  have hsum : ∀ value : mode → ℝ,
      ∑ place, (if place = grown then (1 : ℝ) else if place = shrunk then -1 else 0) * value place =
        value grown - value shrunk := fun value => by
    rw [← Finset.add_sum_erase _ _ (mem_univ grown), Finset.sum_eq_single shrunk]
    · simp [different.symm]
      ring
    · intro place hplace hne
      simp [(Finset.mem_erase.1 hplace).1, hne]
    · intro hne
      simp [different.symm] at hne
  have hsquare : ∑ place,
      (if place = grown then (1 : ℝ) else if place = shrunk then -1 else 0) ^ 2 *
      (modeProduct weights place).re = 2 * amount := by
    rw [← Finset.add_sum_erase _ _ (mem_univ grown), Finset.sum_eq_single shrunk]
    · simp [different.symm, hgrown.1, hshrunk.1]
      ring
    · intro place hplace hne
      simp [(Finset.mem_erase.1 hplace).1, hne]
    · intro hne
      simp [different.symm] at hne
  unfold scaleCurvature
  rw [hsum, hsum, hsum, hsquare, hgrown.2, hgrown.2, hgrown.2, hshrunk.2, hshrunk.2, hshrunk.2]
  nlinarith [mul_pos gain_pos hamount]

example : IsStrictSaddle (modeLoss 4 0) (WithLp.toLp 2 fun _ => 1 : RoleWeights (Fin 2)) :=
  isStrictSaddle_of_two (by norm_num) le_rfl critical_even_pair (grown := 0) (shrunk := 1)
    (by decide) (by simp [modeProduct]) (by simp [modeProduct])

end Transformer.TwoBases.SelfFound
