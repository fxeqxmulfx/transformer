module

public import Transformer.TwoBases.SelfFound.DynamicsSpread

/-!
# A critical unit with one place

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of one unit; the loss is `modeLoss` of `DynamicsModes`.

`SettledOn` describes the units training ends in: the three functions live at one `place`, their
product there is a positive `amount`, and `amount² + decay · |zᵢ|² = gain · amount` for the value
`zᵢ` of each function there. Without decay the amount is the gain. With decay the three sizes are
equal, say to `s`, the amount is `s³`, and the balance is `s⁴ + decay = gain · s`. This equation has
two solutions when `256 decay³ < 27 gain⁴`, and `SettledOn` asks for the greater one, `4 s³ > gain`.
A critical unit with one place is settled or a strict saddle (`settled_or_isStrictSaddle_of_one`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset InnerProductSpace
open Transformer.Landscape.SaddleAvoidance

variable {mode : Type*} [Fintype mode] {gain decay : ℝ} {weights : RoleWeights mode}

/-- **A unit settled on one** `place`, with the product `amount` there. The balance is that of a
critical point. Of the two amounts that solve it with decay, `large` picks the greater one.
Without decay the amount is the gain, and the sizes of the three functions are free. -/
structure SettledOn (gain decay : ℝ) (weights : RoleWeights mode) (place : mode) (amount : ℝ) :
    Prop where
  /-- The three functions vanish at every other place. -/
  elsewhere : ∀ role other, other ≠ place → weights (role, other) = 0
  /-- The product at the place is the amount. -/
  product : modeProduct weights place = amount
  /-- The amount exceeds a quarter of the gain. -/
  large : gain < 4 * amount
  /-- The balance of each role. -/
  balance : ∀ role, amount ^ 2 + decay * ‖weights (role, place)‖ ^ 2 = gain * amount

variable [DecidableEq mode]

/-- The balance of a critical unit that writes at one place only. -/
lemma balance_of_one (gain_pos : 0 < gain) (decay_nonneg : 0 ≤ decay)
    (critical : gradient (modeLoss gain decay) weights = 0) {place : mode}
    (alive : modeProduct weights place ≠ 0)
    (alone : ∀ other ≠ place, modeProduct weights other = 0) :
    ∃ amount : ℝ, 0 < amount ∧ (∀ role other, other ≠ place → weights (role, other) = 0) ∧
      modeProduct weights place = amount ∧
      ∀ role, amount ^ 2 + decay * ‖weights (role, place)‖ ^ 2 = gain * amount := by
  obtain ⟨amount, hamount, height, hheight, hall⟩ :=
    critical_spread gain_pos decay_nonneg critical ⟨place, alive⟩
  have hplace := (hall place).resolve_right fun h => alive (by simp [modeProduct, h])
  have hoff : ∀ role other, other ≠ place → weights (role, other) = 0 := fun role other hother =>
    (hall other).resolve_left (fun h => by
      rw [alone other hother] at h
      exact hamount.ne (by exact_mod_cast h.1)) role
  have hsquare : ∀ role, roleSquare weights role = ‖weights (role, place)‖ ^ 2 := fun role =>
    Finset.sum_eq_single place (fun other _ hother => by simp [hoff role other hother]) (by simp)
  have hnorm : ‖weights (0, place)‖ ^ 2 * ‖weights (1, place)‖ ^ 2 * ‖weights (2, place)‖ ^ 2 =
      amount ^ 2 := by
    rw [← norm_sq_modeProduct, hplace.1, Complex.norm_real, Real.norm_eq_abs, sq_abs]
  refine ⟨amount, hamount, hoff, hplace.1, fun role => ?_⟩
  have h := (critical_product gain_pos critical role place).2
  rw [hplace.1, Complex.ofReal_re, roleRate, hsquare, hsquare] at h
  have hcycle : ‖weights (role + 1, place)‖ ^ 2 * ‖weights (role + 2, place)‖ ^ 2 *
      ‖weights (role, place)‖ ^ 2 = amount ^ 2 := by
    rw [← hnorm]
    have h12 : (1 : Fin 3) + 1 = 2 := rfl
    have h13 : (1 : Fin 3) + 2 = 0 := rfl
    have h21 : (2 : Fin 3) + 1 = 0 := rfl
    have h22 : (2 : Fin 3) + 2 = 1 := rfl
    fin_cases role <;> simp only [Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk, zero_add, h12,
      h13, h21, h22] <;> ring
  linear_combination h - hcycle

/-- **A critical unit that writes at one place only is settled or a strict saddle.** With its
product below a quarter of the gain, scaling the whole unit up lowers the loss. The case of equality
is the one decay `256 decay³ = 27 gain⁴` at which the two solutions of the balance meet. -/
theorem settled_or_isStrictSaddle_of_one (gain_pos : 0 < gain) (decay_nonneg : 0 ≤ decay)
    (generic : 256 * decay ^ 3 ≠ 27 * gain ^ 4)
    (critical : gradient (modeLoss gain decay) weights = 0) {place : mode}
    (alive : modeProduct weights place ≠ 0)
    (alone : ∀ other ≠ place, modeProduct weights other = 0) :
    (∃ amount, SettledOn gain decay weights place amount) ∨
      IsStrictSaddle (modeLoss gain decay) weights := by
  obtain ⟨amount, hamount, hoff, hplace, hbalance⟩ :=
    balance_of_one gain_pos decay_nonneg critical alive alone
  have hsquare : ∀ role, roleSquare weights role = ‖weights (role, place)‖ ^ 2 := fun role =>
    Finset.sum_eq_single place (fun other _ hother => by simp [hoff role other hother]) (by simp)
  have hnorm : ‖weights (0, place)‖ ^ 2 * ‖weights (1, place)‖ ^ 2 * ‖weights (2, place)‖ ^ 2 =
      amount ^ 2 := by
    rw [← norm_sq_modeProduct, hplace, Complex.norm_real, Real.norm_eq_abs, sq_abs]
  rcases lt_trichotomy gain (4 * amount) with h | h | h
  · exact Or.inl ⟨amount, hoff, hplace, h, hbalance⟩
  · refine absurd ?_ generic
    have h3 : ∀ role, decay * ‖weights (role, place)‖ ^ 2 = 3 * amount ^ 2 := fun role => by
      have := hbalance role
      rw [h] at this
      linarith
    have hcube : decay ^ 3 * amount ^ 2 = 27 * amount ^ 6 := by
      calc decay ^ 3 * amount ^ 2 = (decay * ‖weights (0, place)‖ ^ 2) *
          (decay * ‖weights (1, place)‖ ^ 2) * (decay * ‖weights (2, place)‖ ^ 2) := by
            rw [← hnorm]
            ring
        _ = _ := by rw [h3, h3, h3]; ring
    have hdecay : decay ^ 3 = 27 * amount ^ 4 :=
      mul_right_cancel₀ (pow_ne_zero 2 hamount.ne') (by rw [hcube]; ring)
    rw [hdecay, h]
    ring
  · right
    refine isStrictSaddle_of_scaleCurvature gain_pos critical (fun _ => 1) ?_
    have hsum : ∑ other, (modeProduct weights other).re = amount := by
      rw [Finset.sum_eq_single place (fun other _ hother => by simp [alone other hother]) (by simp),
        hplace, Complex.ofReal_re]
    unfold scaleCurvature
    simp only [one_mul, one_pow, hsum]
    simp only [← roleSquare.eq_1, hsquare]
    nlinarith [mul_pos hamount (sub_pos.2 h)]

/-- The unit with the value `1` at the first of two places is settled there for the gain `1`. -/
lemma settledOn_first : SettledOn 1 0
    (WithLp.toLp 2 fun place => if place.2 = 0 then 1 else 0 : RoleWeights (Fin 2)) 0 1 where
  elsewhere role other hother := by simp [hother]
  product := by simp [modeProduct]
  large := by norm_num
  balance role := by simp

/-- It is a critical point. -/
lemma critical_first : gradient (modeLoss 1 0)
    (WithLp.toLp 2 fun place => if place.2 = 0 then 1 else 0 : RoleWeights (Fin 2)) = 0 := by
  ext ⟨role, place⟩
  rw [gradient_modeLoss_apply]
  fin_cases place <;> simp [roleRate, roleSquare]

example := balance_of_one one_pos le_rfl critical_first (place := 0) (by simp [modeProduct])
  fun other hother => by simp [modeProduct, hother]

example := settled_or_isStrictSaddle_of_one one_pos le_rfl (by norm_num) critical_first (place := 0)
  (by simp [modeProduct]) fun other hother => by simp [modeProduct, hother]

end Transformer.TwoBases.SelfFound
