module

public import Transformer.TwoBases.SelfFound.DynamicsUnitCritical

/-!
# How much weight decay a unit can bear

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the loss `unitLoss` of one unit with weight decay.

A unit that carries a character with strength `s` satisfies `s · (1 - s)³ = decay³ / |G|²`, and
`s · (1 - s)³` is at most `27 / 256`, at `s = 1 / 4`.

* `exists_carries`: when `256 decay³ < 27 |G|²`, there is a unit for every character.
* `not_carries_of_large`: when `256 decay³ > 27 |G|²`, there is none, and by
  `unit_isLocalMin_iff` the empty unit is the only local minimum.

For the sums modulo 97 the threshold lies between the decays `9.97` and `9.98`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- **Below the threshold there is a unit for every character.** -/
theorem exists_carries (turn : G ≃+ G) {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    (mild : 256 * decay ^ 3 < 27 * (Fintype.card G : ℝ) ^ 2) (character : AddChar G ℂ) :
    ∃ strength scale, CarriesCharacter turn decay (characterUnit turn character scale) character
      strength scale := by
  have hcard : 0 < (Fintype.card G : ℝ) := Nat.cast_pos.2 Fintype.card_pos
  rcases decay_nonneg.eq_or_lt with rfl | hdecay
  · exact ⟨1, _, carries_plain turn character⟩
  have hvalue : decay ^ 3 / (Fintype.card G : ℝ) ^ 2 < 27 / 256 := by
    rw [div_lt_div_iff₀ (by positivity) (by norm_num)]
    linarith
  have hcontinuous : ContinuousOn (fun strength : ℝ => strength * (1 - strength) ^ 3)
      (Set.Icc (1 / 4) 1) := by fun_prop
  obtain ⟨strength, ⟨hlow, hhigh⟩, hstrength⟩ := intermediate_value_Icc' (by norm_num) hcontinuous
    (show decay ^ 3 / (Fintype.card G : ℝ) ^ 2 ∈ Set.Icc _ _ from
      ⟨by norm_num; positivity, by norm_num; linarith⟩)
  simp only at hstrength
  have hlarge : 1 / 4 < strength := by
    refine lt_of_le_of_ne hlow fun h => ?_
    rw [← h] at hstrength
    norm_num at hstrength
    linarith
  have hsmall : strength < 1 := by
    refine lt_of_le_of_ne hhigh fun h => ?_
    rw [h, sub_self, zero_pow three_ne_zero, mul_zero] at hstrength
    exact (show (0 : ℝ) < decay ^ 3 / (Fintype.card G : ℝ) ^ 2 by positivity).ne hstrength
  have hpositive : 0 < strength := by linarith
  set size := √((strength - strength ^ 2) / decay) with hsize
  have hsquare : size ^ 2 = (strength - strength ^ 2) / decay :=
    Real.sq_sqrt (div_nonneg (by nlinarith) hdecay.le)
  have hcube : size ^ 3 = strength / Fintype.card G := by
    refine (pow_left_inj₀ (by positivity) (by positivity) two_ne_zero).1 ?_
    calc (size ^ 3) ^ 2 = (size ^ 2) ^ 3 := by ring
      _ = strength ^ 2 * (strength * (1 - strength) ^ 3) / decay ^ 3 := by
          rw [hsquare]
          ring
      _ = _ := by
          rw [hstrength]
          field_simp
  refine ⟨strength, fun _ => (size : ℂ), carries_characterUnit turn character ?_ hlarge
    fun role => ?_⟩
  · have h : ((size ^ 3 : ℝ) : ℂ) = ((strength / Fintype.card G : ℝ) : ℂ) := by rw [hcube]
    push_cast at h
    rw [← h]
    ring
  · rw [Complex.norm_real, Real.norm_eq_abs, sq_abs, hsquare]
    field_simp
    ring

example := exists_carries (AddEquiv.refl (ZMod 97)) (decay := 9.97) (by norm_num)
  (by rw [ZMod.card]; norm_num) 1

/-- **Above the threshold no unit carries a character.** -/
theorem not_carries_of_large {turn : G ≃+ G} {decay : ℝ}
    (large : 27 * (Fintype.card G : ℝ) ^ 2 < 256 * decay ^ 3) {weights : RoleWeights G}
    {character : AddChar G ℂ} {strength : ℝ} {scale : Fin 3 → ℂ} :
    ¬ CarriesCharacter turn decay weights character strength scale := by
  intro carries
  have hcard : 0 < (Fintype.card G : ℝ) := Nat.cast_pos.2 Fintype.card_pos
  have h := carries.strength_eq
  have hbound : strength * (1 - strength) ^ 3 ≤ 27 / 256 := by
    nlinarith [mul_nonneg (sq_nonneg (4 * strength - 1))
      (show 0 ≤ (4 * strength - 5) ^ 2 + 2 by positivity), sq_nonneg (4 * strength - 1),
      sq_nonneg ((4 * strength - 1) * (4 * strength - 5))]
  rw [h, div_le_div_iff₀ (by positivity) (by norm_num)] at hbound
  linarith

example : ¬ CarriesCharacter (AddEquiv.refl (ZMod 97)) 9.98 0 1 1 0 :=
  not_carries_of_large (by rw [ZMod.card]; norm_num)

end Transformer.TwoBases.SelfFound
