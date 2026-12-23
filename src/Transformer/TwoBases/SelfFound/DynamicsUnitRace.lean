module

public import Transformer.TwoBases.SelfFound.DynamicsUnitFlow
public import Transformer.TwoBases.SelfFound.DynamicsWinner

/-!
# The character with the largest first product wins the race

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the gradient flow of one unit on the plain labels.

The start is even in the amounts of the characters (`EvenStart (amounts turn start)`): every
character has amounts of the same size in the three functions, and their product is a real number
`≥ 0`. This hypothesis names the characters, and these starts have measure zero
(`ae_not_evenStart`). They are where the race has a formula. A start drawn at random is not one of
them: for almost every start `flow_finds_character` says that one character wins, not which one.

* `unit_race`: the gap between two characters, read in `1 / amount`, grows by an exponential.
* `unit_race_winner`: without decay the flow ends in the unit that carries the character whose
  amounts, and so whose product, were the largest at the start.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Filter MeasureTheory
open scoped Topology
open Transformer.Landscape.SaddleAvoidance

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- **Even starts have measure zero**: their first two functions have the same size. -/
theorem ae_not_evenStart (turn : G ≃+ G) :
    ∀ᵐ start : RoleWeights G, ¬ EvenStart (amounts turn start) :=
  (ae_roleSquare_ne (index := G)).mono fun start different even => different (by
    rw [← roleSquare_amounts turn start 0, ← roleSquare_amounts turn start 1]
    simp only [roleSquare, even.even 1])

/-- A start with amount `1` of one character and amount `1 / 2` of every other. -/
lemma exists_even_flow (turn : G ≃+ G) (leader : AddChar G ℂ) :
    ∃ curve, IsTrainingFlow (unitLoss turn 0) curve ∧ EvenStart (amounts turn (curve 0)) ∧
      ‖amounts turn (curve 0) (0, leader)‖ = 1 ∧
      ∀ other ≠ leader, ‖amounts turn (curve 0) (0, other)‖ = 1 / 2 := by
  obtain ⟨curve, hzero, hsolves⟩ := exists_unit_flow turn (decay := 0) le_rfl
    (fromAmounts turn (WithLp.toLp 2 fun place => if place.2 = leader then 1 else 1 / 2))
  refine ⟨curve, hsolves, ?_⟩
  rw [hzero, amounts_fromAmounts]
  refine ⟨⟨fun _ _ => rfl, fun character => ?_⟩, by simp, fun other hother => by simp [hother]⟩
  by_cases h : character = leader <;> simp [modeProduct, h]

/-- **The race between two characters**: from an even start the gap between their amounts, read in
`1 / amount`, grows by the exponential of the common rate summed over time. -/
theorem unit_race (turn : G ≃+ G) {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    {curve : ℝ → RoleWeights G} (start : EvenStart (amounts turn (curve 0)))
    (solves : IsTrainingFlow (unitLoss turn decay) curve) {leader other : AddChar G ℂ}
    (first : 0 < ‖amounts turn (curve 0) (0, leader)‖)
    (second : 0 < ‖amounts turn (curve 0) (0, other)‖) {time : ℝ} (time_nonneg : 0 ≤ time) :
    1 / ‖amounts turn (curve time) (0, other)‖ - 1 / ‖amounts turn (curve time) (0, leader)‖ =
      (1 / ‖amounts turn (curve 0) (0, other)‖ - 1 / ‖amounts turn (curve 0) (0, leader)‖) *
        Real.exp (∫ moment in (0 : ℝ)..time,
          roleRate decay (amounts turn (curve moment)) 0) :=
  race_exact (curve := fun time => amounts turn (curve time)) (Real.sqrt_nonneg _) decay_nonneg
    start ((isTrainingFlow_amounts_iff turn decay curve).1 solves) time_nonneg first second

example : ∃ (curve : ℝ → RoleWeights (ZMod 97)) (leader other : AddChar (ZMod 97) ℂ),
    other ≠ leader ∧
    1 / ‖amounts (AddEquiv.refl _) (curve 1) (0, other)‖ -
        1 / ‖amounts (AddEquiv.refl _) (curve 1) (0, leader)‖ =
      (2 - 1) * Real.exp (∫ moment in (0 : ℝ)..1,
        roleRate 0 (amounts (AddEquiv.refl _) (curve moment)) 0) := by
  have : Nontrivial (AddChar (ZMod 97) ℂ) := by
    rw [← Fintype.one_lt_card_iff_nontrivial, AddChar.card_eq, ZMod.card]
    norm_num
  obtain ⟨other, leader, hdifferent⟩ := exists_pair_ne (AddChar (ZMod 97) ℂ)
  obtain ⟨curve, hsolves, heven, hleader, hothers⟩ :=
    exists_even_flow (AddEquiv.refl (ZMod 97)) leader
  refine ⟨curve, leader, other, hdifferent, (unit_race (AddEquiv.refl (ZMod 97)) le_rfl heven
    hsolves (by rw [hleader]; norm_num) (by rw [hothers other hdifferent]; norm_num)
    zero_le_one).trans ?_⟩
  rw [hleader, hothers other hdifferent]
  norm_num

/-- **The character with the largest first product wins**: from an even start without weight decay
the gradient flow on the plain labels ends in the unit that carries it. -/
theorem unit_race_winner (turn : G ≃+ G) {curve : ℝ → RoleWeights G}
    (start : EvenStart (amounts turn (curve 0)))
    (solves : IsTrainingFlow (unitLoss turn 0) curve) {leader : AddChar G ℂ}
    (alive : 0 < ‖amounts turn (curve 0) (0, leader)‖)
    (ahead : ∀ other ≠ leader,
      ‖amounts turn (curve 0) (0, other)‖ < ‖amounts turn (curve 0) (0, leader)‖) :
    ∃ limit scale, Tendsto curve atTop (𝓝 limit) ∧
      CarriesCharacter turn 0 limit leader 1 scale := by
  obtain ⟨limit, hlimit, hsettled⟩ := race_winner
    (curve := fun time => amounts turn (curve time)) sqrt_card_pos start
    ((isTrainingFlow_amounts_iff turn 0 curve).1 solves) alive ahead
  have h : SettledOn √(Fintype.card G : ℝ) 0 (amounts turn ((amountsEquiv turn).symm limit)) leader
      (1 * √(Fintype.card G : ℝ)) := by
    rw [one_mul, ← amountsEquiv_apply, LinearIsometryEquiv.apply_symm_apply]
    exact hsettled
  obtain ⟨scale, carries⟩ := (settledOn_amounts_iff turn 0 _ leader 1).1 h
  refine ⟨_, scale, ?_, carries⟩
  have := ((amountsEquiv turn).symm.continuous.tendsto limit).comp hlimit
  simpa only [Function.comp_def, ← amountsEquiv_apply, LinearIsometryEquiv.symm_apply_apply]
    using this

example (leader : AddChar (ZMod 97) ℂ) : ∃ curve limit scale,
    IsTrainingFlow (unitLoss (AddEquiv.refl (ZMod 97)) 0) curve ∧
      Tendsto curve atTop (𝓝 limit) ∧
      CarriesCharacter (AddEquiv.refl (ZMod 97)) 0 limit leader 1 scale := by
  obtain ⟨curve, hsolves, heven, hleader, hothers⟩ :=
    exists_even_flow (AddEquiv.refl (ZMod 97)) leader
  obtain ⟨limit, scale, hlimit, hcarries⟩ := unit_race_winner (AddEquiv.refl (ZMod 97)) heven
    hsolves
    (by rw [hleader]; norm_num) fun other hother => by rw [hleader, hothers other hother]; norm_num
  exact ⟨curve, limit, scale, hsolves, hlimit, hcarries⟩

end Transformer.TwoBases.SelfFound
