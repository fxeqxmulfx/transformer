module

public import Transformer.TwoBases.SelfFound.DynamicsChance
public import Transformer.TwoBases.SelfFound.DynamicsDirichletLandscape
public import Transformer.TwoBases.SelfFound.DynamicsUnitRace

/-!
# The race and the chances of the Dirichlet characters on the quotients modulo 97

Source: Field Notes, *Capri-Milli computes a / b + c in two bases*
(`experiments/rotate90_analytic/blog/src/two-bases.ts`), and the question whether a network finds
the two bases by itself. This file says in Dirichlet characters what `DynamicsUnitRace` and
`DynamicsChance` prove for the characters of any finite commutative group.

* `amounts_dirichletCharacter`: the amount of a Dirichlet character in the function of the
  numerator.
* `quotient_unit_race`: from an even start the gap between two characters, read in `1 / amount`,
  grows by an exponential.
* `quotient_unit_race_winner`: without decay the character with the largest first amount wins.
* `quotient_unit_characters_equally_likely`: each of the 96 characters has the chance `1 / 96`.

What is assumed. The race starts from an even start, which is a hypothesis on the amounts of the
characters and has measure zero. The chances need a law of the start that sees no phases, lives in a
ball and keeps the first two sizes apart; independent Gaussian weights are not covered. What is
built in is listed in `DynamicsDirichlet`: the labels of the quotient are given to the unit, and the
numerators and answers are not zero.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Filter MeasureTheory
open scoped Topology ComplexConjugate
open Transformer.Landscape.SaddleAvoidance

local instance factNinetySevenDirichletRace : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- The amount of a Dirichlet character in the function of the numerator. -/
lemma amounts_dirichletCharacter (weights : RoleWeights Remainders)
    (character : MulChar (ZMod 97) ℂ) :
    amounts (AddEquiv.neg Remainders) weights (0, dirichletCharacter character) =
      (√96 : ℂ)⁻¹ * ∑ numerator : (ZMod 97)ˣ,
        conj (character numerator) * weights (0, Additive.ofMul numerator) := by
  have h : ((√(Fintype.card Remainders : ℝ) : ℝ) : ℂ) = ((√96 : ℝ) : ℂ) := by
    rw [card_remainders]
    norm_num
  have hsum := (Additive.ofMul : (ZMod 97)ˣ ≃ Remainders).sum_comp fun place =>
    conj (dirichletCharacter character place) * weights (0, place)
  have hread : ∀ numerator : (ZMod 97)ˣ,
      dirichletCharacter character (Additive.ofMul numerator) = character numerator := fun _ => rfl
  simp only [hread] at hsum
  simp only [amounts, h]
  rw [hsum]
  rfl

/-- Two different Dirichlet characters differ on the nonzero remainders. -/
lemma dirichletCharacter_ne {leader other : MulChar (ZMod 97) ℂ} (different : other ≠ leader) :
    dirichletCharacter other ≠ dirichletCharacter leader :=
  fun h => different (dirichletEquiv.injective h)

/-- **The race between two Dirichlet characters**: from an even start the gap between their amounts,
read in `1 / amount`, grows by the exponential of the common rate summed over time. -/
theorem quotient_unit_race {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    {curve : ℝ → RoleWeights Remainders}
    (start : EvenStart (amounts (AddEquiv.neg Remainders) (curve 0)))
    (solves : IsTrainingFlow (quotientLoss decay) curve) {leader other : MulChar (ZMod 97) ℂ}
    (first : 0 < ‖amounts (AddEquiv.neg Remainders) (curve 0) (0, dirichletCharacter leader)‖)
    (second : 0 < ‖amounts (AddEquiv.neg Remainders) (curve 0) (0, dirichletCharacter other)‖)
    {time : ℝ} (time_nonneg : 0 ≤ time) :
    1 / ‖amounts (AddEquiv.neg Remainders) (curve time) (0, dirichletCharacter other)‖ -
        1 / ‖amounts (AddEquiv.neg Remainders) (curve time) (0, dirichletCharacter leader)‖ =
      (1 / ‖amounts (AddEquiv.neg Remainders) (curve 0) (0, dirichletCharacter other)‖ -
          1 / ‖amounts (AddEquiv.neg Remainders) (curve 0) (0, dirichletCharacter leader)‖) *
        Real.exp (∫ moment in (0 : ℝ)..time,
          roleRate decay (amounts (AddEquiv.neg Remainders) (curve moment)) 0) :=
  unit_race _ decay_nonneg start (quotientLoss_eq decay ▸ solves) first second time_nonneg

/-- From the start with amount `1` of one character and `1 / 2` of every other, the gap between this
one and another starts at `1` and grows. -/
example : ∃ (curve : ℝ → RoleWeights Remainders) (leader other : MulChar (ZMod 97) ℂ),
    other ≠ leader ∧
      1 / ‖amounts (AddEquiv.neg Remainders) (curve 1) (0, dirichletCharacter other)‖ -
          1 / ‖amounts (AddEquiv.neg Remainders) (curve 1) (0, dirichletCharacter leader)‖ =
        (2 - 1) * Real.exp (∫ moment in (0 : ℝ)..1,
          roleRate 0 (amounts (AddEquiv.neg Remainders) (curve moment)) 0) := by
  have : Nontrivial (AddChar Remainders ℂ) := by
    rw [← Fintype.one_lt_card_iff_nontrivial, AddChar.card_eq, card_remainders]
    norm_num
  have : Nontrivial (MulChar (ZMod 97) ℂ) := dirichletEquiv.nontrivial
  obtain ⟨other, leader, different⟩ := exists_pair_ne (MulChar (ZMod 97) ℂ)
  obtain ⟨curve, hsolves, heven, hleader, hothers⟩ :=
    exists_even_flow (AddEquiv.neg Remainders) (dirichletCharacter leader)
  have hother := hothers _ (dirichletCharacter_ne different)
  refine ⟨curve, leader, other, different, (quotient_unit_race le_rfl heven
    (quotientLoss_eq 0 ▸ hsolves) (by rw [hleader]; norm_num) (by rw [hother]; norm_num)
    zero_le_one).trans ?_⟩
  rw [hleader, hother]
  norm_num

/-- **The Dirichlet character with the largest first amount wins**: from an even start without
weight decay the gradient flow on the quotients modulo 97 ends in a unit that carries it. -/
theorem quotient_unit_race_winner {curve : ℝ → RoleWeights Remainders}
    (start : EvenStart (amounts (AddEquiv.neg Remainders) (curve 0)))
    (solves : IsTrainingFlow (quotientLoss 0) curve) {leader : MulChar (ZMod 97) ℂ}
    (alive : 0 < ‖amounts (AddEquiv.neg Remainders) (curve 0) (0, dirichletCharacter leader)‖)
    (ahead : ∀ other ≠ leader,
      ‖amounts (AddEquiv.neg Remainders) (curve 0) (0, dirichletCharacter other)‖ <
        ‖amounts (AddEquiv.neg Remainders) (curve 0) (0, dirichletCharacter leader)‖) :
    ∃ limit, Tendsto curve atTop (𝓝 limit) ∧ CarriesDirichletCharacter limit leader := by
  obtain ⟨limit, scale, hlimit, carries⟩ := unit_race_winner _ start (quotientLoss_eq 0 ▸ solves)
    alive (dirichletEquiv.surjective.forall.2 fun other different =>
      ahead other fun h => different (congrArg dirichletEquiv h))
  exact ⟨limit, hlimit, (carriesDirichletCharacter_iff limit leader).2 ⟨scale, carries⟩⟩

example (leader : MulChar (ZMod 97) ℂ) : ∃ curve limit, IsTrainingFlow (quotientLoss 0) curve ∧
    Tendsto curve atTop (𝓝 limit) ∧ CarriesDirichletCharacter limit leader := by
  obtain ⟨curve, hsolves, heven, hleader, hothers⟩ :=
    exists_even_flow (AddEquiv.neg Remainders) (dirichletCharacter leader)
  have hquotient : IsTrainingFlow (quotientLoss 0) curve := quotientLoss_eq 0 ▸ hsolves
  obtain ⟨limit, h⟩ := quotient_unit_race_winner heven hquotient (by rw [hleader]; norm_num)
    fun other different => by rw [hleader, hothers _ (dirichletCharacter_ne different)]; norm_num
  exact ⟨curve, limit, hquotient, h⟩

/-- **Each of the 96 Dirichlet characters is found with probability `1 / 96`** by gradient descent
with a small rate on the quotients, from a law of the start that sees no phases, lives in a ball and
keeps the first two sizes apart. -/
theorem quotient_unit_characters_equally_likely (radius : ℝ) {gap : ℝ} (gap_pos : 0 < gap)
    {law : Measure (RoleWeights Remainders)} [IsProbabilityMeasure law] (density : law ≪ volume)
    (bounded : ∀ᵐ start ∂law, ‖start‖ ≤ radius)
    (uneven : ∀ᵐ start ∂law, gap ≤ |roleSquare start 0 - roleSquare start 1|)
    (isotropic : ∀ (phase : Fin 3 × Remainders → ℂ) (unit : ∀ place, ‖phase place‖ = 1),
      law.map (turnPhases phase unit) = law) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∀ character : MulChar (ZMod 97) ℂ,
      law {start | ∃ limit, CarriesDirichletCharacter limit character ∧ Tendsto
        (fun step => (gradientStep (quotientLoss 0) rate)^[step] start) atTop (𝓝 limit)} =
          1 / 96 := by
  obtain ⟨largest, hlargest, h⟩ := every_character_equally_likely (AddEquiv.neg Remainders) radius
    gap_pos density bounded uneven isotropic
  refine ⟨largest, hlargest, fun rate hrate hsmall character => ?_⟩
  have hchance := h rate hrate hsmall (dirichletCharacter character)
  rw [card_remainders] at hchance
  simpa only [startsThatFind, carriesDirichletCharacter_iff, exists_and_right, Nat.cast_ofNat,
    quotientLoss_eq] using hchance

example : ∃ (law : Measure (RoleWeights Remainders)) (rate : ℝ), 0 < rate ∧
    ∀ character, law {start | ∃ limit, CarriesDirichletCharacter limit character ∧ Tendsto
      (fun step => (gradientStep (quotientLoss 0) rate)^[step] start) atTop (𝓝 limit)} =
        1 / 96 := by
  obtain ⟨law, hprobability, hdensity, hbounded, huneven, hisotropic⟩ :=
    exists_isotropic_law (index := Remainders)
  obtain ⟨largest, hlargest, h⟩ := quotient_unit_characters_equally_likely 1 (by norm_num) hdensity
    hbounded huneven hisotropic
  exact ⟨law, largest / 2, by positivity, h _ (by positivity) (by linarith)⟩

end Transformer.TwoBases.SelfFound
