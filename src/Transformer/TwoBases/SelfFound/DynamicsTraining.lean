module

public import Transformer.TwoBases.SelfFound.DynamicsDescent
public import Transformer.TwoBases.SelfFound.DynamicsThreshold

/-!
# Gradient descent on the plain labels finds one character

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself. The run is `gradientStep (unitLoss turn decay) rate`: full gradient descent on the real and
imaginary parts of the three functions of one unit, on the squared error against the plain labels
plus weight decay. No character stands in the loss, in the step or in the law of the start.

* `training_finds_character`: without weight decay, for a small rate, almost every start in a ball
  whose first two functions have squared sizes at least `gap` apart ends in a unit that carries one
  character with strength `1`. `DynamicsAlmostEvery` removes the ball and the gap.
* `training_with_decay`: with weight decay almost every start in a ball ends in a unit that carries
  one character or in the empty unit. A start whose loss is below that of the empty unit ends in a
  character.
* `training_empties`: with weight decay above the threshold of `DynamicsThreshold` almost every run
  ends in the empty unit.

What is assumed: the start has a law with a density, and the rate is below a bound that depends on
the ball and the gap. The bound comes from compactness, so no number is given for it.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Filter MeasureTheory
open scoped Topology
open Transformer.Landscape.SaddleAvoidance

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- The empty unit has the loss of the labels themselves. -/
lemma unitLoss_zero (turn : G ≃+ G) (decay : ℝ) :
    unitLoss turn decay 0 = (Fintype.card G : ℝ) ^ 2 / 2 := by
  rw [unitLoss_eq_modeLoss, map_zero, modeLoss_zero, add_zero]

/-- **Gradient descent on one unit ends in one character or empties the unit**, for every small rate
and from almost every start in a ball. -/
theorem unit_descent_settles (turn : G ≃+ G) {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    (generic : 256 * decay ^ 3 ≠ 27 * (Fintype.card G : ℝ) ^ 2) (radius : ℝ) {gap : ℝ}
    (gap_pos : 0 < gap) {law : Measure (RoleWeights G)} (density : law ≪ volume) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∀ᵐ start ∂law, ‖start‖ ≤ radius →
      ∃ limit, Tendsto (fun step => (gradientStep (unitLoss turn decay) rate)^[step] start) atTop
          (𝓝 limit) ∧
        unitLoss turn decay limit ≤ unitLoss turn decay start ∧
        (limit = 0 ∨ ∃ character strength scale,
          CarriesCharacter turn decay limit character strength scale) ∧
        (decay = 0 → gap ≤ |roleSquare start 0 - roleSquare start 1| → limit ≠ 0) := by
  obtain ⟨largest, hlargest, h⟩ := descent_settles (mode := AddChar G ℂ) (sqrt_card_pos (G := G))
    decay_nonneg (by rwa [sqrt_card_pow_four]) radius gap_pos
  refine ⟨largest, hlargest, fun rate hrate hsmall => density.ae_le ?_⟩
  have hsame := unitLoss_eq_modeLoss turn decay
  filter_upwards [(amountsEquiv turn).measurePreserving.quasiMeasurePreserving.ae
    (h rate hrate hsmall)] with start hstart hball
  obtain ⟨limit, hlimit, hle, hcases, hnonzero⟩ := hstart (by simpa using hball)
  have hrun : (fun step => (gradientStep (unitLoss turn decay) rate)^[step] start) = fun step =>
      (amountsEquiv turn).symm ((gradientStep (modeLoss √(Fintype.card G : ℝ) decay) rate)^[step]
        (amountsEquiv turn start)) := funext fun step => by
    rw [← iterate_gradientStep_rotation (differentiable_modeLoss _ decay) hsame,
      LinearIsometryEquiv.symm_apply_apply]
  refine ⟨(amountsEquiv turn).symm limit, ?_, ?_, ?_, fun hdecay hgap hzero => ?_⟩
  · rw [hrun]
    exact ((amountsEquiv turn).symm.continuous.tendsto limit).comp hlimit
  · rw [hsame, hsame, LinearIsometryEquiv.apply_symm_apply]
    linarith
  · refine hcases.imp (fun hzero => by rw [hzero, map_zero]) ?_
    rintro ⟨character, amount, hsettled⟩
    refine ⟨character, amount / √(Fintype.card G : ℝ), ?_⟩
    rw [← settledOn_amounts_iff, div_mul_cancel₀ _ (sqrt_card_pos (G := G)).ne',
      ← amountsEquiv_apply, LinearIsometryEquiv.apply_symm_apply]
    exact hsettled
  · refine hnonzero hdecay ?_ ((LinearIsometryEquiv.map_eq_zero_iff _).1 hzero)
    rwa [amountsEquiv_apply, roleSquare_amounts, roleSquare_amounts]

example := unit_descent_settles (AddEquiv.refl (ZMod 97)) (decay := 1) zero_le_one
  (by rw [ZMod.card]; norm_num) 1 (gap := 1 / 4) (by norm_num) (law := volume)
  Measure.AbsolutelyContinuous.rfl

/-- **Without weight decay gradient descent on the plain labels finds one character**, for every
small rate and from almost every start in a ball whose first two functions have squared sizes at
least `gap` apart. The unit in the end is a best single unit (`unit_isMinOn_iff`). -/
theorem training_finds_character (turn : G ≃+ G) (radius : ℝ) {gap : ℝ} (gap_pos : 0 < gap)
    {law : Measure (RoleWeights G)} (density : law ≪ volume) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∀ᵐ start ∂law, ‖start‖ ≤ radius →
      gap ≤ |roleSquare start 0 - roleSquare start 1| →
      ∃ character limit scale, CarriesCharacter turn 0 limit character 1 scale ∧
        Tendsto (fun step => (gradientStep (unitLoss turn 0) rate)^[step] start) atTop
          (𝓝 limit) := by
  obtain ⟨largest, hlargest, h⟩ := unit_descent_settles turn le_rfl (by simp) radius gap_pos density
  refine ⟨largest, hlargest, fun rate hrate hsmall => ?_⟩
  filter_upwards [h rate hrate hsmall] with start hstart hball hgap
  obtain ⟨limit, hlimit, -, hcases, hnonzero⟩ := hstart hball
  obtain ⟨character, strength, scale, carries⟩ := hcases.resolve_left (hnonzero rfl hgap)
  exact ⟨character, limit, scale, carries.strength_eq_one ▸ carries, hlimit⟩

/-- The ball of radius `1` holds a set of positive volume on which the gap is at least `1 / 4`
(`volume_unevenBall_ne_zero` in `DynamicsLaw`). -/
example := training_finds_character (AddEquiv.refl (ZMod 97)) 1 (gap := 1 / 4) (by norm_num)
  (law := volume) Measure.AbsolutelyContinuous.rfl

/-- **With weight decay gradient descent finds one character or empties the unit**, for every small
rate and from almost every start in a ball. It finds a character when the loss at the start is below
`|G|² / 2`, the loss of the empty unit. The empty unit cannot be left out: it is a local minimum. -/
theorem training_with_decay (turn : G ≃+ G) {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    (generic : 256 * decay ^ 3 ≠ 27 * (Fintype.card G : ℝ) ^ 2) (radius : ℝ)
    {law : Measure (RoleWeights G)} (density : law ≪ volume) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∀ᵐ start ∂law, ‖start‖ ≤ radius →
      ∃ limit, Tendsto (fun step => (gradientStep (unitLoss turn decay) rate)^[step] start) atTop
          (𝓝 limit) ∧
        (limit = 0 ∨ ∃ character strength scale,
          CarriesCharacter turn decay limit character strength scale) ∧
        (unitLoss turn decay start < (Fintype.card G : ℝ) ^ 2 / 2 →
          ∃ character strength scale,
            CarriesCharacter turn decay limit character strength scale) := by
  obtain ⟨largest, hlargest, h⟩ :=
    unit_descent_settles turn decay_nonneg generic radius one_pos density
  refine ⟨largest, hlargest, fun rate hrate hsmall => ?_⟩
  filter_upwards [h rate hrate hsmall] with start hstart hball
  obtain ⟨limit, hlimit, hle, hcases, -⟩ := hstart hball
  refine ⟨limit, hlimit, hcases, fun hlow => hcases.resolve_left fun hzero => ?_⟩
  rw [hzero, unitLoss_zero] at hle
  linarith

example := training_with_decay (AddEquiv.refl (ZMod 97)) (decay := 1) zero_le_one
  (by rw [ZMod.card]; norm_num) 1 (law := volume) Measure.AbsolutelyContinuous.rfl

/-- **With too much weight decay almost every run empties the unit**, for every small rate and from
almost every start in a ball. -/
theorem training_empties (turn : G ≃+ G) {decay : ℝ}
    (large : 27 * (Fintype.card G : ℝ) ^ 2 < 256 * decay ^ 3) (radius : ℝ)
    {law : Measure (RoleWeights G)} (density : law ≪ volume) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∀ᵐ start ∂law, ‖start‖ ≤ radius →
      Tendsto (fun step => (gradientStep (unitLoss turn decay) rate)^[step] start) atTop (𝓝 0) := by
  have hdecay : 0 ≤ decay := by
    by_contra hnegative
    have h := Odd.pow_neg (n := 3) (by decide) (not_le.1 hnegative)
    nlinarith [sq_nonneg (Fintype.card G : ℝ)]
  obtain ⟨largest, hlargest, h⟩ := training_with_decay turn hdecay large.ne' radius density
  refine ⟨largest, hlargest, fun rate hrate hsmall => ?_⟩
  filter_upwards [h rate hrate hsmall] with start hstart hball
  obtain ⟨limit, hlimit, rfl | ⟨character, strength, scale, hcarries⟩, -⟩ := hstart hball
  · exact hlimit
  · exact (not_carries_of_large large hcarries).elim

example := training_empties (AddEquiv.refl (ZMod 97)) (decay := 10) (by rw [ZMod.card]; norm_num) 1
  (law := volume) Measure.AbsolutelyContinuous.rfl

end Transformer.TwoBases.SelfFound
