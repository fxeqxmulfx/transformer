module

public import Transformer.TwoBases.SelfFound.DynamicsAlmostEvery
public import Transformer.TwoBases.SelfFound.DynamicsFlowExists
public import Transformer.TwoBases.SelfFound.DynamicsFlowLimit

/-!
# The gradient flow on the plain labels finds one character

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the loss `unitLoss` of one unit on the plain labels.

* `exists_unit_flow`: the flow exists for all time from every start.
* `unit_flow_settles`, `flow_finds_character`: from almost every start the flow without weight decay
  ends in a unit that carries one character with strength `1`. No ball, gap or rate is left. With
  decay it may also end in the empty unit, but not from a start whose loss is below `|G|² / 2`.

`DynamicsUnitRace` says which character it is, for a special class of starts.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Filter MeasureTheory
open scoped Topology
open Transformer.Landscape.SaddleAvoidance

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- The flow of the weights is the flow of the amounts of the characters. -/
lemma isTrainingFlow_amounts_iff (turn : G ≃+ G) (decay : ℝ) (curve : ℝ → RoleWeights G) :
    IsTrainingFlow (unitLoss turn decay) curve ↔
      IsTrainingFlow (modeLoss √(Fintype.card G : ℝ) decay)
        fun time => amountsEquiv turn (curve time) := by
  have hgradient := gradient_rotation (differentiable_modeLoss (mode := AddChar G ℂ)
    √(Fintype.card G : ℝ) decay) (unitLoss_eq_modeLoss turn decay)
  constructor
  · intro solves time htime
    refine ((amountsEquiv turn).toContinuousLinearEquiv.hasFDerivAt.comp_hasDerivAt time
      (solves time htime)).congr_deriv ?_
    show amountsEquiv turn (-gradient (unitLoss turn decay) (curve time)) = _
    rw [hgradient, map_neg, LinearIsometryEquiv.apply_symm_apply]
  · intro solves time htime
    have h := ((amountsEquiv turn).symm.toContinuousLinearEquiv.hasFDerivAt.comp_hasDerivAt time
      (solves time htime))
    have hcurve : curve = (amountsEquiv turn).symm ∘ fun time => amountsEquiv turn (curve time) :=
      funext fun time => ((amountsEquiv turn).symm_apply_apply _).symm
    rw [hcurve]
    refine h.congr_deriv ?_
    show (amountsEquiv turn).symm (-gradient _ (amountsEquiv turn (curve time))) = _
    rw [hgradient, map_neg, Function.comp_apply, LinearIsometryEquiv.apply_symm_apply]

/-- **From every start the gradient flow of one unit exists for all time.** -/
theorem exists_unit_flow (turn : G ≃+ G) {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    (start : RoleWeights G) :
    ∃ curve, curve 0 = start ∧ IsTrainingFlow (unitLoss turn decay) curve := by
  obtain ⟨curve, hzero, hsolves⟩ := exists_flow (mode := AddChar G ℂ)
    (sqrt_card_pos (G := G)).le decay_nonneg (amountsEquiv turn start)
  refine ⟨fun time => (amountsEquiv turn).symm (curve time), ?_, ?_⟩
  · simp only [hzero, LinearIsometryEquiv.symm_apply_apply]
  · rw [isTrainingFlow_amounts_iff]
    simp only [LinearIsometryEquiv.apply_symm_apply]
    exact hsolves

example := exists_unit_flow (AddEquiv.refl (ZMod 97)) (decay := 1) zero_le_one 0

/-- **From almost every start the gradient flow of one unit ends in one character or in the empty
unit**, and in a character without decay or when the loss at the start is below that of the empty
unit. -/
theorem unit_flow_settles (turn : G ≃+ G) {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    (generic : 256 * decay ^ 3 ≠ 27 * (Fintype.card G : ℝ) ^ 2)
    {law : Measure (RoleWeights G)} (density : law ≪ volume) :
    ∀ᵐ start ∂law, ∀ curve, curve 0 = start → IsTrainingFlow (unitLoss turn decay) curve →
      ∃ limit, Tendsto curve atTop (𝓝 limit) ∧
        (limit = 0 ∨ ∃ character strength scale,
          CarriesCharacter turn decay limit character strength scale) ∧
        (decay = 0 ∨ unitLoss turn decay start < (Fintype.card G : ℝ) ^ 2 / 2 → limit ≠ 0) := by
  have h := (amountsEquiv turn).measurePreserving.quasiMeasurePreserving.ae
    (flow_settles (mode := AddChar G ℂ) (sqrt_card_pos (G := G)) decay_nonneg
      (by rwa [sqrt_card_pow_four]))
  have hsame := unitLoss_eq_modeLoss turn decay
  filter_upwards [density.ae_le h, density.ae_le (ae_roleSquare_ne (index := G))] with start
    hstart hsizes curve hcurve hsolves
  obtain ⟨limit, hlimit, hle, hcases, hnonzero⟩ := hstart
    (fun time => amountsEquiv turn (curve time)) (by rw [hcurve])
    ((isTrainingFlow_amounts_iff turn decay curve).1 hsolves)
  refine ⟨(amountsEquiv turn).symm limit, ?_, ?_, fun halive hzero => ?_⟩
  · have := ((amountsEquiv turn).symm.continuous.tendsto limit).comp hlimit
    simpa only [Function.comp_def, LinearIsometryEquiv.symm_apply_apply] using this
  · refine hcases.imp (fun hzero => by rw [hzero, map_zero]) ?_
    rintro ⟨character, amount, hsettled⟩
    refine ⟨character, amount / √(Fintype.card G : ℝ), ?_⟩
    rw [← settledOn_amounts_iff, div_mul_cancel₀ _ (sqrt_card_pos (G := G)).ne',
      ← amountsEquiv_apply, LinearIsometryEquiv.apply_symm_apply]
    exact hsettled
  · have hzero' : limit = 0 := (LinearIsometryEquiv.map_eq_zero_iff _).1 hzero
    rcases halive with hdecay | hlow
    · refine hnonzero hdecay ?_ hzero'
      rwa [amountsEquiv_apply, roleSquare_amounts, roleSquare_amounts]
    · rw [hzero', modeLoss_zero] at hle
      rw [hsame] at hlow
      linarith

example := unit_flow_settles (AddEquiv.refl (ZMod 97)) (decay := 1) zero_le_one
  (by rw [ZMod.card]; norm_num) (law := volume) Measure.AbsolutelyContinuous.rfl

/-- **From almost every start the gradient flow on the plain labels finds one character.** The unit
in the end is a best single unit (`unit_isMinOn_iff`). -/
theorem flow_finds_character (turn : G ≃+ G) {law : Measure (RoleWeights G)}
    (density : law ≪ volume) :
    ∀ᵐ start ∂law, ∀ curve, curve 0 = start → IsTrainingFlow (unitLoss turn 0) curve →
      ∃ character limit scale, Tendsto curve atTop (𝓝 limit) ∧
        CarriesCharacter turn 0 limit character 1 scale := by
  filter_upwards [unit_flow_settles turn le_rfl (by simp) density] with start hstart curve hcurve
    hsolves
  obtain ⟨limit, hlimit, hcases, hnonzero⟩ := hstart curve hcurve hsolves
  obtain ⟨character, strength, scale, carries⟩ := hcases.resolve_left (hnonzero (Or.inl rfl))
  exact ⟨character, limit, scale, hlimit, carries.strength_eq_one ▸ carries⟩

example := flow_finds_character (AddEquiv.refl (ZMod 97)) (law := volume)
  Measure.AbsolutelyContinuous.rfl

end Transformer.TwoBases.SelfFound
