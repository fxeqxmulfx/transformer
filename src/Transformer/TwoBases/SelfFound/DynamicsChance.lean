module

public import Transformer.TwoBases.SelfFound.DynamicsLaw

/-!
# Every character is found with the same probability

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for gradient descent on one unit with the plain labels and without weight decay.

`every_character_equally_likely`: let the law of the start not change when every weight is turned by
a phase of its own, and let it have a density, a bounded support and a gap (see below). Then, for
every small rate, gradient descent finds each character with probability `1 / |G|`. Turning a start
by a character `ω` turns the whole run, and the character found moves from `χ` to `χ ω`
(`preimage_startsThatFind`). So all characters have the same chance, and by
`training_finds_character` the chances add up to `1`.

What is assumed: the law has a density, lives in a ball, and keeps the squared sizes of the first
two functions at least `gap` apart. `exists_isotropic_law` gives such a law. **Independent Gaussian
weights are not covered.** They see no phases (`map_turnPhases_stdGaussian`), but they lie in no
ball and have no gap, and the largest rate given by `training_finds_character` depends on both. For
them `almost_every_start_finds_character` still gives one character from almost every start, without
the chances of the characters.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Filter MeasureTheory
open scoped Topology ComplexConjugate ENNReal
open Transformer.Landscape.SaddleAvoidance

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- The starts from which gradient descent without decay ends in a unit that carries the
character. -/
def startsThatFind (turn : G ≃+ G) (rate : ℝ) (character : AddChar G ℂ) : Set (RoleWeights G) :=
  {start | ∃ limit scale, CarriesCharacter turn 0 limit character 1 scale ∧
    Tendsto (fun step => (gradientStep (unitLoss turn 0) rate)^[step] start) atTop (𝓝 limit)}

/-- Turning a start by a character turns the character that is found. -/
lemma turnPhases_mem_startsThatFind (turn : G ≃+ G) (rate : ℝ) {character : AddChar G ℂ}
    (other : AddChar G ℂ) {start : RoleWeights G}
    (finds : start ∈ startsThatFind turn rate character) :
    turnPhases (characterPhase turn other) (norm_characterPhase turn other) start ∈
      startsThatFind turn rate (character + other) := by
  obtain ⟨limit, scale, carries, hlimit⟩ := finds
  refine ⟨_, scale, carries.turned other, ?_⟩
  have hrun := iterate_gradientStep_rotation
    (((analyticOnNhd_unitLoss turn 0).contDiff (n := 1)).differentiable one_ne_zero)
    (unitLoss_characterPhase turn 0 other) rate
  refine (((turnPhases (characterPhase turn other)
    (norm_characterPhase turn other)).continuous.tendsto limit).comp hlimit).congr fun step => ?_
  exact hrun step start

/-- The starts that find one character are the starts that find another, turned. -/
lemma preimage_startsThatFind (turn : G ≃+ G) (rate : ℝ) (character other : AddChar G ℂ) :
    turnPhases (characterPhase turn other) (norm_characterPhase turn other) ⁻¹'
      startsThatFind turn rate (character + other) = startsThatFind turn rate character := by
  ext start
  refine ⟨fun h => ?_, turnPhases_mem_startsThatFind turn rate other⟩
  have h1 := turnPhases_mem_startsThatFind turn rate (-other) h
  rw [add_neg_cancel_right] at h1
  convert h1 using 1
  ext place
  rw [turnPhases_apply, turnPhases_apply]
  show _ = (-other) (roleTurn turn place.1 place.2) * (other (roleTurn turn place.1 place.2) * _)
  rw [AddChar.neg_apply, ← mul_assoc, ← AddChar.map_add_eq_mul, neg_add_cancel,
    AddChar.map_zero_eq_one, one_mul]

/-- A law that does not see phases gives every character the same chance. -/
lemma law_startsThatFind_eq (turn : G ≃+ G) (rate : ℝ) {law : Measure (RoleWeights G)}
    (isotropic : ∀ (phase : Fin 3 × G → ℂ) (unit : ∀ place, ‖phase place‖ = 1),
      law.map (turnPhases phase unit) = law) (first second : AddChar G ℂ) :
    law (startsThatFind turn rate first) = law (startsThatFind turn rate second) := by
  have h := preimage_startsThatFind turn rate first (second - first)
  rw [add_sub_cancel] at h
  rw [← h]
  set rotation := turnPhases (characterPhase turn (second - first))
    (norm_characterPhase turn (second - first))
  have hmap := (rotation.toHomeomorph.toMeasurableEquiv).map_apply (μ := law)
    (startsThatFind turn rate second)
  have hsame : law.map rotation = law :=
    isotropic _ (norm_characterPhase turn (second - first))
  calc law (rotation ⁻¹' startsThatFind turn rate second) =
      law.map rotation (startsThatFind turn rate second) := hmap.symm
    _ = _ := by rw [hsame]

/-- The starts that find a character form a measurable set, up to a null set: among the starts that
find some character, they are those at which the amount of this one does not go to zero. -/
lemma nullMeasurableSet_startsThatFind (turn : G ≃+ G) (rate : ℝ) {law : Measure (RoleWeights G)}
    (finds : ∀ᵐ start ∂law, ∃ character, start ∈ startsThatFind turn rate character)
    (character : AddChar G ℂ) :
    NullMeasurableSet (startsThatFind turn rate character) law := by
  have hstep : Continuous (gradientStep (unitLoss turn 0) rate) :=
    (contDiff_gradientStep (analyticOnNhd_unitLoss turn 0).contDiff rate).continuous
  have hread : Continuous fun weights : RoleWeights G => ‖amounts turn weights (0, character)‖ :=
    ((PiLp.continuous_apply 2 (fun _ => ℂ) (0, character)).comp
      (amountsEquiv turn).continuous).norm
  have hmeasurable : MeasurableSet {start : RoleWeights G | Tendsto (fun step =>
      ‖amounts turn ((gradientStep (unitLoss turn 0) rate)^[step] start) (0, character)‖)
        atTop (𝓝 0)} :=
    measurableSet_tendsto (𝓝 0) fun step => (hread.comp (hstep.iterate step)).measurable
  refine hmeasurable.compl.nullMeasurableSet.congr ?_
  filter_upwards [finds] with start hstart
  obtain ⟨found, limit, scale, carries, hlimit⟩ := hstart
  have hvalue := (hread.tendsto limit).comp hlimit
  have hsettled := (settledOn_amounts_iff turn 0 limit found 1).2 ⟨scale, carries⟩
  refine ⟨fun hnot => ?_, fun hfinds hzero => ?_⟩
  · have hsame : character = found := by
      by_contra hne
      refine hnot ?_
      show Tendsto _ _ _
      have h0 : ‖amounts turn limit (0, character)‖ = 0 := by
        rw [hsettled.elsewhere 0 character hne, norm_zero]
      rwa [h0] at hvalue
    subst hsame
    exact ⟨limit, scale, carries, hlimit⟩
  · obtain ⟨limit', scale', carries', hlimit'⟩ := hfinds
    obtain rfl := tendsto_nhds_unique hlimit hlimit'
    obtain rfl := carries.unique carries'
    have h0 := tendsto_nhds_unique hvalue hzero
    have hproduct := hsettled.product
    rw [modeProduct, norm_eq_zero.1 h0, zero_mul, zero_mul, one_mul] at hproduct
    exact (sqrt_card_pos (G := G)).ne (by exact_mod_cast hproduct)

/-- **Every character is found with the same probability**, `1 / |G|`, by gradient descent on the
plain labels with a small rate, from a law of the start that sees no phases, lives in a ball and
keeps the first two sizes apart. -/
theorem every_character_equally_likely (turn : G ≃+ G) (radius : ℝ) {gap : ℝ} (gap_pos : 0 < gap)
    {law : Measure (RoleWeights G)} [IsProbabilityMeasure law] (density : law ≪ volume)
    (bounded : ∀ᵐ start ∂law, ‖start‖ ≤ radius)
    (uneven : ∀ᵐ start ∂law, gap ≤ |roleSquare start 0 - roleSquare start 1|)
    (isotropic : ∀ (phase : Fin 3 × G → ℂ) (unit : ∀ place, ‖phase place‖ = 1),
      law.map (turnPhases phase unit) = law) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∀ character : AddChar G ℂ,
      law (startsThatFind turn rate character) = 1 / Fintype.card G := by
  obtain ⟨largest, hlargest, h⟩ := training_finds_character turn radius gap_pos density
  refine ⟨largest, hlargest, fun rate hrate hsmall character => ?_⟩
  have hfinds : ∀ᵐ start ∂law, ∃ character, start ∈ startsThatFind turn rate character := by
    filter_upwards [h rate hrate hsmall, bounded, uneven] with start hstart hball hgap
    obtain ⟨character, limit, scale, carries, hlimit⟩ := hstart hball hgap
    exact ⟨character, limit, scale, carries, hlimit⟩
  have hdisjoint : Pairwise (Function.onFun (AEDisjoint law) (startsThatFind turn rate)) :=
    fun first second hne => (Set.disjoint_left.2 fun start hfirst hsecond => by
      obtain ⟨limit, scale, carries, hlimit⟩ := hfirst
      obtain ⟨limit', scale', carries', hlimit'⟩ := hsecond
      obtain rfl := tendsto_nhds_unique hlimit hlimit'
      exact hne (carries.unique carries')).aedisjoint
  have hwhole : law (⋃ character, startsThatFind turn rate character) = 1 := by
    rw [← measure_univ (μ := law)]
    refine measure_congr ?_
    filter_upwards [hfinds] with start hstart
    exact ⟨fun _ => trivial, fun _ => Set.mem_iUnion.2 hstart⟩
  rw [measure_iUnion₀ hdisjoint (nullMeasurableSet_startsThatFind turn rate hfinds), tsum_fintype,
    Finset.sum_congr rfl fun other _ => law_startsThatFind_eq turn rate isotropic other character,
    Finset.sum_const, Finset.card_univ, AddChar.card_eq, nsmul_eq_mul] at hwhole
  rw [ENNReal.eq_div_iff (by simp) (ENNReal.natCast_ne_top _), hwhole]

/-- Each of the 97 waves is found with probability `1 / 97`. -/
example : ∃ (law : Measure (RoleWeights (ZMod 97))) (rate : ℝ), 0 < rate ∧
    ∀ character, law (startsThatFind (AddEquiv.refl (ZMod 97)) rate character) = 1 / 97 := by
  obtain ⟨law, hprobability, hdensity, hbounded, huneven, hisotropic⟩ :=
    exists_isotropic_law (index := ZMod 97)
  obtain ⟨largest, hlargest, h⟩ := every_character_equally_likely (AddEquiv.refl (ZMod 97)) 1
    (by norm_num) hdensity hbounded huneven hisotropic
  refine ⟨law, largest / 2, by positivity, fun character => ?_⟩
  rw [h (largest / 2) (by positivity) (by linarith) character, ZMod.card]
  norm_num

end Transformer.TwoBases.SelfFound
