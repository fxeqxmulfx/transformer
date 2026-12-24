module

public import Transformer.TwoBases.SelfFound.DynamicsChance
public import Transformer.TwoBases.SelfFound.DynamicsUnitRace
public import Transformer.TwoBases.SelfFound.DynamicsWaveLandscape

/-!
# The race and the chances of the waves on the sums modulo 97

Source: Field Notes, *Capri-Milli computes a / b + c in two bases*
(`experiments/rotate90_analytic/blog/src/two-bases.ts`), and the question whether a network finds
the two bases by itself. This file says in waves what `DynamicsUnitRace` and `DynamicsChance` prove
for the characters of any finite commutative group.

* `amounts_addWave`: the amount of a wave in the function of the first summand.
* `sum_unit_race`: from an even start the gap between two waves, read in `1 / amount`, grows by an
  exponential.
* `sum_unit_race_winner`: without decay the wave with the largest first amount wins.
* `sum_unit_waves_equally_likely`: each of the 97 waves has the chance `1 / 97`.

What is assumed. The race starts from an even start, which is a hypothesis on the amounts of the
waves and has measure zero. The chances need a law of the start that sees no phases, lives in a ball
and keeps the first two sizes apart; independent Gaussian weights are not covered. What is built in
is listed in `DynamicsWave`: both summands are given to one unit, which has labels of its own.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Filter MeasureTheory
open scoped Topology ComplexConjugate
open Transformer.Landscape.SaddleAvoidance

/-- The amount of a wave in the function of the first summand. -/
lemma amounts_addWave (weights : RoleWeights (ZMod 97)) (frequency : ZMod 97) :
    amounts (AddEquiv.refl (ZMod 97)) weights (0, addWave frequency) =
      (√97 : ℂ)⁻¹ * ∑ first, conj (addWave frequency first) * weights (0, first) := by
  have h : ((√(Fintype.card (ZMod 97) : ℝ) : ℝ) : ℂ) = ((√97 : ℝ) : ℂ) := by
    rw [ZMod.card]
    norm_num
  show ((√(Fintype.card (ZMod 97) : ℝ) : ℝ) : ℂ)⁻¹ * _ = _
  rw [h]
  rfl

/-- Two waves of different frequency are different. -/
lemma addWave_ne {leader other : ZMod 97} (different : other ≠ leader) :
    addWave other ≠ addWave leader := fun h => different (waveEquiv.injective h)

/-- **The race between two waves**: from an even start the gap between their amounts, read in
`1 / amount`, grows by the exponential of the common rate summed over time. -/
theorem sum_unit_race {decay : ℝ} (decay_nonneg : 0 ≤ decay) {curve : ℝ → RoleWeights (ZMod 97)}
    (start : EvenStart (amounts (AddEquiv.refl (ZMod 97)) (curve 0)))
    (solves : IsTrainingFlow (unitLoss (AddEquiv.refl (ZMod 97)) decay) curve)
    {leader other : ZMod 97}
    (first : 0 < ‖amounts (AddEquiv.refl (ZMod 97)) (curve 0) (0, addWave leader)‖)
    (second : 0 < ‖amounts (AddEquiv.refl (ZMod 97)) (curve 0) (0, addWave other)‖)
    {time : ℝ} (time_nonneg : 0 ≤ time) :
    1 / ‖amounts (AddEquiv.refl (ZMod 97)) (curve time) (0, addWave other)‖ -
        1 / ‖amounts (AddEquiv.refl (ZMod 97)) (curve time) (0, addWave leader)‖ =
      (1 / ‖amounts (AddEquiv.refl (ZMod 97)) (curve 0) (0, addWave other)‖ -
          1 / ‖amounts (AddEquiv.refl (ZMod 97)) (curve 0) (0, addWave leader)‖) *
        Real.exp (∫ moment in (0 : ℝ)..time,
          roleRate decay (amounts (AddEquiv.refl (ZMod 97)) (curve moment)) 0) :=
  unit_race _ decay_nonneg start solves first second time_nonneg

/-- From the start with amount `1` of the wave of frequency `52` and `1 / 2` of every other, the gap
between this wave and that of frequency `68` starts at `1` and grows. -/
example : ∃ curve : ℝ → RoleWeights (ZMod 97),
    1 / ‖amounts (AddEquiv.refl (ZMod 97)) (curve 1) (0, addWave 68)‖ -
        1 / ‖amounts (AddEquiv.refl (ZMod 97)) (curve 1) (0, addWave 52)‖ =
      (2 - 1) * Real.exp (∫ moment in (0 : ℝ)..1,
        roleRate 0 (amounts (AddEquiv.refl (ZMod 97)) (curve moment)) 0) := by
  obtain ⟨curve, hsolves, heven, hleader, hothers⟩ :=
    exists_even_flow (AddEquiv.refl (ZMod 97)) (addWave 52)
  have hother := hothers (addWave 68) (addWave_ne (by decide))
  refine ⟨curve, (sum_unit_race le_rfl heven hsolves (by rw [hleader]; norm_num)
    (by rw [hother]; norm_num) zero_le_one).trans ?_⟩
  rw [hleader, hother]
  norm_num

/-- **The wave with the largest first amount wins**: from an even start without weight decay the
gradient flow on the sums modulo 97 ends in a unit that carries it. -/
theorem sum_unit_race_winner {curve : ℝ → RoleWeights (ZMod 97)}
    (start : EvenStart (amounts (AddEquiv.refl (ZMod 97)) (curve 0)))
    (solves : IsTrainingFlow (unitLoss (AddEquiv.refl (ZMod 97)) 0) curve) {leader : ZMod 97}
    (alive : 0 < ‖amounts (AddEquiv.refl (ZMod 97)) (curve 0) (0, addWave leader)‖)
    (ahead : ∀ other ≠ leader,
      ‖amounts (AddEquiv.refl (ZMod 97)) (curve 0) (0, addWave other)‖ <
        ‖amounts (AddEquiv.refl (ZMod 97)) (curve 0) (0, addWave leader)‖) :
    ∃ limit, Tendsto curve atTop (𝓝 limit) ∧ CarriesAdditiveWave limit leader := by
  obtain ⟨limit, scale, hlimit, carries⟩ := unit_race_winner _ start solves alive
    (waveEquiv.surjective.forall.2 fun other different =>
      ahead other fun h => different (congrArg waveEquiv h))
  exact ⟨limit, hlimit, (carriesAdditiveWave_iff limit leader).2 ⟨scale, carries⟩⟩

example : ∃ curve limit, IsTrainingFlow (unitLoss (AddEquiv.refl (ZMod 97)) 0) curve ∧
    Tendsto curve atTop (𝓝 limit) ∧ CarriesAdditiveWave limit 52 := by
  obtain ⟨curve, hsolves, heven, hleader, hothers⟩ :=
    exists_even_flow (AddEquiv.refl (ZMod 97)) (addWave 52)
  obtain ⟨limit, h⟩ := sum_unit_race_winner heven hsolves (by rw [hleader]; norm_num)
    fun other different => by rw [hleader, hothers _ (addWave_ne different)]; norm_num
  exact ⟨curve, limit, hsolves, h⟩

/-- **Each of the 97 waves is found with probability `1 / 97`** by gradient descent with a small
rate on the sums, from a law of the start that sees no phases, lives in a ball and keeps the first
two sizes apart. -/
theorem sum_unit_waves_equally_likely (radius : ℝ) {gap : ℝ} (gap_pos : 0 < gap)
    {law : Measure (RoleWeights (ZMod 97))} [IsProbabilityMeasure law] (density : law ≪ volume)
    (bounded : ∀ᵐ start ∂law, ‖start‖ ≤ radius)
    (uneven : ∀ᵐ start ∂law, gap ≤ |roleSquare start 0 - roleSquare start 1|)
    (isotropic : ∀ (phase : Fin 3 × ZMod 97 → ℂ) (unit : ∀ place, ‖phase place‖ = 1),
      law.map (turnPhases phase unit) = law) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∀ frequency : ZMod 97,
      law {start | ∃ limit, CarriesAdditiveWave limit frequency ∧ Tendsto
        (fun step => (gradientStep (unitLoss (AddEquiv.refl (ZMod 97)) 0) rate)^[step] start)
        atTop (𝓝 limit)} = 1 / 97 := by
  obtain ⟨largest, hlargest, h⟩ := every_character_equally_likely (AddEquiv.refl (ZMod 97)) radius
    gap_pos density bounded uneven isotropic
  refine ⟨largest, hlargest, fun rate hrate hsmall frequency => ?_⟩
  have hchance := h rate hrate hsmall (addWave frequency)
  rw [ZMod.card] at hchance
  simpa only [startsThatFind, carriesAdditiveWave_iff, exists_and_right, Nat.cast_ofNat] using
    hchance

example : ∃ (law : Measure (RoleWeights (ZMod 97))) (rate : ℝ), 0 < rate ∧
    ∀ frequency, law {start | ∃ limit, CarriesAdditiveWave limit frequency ∧
      Tendsto (fun step => (gradientStep (unitLoss (AddEquiv.refl (ZMod 97)) 0) rate)^[step] start)
        atTop (𝓝 limit)} = 1 / 97 := by
  obtain ⟨law, hprobability, hdensity, hbounded, huneven, hisotropic⟩ :=
    exists_isotropic_law (index := ZMod 97)
  obtain ⟨largest, hlargest, h⟩ := sum_unit_waves_equally_likely 1 (by norm_num) hdensity hbounded
    huneven hisotropic
  exact ⟨law, largest / 2, by positivity, h _ (by positivity) (by linarith)⟩

end Transformer.TwoBases.SelfFound
