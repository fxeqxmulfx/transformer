module

public import Transformer.TwoBases.Gauss
public import Transformer.TwoBases.SelfFound.DynamicsUnitFlow

/-!
# A unit trained on the sums modulo 97 finds an additive wave

Source: Field Notes, *Capri-Milli computes a / b + c in two bases*
(`experiments/rotate90_analytic/blog/src/two-bases.ts`), and the question whether a network finds
the two bases by itself. Here the second operation, the sum, for one product unit on the plain
labels: `1` at `first + second` modulo 97 and `0` elsewhere.

`sum_unit_finds_wave`: from almost every start the training ends in a unit that multiplies an
additive wave `addWave m` of the first input by the same wave of the second, and writes the
conjugate wave at the answer (`CarriesAdditiveWave`). This holds for gradient descent with the rate
`1 / (n + 1)` for every large `n`, how large depends on the start, and for the gradient flow. The
waves appear in this conclusion only: `unitLoss` and the law of the start do not name them. Which
wave is found depends on the start (`DynamicsChance`), and `m = 0`, the constant, is one of the 97.
The landscape, the race and the chances are written in waves in `DynamicsWaveLandscape` and
`DynamicsWaveRace`.

What is built in, chosen by hand:

* **The unit is given both summands.** The task `a / b + c` is split into two operations, and this
  unit reads the first summand directly. In a network that learns `a / b + c` the first summand is
  the quotient `a / b`. It is no input of the task: the second layer has to read it from what the
  first layer writes. Training the two layers together is not treated here.
* One unit alone with complex weights, a product of the two inputs, the squared error on the whole
  table, and full gradients, as in `DynamicsUnit`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Filter MeasureTheory
open scoped Topology ComplexConjugate
open Transformer.Landscape.SaddleAvoidance

local instance factNinetySevenWave : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- Every additive character modulo 97 is a wave. -/
lemma exists_eq_addWave (character : AddChar (ZMod 97) ℂ) :
    ∃ frequency : ZMod 97, character = addWave frequency := by
  have hinjective : Function.Injective (addWave : ZMod 97 → AddChar (ZMod 97) ℂ) :=
    AddChar.to_mulShift_inj_of_isPrimitive (ZMod.isPrimitive_stdAddChar 97)
  have hbijective := (Fintype.bijective_iff_injective_and_card _).2
    ⟨hinjective, (AddChar.card_eq (α := ZMod 97)).symm⟩
  obtain ⟨frequency, h⟩ := hbijective.surjective character
  exact ⟨frequency, h.symm⟩

/-- A unit that multiplies a wave of the first input by the same wave of the second and writes the
wave turned back at the answer. -/
def CarriesAdditiveWave (weights : RoleWeights (ZMod 97)) (frequency : ZMod 97) : Prop :=
  ∃ left right out : ℂ, left * right * out = 1 / 97 ∧
    (∀ first, weights (0, first) = left * addWave frequency first) ∧
    (∀ second, weights (1, second) = right * addWave frequency second) ∧
    ∀ answer, weights (2, answer) = out * conj (addWave frequency answer)

/-- Modulo 97 a unit that carries a character carries an additive wave. -/
lemma CarriesCharacter.carriesAdditiveWave {weights : RoleWeights (ZMod 97)}
    {character : AddChar (ZMod 97) ℂ} {scale : Fin 3 → ℂ}
    (carries : CarriesCharacter (AddEquiv.refl (ZMod 97)) 0 weights character 1 scale) :
    ∃ frequency, CarriesAdditiveWave weights frequency := by
  obtain ⟨frequency, rfl⟩ := exists_eq_addWave character
  refine ⟨frequency, scale 0, scale 1, scale 2, ?_, carries.first, carries.second, carries.answer⟩
  rw [carries.product, ZMod.card]
  norm_num

/-- **A unit trained on the plain labels of the sums modulo 97 finds an additive wave**, from almost
every start, by gradient descent with a small rate and by the gradient flow. The unit reads both
summands directly. In `a / b + c` the first one is no input. -/
theorem sum_unit_finds_wave {law : Measure (RoleWeights (ZMod 97))} (density : law ≪ volume) :
    ∀ᵐ start ∂law,
      (∀ᶠ count : ℕ in atTop, ∃ frequency limit, CarriesAdditiveWave limit frequency ∧
        Tendsto (fun step => (gradientStep (unitLoss (AddEquiv.refl (ZMod 97)) 0)
          (1 / ((count : ℝ) + 1)))^[step] start) atTop (𝓝 limit)) ∧
      ∀ curve, curve 0 = start → IsTrainingFlow (unitLoss (AddEquiv.refl (ZMod 97)) 0) curve →
        ∃ frequency limit, CarriesAdditiveWave limit frequency ∧ Tendsto curve atTop (𝓝 limit) := by
  filter_upwards [almost_every_start_finds_character (AddEquiv.refl (ZMod 97)) density,
    flow_finds_character (AddEquiv.refl (ZMod 97)) density] with start hdescent hflow
  refine ⟨hdescent.mono fun count h => ?_, fun curve hcurve hsolves => ?_⟩
  · obtain ⟨character, limit, scale, carries, hlimit⟩ := h
    obtain ⟨frequency, h⟩ := carries.carriesAdditiveWave
    exact ⟨frequency, limit, h, hlimit⟩
  · obtain ⟨character, limit, scale, hlimit, carries⟩ := hflow curve hcurve hsolves
    obtain ⟨frequency, h⟩ := carries.carriesAdditiveWave
    exact ⟨frequency, limit, h, hlimit⟩

example := sum_unit_finds_wave (law := volume) Measure.AbsolutelyContinuous.rfl

end Transformer.TwoBases.SelfFound
