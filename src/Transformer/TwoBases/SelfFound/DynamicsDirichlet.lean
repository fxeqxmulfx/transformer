module

public import Transformer.TwoBases.Gauss
public import Transformer.TwoBases.SelfFound.DynamicsUnitFlow

/-!
# A unit trained on the quotients modulo 97 finds a Dirichlet character

Source: Field Notes, *Capri-Milli computes a / b + c in two bases*
(`experiments/rotate90_analytic/blog/src/two-bases.ts`), and the question whether a network finds
the two bases by itself. Here the first operation, the quotient, for one product unit on the plain
labels: `1` at `numerator / denominator` modulo 97 and `0` elsewhere (`quotientLoss`). These labels
are given to the unit; see below.

`quotient_unit_finds_dirichlet`: from almost every start the training ends in a unit that multiplies
a Dirichlet character of the numerator by its conjugate at the denominator, and writes the conjugate
at the answer (`CarriesDirichletCharacter`). This holds for gradient descent with the rate
`1 / (n + 1)` for every large `n`, how large depends on the start, and for the gradient flow. The
characters appear in this conclusion only. The landscape, the race and the chances are written in
Dirichlet characters in `DynamicsDirichletLandscape` and `DynamicsDirichletRace`.

What is built in, chosen by hand:

* **The unit is given the labels of the quotient.** The task `a / b + c` is split into two
  operations, and each has labels of its own. A network that learns `a / b + c` sees only the final
  answer. The labels of `a / b` are the answers of its questions with `c = 0`, but nothing tells it
  to learn these first. So the theorem says what training finds when it is asked for the quotient.
  It does not say that a first layer finds a Dirichlet character when it is trained through a second
  one. That training is not treated here.
* Numerators and answers run over the nonzero remainders. The numerator `0`, whose answer is `0`, is
  not treated here either.
* One unit alone with complex weights, a product of the two inputs, the squared error on the whole
  table, and full gradients, as in `DynamicsUnit`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Filter MeasureTheory
open scoped Topology ComplexConjugate
open Transformer.Landscape.SaddleAvoidance

local instance factNinetySevenQuotient : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- The nonzero remainders modulo 97, with their product written as a sum so that the theorems on
commutative groups apply. -/
abbrev Remainders : Type := Additive (ZMod 97)ˣ

/-- **The training loss of one unit on the quotients of nonzero remainders**: half the squared error
on the plain labels, for all numerators, denominators and candidate answers, plus weight decay. -/
noncomputable def quotientLoss (decay : ℝ) (weights : RoleWeights Remainders) : ℝ :=
  1 / 2 * ∑ numerator : (ZMod 97)ˣ, ∑ denominator : (ZMod 97)ˣ, ∑ answer : (ZMod 97)ˣ,
      ‖weights (0, Additive.ofMul numerator) * weights (1, Additive.ofMul denominator) *
          weights (2, Additive.ofMul answer) -
        if answer = numerator / denominator then 1 else 0‖ ^ 2 +
    decay / 2 * ‖weights‖ ^ 2

/-- A quotient is a sum with the second term turned back, so this is the loss of `DynamicsUnit`. -/
lemma quotientLoss_eq (decay : ℝ) :
    quotientLoss decay = unitLoss (AddEquiv.neg Remainders) decay := by
  funext weights
  simp only [quotientLoss, unitLoss, unitScores, Finset.univ_unique, Finset.sum_singleton]
  have hsum : ∀ value : Remainders → ℝ, ∑ place : Remainders, value place =
      ∑ place : (ZMod 97)ˣ, value (Additive.ofMul place) := fun value =>
    ((Additive.ofMul : (ZMod 97)ˣ ≃ Remainders).sum_comp value).symm
  simp only [hsum]
  have hanswer : ∀ numerator denominator answer : (ZMod 97)ˣ,
      (Additive.ofMul answer = Additive.ofMul numerator +
        AddEquiv.neg Remainders (Additive.ofMul denominator)) =
      (answer = numerator / denominator) :=
    fun numerator denominator answer => by
      rw [AddEquiv.neg_apply, ← ofMul_inv, ← ofMul_mul, ← div_eq_mul_inv,
        Additive.ofMul.injective.eq_iff]
  simp only [hanswer]

/-- A unit that multiplies a Dirichlet character of the numerator by the same character of the
denominator turned back, and writes the character turned back at the answer. -/
def CarriesDirichletCharacter (weights : RoleWeights Remainders)
    (character : MulChar (ZMod 97) ℂ) : Prop :=
  ∃ left right out : ℂ, left * right * out = 1 / 96 ∧
    (∀ numerator : (ZMod 97)ˣ,
      weights (0, Additive.ofMul numerator) = left * character numerator) ∧
    (∀ denominator : (ZMod 97)ˣ,
      weights (1, Additive.ofMul denominator) = right * conj (character denominator)) ∧
    ∀ answer : (ZMod 97)ˣ, weights (2, Additive.ofMul answer) = out * conj (character answer)

/-- Every character of the nonzero remainders is a Dirichlet character. -/
lemma exists_eq_mulChar (character : AddChar Remainders ℂ) :
    ∃ dirichlet : MulChar (ZMod 97) ℂ, ∀ place : (ZMod 97)ˣ,
      character (Additive.ofMul place) = dirichlet place := by
  set multiplicative : (ZMod 97)ˣ →* ℂ :=
    { toFun := fun place => character (Additive.ofMul place)
      map_one' := by rw [ofMul_one, AddChar.map_zero_eq_one]
      map_mul' := fun first second => by rw [ofMul_mul, AddChar.map_add_eq_mul] } with hdef
  refine ⟨MulChar.ofUnitHom multiplicative.toHomUnits, fun place => ?_⟩
  rw [MulChar.ofUnitHom_coe]
  rfl

/-- On the nonzero remainders a unit that carries a character carries a Dirichlet character. -/
lemma CarriesCharacter.carriesDirichletCharacter {weights : RoleWeights Remainders}
    {character : AddChar Remainders ℂ} {scale : Fin 3 → ℂ}
    (carries : CarriesCharacter (AddEquiv.neg Remainders) 0 weights character 1 scale) :
    ∃ dirichlet, CarriesDirichletCharacter weights dirichlet := by
  obtain ⟨dirichlet, h⟩ := exists_eq_mulChar character
  refine ⟨dirichlet, scale 0, scale 1, scale 2, ?_, fun numerator => ?_, fun denominator => ?_,
    fun answer => ?_⟩
  · have hcard : Fintype.card Remainders = 96 := by
      rw [Fintype.card_additive, ZMod.card_units]
    rw [carries.product, hcard]
    norm_num
  · rw [carries.first, h]
  · rw [carries.second, AddEquiv.neg_apply, AddChar.map_neg_eq_conj, h]
  · rw [carries.answer, h]

/-- **A unit trained on the plain labels of the quotients modulo 97 finds a Dirichlet character**,
from almost every start, by gradient descent with a small rate and by the gradient flow. The labels
of the quotient are given to the unit. -/
theorem quotient_unit_finds_dirichlet {law : Measure (RoleWeights Remainders)}
    (density : law ≪ volume) :
    ∀ᵐ start ∂law,
      (∀ᶠ count : ℕ in atTop, ∃ character limit, CarriesDirichletCharacter limit character ∧
        Tendsto (fun step => (gradientStep (quotientLoss 0) (1 / ((count : ℝ) + 1)))^[step] start)
          atTop (𝓝 limit)) ∧
      ∀ curve, curve 0 = start → IsTrainingFlow (quotientLoss 0) curve →
        ∃ character limit, CarriesDirichletCharacter limit character ∧
          Tendsto curve atTop (𝓝 limit) := by
  rw [quotientLoss_eq]
  filter_upwards [almost_every_start_finds_character (AddEquiv.neg Remainders) density,
    flow_finds_character (AddEquiv.neg Remainders) density] with start hdescent hflow
  refine ⟨hdescent.mono fun count h => ?_, fun curve hcurve hsolves => ?_⟩
  · obtain ⟨character, limit, scale, carries, hlimit⟩ := h
    obtain ⟨dirichlet, h⟩ := carries.carriesDirichletCharacter
    exact ⟨dirichlet, limit, h, hlimit⟩
  · obtain ⟨character, limit, scale, hlimit, carries⟩ := hflow curve hcurve hsolves
    obtain ⟨dirichlet, h⟩ := carries.carriesDirichletCharacter
    exact ⟨dirichlet, limit, h, hlimit⟩

example := quotient_unit_finds_dirichlet (law := volume) Measure.AbsolutelyContinuous.rfl

end Transformer.TwoBases.SelfFound
