module

public import Transformer.TwoBases.SelfFound.DynamicsDirichlet
public import Transformer.TwoBases.SelfFound.DynamicsUnitSpread

/-!
# The landscape of one unit on the quotients modulo 97, in Dirichlet characters

Source: Field Notes, *Capri-Milli computes a / b + c in two bases*
(`experiments/rotate90_analytic/blog/src/two-bases.ts`), and the question whether a network finds
the two bases by itself. `DynamicsDirichlet` shows that training ends in a Dirichlet character. This
file says in Dirichlet characters what `DynamicsUnitCritical` and `DynamicsUnitSpread` prove for the
characters of any finite commutative group.

* `dirichletEquiv`: a Dirichlet character modulo 97, read on the nonzero remainders, is a character
  of their group, and every character of the group is one of them.
* `quotient_unit_critical_cases`, `quotient_unit_critical_spread`: a critical unit is empty, carries
  one Dirichlet character, or is a strict saddle. If it writes something, it spreads evenly over a
  set of them.
* `quotient_unit_isLocalMin_iff`, `quotient_unit_isMinOn_iff`: the minima carry one Dirichlet
  character, and with weight decay the empty unit is one more.

What is built in is listed in `DynamicsDirichlet`: the labels of the quotient are given to the unit,
and the numerators and answers are not zero.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open scoped ComplexConjugate
open Transformer.Landscape.SaddleAvoidance

local instance factNinetySevenDirichlet : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- A Dirichlet character modulo 97, read on the nonzero remainders. -/
noncomputable def dirichletCharacter (character : MulChar (ZMod 97) ℂ) : AddChar Remainders ℂ where
  toFun place := character ((Additive.toMul place : (ZMod 97)ˣ) : ZMod 97)
  map_zero_eq_one' := by simp
  map_add_eq_mul' first second := by simp

/-- The characters of the group of nonzero remainders, named by the Dirichlet characters. -/
noncomputable def dirichletEquiv : MulChar (ZMod 97) ℂ ≃ AddChar Remainders ℂ :=
  Equiv.ofBijective dirichletCharacter
    ⟨fun _ _ h => MulChar.ext fun place => DFunLike.congr_fun h (Additive.ofMul place),
      fun character => (exists_eq_mulChar character).imp fun _ h =>
        DFunLike.ext _ _ fun place => (h (Additive.toMul place)).symm⟩

/-- The size of the group of nonzero remainders. -/
lemma card_remainders : Fintype.card Remainders = 96 := by
  rw [Fintype.card_additive, ZMod.card_units]

/-- A unit carries a Dirichlet character exactly when it carries it as a character of the group with
strength `1`. -/
lemma carriesDirichletCharacter_iff (weights : RoleWeights Remainders)
    (character : MulChar (ZMod 97) ℂ) :
    CarriesDirichletCharacter weights character ↔ ∃ scale,
      CarriesCharacter (AddEquiv.neg Remainders) 0 weights (dirichletCharacter character) 1
        scale := by
  constructor
  · rintro ⟨left, right, out, hproduct, hnumerator, hdenominator, hanswer⟩
    refine ⟨![left, right, out], fun place => hnumerator (Additive.toMul place), fun place => ?_,
      fun place => hanswer (Additive.toMul place), ?_, by norm_num, by simp⟩
    · rw [AddEquiv.neg_apply, AddChar.map_neg_eq_conj]
      exact hdenominator (Additive.toMul place)
    · show left * right * out = ((1 : ℝ) : ℂ) / Fintype.card Remainders
      rw [card_remainders, hproduct]
      norm_num
  · rintro ⟨scale, carries⟩
    refine ⟨scale 0, scale 1, scale 2, ?_, fun numerator => carries.first _, fun denominator => ?_,
      fun answer => carries.answer _⟩
    · rw [carries.product, card_remainders]
      norm_num
    · rw [carries.second, AddEquiv.neg_apply, AddChar.map_neg_eq_conj]
      rfl

/-- The unit that carries the trivial character is a critical point of the loss of the quotients. -/
lemma critical_quotient_plain : gradient (quotientLoss 0) (characterUnit (AddEquiv.neg Remainders) 1
    ![1 / Fintype.card Remainders, 1, 1]) = 0 := by
  rw [quotientLoss_eq, gradient, ((carries_plain (AddEquiv.neg Remainders) 1).isLocalMin
    le_rfl).fderiv_eq_zero, map_zero]

/-- **Every critical unit on the quotients modulo 97** is empty, carries one Dirichlet character, or
is a strict saddle. Without decay the strength is `1`, and the unit is that of
`CarriesDirichletCharacter`. -/
theorem quotient_unit_critical_cases {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    (generic : 256 * decay ^ 3 ≠ 27 * 96 ^ 2) {weights : RoleWeights Remainders}
    (critical : gradient (quotientLoss decay) weights = 0) :
    weights = 0 ∨
      (∃ character strength scale, CarriesCharacter (AddEquiv.neg Remainders) decay weights
        (dirichletCharacter character) strength scale) ∨
      IsStrictSaddle (quotientLoss decay) weights := by
  rw [quotientLoss_eq] at critical ⊢
  refine (unit_critical_cases _ decay_nonneg (by rw [card_remainders]; exact_mod_cast generic)
    critical).imp_right (Or.imp_left ?_)
  exact dirichletEquiv.surjective.exists.1

example := quotient_unit_critical_cases le_rfl (by norm_num) critical_quotient_plain

/-- **A critical unit that writes something on the quotients modulo 97** is a sum over a set of
Dirichlet characters, with coefficients of one size in each function and products of one positive
value. With two characters or more it is a strict saddle. -/
theorem quotient_unit_critical_spread {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    {weights : RoleWeights Remainders} (critical : gradient (quotientLoss decay) weights = 0)
    (writes : ∀ role, ∃ element, weights (role, element) ≠ 0) :
    ∃ characters : Finset (MulChar (ZMod 97) ℂ), characters.Nonempty ∧
      ∃ (scale : Fin 3 → MulChar (ZMod 97) ℂ → ℂ) (height : Fin 3 → ℝ) (amount : ℝ), 0 < amount ∧
        (∀ numerator : (ZMod 97)ˣ, weights (0, Additive.ofMul numerator) =
          ∑ character ∈ characters, scale 0 character * character numerator) ∧
        (∀ denominator : (ZMod 97)ˣ, weights (1, Additive.ofMul denominator) =
          ∑ character ∈ characters, scale 1 character * conj (character denominator)) ∧
        (∀ answer : (ZMod 97)ˣ, weights (2, Additive.ofMul answer) =
          ∑ character ∈ characters, scale 2 character * conj (character answer)) ∧
        (∀ role, 0 < height role ∧
          ∀ character ∈ characters, ‖scale role character‖ = height role) ∧
        (∀ character ∈ characters,
          scale 0 character * scale 1 character * scale 2 character = amount) ∧
        (2 ≤ characters.card → IsStrictSaddle (quotientLoss decay) weights) := by
  rw [quotientLoss_eq] at critical ⊢
  obtain ⟨characters, hnonempty, scale, height, amount, hamount, hsum, hrest⟩ :=
    unit_critical_spread_named dirichletEquiv _ decay_nonneg critical writes
  have hturned : ∀ (character : MulChar (ZMod 97) ℂ) (place : (ZMod 97)ˣ),
      dirichletEquiv character (-Additive.ofMul place) = conj (character place) :=
    fun character place => AddChar.map_neg_eq_conj _ _
  refine ⟨characters, hnonempty, scale, height, amount, hamount, fun numerator => hsum 0 _,
    fun denominator => (hsum 1 _).trans (Finset.sum_congr rfl fun character _ =>
      congrArg _ (hturned character denominator)),
    fun answer => (hsum 2 _).trans (Finset.sum_congr rfl fun character _ =>
      congrArg _ (hturned character answer)), hrest⟩

example := quotient_unit_critical_spread le_rfl critical_quotient_plain fun role => ⟨0, by
  rw [(carries_plain (AddEquiv.neg Remainders) 1).eq_mul role 0]
  fin_cases role <;> simp⟩

/-- **The local minima on the quotients modulo 97** carry one Dirichlet character each. With weight
decay the empty unit is one more. -/
theorem quotient_unit_isLocalMin_iff {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    (generic : 256 * decay ^ 3 ≠ 27 * 96 ^ 2) (weights : RoleWeights Remainders) :
    IsLocalMin (quotientLoss decay) weights ↔
      (0 < decay ∧ weights = 0) ∨ ∃ character strength scale,
        CarriesCharacter (AddEquiv.neg Remainders) decay weights (dirichletCharacter character)
          strength scale := by
  rw [quotientLoss_eq, unit_isLocalMin_iff _ decay_nonneg
    (by rw [card_remainders]; exact_mod_cast generic)]
  exact or_congr_right dirichletEquiv.surjective.exists

example := quotient_unit_isLocalMin_iff zero_le_one (by norm_num) 0

/-- **Without decay the best single units on the quotients modulo 97** are exactly those that carry
one Dirichlet character. -/
theorem quotient_unit_isMinOn_iff (weights : RoleWeights Remainders) :
    IsMinOn (quotientLoss 0) Set.univ weights ↔
      ∃ character, CarriesDirichletCharacter weights character := by
  simp only [quotientLoss_eq, unit_isMinOn_iff, carriesDirichletCharacter_iff]
  exact dirichletEquiv.surjective.exists

end Transformer.TwoBases.SelfFound
