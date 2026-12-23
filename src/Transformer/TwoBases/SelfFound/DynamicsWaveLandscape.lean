module

public import Transformer.TwoBases.SelfFound.DynamicsUnitSpread
public import Transformer.TwoBases.SelfFound.DynamicsWave

/-!
# The landscape of one unit on the sums modulo 97, in waves

Source: Field Notes, *Capri-Milli computes a / b + c in two bases*
(`experiments/rotate90_analytic/blog/src/two-bases.ts`), and the question whether a network finds
the two bases by itself. `DynamicsWave` shows that training ends in a wave. This file says in waves
what `DynamicsUnitCritical` and `DynamicsUnitSpread` prove for the characters of any finite
commutative group.

* `sum_unit_critical_cases`, `sum_unit_critical_spread`: a critical unit is empty, carries one wave,
  or is a strict saddle. If it writes something, it spreads evenly over a set of waves.
* `sum_unit_isLocalMin_iff`, `sum_unit_isMinOn_iff`: the minima carry one wave, and with weight
  decay the empty unit is one more.

What is built in is listed in `DynamicsWave`: both summands are given to one unit, which has labels
of its own.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open scoped ComplexConjugate
open Transformer.Landscape.SaddleAvoidance

/-- The additive characters modulo 97, named by the frequencies of the waves. -/
noncomputable def waveEquiv : ZMod 97 ≃ AddChar (ZMod 97) ℂ :=
  Equiv.ofBijective addWave ((Fintype.bijective_iff_surjective_and_card _).2
    ⟨fun character => (exists_eq_addWave character).imp fun _ => Eq.symm,
      (AddChar.card_eq (α := ZMod 97)).symm⟩)

/-- A unit carries a wave exactly when it carries that wave as a character with strength `1`. -/
lemma carriesAdditiveWave_iff (weights : RoleWeights (ZMod 97)) (frequency : ZMod 97) :
    CarriesAdditiveWave weights frequency ↔ ∃ scale,
      CarriesCharacter (AddEquiv.refl (ZMod 97)) 0 weights (addWave frequency) 1 scale := by
  constructor
  · rintro ⟨left, right, out, hproduct, hfirst, hsecond, hanswer⟩
    exact ⟨![left, right, out], hfirst, hsecond, hanswer, by
      simpa [ZMod.card] using hproduct, by norm_num, by simp⟩
  · rintro ⟨scale, carries⟩
    refine ⟨scale 0, scale 1, scale 2, ?_, carries.first, carries.second, carries.answer⟩
    rw [carries.product, ZMod.card]
    norm_num

/-- **Every critical unit on the sums modulo 97** is empty, carries one wave, or is a strict saddle.
Without decay the strength is `1`, and the unit is that of `CarriesAdditiveWave`. -/
theorem sum_unit_critical_cases {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    (generic : 256 * decay ^ 3 ≠ 27 * 97 ^ 2) {weights : RoleWeights (ZMod 97)}
    (critical : gradient (unitLoss (AddEquiv.refl (ZMod 97)) decay) weights = 0) :
    weights = 0 ∨
      (∃ frequency strength scale, CarriesCharacter (AddEquiv.refl (ZMod 97)) decay weights
        (addWave frequency) strength scale) ∨
      IsStrictSaddle (unitLoss (AddEquiv.refl (ZMod 97)) decay) weights := by
  refine (unit_critical_cases _ decay_nonneg (by rw [ZMod.card]; exact_mod_cast generic)
    critical).imp_right (Or.imp_left ?_)
  exact waveEquiv.surjective.exists.1

example := sum_unit_critical_cases le_rfl (by norm_num)
  (weights := characterUnit (AddEquiv.refl (ZMod 97)) 1 ![1 / Fintype.card (ZMod 97), 1, 1])
  (by rw [gradient, ((carries_plain (AddEquiv.refl (ZMod 97)) 1).isLocalMin
    le_rfl).fderiv_eq_zero, map_zero])

/-- **A critical unit that writes something on the sums modulo 97** is a sum over a set of waves,
with coefficients of one size in each function and products of one positive value. With two waves or
more it is a strict saddle. -/
theorem sum_unit_critical_spread {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    {weights : RoleWeights (ZMod 97)}
    (critical : gradient (unitLoss (AddEquiv.refl (ZMod 97)) decay) weights = 0)
    (writes : ∀ role, ∃ element, weights (role, element) ≠ 0) :
    ∃ frequencies : Finset (ZMod 97), frequencies.Nonempty ∧
      ∃ (scale : Fin 3 → ZMod 97 → ℂ) (height : Fin 3 → ℝ) (amount : ℝ), 0 < amount ∧
        (∀ first, weights (0, first) =
          ∑ frequency ∈ frequencies, scale 0 frequency * addWave frequency first) ∧
        (∀ second, weights (1, second) =
          ∑ frequency ∈ frequencies, scale 1 frequency * addWave frequency second) ∧
        (∀ answer, weights (2, answer) =
          ∑ frequency ∈ frequencies, scale 2 frequency * conj (addWave frequency answer)) ∧
        (∀ role, 0 < height role ∧
          ∀ frequency ∈ frequencies, ‖scale role frequency‖ = height role) ∧
        (∀ frequency ∈ frequencies,
          scale 0 frequency * scale 1 frequency * scale 2 frequency = amount) ∧
        (2 ≤ frequencies.card →
          IsStrictSaddle (unitLoss (AddEquiv.refl (ZMod 97)) decay) weights) := by
  obtain ⟨frequencies, hnonempty, scale, height, amount, hamount, hsum, hrest⟩ :=
    unit_critical_spread_named waveEquiv _ decay_nonneg critical writes
  refine ⟨frequencies, hnonempty, scale, height, amount, hamount, hsum 0, hsum 1,
    fun answer => (hsum 2 answer).trans (Finset.sum_congr rfl fun frequency _ => ?_), hrest⟩
  rw [← AddChar.map_neg_eq_conj]
  rfl

example := sum_unit_critical_spread le_rfl
  (weights := characterUnit (AddEquiv.refl (ZMod 97)) 1 ![1 / Fintype.card (ZMod 97), 1, 1])
  (by rw [gradient, ((carries_plain (AddEquiv.refl (ZMod 97)) 1).isLocalMin
    le_rfl).fderiv_eq_zero, map_zero])
  fun role => ⟨0, by
    rw [(carries_plain (AddEquiv.refl (ZMod 97)) 1).eq_mul role 0]
    fin_cases role <;> simp⟩

/-- **The local minima on the sums modulo 97** carry one wave each. With weight decay the empty unit
is one more. -/
theorem sum_unit_isLocalMin_iff {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    (generic : 256 * decay ^ 3 ≠ 27 * 97 ^ 2) (weights : RoleWeights (ZMod 97)) :
    IsLocalMin (unitLoss (AddEquiv.refl (ZMod 97)) decay) weights ↔
      (0 < decay ∧ weights = 0) ∨ ∃ frequency strength scale,
        CarriesCharacter (AddEquiv.refl (ZMod 97)) decay weights (addWave frequency) strength
          scale := by
  rw [unit_isLocalMin_iff _ decay_nonneg (by rw [ZMod.card]; exact_mod_cast generic)]
  exact or_congr_right waveEquiv.surjective.exists

example := sum_unit_isLocalMin_iff zero_le_one (by norm_num) 0

/-- **Without decay the best single units on the sums modulo 97** are exactly those that carry one
wave. -/
theorem sum_unit_isMinOn_iff (weights : RoleWeights (ZMod 97)) :
    IsMinOn (unitLoss (AddEquiv.refl (ZMod 97)) 0) Set.univ weights ↔
      ∃ frequency, CarriesAdditiveWave weights frequency := by
  simp only [unit_isMinOn_iff, carriesAdditiveWave_iff]
  exact waveEquiv.surjective.exists

end Transformer.TwoBases.SelfFound
