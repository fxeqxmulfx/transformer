module

public import Transformer.TwoBases.SelfFound.SpeedBlindNear
public import Transformer.TwoBases.SelfFound.SpeedLarge

/-!
# No choice of rates that is made before the starts works for almost every start

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, here whether one choice of rates does for all starts, for the training of `Main`.

For almost every start every choice of rates works that fits it (`two_bases_at_every_rate`), and one
rate for all units is among them (`ae_exists_floor`). Here the order is turned round: the rates are
given first. `no_rates_for_almost_every_start` says that then the starts from which the run of the
first unit does not converge are no null set. They are those from which all three functions of this
unit are large against its rate, so that every step at least doubles them (`run_doubles` of
`SpeedLarge`). From them the network does not end with the two bases, for the unit does not end at
all. So the rates have to depend on the starts, or a share of the starts has to be given up.

**What is not said.** How large that share is, for any law of the starts. Nor is it said that a
network with such a unit gives wrong answers after finitely many steps.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology MeasureTheory
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

local instance fact97Large : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- A unit whose three functions have one place each, all with the same value. -/
def evenUnit (value : ℂ) : ProductUnit (ZMod 97) (ZMod 97)ˣ (ZMod 97) :=
  (Pi.single 0 value, Pi.single 1 value, Pi.single 0 value)

lemma roleSize_evenUnit (value : ℂ) (role : Fin 3) :
    roleSize (evenUnit value) role = ‖value‖ ^ 2 := by
  have one {Z : Type} [Fintype Z] [DecidableEq Z] (place : Z) :
      size (Pi.single place value : Z → ℂ) ^ 2 = ‖value‖ ^ 2 := by
    rw [size_sq, sum_eq_single place (fun other _ differ => by
      rw [Pi.single_eq_of_ne differ, norm_zero, zero_pow two_ne_zero]) (by simp),
      Pi.single_eq_same]
  fin_cases role
  · exact one (0 : ZMod 97)
  · exact one (1 : (ZMod 97)ˣ)
  · exact one (0 : ZMod 97)

/-- **No choice of rates that is made before the starts works for almost every start**: the run of
the first unit does not converge from a set of starts that is no null set. -/
theorem no_rates_for_almost_every_start (number : (Fin 97 → ℕ) × (Fin 97 → ℕ)) :
    ¬ ∀ᵐ start ∂(volume : Measure FirstLayer).prod (volume : Measure SecondLayer),
      ∃ unit, Tendsto (runOnData numeratorInput quotientLabels number.1 start.1 0) atTop
        (𝓝 unit) := by
  intro all
  set least : ℝ := 6 * ((number.1 0 : ℝ) + 1) + 8 with least_eq
  have number_nonneg : 0 ≤ (number.1 0 : ℝ) := Nat.cast_nonneg _
  have least_ge : 8 ≤ least := by linarith
  let center : ProductNetwork := (fun _ => evenUnit least, fun _ => (0, 0, 0))
  have near : ∀ᶠ start in 𝓝 center, ∀ role, least < roleSize (start.1 0) role := by
    refine eventually_all.mpr fun role => ?_
    have own : Continuous fun start : ProductNetwork => roleSize (start.1 0) role :=
      (continuous_roleSize role).comp ((continuous_apply 0).comp continuous_fst)
    refine own.continuousAt.eventually_const_lt ?_
    change least < roleSize (evenUnit least) role
    rw [roleSize_evenUnit, Complex.norm_real, Real.norm_of_nonneg (by linarith)]
    nlinarith
  obtain ⟨start, far, unit, tends⟩ := mem_closure_iff_nhds.mp (dense_units all center) _ near
  have cube : (4 : ℝ) * 96 ≤ least ^ 3 := by
    have := pow_le_pow_left₀ (by norm_num) least_ge 3
    linarith
  have square : 6 * ((number.1 0 : ℝ) + 1) ≤ (1 : ℕ) * least ^ 2 := by
    rw [Nat.cast_one, one_mul]
    nlinarith
  refine run_diverges isParts_quotient isOrthogonal_denominator isOrthogonal_numeratorInput
    (fun role => (far role).le) cube square ⟨unit, ?_⟩
  rw [← quotientLabels_eq]
  exact tends

/-- The rate `1 / 100` for all units: with three squared sizes of `36` the first one runs away. -/
example := run_diverges (number := 99) (least := 36) (start := evenUnit 6) isParts_quotient
  isOrthogonal_denominator isOrthogonal_numeratorInput
  (fun _ => by rw [roleSize_evenUnit]; norm_num) (by norm_num) (by norm_num)

end Transformer.TwoBases.SelfFound
