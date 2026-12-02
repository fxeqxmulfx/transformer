module

public import Transformer.Rotate90.CapriMicro.DivisionSeedMatchingFamily
public import Transformer.Rotate90.CapriMicro.DivisionAdamWFrozen

/-!
# The observed matching on the seed-17 continuation boundary

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*
and *Theorem G for moduli one*. The nonzero part of the exact split has
six disjoint matchings. These lemmas retain the single-matching
interface for the frozen-prefix estimates.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

/-- The observed half of the exact split contains a distinct nonzero
numerator for each of the 96 denominator columns. -/
theorem divisionSeed17_observed_matching {table : Vector (Fin 9312) 9312}
    (htable : Reference.splitOrder 17 = some table) :
    ∃ r : Fin 96 ↪ Token, (∀ b, r b ≠ 0) ∧ ∀ b, (r b, b) ∈ divisionObserved table := by
  obtain ⟨r, hr, _⟩ := divisionSeed_observed_six_matchings (Or.inr rfl) htable
  exact ⟨r 0, fun b => (hr 0 b).1, fun b => (hr 0 b).2⟩

/-- The state at the continuation boundary still has the source split. -/
theorem divisionAdamWFrozenState_split :
    Reference.splitOrder 17 = some (divisionAdamWFrozenState 0).table :=
  divisionAdamWRun_split (t := 2000) (divisionAdamWFrozenState_spec 0)

theorem divisionSeed17_frozen_matching :
    ∃ r : Fin 96 ↪ Token, (∀ b, r b ≠ 0) ∧
      ∀ b, (r b, b) ∈ divisionObserved (divisionAdamWFrozenState 0).table :=
  divisionSeed17_observed_matching divisionAdamWFrozenState_split

end Transformer.Rotate90.CapriMicro
