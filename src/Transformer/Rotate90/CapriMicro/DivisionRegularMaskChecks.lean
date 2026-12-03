module

public import Transformer.Rotate90.CapriMicro.DivisionRegularMaskData
public import Transformer.Rotate90.CapriMicro.DivisionSeedMatchingFamily

/-!
# Integer checks for the regular division subgraphs

Source: `review/flat_spectrum.md`, *Strict nuclear completion certificates on the two splits*.
A 33-regular subgraph of the exact observed split defines a doubly
stochastic matrix. Integer column overlaps verify the Schur bound
on its centered Gram matrix.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset
open Grokking.FlatSpectrum.TablePart.E6 (strict strict_eq)

/-- The selected witness columns, with separate data for the two seeds. -/
def divisionRegularColumns (seed : UInt32) : Vector ℕ 96 :=
  if seed = 11 then divisionRegularColumns11 else divisionRegularColumns17

/-- Nonzero numerators selected in a denominator column of the witness. -/
def divisionRegularColumnSupport (seed : UInt32) (b : Fin 96) : Finset (Fin 96) :=
  univ.filter fun a => (divisionRegularColumns seed |>.get b).testBit a.val = true

/-- Denominator columns selected in a numerator row of the witness. -/
def divisionRegularRowSupport (seed : UInt32) (a : Fin 96) : Finset (Fin 96) :=
  univ.filter fun b => a ∈ divisionRegularColumnSupport seed b

/-- Number of common nonzero numerators of two witness columns. -/
def divisionRegularOverlap (seed : UInt32) (b c : Fin 96) : ℕ :=
  (divisionRegularColumnSupport seed b ∩ divisionRegularColumnSupport seed c).card

private def regularSupportChecks (seed : UInt32) (mask : ℕ) : Prop :=
  (∀ b, (divisionRegularColumnSupport seed b).card = 33) ∧
  (∀ a, (divisionRegularRowSupport seed a).card = 33) ∧
  ∀ b : Fin 96, ∀ a ∈ divisionRegularColumnSupport seed b,
    mask.testBit (a.succ.val * 96 + b.val) = true

private instance (seed : UInt32) (mask : ℕ) : Decidable (regularSupportChecks seed mask) := by
  unfold regularSupportChecks
  infer_instance

private def checkSupport (seed : UInt32) : Bool :=
  strict (Reference.divisionTrainingMask seed) fun mask => decide (regularSupportChecks seed mask)

/-- Absolute Gram row sum scaled by `96 * 33²`. -/
def divisionRegularGramRowNumerator (seed : UInt32) (b : Fin 96) : ℕ :=
  ∑ c : Fin 96, (96 * (divisionRegularOverlap seed b c : ℤ) - 1089).natAbs

set_option maxRecDepth 8192 in
set_option maxHeartbeats 0 in
private theorem checkSupport_seed11 : checkSupport 11 = true := by decide +kernel

set_option maxRecDepth 8192 in
set_option maxHeartbeats 0 in
private theorem checkSupport_seed17 : checkSupport 17 = true := by decide +kernel

set_option maxRecDepth 8192 in
set_option maxHeartbeats 0 in
private theorem gramRow_seed11 : ∀ b, divisionRegularGramRowNumerator 11 b ≤ 33000 := by decide +kernel

set_option maxRecDepth 8192 in
set_option maxHeartbeats 0 in
private theorem gramRow_seed17 : ∀ b, divisionRegularGramRowNumerator 17 b ≤ 33000 := by decide +kernel

/-- The kernel verifies the degrees, split membership and Gram row
bound of each integer witness. -/
theorem divisionRegularMask_checked {seed : UInt32} (hseed : seed = 11 ∨ seed = 17) :
    (∀ b, (divisionRegularColumnSupport seed b).card = 33) ∧
    (∀ a, (divisionRegularRowSupport seed a).card = 33) ∧
    (∀ b : Fin 96, ∀ a ∈ divisionRegularColumnSupport seed b,
      (Reference.divisionTrainingMask seed).testBit (a.succ.val * 96 + b.val) = true) ∧
    ∀ b, divisionRegularGramRowNumerator seed b ≤ 33000 := by
  have hcheck : checkSupport seed = true := by
    rcases hseed with rfl | rfl
    · exact checkSupport_seed11
    · exact checkSupport_seed17
  have h := (show regularSupportChecks seed (Reference.divisionTrainingMask seed) by
    simpa only [checkSupport, strict_eq, decide_eq_true_eq] using hcheck)
  refine ⟨h.1, h.2.1, h.2.2, ?_⟩
  rcases hseed with rfl | rfl
  · exact gramRow_seed11
  · exact gramRow_seed17

example := divisionRegularMask_checked (seed := 11) (Or.inl rfl)

end Transformer.Rotate90.CapriMicro
