module

public import Transformer.Rotate90.CapriMicro.RowAdjoint
public import Transformer.Rotate90.Reference.FirstHit
public import Mathlib.NumberTheory.MulChar.Basic

/-!
# The observed half and the character feature of Capri Micro on division modulo 97

Source: `review/flat_spectrum.md`, *From the joint code to Capri Micro*, stage 5.
The 97-by-96 division table has one column for each nonzero denominator. A seeded
permutation of its slots observes the first half. A multiplicative character probes
the softmax of the ordinary tied logits.

Stage 5 also stated a full-gradient endpoint conjecture on this table. At the user's
decision of 2026-12-02 it was removed, after binary64 runs of full-batch gradient descent
found no positive held-out margin (`experiments/capri_micro_endpoints/README.md`).
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

variable {pairs ffnWidth depth : ℕ+}

open CapriMini (softmaxValue)

/-- Column `j` of the division table corresponds to denominator `j + 1`. -/
def divisionDenominator (j : Fin 96) : Token := ⟨j.val + 1, by omega⟩

/-- The first half of the source permutation, indexed on the 97-by-96 table. -/
def divisionObserved (table : Vector (Fin 9312) 9312) : Finset (Token × Fin 96) :=
  Finset.univ.image fun i : Fin 4656 =>
    let slot := table.get ⟨i.val, by omega⟩
    (⟨slot.val / 96, by omega⟩, ⟨slot.val % 96, by omega⟩)

/-- Read a division logit table in the multiplicative character. -/
noncomputable def divisionFeatureOfLogits (χ : MulChar (ZMod 97) ℂ)
    (z : Token → Fin 96 → Token → ℝ) : Matrix Token (Fin 96) ℂ :=
  fun a j => ∑ q : Token, softmaxValue (z a j) q • χ (q.val : ZMod 97)

/-- Read the exact network's output distribution in the multiplicative character. -/
noncomputable def divisionFeature (χ : MulChar (ZMod 97) ℂ)
    (w : Weights pairs ffnWidth depth) : Matrix Token (Fin 96) ℂ :=
  fun a j => ∑ q : Token, softmaxValue (CapriNorm.logits w a (divisionDenominator j)) q •
    χ (q.val : ZMod 97)

/-- The native score table induces the native softmax character probe. -/
theorem divisionFeatureOfLogits_native (χ : MulChar (ZMod 97) ℂ)
    (w : Weights pairs ffnWidth depth) :
    divisionFeatureOfLogits χ (fun a b => CapriNorm.logits w a (divisionDenominator b)) =
      divisionFeature χ w := rfl

end Transformer.Rotate90.CapriMicro
