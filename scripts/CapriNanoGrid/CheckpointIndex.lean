import CapriNanoGrid.CheckpointBounds

/-!
# Integer order of the quotient-aligned rows

Enumerate a row by its nonzero quotient and its nonzero denominator.
Enumerate relative classes by their residues from 1 through 96. The
certificate uses this order for its integer readout statistics.
-/

namespace Transformer.Grokking.FiniteRecovery.CapriNano

open Transformer.Rotate90.CapriMini
open scoped BigOperators

noncomputable section

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

private def unitOf (i : Fin 96) : Units97 :=
  Units.mk0 ((i.val + 1 : ℕ) : ZMod 97) (by
    intro h
    have hv := congrArg ZMod.val h
    rw [ZMod.val_natCast_of_lt (by omega), ZMod.val_zero] at hv
    omega)

private theorem unitOf_val (i : Fin 96) : ((unitOf i : Units97) : ZMod 97).val = i.val + 1 :=
  ZMod.val_natCast_of_lt (by omega)

private theorem unit_val_pos (u : Units97) : 0 < (u : ZMod 97).val := by
  apply Nat.pos_of_ne_zero
  intro hu
  have h := ZMod.val_injective 97 (hu.trans ZMod.val_zero.symm)
  exact u.ne_zero h

/-- Order the units by their nonzero natural representatives. -/
def unitsInOrder : Fin 96 ≃ Units97 where
  toFun := unitOf
  invFun u := ⟨(u : ZMod 97).val - 1, by have := ZMod.val_lt (u : ZMod 97); omega⟩
  left_inv i := by
    apply Fin.ext
    change ((unitOf i : Units97) : ZMod 97).val - 1 = i.val
    rw [unitOf_val]
    omega
  right_inv u := by
    apply Units.ext
    apply ZMod.val_injective 97
    rw [unitOf_val]
    exact Nat.sub_add_cancel (unit_val_pos u)

/-- Map the quotient and denominator to the operand pair they determine. -/
def gridOperands : (Fin 96 × Fin 96) ≃ (Units97 × Units97) :=
  (unitsInOrder.prodCongr unitsInOrder).trans {
    toFun ab := (ab.1 * ab.2, ab.2)
    invFun ab := (ab.1 / ab.2, ab.2)
    left_inv ab := by simp
    right_inv ab := by simp
  }

/-- A nonzero class as an index in the full 97-class readout. -/
def nonzeroToken (i : Fin 96) : Token := ⟨i.val + 1, by omega⟩

/-- The output token representing multiplication in the nonzero group. -/
def productToken (i j : Fin 96) : Token :=
  ⟨((i.val + 1) * (j.val + 1)) % 97, Nat.mod_lt _ (by decide)⟩

private def actualToken (u : Units97) : Token :=
  ⟨(u : ZMod 97).val, ZMod.val_lt _⟩

private theorem nonzeroToken_eq (i : Fin 96) : actualToken (unitsInOrder i) = nonzeroToken i :=
  Fin.ext (unitOf_val i)

private theorem productToken_eq (i j : Fin 96) :
    actualToken (unitsInOrder i * unitsInOrder j) = productToken i j := by
  apply Fin.ext
  change (((unitOf i : Units97) : ZMod 97) * ((unitOf j : Units97) : ZMod 97)).val = _
  rw [ZMod.val_mul, unitOf_val, unitOf_val]
  rfl

/-- The raw scores in the arithmetic order of the checkpoint checker. -/
def orderedRaw (w : Paired.Weights 16 4) (ab : Fin 96 × Fin 96) (c : Fin 96) : ℝ :=
  Paired.logit w (productToken ab.1 ab.2) (nonzeroToken ab.2) (productToken ab.1 c)

/-- Center the arithmetic-order scores over the relative classes. -/
def orderedAligned (w : Paired.Weights 16 4) (ab : Fin 96 × Fin 96) (c : Fin 96) : ℝ :=
  orderedRaw w ab c - (∑ j, orderedRaw w ab j) / 96

theorem orderedAligned_eq (s : RunState config) (ab : Fin 96 × Fin 96) (c : Fin 96) :
    orderedAligned s.weights ab c = alignedLogits s (gridOperands ab) (unitsInOrder c) := by
  let L := Paired.logit s.weights (productToken ab.1 ab.2) (nonzeroToken ab.2)
  change L (productToken ab.1 c) - (∑ j, L (productToken ab.1 j)) / 96 = _
  have hsum : (∑ j, L (productToken ab.1 j)) = ∑ u : Units97, L (actualToken u) := by
    simp_rw [← productToken_eq]
    exact Equiv.sum_comp (unitsInOrder.trans (Equiv.mulLeft (unitsInOrder ab.1))) (fun u => L (actualToken u))
  rw [hsum]
  change _ = Paired.logit s.weights (actualToken (unitsInOrder ab.1 * unitsInOrder ab.2))
      (actualToken (unitsInOrder ab.2))
      (actualToken ((unitsInOrder ab.1 * unitsInOrder ab.2 / unitsInOrder ab.2) * unitsInOrder c)) -
    (∑ u : Units97, Paired.logit s.weights (actualToken (unitsInOrder ab.1 * unitsInOrder ab.2))
      (actualToken (unitsInOrder ab.2)) (actualToken u)) / 96
  rw [mul_div_cancel_right, productToken_eq, nonzeroToken_eq, productToken_eq]

private theorem discovered_reindex {X Y C D : Type*}
    [Fintype X] [Fintype Y] [Fintype C] [Fintype D]
    (x : X ≃ Y) (c : C ≃ D) (z : Y → D → ℝ) :
    Discovered (fun i j => z (x i) (c j)) ↔ Discovered z := by
  have hm (j : C) : quotientMean (fun i j => z (x i) (c j)) j = quotientMean z (c j) := by
    unfold quotientMean
    rw [Fintype.card_congr x]
    congr 1
    exact Equiv.sum_comp x (fun i => z i (c j))
  have hc : coherentEnergy (fun i j => z (x i) (c j)) = coherentEnergy z := by
    unfold coherentEnergy
    simp only [hm]
    exact Equiv.sum_comp c (fun j => quotientMean z j ^ 2)
  have hr : residualEnergy (fun i j => z (x i) (c j)) = residualEnergy z := by
    unfold residualEnergy
    simp only [hm]
    have hcol (i : X) :
        (∑ j, (z (x i) (c j) - quotientMean z (c j)) ^ 2) =
          ∑ j, (z (x i) j - quotientMean z j) ^ 2 :=
      Equiv.sum_comp c (fun j => (z (x i) j - quotientMean z j) ^ 2)
    simp_rw [hcol]
    rw [Fintype.card_congr x]
    congr 1
    exact Equiv.sum_comp x (fun i => ∑ j, (z i j - quotientMean z j) ^ 2)
  unfold Discovered
  rw [hc, hr]

/-- Discovery on the integer grid implies discovery on the unit table. -/
theorem discovered_of_orderedAligned (s : RunState config) (h : Discovered (orderedAligned s.weights)) :
    Discovered (alignedLogits s) := by
  apply (discovered_reindex gridOperands unitsInOrder (alignedLogits s)).mp
  simpa only [← orderedAligned_eq] using h

end

end Transformer.Grokking.FiniteRecovery.CapriNano
