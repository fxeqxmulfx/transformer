import CapriNanoGrid.CheckpointIndex
import CapriNanoGrid.CheckpointForward

/-!
# Sound integer row statistics for discovery

The two row budgets are integers in units of 96 times the output grid.
The projection is signed. The energy upper bound squares absolute
values after expanding each interval by four output grid units.
-/

namespace Transformer.Grokking.FiniteRecovery.CapriNano

open Transformer.Rotate90.CapriNano Transformer.Rotate90.CapriMini
open scoped BigOperators

noncomputable section

/-- The centered logit digit, multiplied by the number of nonzero classes. -/
def centeredDigit (Z : List ℕ) (quot c : Fin 96) : ℤ :=
  96 * (at' Z (productToken quot c).val : ℤ) -
    ((List.ofFn fun j : Fin 96 => at' Z (productToken quot j).val).sum : ℤ)

/-- Signed integer projection lower bound for a row. -/
def rowProjectionK (Z : List ℕ) (v : List ℤ) (quot : Fin 96) : ℤ :=
  (List.ofFn fun c : Fin 96 => centeredDigit Z quot c * v.getD c.val 0).sum -
    384 * ((List.ofFn fun c : Fin 96 => (v.getD c.val 0).natAbs).sum : ℤ)

/-- Integer upper bound on squared energy for a row. -/
def rowEnergyK (Z : List ℕ) (quot : Fin 96) : ℕ :=
  (List.ofFn fun c : Fin 96 => ((centeredDigit Z quot c).natAbs + 384) ^ 2).sum

/-- Check the two supplied integers using a forward pass only. -/
def orderedRowK (q shift : ℕ) (net : Net) (v : List ℤ) (ab : Fin 96 × Fin 96)
    (lower : ℤ) (upper : ℕ) : Bool :=
  roundedLogitsK q shift net (productToken ab.1 ab.2).val (nonzeroToken ab.2).val fun Z =>
    decide (rowProjectionK Z v ab.1 = lower ∧ rowEnergyK Z ab.1 = upper)

/-- The factor converting real centered logits into integer units. -/
noncomputable def logitScale (q : ℕ) : ℝ := 96 * 2 ^ q

private theorem logitScale_pos (q : ℕ) : 0 < logitScale q := by unfold logitScale; positivity

private theorem cast_centered_readout (q : ℕ) (d : Fin 96 → ℕ) (c : Fin 96) :
    ((96 * (d c : ℤ) - ((List.ofFn d).sum : ℤ) : ℤ) : ℝ) =
      logitScale q * (dec q (q + 10) (d c) - (∑ j, dec q (q + 10) (d j)) / 96) := by
  simp only [List.sum_ofFn, Int.cast_sub, Int.cast_mul, Int.cast_sum, Int.cast_ofNat, Int.cast_natCast,
    Nat.cast_sum, logitScale, dec]
  rw [← Finset.sum_div, Finset.sum_sub_distrib]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, Nat.cast_ofNat]
  field_simp
  ring

private theorem cast_centeredDigit (q : ℕ) (Z : List ℕ) (quot c : Fin 96) :
    (centeredDigit Z quot c : ℝ) =
      logitScale q * ((vec q Z : Token → ℝ) (productToken quot c) -
        (∑ j, (vec q Z : Token → ℝ) (productToken quot j)) / 96) :=
  cast_centered_readout q (fun j => at' Z (productToken quot j).val) c

private theorem cast_natAbs_int (n : ℤ) : ((n.natAbs : ℤ) : ℝ) = |(n : ℝ)| := by
  rw [Int.natCast_natAbs, Int.cast_abs]

private theorem cast_rowProjection (Z : List ℕ) (v : List ℤ) (quot : Fin 96) :
    (rowProjectionK Z v quot : ℝ) =
      (∑ c : Fin 96, (centeredDigit Z quot c : ℝ) * (v.getD c.val 0 : ℝ)) -
        384 * ∑ c : Fin 96, |(v.getD c.val 0 : ℝ)| := by
  simp only [rowProjectionK, List.sum_ofFn, Int.cast_sub, Int.cast_sum, Int.cast_mul, Int.cast_ofNat,
    Nat.cast_sum, cast_natAbs_int]

private theorem cast_rowEnergy (Z : List ℕ) (quot : Fin 96) :
    (rowEnergyK Z quot : ℝ) = ∑ c : Fin 96, (|(centeredDigit Z quot c : ℝ)| + 384) ^ 2 := by
  simp only [rowEnergyK, List.sum_ofFn, Nat.cast_sum, Nat.cast_pow, Nat.cast_add, Nat.cast_ofNat,
    Nat.cast_natAbs, Int.cast_abs]

set_option maxRecDepth 4096 in
/-- The checked integers bound the real projection and energy of the
row, both in the same scaled units. -/
theorem orderedRowK_spec {q shift : ℕ} {net : Net} {w : Paired.Weights 16 4}
    (hw : NetNear (q + shift) net w) (v : List ℤ) (ab : Fin 96 × Fin 96)
    (lower : ℤ) (upper : ℕ) (h : orderedRowK q shift net v ab lower upper = true) :
    (lower : ℝ) ≤ ∑ c : Fin 96, (logitScale q * orderedAligned w ab c) * (v.getD c.val 0 : ℝ) ∧
    (∑ c : Fin 96, (logitScale q * orderedAligned w ab c) ^ 2) ≤ (upper : ℝ) := by
  obtain ⟨Z, -, hZ, hc⟩ := roundedLogitsK_spec hw (productToken ab.1 ab.2) (nonzeroToken ab.2) h
  obtain ⟨hl, hu⟩ := of_decide_eq_true hc
  let exactRow : Unit → Fin 96 → ℝ := fun _ c => logitScale q * orderedAligned w ab c
  let gridRow : Unit → Fin 96 → ℝ := fun _ c => (centeredDigit Z ab.1 c : ℝ)
  have he : ∀ x c, |exactRow x c - gridRow x c| ≤ 384 := by
    intro x c
    rw [show exactRow x c = logitScale q * orderedAligned w ab c from rfl,
      show gridRow x c = (centeredDigit Z ab.1 c : ℝ) from rfl, cast_centeredDigit,
      ← mul_sub, abs_mul, abs_of_pos (logitScale_pos q)]
    have hh := centered_error_of_rows (fun (_ : Unit) => orderedRaw w ab)
      (fun _ j => (vec q Z : Token → ℝ) (productToken ab.1 j)) (fun _ => 2 * ulp q)
      (fun _ j => hZ (productToken ab.1 j)) () c
    simp only [Fintype.card_fin, Nat.cast_ofNat, orderedAligned] at hh ⊢
    have hb := mul_le_mul_of_nonneg_left hh (logitScale_pos q).le
    refine hb.trans_eq ?_
    unfold logitScale ulp
    field_simp
    ring
  constructor
  · rw [← hl, cast_rowProjection]
    simpa only [exactRow, gridRow, quotientMean, Finset.univ_unique, Finset.sum_singleton, Fintype.card_unit, Nat.cast_one,
      div_one] using projection_ge_of_rows exactRow gridRow
        (fun c => (v.getD c.val 0 : ℝ)) (fun _ => 384) he
  · rw [← hu, cast_rowEnergy]
    simpa only [totalLogitEnergy, exactRow, gridRow, Finset.univ_unique, Finset.sum_singleton, Fintype.card_unit,
      Nat.cast_one, div_one] using totalLogitEnergy_le_of_rows exactRow gridRow (fun _ => 384) he

end

end Transformer.Grokking.FiniteRecovery.CapriNano
