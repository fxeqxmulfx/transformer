module

public import Transformer.Rotate90.CapriMicro.DivisionSeedMatchingFamily
public import Transformer.Rotate90.CapriMicro.DivisionLossBounds

/-!
# The observed phase anchor for the zero numerator

Source: `review/flat_spectrum.md`, *From the observed block to every nonzero answer*.
The zero row has ideal phase zero. The exact split supplies at least
32 observations on this row, so their mean phase is bounded by the
training code error divided by the square root of that count.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Matrix
open Grokking.FlatSpectrum.TablePart.E6 (strict strict_eq)

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- Observed denominator columns in the row with numerator zero. -/
def divisionZeroObservedColumns (table : Vector (Fin 9312) 9312) : Finset (Fin 96) :=
  univ.filter fun b => ((0 : Token), b) ∈ divisionObserved table

private def zeroMaskColumns (mask : ℕ) : Finset (Fin 96) :=
  univ.filter fun b => mask.testBit b.val = true

private def checkZeroMask (seed : UInt32) : Bool :=
  strict (Reference.divisionTrainingMask seed) fun mask => decide (32 ≤ (zeroMaskColumns mask).card)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 0 in
private theorem checkZeroMask_seed11 : checkZeroMask 11 = true := by decide +kernel

set_option maxRecDepth 8192 in
set_option maxHeartbeats 0 in
private theorem checkZeroMask_seed17 : checkZeroMask 17 = true := by decide +kernel

/-- Each exact observed split includes at least 32 zero-numerator rows. -/
theorem divisionSeed_zeroObservedColumns_card {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {table : Vector (Fin 9312) 9312} (htable : Reference.splitOrder seed = some table) :
    32 ≤ (divisionZeroObservedColumns table).card := by
  have hc : checkZeroMask seed = true := by
    rcases hseed with rfl | rfl
    · exact checkZeroMask_seed11
    · exact checkZeroMask_seed17
  have hcount : 32 ≤ (zeroMaskColumns (Reference.divisionTrainingMask seed)).card := by
    simpa only [checkZeroMask, strict_eq, decide_eq_true_eq] using hc
  refine hcount.trans (card_le_card ?_)
  intro b hb
  have hb' : (Reference.divisionTrainingMask seed).testBit b.val = true := (mem_filter.mp hb).2
  obtain ⟨p, hp, hs⟩ := Reference.divisionTrainingMask_read htable
    (b.castLE (by decide)) hb'
  apply mem_filter.mpr
  refine ⟨mem_univ _, mem_image.mpr ⟨⟨p.val, hp⟩, mem_univ _, ?_⟩⟩
  have he : (table.get p).val = b.val := congrArg Fin.val hs
  apply Prod.ext <;> apply Fin.ext
  · change (table.get p).val / 96 = 0
    rw [he, Nat.div_eq_of_lt b.isLt]
  · change (table.get p).val % 96 = b.val
    rw [he, Nat.mod_eq_of_lt b.isLt]

/-- Mean of the complex phase on the observed zero-numerator columns. -/
noncomputable def divisionZeroObservedPhaseMean (table : Vector (Fin 9312) 9312)
    (X : Matrix Token (Fin 96) ℂ) : ℂ :=
  (∑ b ∈ divisionZeroObservedColumns table, X 0 b) / (divisionZeroObservedColumns table).card

/-- At a zero-numerator row, the observed mean is at most
`ρ / √32` in norm when the total observed phase error is at most `ρ²`. -/
theorem divisionSeed_zeroObservedPhaseMean_norm_le {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {table : Vector (Fin 9312) 9312} (htable : Reference.splitOrder seed = some table)
    (χ : MulChar (ZMod 97) ℂ) (X : Matrix Token (Fin 96) ℂ) {ρ : ℝ} (hρ : 0 ≤ ρ)
    (hfit : (∑ cell ∈ divisionObserved table,
        ‖X cell.1 cell.2 - divisionTargetFeature χ cell.1 cell.2‖ ^ 2) ≤ ρ ^ 2) :
    ‖divisionZeroObservedPhaseMean table X‖ ≤ ρ / √(32 : ℝ) := by
  let columns := divisionZeroObservedColumns table
  let embed : Fin 96 ↪ Token × Fin 96 := ⟨fun b => (0, b), fun _ _ h => congrArg Prod.snd h⟩
  let count : ℝ := columns.card
  have hn : (32 : ℝ) ≤ count :=
    (Nat.cast_le (α := ℝ)).mpr (divisionSeed_zeroObservedColumns_card hseed htable)
  have hn₀ : 0 < count := (by norm_num : (0 : ℝ) < 32).trans_le hn
  have he (b : Fin 96) : divisionTargetFeature χ 0 b = 0 := by
    rw [divisionTargetFeature_eq_vecMulVec, vecMulVec_apply]
    change χ 0 * _ = 0
    rw [MulChar.map_zero, zero_mul]
  have hsub : columns.map embed ⊆ divisionObserved table := by
    intro row hr
    obtain ⟨b, hb, rfl⟩ := mem_map.mp hr
    exact (mem_filter.mp hb).2
  have hsq : ∑ b ∈ columns, ‖X 0 b‖ ^ 2 ≤ ρ ^ 2 := calc
    _ = ∑ cell ∈ columns.map embed, ‖X cell.1 cell.2 - divisionTargetFeature χ cell.1 cell.2‖ ^ 2 := by
      rw [sum_map]
      refine sum_congr rfl fun b _ => ?_
      change ‖X 0 b‖ ^ 2 = ‖X 0 b - divisionTargetFeature χ 0 b‖ ^ 2
      rw [he, sub_zero]
    _ ≤ _ := (sum_le_sum_of_subset_of_nonneg hsub (fun _ _ _ => sq_nonneg _)).trans hfit
  have hs : ‖∑ b ∈ columns, X 0 b‖ ≤ √count * ρ := by
    refine (norm_sum_le _ _).trans ?_
    have h := Real.sum_mul_le_sqrt_mul_sqrt columns (fun _ => 1) (fun b => ‖X 0 b‖)
    simp only [one_mul, one_pow, sum_const, nsmul_eq_mul, mul_one] at h
    exact h.trans (mul_le_mul_of_nonneg_left ((Real.sqrt_le_sqrt hsq).trans_eq
      (Real.sqrt_sq hρ)) (Real.sqrt_nonneg _))
  change ‖(∑ b ∈ columns, X 0 b) / (columns.card : ℂ)‖ ≤ ρ / √(32 : ℝ)
  rw [norm_div, Complex.norm_natCast]
  change ‖∑ b ∈ columns, X 0 b‖ / count ≤ _
  calc
    _ ≤ √count * ρ / count := div_le_div_of_nonneg_right hs hn₀.le
    _ = ρ / √count := by
      have hroot : 0 < √count := Real.sqrt_pos.mpr hn₀
      apply (div_eq_div_iff hn₀.ne' hroot.ne').mpr
      calc
        _ = ρ * (√count * √count) := by ring
        _ = _ := by rw [Real.mul_self_sqrt hn₀.le]
    _ ≤ _ := div_le_div_of_nonneg_left hρ (by positivity) (Real.sqrt_le_sqrt hn)

example {table : Vector (Fin 9312) 9312} (h : Reference.splitOrder 11 = some table) :=
  divisionSeed_zeroObservedColumns_card (Or.inl rfl) h

example {table : Vector (Fin 9312) 9312} (h : Reference.splitOrder 11 = some table)
    (χ : MulChar (ZMod 97) ℂ) :
    ‖divisionZeroObservedPhaseMean table (divisionTargetFeature χ)‖ ≤ 0 := by
  simpa only [zero_div] using divisionSeed_zeroObservedPhaseMean_norm_le (Or.inl rfl)
    h χ (divisionTargetFeature χ) (ρ := 0) le_rfl (by simp)

end Transformer.Rotate90.CapriMicro
