module

public import Transformer.Rotate90.CapriMicro.DivisionSeed17Matching
public import Transformer.Rotate90.CapriMicro.DivisionMatchingLoss
public import Mathlib.Algebra.Order.Chebyshev

/-!
# A matching-independent loss threshold for seed 17

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
The sum of losses on a matching is at most the square root of 96
times the full Euclidean row-loss norm. The verified source mask has
such a matching, so the first continuation rate needs only one
sufficient bound on the actual full-table squared loss.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Filter
open scoped Topology

private theorem matched_sq_le_total {m n : Type*} [Fintype m] [Fintype n]
    (r : n → m) (loss : m × n → ℝ) :
    (∑ b, loss (r b, b) ^ 2) ≤ ∑ c, loss c ^ 2 := by
  let e : n ↪ m × n := ⟨fun b => (r b, b), fun _ _ h => congrArg Prod.snd h⟩
  calc
    _ = ∑ c ∈ (univ : Finset n).map e, loss c ^ 2 :=
      (Finset.sum_map univ e (fun c => loss c ^ 2)).symm
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun _ _ _ => sq_nonneg _)

/-- Cauchy-Schwarz bounds the matching term without choosing its rows
to optimize the trained losses. -/
theorem divisionMatchingLossBound_le_total (r : Fin 96 ↪ Token) (w : Weights 8 16 4) :
    divisionMatchingLossBound r w ≤ 2 * √(384 * divisionTotalSquaredRowLoss w) := by
  have hm := matched_sq_le_total r (fun c : Token × Fin 96 => divisionRowLoss w c.1 c.2)
  change (∑ b, divisionRowLoss w (r b) b ^ 2) ≤ divisionTotalSquaredRowLoss w at hm
  have hc := sq_sum_le_card_mul_sum_sq (s := (univ : Finset (Fin 96)))
    (f := fun b => divisionRowLoss w (r b) b)
  simp only [card_univ, Fintype.card_fin, Nat.cast_ofNat] at hc
  have hh : (2 * ∑ b, divisionRowLoss w (r b) b) ^ 2 ≤ 384 * divisionTotalSquaredRowLoss w := by
    linarith only [hc, hm,
      show (2 * ∑ b, divisionRowLoss w (r b) b) ^ 2 =
        4 * (∑ b, divisionRowLoss w (r b) b) ^ 2 by ring]
  have ht := Real.le_sqrt_of_sq_le hh
  unfold divisionMatchingLossBound
  linarith only [ht]

/-- After the original 2,000 updates, a first positive rate which
makes the total squared row loss below `1/1536` admits a continuation
whose limit meets the three strict division criteria. -/
theorem division_adamW_limit_of_immediate_total_rowLoss {jump : ℝ} (hj : 0 < jump)
    (hs : divisionTotalSquaredRowLoss (divisionAdamWFrozenJump 0 jump) < 1 / 1536) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4)
      (χ : MulChar (ZMod 97) ℂ),
      rate 0 = jump ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      Function.Injective χ ∧ χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I) ∧
      w ∈ divisionStrictBounds (divisionObserved (state 0).table) χ := by
  obtain ⟨r, hrow, hseen⟩ := divisionSeed17_frozen_matching
  have hroot : √(384 * divisionTotalSquaredRowLoss (divisionAdamWFrozenJump 0 jump)) < 1 / 2 :=
    (Real.sqrt_lt' (by norm_num : (0 : ℝ) < 1 / 2)).2 (by linarith only [hs])
  refine division_adamW_limit_of_immediate_matchingLoss r hrow hseen hj ?_
  have he := divisionMatchingLossBound_le_total r (divisionAdamWFrozenJump 0 jump)
  linarith only [he, hroot]

example (w : Weights 8 16 4) :=
  divisionMatchingLossBound_le_total ⟨Fin.succ, Fin.succ_injective _⟩ w

end Transformer.Rotate90.CapriMicro
