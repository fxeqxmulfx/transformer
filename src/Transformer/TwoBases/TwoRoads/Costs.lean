module

public import Transformer.TwoBases.TwoRoads.SteepestUnit

/-!
# What one steepest unit of each road costs and wins

Source: `experiments/capri_milli_convergence/tracks/roads.md`: the two roads have 9,312 divisions
and 9,409 sums to hold in their tables.

At the standstill the loss is `442320`. A unit takes from it what it has learnt, and pays the weight
decay on its three parts. `networkLoss_common_unit`, `networkLoss_other_unit` have the loss with one
steepest unit of either road at work, of any size and for any weight decay.

* `losses_without_decay`: without a weight decay the unit of the common road takes `4656` of the
  loss and that of the other half of it, `2328`. The scores, the product of the three parts, have to
  grow to the size `√9312 ≈ 96.5` in the common road and to `√4656 ≈ 68.2` in the other.
* `product_loss_ge_common`, `product_loss_ge_other`: no single product of either road takes more.
* `common_unit_deeper`: at every weight decay at which both units have a rest size the state with
  that of the common road has the lower loss.

One unit takes one part in 95 of the loss, or one in 190: a first step and no finished half. That of
the common road reads the Legendre symbol and does not divide. `Price` has the whole task.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair fact97)
open Transformer.TwoBases.Standstill (missed missedTable norm_sq_missedTable)

attribute [local instance] fact97

/-- The square of what the guess of the standstill misses. -/
lemma norm_sq_missedScores : ‖missedScores‖ ^ 2 = 884640 := by
  rw [← norm_sq_missedTable, EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq]
  exact sum_congr rfl fun place _ => congrArg (· ^ 2)
    (Complex.norm_real (missed place.1 place.2)).symm

variable {k l : Type*} [Fintype k] [Fintype l] [DecidableEq k] [DecidableEq l] {wave : ZMod 97}
  {decay commonSize otherSize : ℝ}

omit [DecidableEq l] in
/-- The loss with the Legendre unit alone at work. -/
theorem networkLoss_common_unit (here : k) (size : ℝ) :
    networkLoss decay (size • legendreWeights here) (0 : OtherWeights l) =
      442320 + floorAt √9312 decay size := by
  have held := inner_missedScores_legendreWeights here
  rw [commonScores_legendreWeights] at held
  have flat := roadsLoss_unit (two := otherScores (l := l)) (decay := decay) (top := size) held
    realSize_legendreNumerator realSize_legendreDenominator realSize_legendreSums here
    (norm_roadScores_le_cube otherCut)
  rw [networkLoss_eq]
  refine flat.trans ?_
  rw [norm_sq_missedScores]
  norm_num

omit [DecidableEq k] in
/-- The loss with one sine unit alone at work. -/
theorem networkLoss_other_unit (wave_ne : wave ≠ 0) (there : l) (size : ℝ) :
    networkLoss decay (0 : CommonWeights k) (size • sineWeights wave there) =
      442320 + floorAt √4656 decay size := by
  have held := inner_missedScores_sineWeights wave_ne there
  rw [otherScores_sineWeights] at held
  have flat := roadsLoss_unit (two := commonScores (k := k)) (decay := decay) (top := size) held
    (realSize_sineDivisions wave_ne) (realSize_cosineSummand wave_ne)
    (realSize_sineCandidate wave_ne) there (norm_roadScores_le_cube commonCut)
  rw [networkLoss_eq, roadsLoss_comm]
  refine flat.trans ?_
  rw [norm_sq_missedScores]
  norm_num

/-- Without a weight decay the rest size to the third power is the gain. -/
lemma IsRestSize.cube_eq {gain top : ℝ} (rests : IsRestSize gain 0 top) : top ^ 3 = gain := by
  linarith [(mul_eq_zero.1 rests.2.1).resolve_left rests.1.ne']

/-- **Without a weight decay the Legendre unit takes twice as much of the loss as a sine**, `4656`
of `442320` against `2328`, and its product is `√2` times as large. -/
theorem losses_without_decay (wave_ne : wave ≠ 0) (rests : IsRestSize √9312 0 commonSize)
    (rests' : IsRestSize √4656 0 otherSize) (here : k) (there : l) :
    networkLoss 0 (commonSize • legendreWeights here) (0 : OtherWeights l) = 442320 - 4656 ∧
      networkLoss 0 (0 : CommonWeights k) (otherSize • sineWeights wave there) = 442320 - 2328 ∧
        ‖commonScores (commonSize • legendreWeights here)‖ = √9312 ∧
          ‖otherScores (otherSize • sineWeights wave there)‖ = √4656 := by
  have value {gain top square : ℝ} (rests : IsRestSize gain 0 top) (same : gain ^ 2 = square) :
      floorAt gain 0 top = -(square / 2) := by
    rw [floorAt, show top ^ 6 = (top ^ 3) ^ 2 by ring, rests.cube_eq, ← same]
    ring
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [networkLoss_common_unit, value rests (Real.sq_sqrt (by norm_num))]
    norm_num
  · rw [networkLoss_other_unit wave_ne, value rests' (Real.sq_sqrt (by norm_num))]
    norm_num
  · rw [(line_common here).products, norm_smul, norm_commonScores_legendreWeights, mul_one,
      rests.cube_eq, Real.norm_of_nonneg (Real.sqrt_nonneg _)]
  · rw [(line_other wave_ne there).products, norm_smul, norm_otherScores_sineWeights wave_ne,
      mul_one, rests'.cube_eq, Real.norm_of_nonneg (Real.sqrt_nonneg _)]

/-- What some scores take off the loss is bounded by what they hold for their size. -/
lemma half_sq_ge {scores : Scores} {gain : ℝ} (held : ⟪missedScores, scores⟫_ℝ ≤ gain * ‖scores‖) :
    442320 - gain ^ 2 / 2 ≤ 1 / 2 * ‖scores - missedScores‖ ^ 2 := by
  rw [norm_sub_sq_real, norm_sq_missedScores, real_inner_comm]
  nlinarith [sq_nonneg (gain - ‖scores‖)]

/-- **No single product of the common road takes more than `4656` off the loss.** -/
theorem product_loss_ge_common (numerator : ZMod 97 → ℝ) (denominator : (ZMod 97)ˣ → ℝ)
    (sums : ZMod 97 × ZMod 97 → ℝ) : 442320 - 4656 ≤
      1 / 2 * ‖product commonCut numerator denominator sums - missedScores‖ ^ 2 := by
  refine le_trans (le_of_eq ?_) (half_sq_ge (gain := √9312) ?_)
  · rw [Real.sq_sqrt (by norm_num)]
    norm_num
  · rw [norm_product]
    exact inner_missedScores_common_le _ _ _

/-- **No single product of the other road takes more than `2328` off the loss**, with real
weights. -/
theorem product_loss_ge_other (divisions : Pair → ℝ) (summand candidate : ZMod 97 → ℝ) :
    442320 - 2328 ≤
      1 / 2 * ‖product otherCut divisions summand candidate - missedScores‖ ^ 2 := by
  refine le_trans (le_of_eq ?_) (half_sq_ge (gain := √4656) ?_)
  · rw [Real.sq_sqrt (by norm_num)]
    norm_num
  · rw [norm_product]
    exact inner_missedScores_other_le _ _ _

/-- With the larger gain the floor at the rest size is the lower one. -/
lemma floorAt_lt {gain gain' top top' : ℝ} (larger : gain' < gain)
    (rests : IsRestSize gain decay top) (rests' : IsRestSize gain' decay top') :
    floorAt gain decay top < floorAt gain' decay top' := by
  have above : decay < gain * top' - top' ^ 4 := by
    rw [← rests'.2.1]
    linarith [mul_pos (sub_pos.2 larger) rests'.1]
  have order := rests.lt_of_grows above
  have squeezed : gain ≤ (top + top') * (top ^ 2 + top' ^ 2) := by
    rw [← rests.2.1] at above
    refine le_of_mul_le_mul_right ?_ (sub_pos.2 order)
    linarith
  have same : floorAt gain decay top' - floorAt gain decay top = (top' - top) ^ 2 *
      (1 / 2 * (top' + top) ^ 2 * (top' ^ 2 + 2 * top ^ 2) - gain * (top' + top / 2)) := by
    rw [floorAt, floorAt, ← rests.2.1]
    ring
  have half : 0 ≤ 1 / 2 * (top' + top) ^ 2 * (top' ^ 2 + 2 * top ^ 2) -
      gain * (top' + top / 2) := by
    have cubes := pow_le_pow_left₀ rests'.1.le order.le 3
    have := mul_le_mul_of_nonneg_right squeezed
      (by linarith [rests.1, rests'.1] : 0 ≤ top' + top / 2)
    have := mul_nonneg (add_pos rests.1 rests'.1).le (sub_nonneg.2 cubes)
    linarith
  have lower := mul_nonneg (sq_nonneg (top' - top)) half
  rw [← same] at lower
  have drop : floorAt gain decay top' = floorAt gain' decay top' - (gain - gain') * top' ^ 3 := by
    rw [floorAt, floorAt]
    ring
  have := mul_pos (sub_pos.2 larger) (pow_pos rests'.1 3)
  linarith

/-- **At every weight decay at which both have a rest size, the Legendre unit alone has a lower loss
than one sine unit alone.** -/
theorem common_unit_deeper (wave_ne : wave ≠ 0) (rests : IsRestSize √9312 decay commonSize)
    (rests' : IsRestSize √4656 decay otherSize) (here : k) (there : l) :
    networkLoss decay (commonSize • legendreWeights here) (0 : OtherWeights l) <
      networkLoss decay (0 : CommonWeights k) (otherSize • sineWeights wave there) := by
  rw [networkLoss_common_unit, networkLoss_other_unit wave_ne]
  have := floorAt_lt (Real.sqrt_lt_sqrt (by norm_num) (by norm_num)) rests rests'
  linarith

/-- At the decay `1` both states with one steepest unit are local minima of one network, and that of
the common road is the deeper one. -/
example : ∃ size size' : ℝ, 0 < size ∧ 0 < size' ∧
    IsLocalMin (fun place : CommonWeights (Fin 2) × OtherWeights (Fin 3) =>
      networkLoss 1 place.1 place.2) (size • legendreWeights 0, 0) ∧
    IsLocalMin (fun place : OtherWeights (Fin 3) × CommonWeights (Fin 2) =>
      networkLoss 1 place.2 place.1) (size' • sineWeights 4 0, 0) ∧
    networkLoss 1 (size • legendreWeights (0 : Fin 2)) (0 : OtherWeights (Fin 3)) <
      networkLoss 1 (0 : CommonWeights (Fin 2)) (size' • sineWeights 4 (0 : Fin 3)) := by
  have wave_ne : (4 : ZMod 97) ≠ 0 := by decide
  obtain ⟨⟨size, rests⟩, size', rests'⟩ := exists_rests (decay := 1) (by norm_num) (by norm_num)
  exact ⟨size, size', rests.1, rests'.1, common_unit_minimum one_pos rests 0,
    other_unit_minimum wave_ne one_pos rests' 0, common_unit_deeper wave_ne rests rests' 0 0⟩

/-- Without a weight decay the same states exist and are no minima. -/
example : ∃ size : ℝ, 0 < size ∧
    networkLoss 0 (size • legendreWeights (0 : Fin 2)) (0 : OtherWeights (Fin 3)) = 437664 ∧
    ¬ IsLocalMin (fun place : CommonWeights (Fin 2) × OtherWeights (Fin 3) =>
      networkLoss 0 place.1 place.2) (size • legendreWeights 0, 0) := by
  obtain ⟨⟨size, rests⟩, size', rests'⟩ := exists_rests (decay := 0) (by norm_num) (by norm_num)
  refine ⟨size, rests.1, ?_, common_unit_not_minimum size 0⟩
  rw [(losses_without_decay (wave := 4) (by decide) rests rests' (0 : Fin 2) (0 : Fin 3)).1]
  norm_num

/-- At the decay `1` one Legendre unit of the size `4` has a lower loss than the standstill. -/
example : networkLoss 1 ((4 : ℝ) • legendreWeights (0 : Fin 2)) (0 : OtherWeights (Fin 3)) <
    442320 := by
  have steep := sqrt_common_bounds.1
  norm_num [networkLoss_common_unit, floorAt] at steep ⊢
  linarith

end Transformer.TwoBases.TwoRoads
