module

public import Mathlib.Analysis.Complex.ExponentialBounds
public import Mathlib.Topology.Order.Compact
public import Transformer.TwoBases.TableAtRest.CrossLayer
public import Transformer.TwoBases.TableAtRest.Wall

/-!
# A local minimum with weights, for the hypotheses

Source: the hypotheses of `Weights.lean` and `Wall.lean`, which speak of a layer at a local minimum.
Loss plus decay has a least value, and with every pair of five numbers seen and a small decay a layer
without weights does not have it, for the plain table is better.

* `exists_least`: some layer has the least loss plus decay, for a continuous loss that is never
  negative and a positive decay.
* `exists_least_ne_zero`: for five numbers, the mean cross-entropy and the decay `1 / 100` it has
  weights.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset Filter Topology
open Transformer.DirichletClocks (crossEntropy crossEntropy_nonneg)

variable {k G : Type*} [Fintype k] [Fintype G]

/-- One weight is at most the root of all squares. -/
lemma norm_le_sqrt_squares (weights : Weights k G) : ‖weights‖ ≤ √(layerSquares weights) := by
  have each : ∀ j x, weights.1 j x ^ 2 ≤ layerSquares weights ∧
      weights.2.1 j x ^ 2 ≤ layerSquares weights ∧ weights.2.2 j x ^ 2 ≤ layerSquares weights :=
    fun j x => by
      have one := single_le_sum (f := fun x => weights.1 j x ^ 2 + weights.2.1 j x ^ 2 +
        weights.2.2 j x ^ 2) (fun _ _ => by positivity) (mem_univ x)
      have two := single_le_sum (f := fun j => unitSquares (weights.1 j) (weights.2.1 j)
        (weights.2.2 j)) (fun _ _ => sum_nonneg fun _ _ => by positivity) (mem_univ j)
      have total : weights.1 j x ^ 2 + weights.2.1 j x ^ 2 + weights.2.2 j x ^ 2 ≤
        layerSquares weights := one.trans two
      have first := sq_nonneg (weights.1 j x)
      have second := sq_nonneg (weights.2.1 j x)
      have third := sq_nonneg (weights.2.2 j x)
      exact ⟨by linarith, by linarith, by linarith⟩
  have part : ∀ function : k → G → ℝ, (∀ j x, function j x ^ 2 ≤ layerSquares weights) →
      ‖function‖ ≤ √(layerSquares weights) := fun function small =>
    (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).mpr fun j =>
      (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).mpr fun x => Real.abs_le_sqrt (small j x)
  exact max_le (part _ fun j x => (each j x).1)
    (max_le (part _ fun j x => (each j x).2.1) (part _ fun j x => (each j x).2.2))

/-- **Loss plus decay has a least value**, for a continuous loss that is never negative and a
positive decay. -/
theorem exists_least {loss : Scores G → ℝ} (continuous : Continuous loss)
    (nonneg : ∀ scores, 0 ≤ loss scores) {decay : ℝ} (decays : 0 < decay) :
    ∃ least : Weights k G, ∀ other : Weights k G,
      objective loss decay least ≤ objective loss decay other := by
  have whole : Continuous (objective (k := k) loss decay) := by
    unfold objective
    exact (continuous.comp continuous_layerScores).add (continuous_const.mul continuous_layerSquares)
  have grows : Tendsto (fun weights : Weights k G => decay / 2 * ‖weights‖ ^ 2)
      (cocompact (Weights k G)) atTop :=
    ((tendsto_pow_atTop two_ne_zero).comp (tendsto_norm_cocompact_atTop (E := Weights k G)))
      |>.const_mul_atTop (half_pos decays)
  refine whole.exists_forall_le (tendsto_atTop_mono (fun weights => ?_) grows)
  have squares := pow_le_pow_left₀ (norm_nonneg _) (norm_le_sqrt_squares weights) 2
  rw [Real.sq_sqrt (layerSquares_nonneg weights)] at squares
  exact (mul_le_mul_of_nonneg_left squares (half_pos decays).le).trans
    (le_add_of_nonneg_left (nonneg _))

/-- **A local minimum with weights**: for the pairs of five numbers, all seen, and the decay
`1 / 100`. -/
theorem exists_least_ne_zero : ∃ least : Weights (ZMod 5 × ZMod 5) (ZMod 5), least ≠ 0 ∧
    IsLocalMin (objective (seenLoss univ) (1 / 100)) least := by
  obtain ⟨least, low⟩ := exists_least (k := ZMod 5 × ZMod 5)
    (differentiable_seenLoss (univ : Finset (ZMod 5 × ZMod 5))).continuous
    (fun scores => div_nonneg (sum_nonneg fun pair _ => crossEntropy_nonneg _ _)
      (Nat.cast_nonneg _)) (show (0 : ℝ) < 1 / 100 by norm_num)
  refine ⟨least, fun zero => ?_, .of_forall low⟩
  have table := low (fullTable 1 1)
  have squares := squares_crossLayer (G := ZMod 5) 1 1 (first := 1) (second := 1) (by simp) (by simp)
  rw [crossLayer_one] at squares
  have none : layerSquares (0 : Weights (ZMod 5 × ZMod 5) (ZMod 5)) = 0 := by
    simp [layerSquares, unitSquares]
  have scores : ∀ x c q, layerScores (fullTable (G := ZMod 5) 1 1) x c q =
      if q = x + c then 1 else 0 := fun x c q => by
    rw [layerScores, Fintype.sum_eq_single (x, c) fun pair other => ?_]
    · simp [fullTable, unitProduct, peak]
    · rcases not_and_or.mp fun both => other (Prod.ext both.1 both.2) with h | h <;>
        simp [fullTable, unitProduct, peak, Ne.symm h]
  have silent : seenLoss (univ : Finset (ZMod 5 × ZMod 5)) (layerScores (0 : Weights
      (ZMod 5 × ZMod 5) (ZMod 5))) = Real.log 5 := by
    simp [seenLoss, crossEntropy, layerScores_zero, ZMod.card]
  have answered : seenLoss (univ : Finset (ZMod 5 × ZMod 5)) (layerScores (fullTable 1 1)) =
      Real.log (Real.exp 1 + 4) - 1 := by
    have each : ∀ pair : ZMod 5 × ZMod 5, crossEntropy (layerScores (fullTable (G := ZMod 5) 1 1)
        pair.1 pair.2) (pair.1 + pair.2) = Real.log (Real.exp 1 + 4) - 1 := fun pair => by
      simp only [crossEntropy, scores, ite_true]
      rw [← add_sum_erase _ _ (mem_univ (pair.1 + pair.2)), sum_congr rfl fun q member => by
        rw [ite_eq_right (ne_of_mem_erase member)]]
      simp [card_erase_of_mem, ZMod.card]
    rw [seenLoss, sum_congr rfl fun pair _ => each pair, sum_const, nsmul_eq_mul]
    exact mul_div_cancel_left₀ _ (by simp [ZMod.card])
  rw [zero, objective, objective, silent, answered, none, squares, ZMod.card] at table
  have gain : Real.log (Real.exp 1 + 4) - Real.log 5 ≤ (Real.exp 1 + 4) / 5 - 1 := by
    rw [← Real.log_div (by positivity) (by norm_num)]
    exact Real.log_le_sub_one_of_pos (by positivity)
  have euler := Real.exp_one_lt_three
  norm_num at table
  linarith

/-- The slope of the loss balances that of the decay at a layer with weights. -/
example : ∃ weights : Weights (ZMod 5 × ZMod 5) (ZMod 5), weights ≠ 0 ∧ ∀ unit direction,
    fderiv ℝ (seenLoss univ) (layerScores weights)
        (unitProduct (weights.1 unit) (weights.2.1 unit) direction) +
      1 / 100 * ∑ q, weights.2.2 unit q * direction q = 0 := by
  obtain ⟨least, loud, rest⟩ := exists_least_ne_zero
  exact ⟨least, loud, slope_out_of_rest (differentiable_seenLoss _ _) rest⟩

/-- Silent units beside a layer with weights. -/
example : ∃ weights : Weights (ZMod 5 × ZMod 5) (ZMod 5), weights ≠ 0 ∧
    IsLocalMin (objective (seenLoss univ) (1 / 100))
      (beside weights (0 : Weights (Fin 4) (ZMod 5))) := by
  obtain ⟨least, loud, rest⟩ := exists_least_ne_zero
  exact ⟨least, loud, isLocalMin_beside_zero univ_nonempty (by norm_num) rest⟩

end Transformer.TwoBases.TableAtRest
