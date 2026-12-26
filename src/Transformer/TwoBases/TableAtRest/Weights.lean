module

public import Mathlib.Analysis.Calculus.FDeriv.Basic
public import Mathlib.Analysis.Calculus.Deriv.Comp
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.LocalExtr.Basic
public import Mathlib.Analysis.Calculus.FDeriv.Pi

/-!
# Loss plus weight decay of a layer of product units with real weights

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3. A unit multiplies a
function of `x`, a function of `c` and a function of the candidate, as in `SelfFound` and
`TablePrice`. Here the weights are real numbers and may all move, so that one can ask whether some
weights are a local minimum.

* `Weights`: what the units `k` read of `x`, read of `c` and write.
* `layerScores`, `layerSquares`: the scores, and the sum of the squares of all weights.
* `objective`: any loss of the scores plus `decay / 2` times the squares.
* `slope_out_of_rest`: at a local minimum what a unit writes is held by the slope of the loss.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset Filter Topology

/-- Scores of a candidate for each pair. -/
abbrev Scores (G : Type*) := G → G → G → ℝ

/-- The weights of a layer: what each unit reads of the first number, what it reads of the second
and what it writes for the candidates. -/
abbrev Weights (k G : Type*) := (k → G → ℝ) × (k → G → ℝ) × (k → G → ℝ)

/-- The scores of one unit. -/
def unitProduct {G : Type*} (left right out : G → ℝ) : Scores G :=
  fun x c q => left x * right c * out q

section Layer

variable {k G : Type*} [Fintype k]

/-- The scores of a layer: the sum over its units. -/
def layerScores (weights : Weights k G) : Scores G :=
  fun x c q => ∑ j, unitProduct (weights.1 j) (weights.2.1 j) (weights.2.2 j) x c q

variable [Fintype G]

/-- The sum of the squares of the weights of one unit. -/
def unitSquares (left right out : G → ℝ) : ℝ := ∑ x, (left x ^ 2 + right x ^ 2 + out x ^ 2)

/-- The sum of the squares of all weights. -/
def layerSquares (weights : Weights k G) : ℝ :=
  ∑ j, unitSquares (weights.1 j) (weights.2.1 j) (weights.2.2 j)

/-- **Loss plus decay**: the loss of the scores and `decay / 2` times the squares of all weights. -/
noncomputable def objective (loss : Scores G → ℝ) (decay : ℝ) (weights : Weights k G) : ℝ :=
  loss (layerScores weights) + decay / 2 * layerSquares weights

omit [Fintype G] in
lemma continuous_layerScores : Continuous (layerScores (k := k) (G := G)) := by
  unfold layerScores unitProduct
  fun_prop

lemma continuous_layerSquares : Continuous (layerSquares (k := k) (G := G)) := by
  unfold layerSquares unitSquares
  fun_prop

variable {loss : Scores G → ℝ} {decay : ℝ} {weights : Weights k G}

/-- A loss along a line has the slope there that its derivative says. -/
lemma hasDerivAt_line (smooth : DifferentiableAt ℝ loss (layerScores weights))
    (direction : Scores G) : HasDerivAt
      (fun height : ℝ => loss (layerScores weights + height • direction))
      (fderiv ℝ loss (layerScores weights) direction) 0 := by
  have line : HasDerivAt (fun height : ℝ => layerScores weights + height • direction) direction 0 :=
    by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const direction).const_add (layerScores weights)
  exact HasFDerivAt.comp_hasDerivAt (0 : ℝ)
    (by simpa using smooth.hasFDerivAt) line

variable [DecidableEq k]

/-- What one unit writes, moved in a direction. -/
def moveOut (weights : Weights k G) (unit : k) (direction : G → ℝ) (height : ℝ) : Weights k G :=
  (weights.1, weights.2.1, fun j q =>
    if j = unit then weights.2.2 j q + height * direction q else weights.2.2 j q)

omit [Fintype G] [Fintype k] in
lemma continuous_moveOut (unit : k) (direction : G → ℝ) :
    Continuous (moveOut weights unit direction) := by
  unfold moveOut
  refine continuous_const.prodMk (continuous_const.prodMk ?_)
  refine continuous_pi fun j => continuous_pi fun q => ?_
  split_ifs <;> fun_prop

omit [Fintype G] in
lemma scores_moveOut (unit : k) (direction : G → ℝ) (height : ℝ) :
    layerScores (moveOut weights unit direction height) = layerScores weights +
      height • unitProduct (weights.1 unit) (weights.2.1 unit) direction := by
  ext x c q
  simp only [layerScores, moveOut, unitProduct, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  rw [← sub_eq_iff_eq_add', ← sum_sub_distrib, Fintype.sum_eq_single unit fun j other => by
    rw [ite_eq_right other, sub_self], ite_eq_left rfl]
  ring

lemma squares_moveOut (unit : k) (direction : G → ℝ) (height : ℝ) :
    layerSquares (moveOut weights unit direction height) = layerSquares weights +
      (height * (2 * ∑ q, weights.2.2 unit q * direction q) +
        height ^ 2 * ∑ q, direction q ^ 2) := by
  simp only [layerSquares, moveOut]
  rw [← sub_eq_iff_eq_add', ← sum_sub_distrib, Fintype.sum_eq_single unit fun j other => by
    simp only [ite_eq_right other, sub_self], unitSquares, unitSquares, ← sum_sub_distrib, mul_sum,
    mul_sum, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun q _ => ?_
  rw [ite_eq_left rfl]
  ring

/-- **At a local minimum the loss holds up what a unit writes**: moved in any direction, the slope
of the loss balances that of the decay. -/
theorem slope_out_of_rest (smooth : DifferentiableAt ℝ loss (layerScores weights))
    (rest : IsLocalMin (objective loss decay) weights) (unit : k) (direction : G → ℝ) :
    fderiv ℝ loss (layerScores weights)
        (unitProduct (weights.1 unit) (weights.2.1 unit) direction) +
      decay * ∑ q, weights.2.2 unit q * direction q = 0 := by
  have here : moveOut weights unit direction 0 = weights := by
    refine Prod.ext rfl (Prod.ext rfl ?_)
    ext j q
    simp [moveOut]
  have least : IsLocalMin (fun height : ℝ =>
      objective loss decay (moveOut weights unit direction height)) 0 := by
    have h := IsLocalMin.comp_continuous (g := moveOut weights unit direction) (b := 0)
      (f := objective loss decay) (by rwa [here])
      (continuous_moveOut unit direction).continuousAt
    exact h
  have square : HasDerivAt (fun height : ℝ => height ^ 2) 0 0 := by simpa using hasDerivAt_pow 2 (0 : ℝ)
  have moves := (hasDerivAt_line smooth
      (unitProduct (weights.1 unit) (weights.2.1 unit) direction)).add
    (((((hasDerivAt_id (0 : ℝ)).mul_const (2 * ∑ q, weights.2.2 unit q * direction q)).add
      (square.mul_const (∑ q, direction q ^ 2))).const_add (layerSquares weights)).const_mul
        (decay / 2))
  have zero := least.hasDerivAt_eq_zero (moves.congr_of_eventuallyEq (.of_forall fun height => by
    simp only [objective, scores_moveOut, squares_moveOut, Pi.add_apply, id]))
  rw [← zero]
  ring

end Layer

end Transformer.TwoBases.TableAtRest
