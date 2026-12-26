module

public import Mathlib.Analysis.Calculus.Deriv.Prod
public import Transformer.TwoBases.TableAtRest.SeenLoss

/-!
# Gradient flow of a layer of product units with weight decay

Source: `experiments/capri_milli_convergence/task.md`, *What is known*. All weights of the layer move
at once, each against its own derivative of loss plus decay.

* `weightsPairing`: the sum of the products of the weights of two layers.
* `movedScores`: how the scores move when the weights move in a direction.
* `hasDerivAt_objective`: the derivative of loss plus decay in any direction.
* `IsRestPoint`: it is `0` in every direction.
* `IsDescent`: the weights move so that their velocity, paired with any direction, is minus that
  derivative.
* `hasDerivAt_squaresOf`: along the flow the squares of one unit change by six times what the loss
  pulls at its own scores, less twice the decay.

It is gradient flow on the full loss, and not AdamW on batches.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset Filter Topology

variable {k G : Type*} [Fintype k]

/-- How the scores of a layer move when its weights move in a direction. -/
def movedScores (weights direction : Weights k G) : Scores G := fun x c q =>
  ∑ j, (unitProduct (direction.1 j) (weights.2.1 j) (weights.2.2 j) x c q +
    unitProduct (weights.1 j) (direction.2.1 j) (weights.2.2 j) x c q +
    unitProduct (weights.1 j) (weights.2.1 j) (direction.2.2 j) x c q)

variable [Fintype G]

/-- The sum of the products of the weights of two layers. -/
def weightsPairing (first second : Weights k G) : ℝ :=
  ∑ j, ∑ x, (first.1 j x * second.1 j x + first.2.1 j x * second.2.1 j x +
    first.2.2 j x * second.2.2 j x)

variable {loss : Scores G → ℝ} {decay : ℝ}

/-- **The derivative of loss plus decay in a direction of the weights.** -/
theorem hasDerivAt_objective {weights : Weights k G}
    (smooth : DifferentiableAt ℝ loss (layerScores weights)) (direction : Weights k G) :
    HasDerivAt (fun height : ℝ => objective loss decay (weights + height • direction))
      (fderiv ℝ loss (layerScores weights) (movedScores weights direction) +
        decay * weightsPairing weights direction) 0 := by
  have line : ∀ start slope : ℝ, HasDerivAt (fun height : ℝ => start + height * slope) slope 0 :=
    fun start slope => by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const slope).const_add start
  have scores : HasDerivAt (fun height : ℝ => layerScores (weights + height • direction))
      (movedScores weights direction) 0 := by
    refine hasDerivAt_pi.mpr fun x => hasDerivAt_pi.mpr fun c => hasDerivAt_pi.mpr fun q => ?_
    simp only [layerScores, movedScores, unitProduct]
    refine HasDerivAt.fun_sum fun j _ => ?_
    refine (((line (weights.1 j x) (direction.1 j x)).mul
      (line (weights.2.1 j c) (direction.2.1 j c))).mul
        (line (weights.2.2 j q) (direction.2.2 j q))).congr_deriv ?_
    simp only [Pi.mul_apply, zero_mul, add_zero]
    ring
  have squares : HasDerivAt (fun height : ℝ => layerSquares (weights + height • direction))
      (2 * weightsPairing weights direction) 0 := by
    simp only [layerSquares, unitSquares, weightsPairing, mul_sum]
    refine HasDerivAt.fun_sum fun j _ => HasDerivAt.fun_sum fun x _ => ?_
    refine ((((line (weights.1 j x) (direction.1 j x)).pow 2).add
      ((line (weights.2.1 j x) (direction.2.1 j x)).pow 2)).add
        ((line (weights.2.2 j x) (direction.2.2 j x)).pow 2)).congr_deriv ?_
    simp only [zero_mul, add_zero]
    push_cast
    ring
  have here : weights + (0 : ℝ) • direction = weights := by rw [zero_smul, add_zero]
  have falls : HasDerivAt (fun height : ℝ => loss (layerScores (weights + height • direction)))
      (fderiv ℝ loss (layerScores weights) (movedScores weights direction)) 0 :=
    HasFDerivAt.comp_hasDerivAt (0 : ℝ) (by rw [here]; exact smooth.hasFDerivAt) scores
  refine (falls.add (squares.const_mul (decay / 2))).congr_deriv ?_
  ring

/-- **The weights are at rest**: loss plus decay has no slope in any direction. -/
def IsRestPoint (loss : Scores G → ℝ) (decay : ℝ) (weights : Weights k G) : Prop :=
  ∀ direction, fderiv ℝ loss (layerScores weights) (movedScores weights direction) +
    decay * weightsPairing weights direction = 0

/-- **Gradient flow on loss plus decay**, all weights at once: at every time from `0` on the weights
have a velocity, and its pairing with any direction is minus the derivative in that direction. -/
def IsDescent (loss : Scores G → ℝ) (decay : ℝ) (flow : ℝ → Weights k G) : Prop :=
  ∀ t, 0 ≤ t → ∃ velocity, HasDerivAt flow velocity t ∧ ∀ direction,
    weightsPairing velocity direction =
      -(fderiv ℝ loss (layerScores (flow t)) (movedScores (flow t) direction) +
        decay * weightsPairing (flow t) direction)

/-- The weights of one unit, with `0` for all others. -/
def onlyUnit [DecidableEq k] (weights : Weights k G) (unit : k) : Weights k G :=
  (fun j => if j = unit then weights.1 unit else 0, fun j => if j = unit then weights.2.1 unit else 0,
    fun j => if j = unit then weights.2.2 unit else 0)

/-- The scores of one unit in a layer. -/
def scoresOf (weights : Weights k G) (unit : k) : Scores G :=
  unitProduct (weights.1 unit) (weights.2.1 unit) (weights.2.2 unit)

/-- The squares of the weights of one unit in a layer. -/
def squaresOf (weights : Weights k G) (unit : k) : ℝ :=
  unitSquares (weights.1 unit) (weights.2.1 unit) (weights.2.2 unit)

omit [Fintype G] in
/-- A unit that grows in all its weights moves its own scores at three times their size. -/
lemma movedScores_onlyUnit [DecidableEq k] (weights : Weights k G) (unit : k) :
    movedScores weights (onlyUnit weights unit) = (3 : ℝ) • scoresOf weights unit := by
  ext x c q
  simp only [movedScores, onlyUnit, unitProduct, Pi.smul_apply, scoresOf, smul_eq_mul]
  rw [Fintype.sum_eq_single unit fun j other => by simp [other]]
  simp only [ite_true]
  ring

lemma weightsPairing_onlyUnit [DecidableEq k] (first second : Weights k G) (unit : k) :
    weightsPairing first (onlyUnit second unit) = ∑ x, (first.1 unit x * second.1 unit x +
      first.2.1 unit x * second.2.1 unit x + first.2.2 unit x * second.2.2 unit x) := by
  simp only [weightsPairing, onlyUnit]
  rw [Fintype.sum_eq_single unit fun j other => by simp [other]]
  simp only [ite_true]

/-- **How the squares of one unit change along the flow**: the loss pulls at the unit's own scores
with weight six, and the decay takes twice its part. The other units come in only through the slope
of the loss. -/
theorem hasDerivAt_squaresOf {flow : ℝ → Weights k G} (descent : IsDescent loss decay flow)
    (unit : k) {t : ℝ} (after : 0 ≤ t) : HasDerivAt (fun s => squaresOf (flow s) unit)
      (-6 * fderiv ℝ loss (layerScores (flow t)) (scoresOf (flow t) unit) -
        2 * decay * squaresOf (flow t) unit) t := by
  classical
  obtain ⟨velocity, moves, law⟩ := descent t after
  have own := law (onlyUnit (flow t) unit)
  rw [movedScores_onlyUnit, map_smul, smul_eq_mul, weightsPairing_onlyUnit,
    weightsPairing_onlyUnit] at own
  have left : ∀ x, HasDerivAt (fun s => (flow s).1 unit x) (velocity.1 unit x) t := fun x =>
    hasDerivAt_pi.mp (hasDerivAt_pi.mp moves.fst unit) x
  have right : ∀ x, HasDerivAt (fun s => (flow s).2.1 unit x) (velocity.2.1 unit x) t := fun x =>
    hasDerivAt_pi.mp (hasDerivAt_pi.mp moves.snd.fst unit) x
  have out : ∀ x, HasDerivAt (fun s => (flow s).2.2 unit x) (velocity.2.2 unit x) t := fun x =>
    hasDerivAt_pi.mp (hasDerivAt_pi.mp moves.snd.snd unit) x
  have total : HasDerivAt (fun s => squaresOf (flow s) unit)
      (∑ x, 2 * (velocity.1 unit x * (flow t).1 unit x + velocity.2.1 unit x * (flow t).2.1 unit x +
        velocity.2.2 unit x * (flow t).2.2 unit x)) t := by
    simp only [squaresOf, unitSquares]
    refine HasDerivAt.fun_sum fun x _ => ?_
    refine ((((left x).pow 2).add ((right x).pow 2)).add ((out x).pow 2)).congr_deriv ?_
    push_cast
    ring
  refine total.congr_deriv ?_
  rw [← mul_sum, own]
  have squares : ∑ x, ((flow t).1 unit x * (flow t).1 unit x + (flow t).2.1 unit x *
      (flow t).2.1 unit x + (flow t).2.2 unit x * (flow t).2.2 unit x) = squaresOf (flow t) unit :=
    sum_congr rfl fun x _ => by ring
  rw [squares]
  ring

end Transformer.TwoBases.TableAtRest
