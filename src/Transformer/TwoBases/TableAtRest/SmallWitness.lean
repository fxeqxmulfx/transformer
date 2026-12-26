module

public import Transformer.TwoBases.TableAtRest.SmallUnits

/-!
# The slope of the training loss, and a flow by formula

Source: the hypotheses of `SmallUnits.lean`.

* `fderiv_seenLoss`: the slope of the mean cross-entropy along a change of the scores is the mean,
  over the seen pairs, of the change that softmax expects less the change at the answer.
* `isDescent_even`: units whose three functions are constants give every candidate the same score. By
  symmetry the loss does not pull at them when every pair is seen, and the decay shrinks them: that
  is a solution of the gradient flow.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset Filter Topology
open Transformer.DirichletClocks (crossEntropy sum_exp_pos)

/-- The slope of the cross-entropy along a line of scores. -/
lemma hasDerivAt_crossEntropy_line {ι : Type*} [Fintype ι] (scores change : ι → ℝ) (answer : ι) :
    HasDerivAt (fun height : ℝ => crossEntropy (scores + height • change) answer)
      ((∑ q, Real.exp (scores q) * change q) / ∑ q, Real.exp (scores q) - change answer) 0 := by
  have line : ∀ q, HasDerivAt (fun height : ℝ => scores q + height * change q) (change q) 0 :=
    fun q => by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (change q)).const_add (scores q)
  have total : HasDerivAt (fun height : ℝ => ∑ q, Real.exp (scores q + height * change q))
      (∑ q, Real.exp (scores q) * change q) 0 :=
    (HasDerivAt.fun_sum fun q _ => (line q).exp).congr_deriv (by simp)
  have logs := total.log (by simpa using (sum_exp_pos scores answer).ne')
  refine (logs.sub (line answer)).congr_deriv ?_
  simp

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- **The slope of the training loss.** -/
theorem fderiv_seenLoss (seen : Finset (G × G)) (scores change : Scores G) :
    fderiv ℝ (seenLoss seen) scores change =
      (∑ pair ∈ seen, ((∑ q, Real.exp (scores pair.1 pair.2 q) * change pair.1 pair.2 q) /
        ∑ q, Real.exp (scores pair.1 pair.2 q) - change pair.1 pair.2 (pair.1 + pair.2))) /
          #seen :=
  (hasDerivAt_line (differentiable_seenLoss seen scores) change).unique
    ((HasDerivAt.fun_sum fun pair _ => hasDerivAt_crossEntropy_line (scores pair.1 pair.2)
      (change pair.1 pair.2) (pair.1 + pair.2)).div_const _)

variable {k : Type*} [Fintype k]

/-- Units whose three functions are all the constant `1`. -/
def evenUnits (k G : Type*) : Weights k G := (fun _ _ => 1, fun _ _ => 1, fun _ _ => 1)

/-- With every pair seen the loss does not pull at units that are constants. -/
lemma slope_even_eq_zero (size : ℝ) (direction : Weights k G) :
    fderiv ℝ (seenLoss univ) (layerScores (size • evenUnits k G))
      (movedScores (size • evenUnits k G) direction) = 0 := by
  have nonempty : (Fintype.card G : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  rw [fderiv_seenLoss]
  have split : ∀ x c q : G, movedScores (size • evenUnits k G) direction x c q =
      ∑ j, (direction.1 j x * size * size + size * direction.2.1 j c * size) +
        ∑ j, size * size * direction.2.2 j q := fun x c q => by
    rw [← sum_add_distrib]
    simp [movedScores, evenUnits, unitProduct]
  have flat : ∀ x c q : G, layerScores (size • evenUnits k G) x c q =
      layerScores (size • evenUnits k G) 0 0 0 := fun x c q => by
    simp [layerScores, evenUnits, unitProduct]
  have term : ∀ pair : G × G, (∑ q, Real.exp (layerScores (size • evenUnits k G) pair.1 pair.2 q) *
      movedScores (size • evenUnits k G) direction pair.1 pair.2 q) /
        ∑ q, Real.exp (layerScores (size • evenUnits k G) pair.1 pair.2 q) -
          movedScores (size • evenUnits k G) direction pair.1 pair.2 (pair.1 + pair.2) =
      (∑ q, ∑ j, size * size * direction.2.2 j q) / Fintype.card G -
        ∑ j, size * size * direction.2.2 j (pair.1 + pair.2) := fun pair => by
    have positive := Real.exp_pos (layerScores (size • evenUnits k G) 0 0 0)
    simp only [flat, split]
    rw [← mul_sum, sum_const, card_univ, nsmul_eq_mul, mul_comm (Fintype.card G : ℝ),
      mul_div_mul_left _ _ positive.ne', sum_add_distrib, sum_const, card_univ, nsmul_eq_mul,
      add_div, mul_div_cancel_left₀ _ nonempty]
    ring
  rw [sum_congr rfl fun pair _ => term pair, sum_sub_distrib, sum_const, card_univ,
    Fintype.card_prod, Fintype.sum_prod_type]
  have rows : ∀ x : G, ∑ c, ∑ j, size * size * direction.2.2 j (x + c) =
      ∑ q, ∑ j, size * size * direction.2.2 j q := fun x =>
    Equiv.sum_comp (Equiv.addLeft x) fun q => ∑ j, size * size * direction.2.2 j q
  rw [sum_congr rfl fun x _ => rows x, sum_const, card_univ, nsmul_eq_mul, nsmul_eq_mul]
  push_cast
  rw [mul_assoc, mul_div_cancel₀ _ nonempty, sub_self, zero_div]

/-- **Units that are constants shrink by the decay alone**, with every pair seen. -/
theorem isDescent_even (decay size : ℝ) : IsDescent (seenLoss (univ : Finset (G × G))) decay
    fun t => (size * Real.exp (-(decay * t))) • evenUnits k G := fun t _ => by
  refine ⟨(-decay * (size * Real.exp (-(decay * t)))) • evenUnits k G, ?_, fun direction => ?_⟩
  · refine HasDerivAt.smul_const ?_ _
    refine ((((hasDerivAt_id t).const_mul decay).neg.exp).const_mul size).congr_deriv ?_
    simp only [Pi.neg_apply, id]
    ring
  · rw [slope_even_eq_zero, zero_add, weightsPairing, weightsPairing, mul_sum, ← sum_neg_distrib]
    refine sum_congr rfl fun j _ => ?_
    rw [mul_sum, ← sum_neg_distrib]
    refine sum_congr rfl fun x _ => ?_
    simp only [Prod.smul_fst, Prod.smul_snd, Pi.smul_apply, smul_eq_mul]
    ring

/-- Two units of the size `1 / 2` on the pairs of five numbers die at the decay `1`. -/
example : Tendsto (fun t : ℝ => squaresOf ((1 / 2 * Real.exp (-(1 * t))) •
    evenUnits (Fin 2) (ZMod 5)) 1) atTop (𝓝 0) :=
  IsDescent.small_unit_dies (isDescent_even 1 (1 / 2)) univ_nonempty one_pos (by
    norm_num [squaresOf, unitSquares, evenUnits, ZMod.card])

end Transformer.TwoBases.TableAtRest
