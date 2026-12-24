module

public import Transformer.Grokking.Protocol.AdamConvergence.LojasiewiczOrthant
public import Transformer.Grokking.Protocol.AdamConvergence.LojasiewiczPieces
public import Transformer.Landscape.SaddleAvoidance.Lojasiewicz

/-!
# The Łojasiewicz gradient inequality of the loss that AdamW penalizes

Source: `review/flat_spectrum.md`, items WD13 and WD17: the limits of AdamW with weight decay
`decay > 0` and `ε > 0` are the critical points of `loss + ε Σ h` in the open box
`decay |x i| < 1`, where `h(t) = -|t| - log(1 - decay |t|) / decay` (`adamPenalty`). For the
inequality of one analytic function: `lojasiewicz1963propriete`.

For a loss that is analytic at a point of the box, `loss + ε Σ h` satisfies

    |F x - F point| ^ exponent ≤ constant * ‖∇ F x‖,   1/2 ≤ exponent < 1,

for all `x` near the point (`exists_gradient_inequality_add_adamPenalty`), although `h` is not
analytic at `0` (`not_analyticAt_adamPenalty_zero`) and a limit of AdamW may have zero coordinates.

The proof. For each of the `2 ^ |ι|` choices of signs replace `h` by its analytic extension `h_i`
from the half-line of the sign of coordinate `i` (`signedPenalty`). The sum
`loss + ε Σ h_i` is analytic at every point of the box
(`analyticAt_add_signedPenalty`), and on the closed orthant of the signs it has the value and the
gradient of `loss + ε Σ h`, because `h_i` has the value and the derivative of `h` on its closed
half-line (`gradient_add_adamPenalty_eq`). The orthants are closed and cover the space, so
`exists_gradient_inequality_of_finite_pieces` takes the largest of the `2 ^ |ι|` exponents and the
sum of the `2 ^ |ι|` constants.

`exists_isLojasiewiczAt_add_adamPenalty` is the same inequality above the level of the point, in
the form `IsLojasiewiczAt` that the convergence theorems of `Landscape.SaddleAvoidance` use.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology Transformer.Grokking.FlatSpectrum.Training
open Transformer.Landscape.SaddleAvoidance (IsLojasiewiczAt)

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ} {eps decay : ℝ}
  {point : EuclideanSpace ℝ ι}

/-- The derivative of a loss plus a function of each coordinate. -/
theorem hasFDerivAt_add_sum_coordinates {scalar : ι → ℝ → ℝ} {slope : ι → ℝ}
    (smooth : DifferentiableAt ℝ loss point)
    (slopes : ∀ coordinate, HasDerivAt (scalar coordinate) (slope coordinate) (point coordinate)) :
    HasFDerivAt (fun nearby : EuclideanSpace ℝ ι =>
        loss nearby + eps * ∑ coordinate, scalar coordinate (nearby coordinate))
      (fderiv ℝ loss point + eps • ∑ coordinate, slope coordinate •
        (EuclideanSpace.proj coordinate : EuclideanSpace ℝ ι →L[ℝ] ℝ)) point := by
  refine smooth.hasFDerivAt.fun_add (HasFDerivAt.const_mul ?_ eps)
  exact HasFDerivAt.fun_sum fun coordinate _ =>
    HasDerivAt.comp_hasFDerivAt (f := fun nearby : EuclideanSpace ℝ ι => nearby coordinate) point
      (slopes coordinate) (EuclideanSpace.proj coordinate : EuclideanSpace ℝ ι →L[ℝ] ℝ).hasFDerivAt

/-- **The penalized loss with the extended penalties is analytic** at every point of the open box
at which the loss is analytic, for every choice of signs. -/
theorem analyticAt_add_signedPenalty (analytic : AnalyticAt ℝ loss point) (decay_pos : 0 < decay)
    (inside : ∀ coordinate, decay * |point coordinate| < 1) (signs : ι → ℤˣ) :
    AnalyticAt ℝ (fun nearby : EuclideanSpace ℝ ι =>
      loss nearby + eps * ∑ coordinate, signedPenalty decay (signs coordinate)
        (nearby coordinate)) point := by
  refine analytic.fun_add (analyticAt_const.fun_mul
    (Finset.analyticAt_fun_sum _ fun coordinate _ => ?_))
  have below := (mul_le_mul_of_nonneg_left
    (sign_mul_le_abs (signs coordinate) (point coordinate)) decay_pos.le).trans_lt
      (inside coordinate)
  exact (analyticAt_signedPenalty below).comp
    (f := fun nearby : EuclideanSpace ℝ ι => nearby coordinate)
    ((EuclideanSpace.proj coordinate : EuclideanSpace ℝ ι →L[ℝ] ℝ).analyticAt point)

/-- **On a closed orthant the penalized loss has the gradient of its analytic extension**, also at
the points with zero coordinates. -/
theorem gradient_add_adamPenalty_eq (smooth : DifferentiableAt ℝ loss point)
    (decay_pos : 0 < decay) (inside : ∀ coordinate, decay * |point coordinate| < 1)
    {signs : ι → ℤˣ} (member : point ∈ closedOrthant signs) :
    gradient (fun nearby : EuclideanSpace ℝ ι =>
        loss nearby + eps * ∑ coordinate, adamPenalty decay (nearby coordinate)) point =
      gradient (fun nearby : EuclideanSpace ℝ ι =>
        loss nearby + eps * ∑ coordinate, signedPenalty decay (signs coordinate)
          (nearby coordinate)) point := by
  have penalty := hasFDerivAt_add_sum_coordinates (eps := eps) smooth
    (scalar := fun _ => adamPenalty decay) fun coordinate =>
      hasDerivAt_adamPenalty decay_pos (inside coordinate)
  have extension := hasFDerivAt_add_sum_coordinates (eps := eps) smooth
    (scalar := fun coordinate => signedPenalty decay (signs coordinate)) fun coordinate =>
      hasDerivAt_signedPenalty decay_pos (by
        rw [← member coordinate]
        exact inside coordinate)
  rw [gradient, gradient, penalty.fderiv, extension.fderiv]
  simp only [member _]

/-- **The Łojasiewicz gradient inequality of the penalized loss of AdamW.** The penalized loss is
that of item WD17; the inequality is not in the source. If the loss is analytic at a
point of the open box `decay |x i| < 1`, then for some exponent in `[1/2, 1)` and some constant,
`|F x - F point| ^ exponent ≤ constant * ‖∇ F x‖` for all `x` near the point, where
`F = loss + ε Σ h`. The point need not be critical, and its coordinates may be `0`, where `h` is not
analytic. The proof holds for every real `ε`. -/
theorem exists_gradient_inequality_add_adamPenalty (analytic : AnalyticAt ℝ loss point) (eps : ℝ)
    (decay_pos : 0 < decay) (inside : ∀ coordinate, decay * |point coordinate| < 1) :
    let penalized : EuclideanSpace ℝ ι → ℝ := fun nearby =>
      loss nearby + eps * ∑ coordinate, adamPenalty decay (nearby coordinate)
    ∃ exponent constant : ℝ, 1 / 2 ≤ exponent ∧ exponent < 1 ∧ 0 < constant ∧
      ∀ᶠ nearby in 𝓝 point,
        |penalized nearby - penalized point| ^ exponent ≤
          constant * ‖gradient penalized nearby‖ := by
  intro penalized
  have continuous : ContinuousAt penalized point :=
    (hasFDerivAt_add_sum_coordinates analytic.differentiableAt fun coordinate =>
      hasDerivAt_adamPenalty decay_pos (inside coordinate)).continuousAt
  have box : ∀ᶠ nearby in 𝓝 point, ∀ coordinate, decay * |nearby coordinate| < 1 :=
    eventually_all.2 fun coordinate => ContinuousAt.eventually_lt
      (continuousAt_const.mul (PiLp.continuous_apply 2 (fun _ => ℝ) coordinate).continuousAt.abs)
      continuousAt_const (inside coordinate)
  refine exists_gradient_inequality_of_finite_pieces continuous isClosed_closedOrthant
    exists_mem_closedOrthant (analyticAt_add_signedPenalty (eps := eps) analytic decay_pos inside)
    fun signs => ?_
  filter_upwards [box, analytic.eventually_analyticAt] with nearby within smooth member
  refine ⟨?_, gradient_add_adamPenalty_eq smooth.differentiableAt decay_pos within member⟩
  simp only [penalized, signedPenalty_eq_adamPenalty (member _)]

/-- **The penalized loss of AdamW satisfies `IsLojasiewiczAt`** at every point of the open box at
which the loss is analytic, with an exponent in `[1/2, 1)`. -/
theorem exists_isLojasiewiczAt_add_adamPenalty (analytic : AnalyticAt ℝ loss point) (eps : ℝ)
    (decay_pos : 0 < decay) (inside : ∀ coordinate, decay * |point coordinate| < 1) :
    ∃ exponent : ℝ, 1 / 2 ≤ exponent ∧ exponent < 1 ∧
      IsLojasiewiczAt (fun nearby : EuclideanSpace ℝ ι =>
        loss nearby + eps * ∑ coordinate, adamPenalty decay (nearby coordinate)) point
          exponent := by
  obtain ⟨exponent, constant, half, less, positive, inequality⟩ :=
    exists_gradient_inequality_add_adamPenalty analytic eps decay_pos inside
  refine ⟨exponent, half, less, constant⁻¹, inv_pos.2 positive, 1, one_pos, ?_⟩
  exact inequality.mono fun nearby bound _ _ => (inv_mul_le_iff₀ positive).2 bound

/-! The witnesses: the loss `(x₀ x₁ - 1)²` on two coordinates at the origin, where both penalties
are not analytic, with weight decay `1` and `ε = 10⁻⁸`. -/

lemma analyticAt_product_loss (point : EuclideanSpace ℝ (Fin 2)) :
    AnalyticAt ℝ (fun nearby : EuclideanSpace ℝ (Fin 2) => (nearby 0 * nearby 1 - 1) ^ 2) point :=
  ((((EuclideanSpace.proj 0 : EuclideanSpace ℝ (Fin 2) →L[ℝ] ℝ).analyticAt point).fun_mul
    ((EuclideanSpace.proj 1 : EuclideanSpace ℝ (Fin 2) →L[ℝ] ℝ).analyticAt point)).fun_sub
      analyticAt_const).fun_pow 2

example := hasFDerivAt_add_sum_coordinates (eps := 1) (scalar := fun _ entry => entry)
  (slope := fun _ => 1) (analyticAt_product_loss 0).differentiableAt fun _ => hasDerivAt_id' _

example := analyticAt_add_signedPenalty (eps := 1 / 10 ^ 8) (analyticAt_product_loss 0) one_pos
  (by simp) fun _ => -1

example := gradient_add_adamPenalty_eq (eps := 1 / 10 ^ 8)
  (analyticAt_product_loss 0).differentiableAt one_pos (by simp) (signs := fun _ => -1)
  fun _ => by simp

example := exists_gradient_inequality_add_adamPenalty (analyticAt_product_loss 0) (1 / 10 ^ 8)
  one_pos (by simp)

example := exists_isLojasiewiczAt_add_adamPenalty (analyticAt_product_loss 0) (1 / 10 ^ 8)
  one_pos (by simp)

end Transformer.Grokking.Protocol.AdamConvergence
