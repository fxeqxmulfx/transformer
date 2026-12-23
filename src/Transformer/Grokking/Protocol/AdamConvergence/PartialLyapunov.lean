module

public import Transformer.Grokking.Protocol.AdamConvergence.Lojasiewicz
public import Transformer.Grokking.Protocol.AdamConvergence.PartialBox

/-!
# The Lyapunov function of a partially decayed AdamW

Source: `review/flat_spectrum.md`, items WD13 and WD17, for the penalty `h` (`adamPenalty`) of a
decayed coordinate; `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, for the choice of the
decayed coordinates; `lojasiewicz1963propriete` for the inequality of one analytic function.

`partialPenalizedLoss` is `loss + ε Σ h`, where the sum is over the decayed coordinates only. Its
gradient `partialPenalizedGradient` has the coordinate `g i + ε h'(x i)` at a decayed coordinate
and `g i` at another one (`hasGradientAt_partialPenalizedLoss`), at the points with
`decay |x i| < 1` at the decayed coordinates. It vanishes exactly where a decayed coordinate
satisfies `decay · x i = -g i / (|g i| + ε)` and the gradient of another one is `0`
(`partialPenalizedGradient_eq_zero_iff`).

The Łojasiewicz inequality (`exists_gradient_inequality_partialPenalizedLoss`) is proved as in the
file `Lojasiewicz`: on each closed orthant the penalties of the decayed coordinates are
replaced by their analytic extensions, and the other coordinates have none.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology Transformer.Grokking.FlatSpectrum.Training

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ} {eps decay : ℝ}
  {decays : ι → Bool} {point : EuclideanSpace ℝ ι}

/-- **The Lyapunov function**: `loss + ε Σ h` with the penalties of the decayed coordinates. -/
noncomputable def partialPenalizedLoss (loss : EuclideanSpace ℝ ι → ℝ) (eps decay : ℝ)
    (decays : ι → Bool) (point : EuclideanSpace ℝ ι) : ℝ :=
  loss point + eps * ∑ coordinate,
    if decays coordinate then adamPenalty decay (point coordinate) else 0

/-- The gradient of the Lyapunov function. The slope `h'` with the decay `0` is `0`. -/
noncomputable def partialPenalizedGradient (loss : EuclideanSpace ℝ ι → ℝ) (eps decay : ℝ)
    (decays : ι → Bool) (point : EuclideanSpace ℝ ι) : EuclideanSpace ℝ ι :=
  WithLp.toLp 2 fun coordinate => gradient loss point coordinate +
    eps * penaltySlope (coordinateDecay decay decays coordinate) (point coordinate)

omit [Fintype ι] in
/-- The penalty of one coordinate, or `0`, has the slope with the decay of that coordinate. -/
lemma hasDerivAt_partialPenalty (decay_pos : 0 < decay) {coordinate : ι} {entry : ℝ}
    (inside : decays coordinate → decay * |entry| < 1) :
    HasDerivAt (fun nearby => if decays coordinate then adamPenalty decay nearby else 0)
      (penaltySlope (coordinateDecay decay decays coordinate) entry) entry := by
  rcases decision : decays coordinate
  · simpa [coordinateDecay, penaltySlope, decision] using hasDerivAt_const entry (0 : ℝ)
  · simpa [coordinateDecay, penaltySlope, decision] using
      hasDerivAt_adamPenalty decay_pos (inside decision)

/-- **The gradient of the Lyapunov function**, where the decayed coordinates are in the open
box. -/
theorem hasGradientAt_partialPenalizedLoss (decay_pos : 0 < decay)
    (smooth : DifferentiableAt ℝ loss point)
    (inside : ∀ coordinate, decays coordinate → decay * |point coordinate| < 1) :
    HasGradientAt (partialPenalizedLoss loss eps decay decays)
      (partialPenalizedGradient loss eps decay decays point) point := by
  rw [hasGradientAt_iff_hasFDerivAt]
  refine (hasFDerivAt_add_sum_coordinates (eps := eps) smooth fun coordinate =>
    hasDerivAt_partialPenalty decay_pos (inside coordinate)).congr_fderiv ?_
  rw [smooth.hasGradientAt.hasFDerivAt.fderiv]
  ext direction
  simp only [_root_.add_apply, _root_.smul_apply, FunLike.coe_sum, Finset.sum_apply,
    InnerProductSpace.toDual_apply_apply, PiLp.inner_apply, PiLp.proj_apply, smul_eq_mul,
    RCLike.inner_apply, conj_trivial, partialPenalizedGradient, Finset.mul_sum,
    ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun coordinate _ => by ring

/-- **The critical points of the Lyapunov function**: a decayed coordinate balances the decay
against the normalized gradient, and the gradient of every other coordinate is `0`. -/
theorem partialPenalizedGradient_eq_zero_iff (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (inside : ∀ coordinate, decays coordinate → decay * |point coordinate| < 1) :
    partialPenalizedGradient loss eps decay decays point = 0 ↔ ∀ coordinate,
      if decays coordinate then decay * point coordinate =
        -(gradient loss point coordinate / (|gradient loss point coordinate| + eps))
      else gradient loss point coordinate = 0 := by
  rw [PiLp.ext_iff]
  refine forall_congr' fun coordinate => ?_
  rcases decision : decays coordinate
  · simp [partialPenalizedGradient, coordinateDecay, penaltySlope, decision]
  · rw [ite_eq_left rfl, decay_mul_eq_iff decay_pos eps_pos]
    simp only [partialPenalizedGradient, coordinateDecay, penaltySlope, decision, ite_true]
    exact ⟨fun critical => ⟨inside coordinate decision, critical⟩, And.right⟩

/-- **The Łojasiewicz gradient inequality of the Lyapunov function**, with an exponent in
`[1/2, 1)`, at every point whose decayed coordinates are in the open box. -/
theorem exists_gradient_inequality_partialPenalizedLoss (analytic : AnalyticAt ℝ loss point)
    (eps : ℝ) (decay_pos : 0 < decay)
    (inside : ∀ coordinate, decays coordinate → decay * |point coordinate| < 1) :
    ∃ exponent constant : ℝ, 1 / 2 ≤ exponent ∧ exponent < 1 ∧ 0 < constant ∧
      ∀ᶠ nearby in 𝓝 point,
        |partialPenalizedLoss loss eps decay decays nearby -
            partialPenalizedLoss loss eps decay decays point| ^ exponent ≤
          constant * ‖partialPenalizedGradient loss eps decay decays nearby‖ := by
  have box : ∀ᶠ nearby in 𝓝 point, ∀ coordinate, decays coordinate →
      decay * |nearby coordinate| < 1 := eventually_all.2 fun coordinate => by
    by_cases decayed : decays coordinate
    · filter_upwards [ContinuousAt.eventually_lt (continuousAt_const.mul
        (PiLp.continuous_apply 2 (fun _ => ℝ) coordinate).continuousAt.abs) continuousAt_const
          (inside coordinate decayed)] with nearby near _ using near
    · exact Eventually.of_forall fun _ holds => absurd holds decayed
  have extended (signs : ι → ℤˣ) : AnalyticAt ℝ (fun nearby : EuclideanSpace ℝ ι =>
      loss nearby + eps * ∑ coordinate, if decays coordinate then
        signedPenalty decay (signs coordinate) (nearby coordinate) else 0) point := by
    refine analytic.fun_add (analyticAt_const.fun_mul
      (Finset.analyticAt_fun_sum _ fun coordinate _ => ?_))
    rcases decision : decays coordinate
    · simpa using analyticAt_const
    · simp only [ite_true]
      exact (analyticAt_signedPenalty ((mul_le_mul_of_nonneg_left
        (sign_mul_le_abs (signs coordinate) (point coordinate)) decay_pos.le).trans_lt
          (inside coordinate decision))).comp
        (f := fun nearby : EuclideanSpace ℝ ι => nearby coordinate)
        ((EuclideanSpace.proj coordinate : EuclideanSpace ℝ ι →L[ℝ] ℝ).analyticAt point)
  obtain ⟨exponent, constant, half_le, less, constant_pos, inequality⟩ :=
    exists_gradient_inequality_of_finite_pieces
      (hasGradientAt_partialPenalizedLoss (eps := eps) decay_pos analytic.differentiableAt
        inside).continuousAt isClosed_closedOrthant exists_mem_closedOrthant extended
      fun signs => by
        filter_upwards [box, analytic.eventually_analyticAt] with nearby within smooth member
        refine ⟨?_, ?_⟩
        · simp only [partialPenalizedLoss, signedPenalty_eq_adamPenalty (member _)]
        have extension := hasFDerivAt_add_sum_coordinates (eps := eps) smooth.differentiableAt
          (scalar := fun coordinate entry => if decays coordinate then
            signedPenalty decay (signs coordinate) entry else 0)
          (slope := fun coordinate =>
            penaltySlope (coordinateDecay decay decays coordinate) (nearby coordinate))
          fun coordinate => by
            rcases decision : decays coordinate
            · simpa [coordinateDecay, penaltySlope, decision] using
                hasDerivAt_const (nearby coordinate) (0 : ℝ)
            · simpa [coordinateDecay, penaltySlope, decision, member coordinate] using
                hasDerivAt_signedPenalty (sign := signs coordinate) decay_pos (by
                  rw [← member coordinate]
                  exact within coordinate decision)
        have penalty := hasFDerivAt_add_sum_coordinates (eps := eps) smooth.differentiableAt
          fun coordinate => hasDerivAt_partialPenalty decay_pos (within coordinate)
        change gradient (fun other : EuclideanSpace ℝ ι => loss other + eps * ∑ coordinate,
          if decays coordinate then adamPenalty decay (other coordinate) else 0) nearby = _
        rw [gradient, gradient, penalty.fderiv, extension.fderiv]
  refine ⟨exponent, constant, half_le, less, constant_pos, ?_⟩
  filter_upwards [inequality, box, analytic.eventually_analyticAt] with nearby bound within smooth
  rwa [(hasGradientAt_partialPenalizedLoss decay_pos smooth.differentiableAt
    within).gradient] at bound

/-! The witnesses: the loss `(x₀ x₁ - 1)²` at the origin, with the first coordinate decayed. -/

example := hasDerivAt_partialPenalty (decay := 1) (decays := fun index : Fin 2 => index = 0)
  (coordinate := 0) (entry := 1 / 2) one_pos fun _ => by norm_num [abs_of_pos]

example := hasGradientAt_partialPenalizedLoss (eps := 1) (decay := 1)
  (decays := fun index => index = 0) one_pos (analyticAt_product_loss 0).differentiableAt (by simp)

example := partialPenalizedGradient_eq_zero_iff (point := 0) (eps := 1) (decay := 1)
  (loss := fun nearby : EuclideanSpace ℝ (Fin 2) => (nearby 0 * nearby 1 - 1) ^ 2)
  (decays := fun index => index = 0) one_pos one_pos (by simp)

example := exists_gradient_inequality_partialPenalizedLoss (analyticAt_product_loss 0)
  (1 / 10 ^ 8) (decay := 1) (decays := fun index => index = 0) one_pos (by simp)

end Transformer.Grokking.Protocol.AdamConvergence
