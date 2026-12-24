module

public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchPair

/-!
# AdamW at a constant rate on one sample at a time does not converge: two parabolas

Source: `partialAdamW_converges`, target T7, which is for the gradient of the full batch;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `triple_windows`, where every update sees another
batch.

One real parameter `x` and two samples with the losses `(x - 1)² / 2` and `(x + 1)² / 2`
(`shiftedSquare`). Both are analytic, and their mean is `x² / 2 + 1 / 2` (`shiftedSquare_mean`),
with the one critical point `0`. Let the updates see the samples in turn, and let the constants be
any of T7: `0 ≤ β₁, β₂ < 1`, `ε > 0`, any decay `≥ 0`. Then **no run converges, whatever its start
and its rate `≠ 0`**, however small (`not_tendsto_of_pair`, `not_tendsto_adamRun_pair`).

The reason is that the ratio of the moments does not vanish at the critical point. If the
parameter converged to `x`, the direction after each of the two samples would have to tend to
`-decay · x`. The first moments after them tend to

    x - (1 - β₁) / (1 + β₁)   and   x + (1 - β₁) / (1 + β₁).

For `x ≥ 0` the second is positive, so the direction after the second sample has a positive limit,
while `-decay · x ≤ 0`; for `x ≤ 0` the first gives the opposite contradiction. So T7 is false for
minibatches, and by more than an exceptional start or rate. How large the steps stay is
not computed here.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology Transformer.Grokking.AdamW

/-- The loss `(x - center)² / 2` of one parameter. -/
noncomputable def shiftedSquare (center : ℝ) (point : EuclideanSpace ℝ Unit) : ℝ :=
  (point () - center) ^ 2 / 2

/-- The parabola is analytic. -/
lemma analyticAt_shiftedSquare (center : ℝ) (point : EuclideanSpace ℝ Unit) :
    AnalyticAt ℝ (shiftedSquare center) point :=
  ((((EuclideanSpace.proj () : EuclideanSpace ℝ Unit →L[ℝ] ℝ).analyticAt point).sub
    analyticAt_const).pow 2).div_const

/-- Its gradient is `x - center`. -/
lemma lossField_shiftedSquare (center : ℝ) (point : Unit → ℝ) (coordinate : Unit) :
    lossField (shiftedSquare center) point coordinate = point () - center := by
  have value : HasGradientAt (shiftedSquare center)
      (WithLp.toLp 2 fun _ : Unit => point () - center) (WithLp.toLp 2 point) := by
    rw [hasGradientAt_iff_hasFDerivAt]
    have projection :=
      (EuclideanSpace.proj () : EuclideanSpace ℝ Unit →L[ℝ] ℝ).hasFDerivAt
        (x := WithLp.toLp 2 point)
    refine HasFDerivAt.congr_of_eventuallyEq ((((projection.sub_const center).pow 2).mul_const
      (1 / 2 : ℝ)).congr_fderiv ?_) (Eventually.of_forall fun nearby => ?_)
    · ext direction
      simp [PiLp.inner_apply, mul_comm]
      ring
    · simp [shiftedSquare, div_eq_mul_inv]
  rw [lossField, value.gradient]

/-- The mean of the two samples is `x² / 2 + 1 / 2`: the full batch has the loss of a parabola at
`0`. -/
lemma shiftedSquare_mean (point : EuclideanSpace ℝ Unit) :
    (shiftedSquare 1 point + shiftedSquare (-1) point) / 2 = shiftedSquare 0 point + 1 / 2 := by
  simp only [shiftedSquare]
  ring

/-- The two samples in turn: an odd update sees `(x - 1)² / 2`, an even one `(x + 1)² / 2`. -/
noncomputable def pairFields (update : ℕ) : (Unit → ℝ) → Unit → ℝ :=
  lossField (shiftedSquare (if Even update then -1 else 1))

lemma pairFields_periodic : Function.Periodic pairFields 2 := fun update => by
  simp only [pairFields, Nat.even_add, even_two, iff_true]

lemma pairFields_apply (update : ℕ) (point : Unit → ℝ) (coordinate : Unit) :
    pairFields update point coordinate = point () - if Even update then -1 else 1 :=
  lossField_shiftedSquare _ point coordinate

/-- **AdamW on the two samples in turn never converges**: for all moment decays in `[0, 1)`, every
`ε > 0`, every decay `≥ 0`, every sequence of rates with a limit other than `0`, and every path. -/
theorem not_tendsto_of_pair {rates : ℕ → ℝ} {decays : Unit → ℝ} {beta1 beta2 eps rate : ℝ}
    {path : ℕ → Unit → ℝ} (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps)
    (decays_nonneg : 0 ≤ decays ()) (rate_ne : rate ≠ 0)
    (rates_tendsto : Tendsto rates atTop (𝓝 rate))
    (run : IsMinibatchPath rates decays beta1 beta2 eps pairFields path) (limit : Unit → ℝ) :
    ¬ Tendsto path atTop (𝓝 limit) := by
  intro converges
  have continuous : ∀ update, ContinuousAt (fun point => pairFields update point ()) limit :=
    fun update => by
      simp only [pairFields_apply]
      exact ((continuous_apply ()).sub continuous_const).continuousAt
  have balance := decay_mul_eq_periodicDirection beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos
    run rate_ne rates_tendsto two_pos pairFields_periodic converges continuous
  have first := balance 0
  have second := balance 1
  simp only [periodicDirection, zero_add, Nat.reduceAdd,
    periodicMoment_two_one beta1_nonneg beta1_lt, periodicMoment_two_two beta1_nonneg beta1_lt]
    at first second
  have firstRoot := add_pos_of_nonneg_of_pos (Real.sqrt_nonneg (periodicMoment beta2 2
    (fun past => seenGradient pairFields (fun _ => limit) () past ^ 2) 1)) eps_pos
  have secondRoot := add_pos_of_nonneg_of_pos (Real.sqrt_nonneg (periodicMoment beta2 2
    (fun past => seenGradient pairFields (fun _ => limit) () past ^ 2) 2)) eps_pos
  have before : seenGradient pairFields (fun _ => limit) () 0 = limit () - 1 := by
    simp [seenGradient, pairFields_apply]
  have after : seenGradient pairFields (fun _ => limit) () 1 = limit () + 1 := by
    simp [seenGradient, pairFields_apply]
  rw [before, after] at first second
  have sum : 0 < 1 + beta1 := by linarith
  rcases le_total 0 (limit ()) with nonneg | nonpos
  · have direction : 0 < (limit () + 1 + beta1 * (limit () - 1)) / (1 + beta1) :=
      div_pos (by nlinarith) sum
    linarith [div_pos direction secondRoot, mul_nonneg decays_nonneg nonneg]
  · have direction : (limit () - 1 + beta1 * (limit () + 1)) / (1 + beta1) < 0 :=
      div_neg_of_neg_of_pos (by nlinarith) sum
    linarith [div_neg_of_neg_of_pos direction firstRoot,
      mul_nonpos_of_nonneg_of_nonpos decays_nonneg nonpos]

/-- **The full batch matters**: the author's AdamW with any regular constants and any decay `≥ 0`,
warmup included, does not converge on the two samples in turn, from any start, at any constant
rate. -/
theorem not_tendsto_adamRun_pair {hyper : Hyper} (regular : hyper.Regular)
    (decay_nonneg : 0 ≤ hyper.decay) (start limit : Unit → ℝ) :
    ¬ Tendsto (fun step => (adamRun hyper pairFields start step).params) atTop (𝓝 limit) := by
  obtain ⟨rate_ne, beta1_nonneg, beta1_lt, beta2_nonneg, beta2_lt, eps_pos⟩ := regular
  refine not_tendsto_of_pair (rate := hyper.rate) beta1_nonneg beta1_lt beta2_nonneg beta2_lt
    eps_pos decay_nonneg rate_ne ?_
    (isMinibatchPath_adamRun beta2_nonneg beta2_lt.le pairFields start) limit
  exact tendsto_const_nhds.congr' ((eventually_gt_atTop (hyper.warmup + 1)).mono fun update late =>
    (Hyper.rateAt_of_lt (by omega)).symm)

/-! The witness: Capri-Milli's constants, the rate `0.003`, the moment decays `0.9` and `0.98`,
`ε = 10⁻⁸` and the decay `0.01`, with 1000 updates of warmup. -/

example (start limit : Unit → ℝ) := not_tendsto_adamRun_pair
  (hyper := ⟨3 / 1000, 1000, 9 / 10, 49 / 50, 1 / 10 ^ 8, 1 / 100⟩)
  (by norm_num [Hyper.Regular]) (by norm_num) start limit

example (limit : Unit → ℝ) := not_tendsto_of_pair (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1)
  (rate := 1) (decays := fun _ => 0) (by norm_num) (by norm_num) (by norm_num) (by norm_num) one_pos
  le_rfl one_ne_zero tendsto_const_nhds
  (isMinibatchPath_scheduledAdamRun (fun _ => 1) _ _ _ _ pairFields 0) limit

end Transformer.Grokking.Protocol.AdamConvergence
