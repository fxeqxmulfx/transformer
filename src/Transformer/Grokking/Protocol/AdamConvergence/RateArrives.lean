module

public import Transformer.Grokking.Protocol.AdamConvergence.RateRepels

/-!
# A run of AdamW that converges to a sharp minimum arrives in the stable directions

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` (the trainer that
`experiments/capri_milli_v3` shares). As in `RateRepels`, the gradient of one coordinate depends on
that coordinate alone, vanishes at `center`, and has there a derivative above the flip weight.

A run from any start and with any warmup may still converge to `center`, but only in a special way
(`eventually_opposed_of_tendsto`): from some update on the coordinate either rests at `center` with
a zero first moment, or its first moment carries it to `center`, `u m < -k u²` with
`k = low (1 - β₁) / (1 + β₁)`. No state whose first moment is closer to zero, or points away, leads
there. This is the set that the statements about almost every state leave out.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology

variable {ι : Type*} {hyper : Hyper} {decays : ι → Bool} {field : (ι → ℝ) → ι → ℝ}
  {start : ι → ℝ} {i : ι} {slope : ℝ → ℝ} {center curvature low : ℝ}

/-- **A run that converges to a sharp minimum arrives in the stable directions**: for every `low`
between the flip weight and the curvature, from some update on the coordinate either rests at
`center` with a zero first moment, or `u m < -k u²` with `k = low (1 - β₁) / (1 + β₁)`. -/
theorem eventually_opposed_of_tendsto (steady : SteadyHyper hyper)
    (separate : ∀ point, field point i = slope (point i))
    (smooth : HasDerivAt slope curvature center) (rest : slope center = 0)
    (free : coordinateDecay hyper.decay decays i * center = 0)
    (steep : flipWeight hyper (coordinateDecay hyper.decay decays i) 0 < low)
    (less : low < curvature)
    (tends : Tendsto (fun step => (partialAdamRun hyper decays field start step).params i) atTop
      (𝓝 center)) :
    ∀ᶠ step in atTop, let state := partialAdamRun hyper decays field start step
      (state.params i = center ∧ state.first i = 0) ∨
        (state.params i - center) * state.first i <
          -(low * ((1 - hyper.beta1) / (1 + hyper.beta1)) * (state.params i - center) ^ 2) := by
  have shrinks : hyper.rate * coordinateDecay hyper.decay decays i ≤ 1 :=
    (mul_le_mul_of_nonneg_left (coordinateDecay_le steady.decay_nonneg decays i)
      steady.rate_pos.le).trans steady.shrinks.le
  obtain ⟨low_pos, width, width_pos, strong⟩ := exists_width steady shrinks steep
  obtain ⟨reach, reach_pos, near⟩ := exists_slope_bounds smooth rest less
  have second : Tendsto (fun step => (partialAdamRun hyper decays field start step).second i) atTop
      (𝓝 0) := by
    refine tendsto_movingAverage steady.beta2_pos.le steady.beta2_lt (fun step => rfl)
      (g := fun step => field (partialAdamRun hyper decays field start step).params i ^ 2) ?_
    simpa [separate, rest] using ((smooth.continuousAt.tendsto.comp tends).pow 2)
  have scale := (((tendsto_add_atTop_iff_nat 1).2 second).sqrt).div
    ((tendsto_add_atTop_iff_nat 1).2 (tendsto_correction steady.beta2_pos.le steady.beta2_lt)).sqrt
    (by simp)
  rw [Real.sqrt_zero, zero_div] at scale
  have close := (tends.sub_const center).abs
  rw [sub_self, abs_zero] at close
  obtain ⟨settled, after⟩ := eventually_atTop.1 ((eventually_gt_atTop hyper.warmup).and
    ((scale.eventually_le_const width_pos).and (close.eventually_le_const reach_pos)))
  have never {begun : ℕ} (late : settled ≤ begun) :
      ¬Overshoots (low * ((1 - hyper.beta1) / (1 + hyper.beta1)))
        ((partialAdamRun hyper decays field start begun).params i - center)
        ((partialAdamRun hyper decays field start begun).first i) := fun state => by
    have grows (count : ℕ) := grows_of_overshoots (count := count) steady separate free
      (after begun late).1 low_pos width_pos strong
      (fun step later _ => (after step (late.trans later)).2.1)
      (fun step later _ => (near _ (after step (late.trans later)).2.2).1) state
    have offset_pos := abs_pos.2 state.1
    obtain ⟨count, large⟩ := pow_unbounded_of_one_lt
      (reach / |(partialAdamRun hyper decays field start begun).params i - center|)
      (by linarith : 1 < hyper.rate / (width + hyper.eps) *
        (low * ((1 - hyper.beta1) / (1 + hyper.beta1))) -
          (1 - hyper.rate * coordinateDecay hyper.decay decays i))
    rw [div_lt_iff₀ offset_pos] at large
    linarith [(grows count).2, (after (begun + count) (by omega)).2.2]
  filter_upwards [eventually_ge_atTop settled] with step late
  by_cases centered : (partialAdamRun hyper decays field start step).params i = center
  · refine Or.inl ⟨centered, ?_⟩
    by_contra moment_ne
    have first : (partialAdamRun hyper decays field start (step + 1)).first i =
        hyper.beta1 * (partialAdamRun hyper decays field start step).first i := by
      change hyper.beta1 * _ + (1 - hyper.beta1) *
        field (partialAdamRun hyper decays field start step).params i = _
      rw [separate, centered, rest, mul_zero, add_zero]
    have gain := le_momentGain steady (after step late).2.1
    have gain_pos := (div_pos steady.rate_pos (by linarith [steady.eps_pos] :
      0 < width + hyper.eps)).trans_le gain
    have height_nonneg : 0 ≤ low * ((1 - hyper.beta1) / (1 + hyper.beta1)) :=
      mul_nonneg low_pos.le (div_nonneg (by linarith [steady.beta1_lt])
        (by linarith [steady.beta1_pos]))
    refine never (late.trans (Nat.le_succ step)) ?_
    rw [offset_succ free (after step late).1, centered, sub_self, mul_zero, zero_sub]
    refine overshoots_of_moment gain_pos ?_
      (by rw [first]; exact mul_ne_zero steady.beta1_pos.ne' moment_ne)
    linarith [mul_le_mul_of_nonneg_right gain height_nonneg]
  · refine Or.inr (not_le.1 fun opposed => never late ⟨sub_ne_zero.2 centered, opposed⟩)

/-! The witness: the constants of the source, one coordinate with the gradient `x`, and the run from
`0`, which stays there. -/

example := eventually_opposed_of_tendsto (i := ()) (field := id) (slope := id) (low := 1 / 2)
  (decays := fun _ => false) (start := 0) steadyHyper_source (fun _ => rfl) (hasDerivAt_id 0) rfl
  (by simp) (by
    rw [flipWeight_zero_slope steadyHyper_source]
    norm_num [Hyper.source, coordinateDecay]) one_half_lt_one (by
    have zero (step : ℕ) : partialAdamRun (Hyper.source 1) (fun _ : Unit => false) id 0 step =
        ⟨0, 0, 0⟩ := by
      induction step with
      | zero => rfl
      | succ step previous =>
        rw [partialAdamRun, previous]
        simp only [partialAdamStep, adamStep]
        congr 1 <;> (funext index; simp)
    simp [zero])

end Transformer.Grokking.Protocol.AdamConvergence
