module

public import Transformer.Rotate90.CapriMicro.DivisionReflectedPhasePath
public import Transformer.Rotate90.CapriMicro.ZeroEpsilonContinuity

/-!
# Large positive AdamW rates and zero RMS epsilon

Source: `review/flat_spectrum.md`, *Large positive rates and zero RMS epsilon*.
The reflected weights after a large step, divided by the learning rate,
approach the sum of the decay term and the next adaptive direction.
Strict logit conditions at the regular zero-epsilon evaluation give a
finite native update followed by a positive convergent continuation.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter
open scoped Topology

/-- The logit table of modular division, including every numerator and
only the allowed, nonzero denominators. -/
noncomputable def divisionLogitTable (eps : ℝ) (w : Weights 8 16 4) :
    Token → Fin 96 → Token → ℝ :=
  fun a b => capriLogits eps w a (divisionDenominator b)

theorem continuous_divisionLogitTable_native :
    Continuous (divisionLogitTable CapriMini.epsilon) :=
  continuous_pi fun a => continuous_pi fun b => continuous_pi fun q =>
    CapriNorm.continuous_logits a (divisionDenominator b) q

theorem divisionLogitTable_native_neg (w : Weights 8 16 4) :
    divisionLogitTable CapriMini.epsilon (-w) = divisionLogitTable CapriMini.epsilon w := by
  funext a b
  unfold divisionLogitTable
  rw [capriLogits_epsilon, capriLogits_epsilon, CapriNorm.logits_neg]

/-- The reflected post-step weights divided by the rate, written as a
continuous function of the reciprocal rate. -/
noncomputable def divisionReciprocalRateWeights (w d : Weights 8 16 4) (δ : ℝ) : Weights 8 16 4 :=
  fun i => w i / 100 + d i - δ * w i

theorem continuousAt_divisionReciprocalRateLogits (w d : Weights 8 16 4)
    (hreg : ∀ a b, ZeroEpsilonRegular (divisionReciprocalRateWeights w d 0) a (divisionDenominator b)) :
    ContinuousAt (fun δ : ℝ => divisionLogitTable (CapriMini.epsilon * δ ^ 2)
      (divisionReciprocalRateWeights w d δ)) 0 := by
  have heps : Continuous (fun δ : ℝ => CapriMini.epsilon * δ ^ 2) :=
    continuous_const.mul (continuous_id.pow 2)
  have hw : Continuous (divisionReciprocalRateWeights w d) :=
    continuous_pi fun i => continuous_const.sub (continuous_id.mul_const (w i))
  exact continuousAt_pi.mpr fun a => continuousAt_pi.mpr fun b =>
    continuousAt_capriLogits_zeroEpsilon heps.continuousAt (by simp) hw.continuousAt
      a (divisionDenominator b) (hreg a b)

/-- For a positive reciprocal rate, the corrected epsilon accounts exactly
for the uniform scale of the reflected native step. -/
theorem divisionLogitTable_largeRate (w d : Weights 8 16 4) {δ : ℝ} (hδ : 0 < δ) :
    divisionLogitTable CapriMini.epsilon (fun i => (δ⁻¹ / 100 - 1) * w i + δ⁻¹ * d i) =
      divisionLogitTable (CapriMini.epsilon * δ ^ 2) (divisionReciprocalRateWeights w d δ) := by
  have hscale : (fun i => (δ⁻¹ / 100 - 1) * w i + δ⁻¹ * d i) =
      (fun i => δ⁻¹ * divisionReciprocalRateWeights w d δ i) := by
    funext i
    unfold divisionReciprocalRateWeights
    field_simp [hδ.ne']
    ring
  rw [hscale]
  funext a b
  unfold divisionLogitTable
  rw [capriLogits_uniformScale (inv_pos.mpr hδ), inv_pow, div_inv_eq_mul]

/-- If the regular zero-epsilon table lies in an open set of logit tables,
an arbitrarily large finite positive rate sends the logits into that set. -/
theorem exists_large_rate_hits_open_logits (w d : Weights 8 16 4)
    (B : ℝ) {S : Set (Token → Fin 96 → Token → ℝ)} (hS : IsOpen S)
    (hreg : ∀ a b, ZeroEpsilonRegular (divisionReciprocalRateWeights w d 0) a (divisionDenominator b))
    (hgood : divisionLogitTable 0 (divisionReciprocalRateWeights w d 0) ∈ S) :
    ∃ jump > max 0 B,
      divisionLogitTable CapriMini.epsilon (fun i => (jump / 100 - 1) * w i + jump * d i) ∈ S := by
  let f (δ : ℝ) := divisionLogitTable (CapriMini.epsilon * δ ^ 2)
    (divisionReciprocalRateWeights w d δ)
  have hf : ContinuousAt f 0 := continuousAt_divisionReciprocalRateLogits w d hreg
  have h₀ : f 0 ∈ S := by simpa [f] using hgood
  obtain ⟨r, hr, hnear⟩ := Metric.eventually_nhds_iff.mp (hf.eventually_mem (hS.mem_nhds h₀))
  let δ := min (r / 2) (1 / (max 0 B + 1))
  have hB : 0 ≤ max 0 B := le_max_left _ _
  have hδ : 0 < δ := lt_min (by linarith) (by positivity)
  have hdist : dist δ 0 < r := by
    rw [Real.dist_eq, sub_zero, abs_of_pos hδ]
    exact (min_le_left _ _).trans_lt (by linarith)
  have hlarge : max 0 B < δ⁻¹ := by
    have hmul : δ * (max 0 B + 1) ≤ 1 :=
      (le_div_iff₀ (by positivity : 0 < max 0 B + 1)).mp (min_le_right _ _)
    rw [← one_div, lt_div_iff₀ hδ]
    nlinarith
  refine ⟨δ⁻¹, hlarge, ?_⟩
  rw [divisionLogitTable_largeRate w d hδ]
  exact hnear hdist

/-- Keep every preceding rate and the exact state at the reached anchor,
take a finite positive step larger than `B`, then continue with positive
rates tending to zero. The common weight limit has its native logits in
the same target. The adaptive direction uses the original batch, buffers
and clock at the anchor. -/
theorem divisionContinuation_limit_mem_of_large_rate
    {seed : UInt32} {oldRate : ℕ → ℝ} {anchor : ℕ} {s : DivisionAdamWState}
    (hold : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpositive : ∀ t < anchor, 0 < oldRate t)
    (B : ℝ) {S : Set (Token → Fin 96 → Token → ℝ)} (hS : IsOpen S)
    (hreg : ∀ a b, ZeroEpsilonRegular
      (divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0)
        a (divisionDenominator b))
    (hgood : divisionLogitTable 0
      (divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0) ∈ S) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ B < rate anchor ∧ (∀ t, 0 < rate t) ∧
      Tendsto rate atTop (𝓝 0) ∧ (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧ divisionLogitTable CapriMini.epsilon w ∈ S := by
  obtain ⟨jump, hjump, hgood'⟩ :=
    exists_large_rate_hits_open_logits s.weights (divisionNativeDirection s anchor) B hS hreg hgood
  let W := divisionLogitTable CapriMini.epsilon ⁻¹' S
  have hW : IsOpen W := hS.preimage continuous_divisionLogitTable_native
  have hneg : ∀ w ∈ W, -w ∈ W := by
    intro w hw
    change divisionLogitTable CapriMini.epsilon (-w) ∈ S
    rwa [divisionLogitTable_native_neg]
  obtain ⟨rate, state, w, hprefix, hstep, hpos, hzero, hpath, hlim, hw⟩ :=
    divisionContinuation_limit_mem_of_native_opposite hold hpositive hW hneg
      ((le_max_left 0 B).trans_lt hjump) hgood'
  exact ⟨rate, state, w, hprefix, hstep ▸ (le_max_right 0 B).trans_lt hjump,
    hpos, hzero, hpath, hlim, hw⟩

/-- A regular zero-epsilon table evaluated in a frozen sampler phase can
complete a finite reflected path into an open native logit target. -/
theorem divisionReflectedPhasePath_step_large_rate
    {R : Set (Weights 8 16 4)} {p : ℕ} {batch : ℕ → List (Fin 9312)}
    {start w : Weights 8 16 4} (hpath : DivisionReflectedPhasePath R p batch start w)
    (hw : w ∈ R) (phase : ℕ) (B : ℝ) {S : Set (Token → Fin 96 → Token → ℝ)} (hS : IsOpen S)
    (hreg : ∀ a b, ZeroEpsilonRegular (divisionReciprocalRateWeights w
      (fun i => divisionFrozenCycleDirection w p batch i phase) 0) a (divisionDenominator b))
    (hgood : divisionLogitTable 0 (divisionReciprocalRateWeights w
      (fun i => divisionFrozenCycleDirection w p batch i phase) 0) ∈ S) :
    ∃ jump > max 0 B,
      DivisionReflectedPhasePath R p batch start (divisionFrozenPhaseStep w p batch phase jump) ∧
      divisionLogitTable CapriMini.epsilon (divisionFrozenPhaseStep w p batch phase jump) ∈ S := by
  obtain ⟨jump, hjump, htarget⟩ := exists_large_rate_hits_open_logits w
    (fun i => divisionFrozenCycleDirection w p batch i phase) B hS hreg hgood
  have hflip : -(divisionFrozenPhaseStep w p batch phase jump) =
      (fun i => (jump / 100 - 1) * w i + jump * divisionFrozenCycleDirection w p batch i phase) := by
    funext i
    simp only [Pi.neg_apply, divisionFrozenPhaseStep]
    ring
  rw [← hflip, divisionLogitTable_native_neg] at htarget
  exact ⟨jump, hjump, .step hpath hw phase ((le_max_left 0 B).trans_lt hjump), htarget⟩

example (w d : Weights 8 16 4) :
    divisionLogitTable CapriMini.epsilon (fun i => (2⁻¹ / 100 - 1) * w i + 2⁻¹ * d i) =
      divisionLogitTable (CapriMini.epsilon * 2 ^ 2) (divisionReciprocalRateWeights w d 2) :=
  divisionLogitTable_largeRate w d two_pos

end Transformer.Rotate90.CapriMicro
