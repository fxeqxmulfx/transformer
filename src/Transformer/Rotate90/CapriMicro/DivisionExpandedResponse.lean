module

public import Transformer.Rotate90.CapriMicro.DivisionExpandedExit
public import Transformer.Rotate90.CapriMicro.DivisionDecayPhaseRegularity

/-!
# The linear response of the retained buffers in a finite window

Source: `review/flat_spectrum.md`, *First-order response to the actual window batches*.
At large weight scale, the zero-epsilon batch gradients determine the first
order of the raw first moment. The raw second moment has zero first order.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Grokking.AdamW
open scoped Topology

variable {seed : UInt32} {oldRate : ℕ → ℝ} {anchor : ℕ}
variable {s : DivisionAdamWState} {path : ℝ → ℕ → DivisionAdamWState}

/-- The coefficient of the inverse launch rate in the gradient of
scheduled batch `k`, with the sign and cumulative decay of the expanded weights. -/
noncomputable def divisionExpandedGradientResponse (v : Weights 8 16 4)
    (batch : List (Fin 9312)) (k : ℕ) : Weights 8 16 4 :=
  fun i => -divisionBatchGradient 0 v batch i / (99 / 100 : ℝ) ^ k

/-- The leading gradient on the actual batch at a fixed step of the
expanded window. Strict zero-epsilon gates allow the scaled gradient to
have a limit. -/
theorem divisionExpandedGradient_div_tendsto
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionExpandedRates oldRate anchor δ) t seed =
      some (path δ t)) (k : ℕ)
    (hreg : ∀ slot ∈ (divisionContinuationSample (path 0 (anchor + 1 + k)) (anchor + 1 + k)).2,
      let (a, b) := Reference.operands slot
      let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
      ZeroEpsilonRegular v a b ∧ ZeroEpsilonRowNonzeroGates v a b)
    (i : Coordinate 8 16 4) :
    let t := anchor + 1 + k
    let batch := (divisionContinuationSample (path 0 t) t).2
    let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
    Tendsto (fun δ => divisionContinuationGradient (path δ t) t i / δ) (𝓝[>] (0 : ℝ))
      (𝓝 (divisionExpandedGradientResponse v batch k i)) := by
  let t := anchor + 1 + k
  let batch := (divisionContinuationSample (path 0 t) t).2
  let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
  let a (δ : ℝ) := δ / (99 / 100 : ℝ) ^ k
  have hδ : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := nhdsWithin_le_nhds
  have ha : Tendsto a (𝓝[>] (0 : ℝ)) (𝓝 0) := by simpa only [a, zero_div] using hδ.div_const _
  have hε : Tendsto (fun δ => CapriMini.epsilon * a δ ^ 2) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    simpa using (ha.pow 2).const_mul CapriMini.epsilon
  have hg := (continuousAt_divisionBatchGradient_zeroEpsilon batch hreg i).tendsto.comp
    (hε.prodMk_nhds (divisionExpandedWeights_tendsto hs hpath k))
  change Tendsto (fun δ => divisionContinuationGradient (path δ t) t i / δ) _
    (𝓝 (divisionExpandedGradientResponse v batch k i))
  apply (hg.neg.div_const ((99 / 100 : ℝ) ^ k)).congr'
  have hpositive : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  filter_upwards [hpositive] with δ hδ
  rw [divisionExpandedGradient_eq hpath k hδ i]
  dsimp only [Function.comp_apply, a]
  field_simp [hδ.ne']
  ring

/-- Accumulate the first-order gradient terms using the native
first-moment recurrence, starting from a fixed raw buffer. -/
noncomputable def divisionMomentResponse (gradient : ℕ → Weights 8 16 4) : ℕ → Weights 8 16 4
  | 0 => 0
  | k + 1 => fun i => (9 / 10 : ℝ) * divisionMomentResponse gradient k i +
      (1 - 9 / 10 : ℝ) * gradient k i

/-- The moment response in a rate-one expanded window. -/
noncomputable def divisionExpandedMomentResponse (v : Weights 8 16 4)
    (batch : ℕ → List (Fin 9312)) : ℕ → Weights 8 16 4 :=
  divisionMomentResponse (fun j => divisionExpandedGradientResponse v (batch j) j)

/-- Fixed initial buffers evolve by geometric decay to zeroth order.
The first-order buffer contributions depend on the scheduled gradient
responses, and gradient squares contribute at higher order. -/
theorem divisionContinuation_buffers_response {rates : ℝ → ℕ → ℝ}
    (hpath : ∀ δ t, divisionAdamWContinuation (rates δ) t seed = some (path δ t))
    (start k : ℕ) (response : ℕ → Weights 8 16 4) (i : Coordinate 8 16 4)
    (hfixed : ∀ δ : ℝ,
      ((path δ start).optimizer i).moment = ((path 0 start).optimizer i).moment ∧
      ((path δ start).optimizer i).variance = ((path 0 start).optimizer i).variance)
    (hresponse : ∀ j < k, Tendsto (fun δ => divisionContinuationGradient (path δ (start + j)) (start + j) i / δ)
      (𝓝[>] (0 : ℝ)) (𝓝 (response j i))) :
    let base := (path 0 start).optimizer i
    let t := start + k
    Tendsto (fun δ => (((path δ t).optimizer i).moment - (9 / 10 : ℝ) ^ k * base.moment) / δ)
      (𝓝[>] (0 : ℝ)) (𝓝 (divisionMomentResponse response k i)) ∧
    Tendsto (fun δ => (((path δ t).optimizer i).variance - (98 / 100 : ℝ) ^ k * base.variance) / δ)
      (𝓝[>] (0 : ℝ)) (𝓝 0) := by
  let base := (path 0 start).optimizer i
  have hto : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := nhdsWithin_le_nhds
  induction k with
  | zero =>
    simp only [Nat.add_zero, pow_zero, one_mul, fun δ => (hfixed δ).1, fun δ => (hfixed δ).2,
      sub_self, zero_div, divisionMomentResponse, Pi.zero_apply]
    exact ⟨tendsto_const_nhds, tendsto_const_nhds⟩
  | succ k ih =>
    let t := start + k
    obtain ⟨hm, hv⟩ := ih (fun j hj => hresponse j (hj.trans (Nat.lt_succ_self k)))
    have hg := hresponse k (Nat.lt_succ_self k)
    have hg0 : Tendsto (fun δ => divisionContinuationGradient (path δ t) t i) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
      have h := hg.mul hto
      simp only [mul_zero] at h
      apply h.congr'
      have hp : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
      filter_upwards [hp] with δ hδ
      change divisionContinuationGradient (path δ t) t i / δ * δ = divisionContinuationGradient (path δ t) t i
      field_simp [hδ.ne']
    have hsq : Tendsto (fun δ => divisionContinuationGradient (path δ t) t i ^ 2 / δ) (𝓝[>] (0 : ℝ))
        (𝓝 0) := by
      simpa only [mul_zero] using (hg.mul hg0).congr' (Eventually.of_forall fun δ => by
        change divisionContinuationGradient (path δ t) t i / δ * divisionContinuationGradient (path δ t) t i =
          divisionContinuationGradient (path δ t) t i ^ 2 / δ
        ring)
    have hfields (δ : ℝ) := divisionContinuation_optimizer (hpath δ) t i
    constructor
    · apply ((hm.const_mul (9 / 10 : ℝ)).add (hg.const_mul (1 - 9 / 10 : ℝ))).congr'
      apply Eventually.of_forall
      intro δ
      change _ = (((path δ (t + 1)).optimizer i).moment - (9 / 10 : ℝ) ^ (k + 1) * base.moment) / δ
      rw [hfields δ, pow_succ]
      dsimp only [scalarNativeStep]
      ring
    · have h := (hv.const_mul (98 / 100 : ℝ)).add (hsq.const_mul (1 - 98 / 100 : ℝ))
      simp only [mul_zero, add_zero] at h
      apply h.congr'
      apply Eventually.of_forall
      intro δ
      change _ = (((path δ (t + 1)).optimizer i).variance - (98 / 100 : ℝ) ^ (k + 1) * base.variance) / δ
      rw [hfields δ, pow_succ]
      dsimp only [scalarNativeStep]
      ring

/-- Relative to the exact zero-gradient decay of the post-launch moments,
the first moment has the scheduled linear response and the variance has
zero linear response. The launch itself has rate-independent buffers. -/
theorem divisionExpandedBuffers_response
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionExpandedRates oldRate anchor δ) t seed =
      some (path δ t)) (k : ℕ)
    (hreg : ∀ j < k, ∀ slot ∈ (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2,
      let (a, b) := Reference.operands slot
      let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
      ZeroEpsilonRegular v a b ∧ ZeroEpsilonRowNonzeroGates v a b)
    (i : Coordinate 8 16 4) :
    let base := (path 0 (anchor + 1)).optimizer i
    let t := anchor + 1 + k
    let batch j := (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2
    let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
    Tendsto (fun δ => (((path δ t).optimizer i).moment - (9 / 10 : ℝ) ^ k * base.moment) / δ)
      (𝓝[>] (0 : ℝ)) (𝓝 (divisionExpandedMomentResponse v batch k i)) ∧
    Tendsto (fun δ => (((path δ t).optimizer i).variance - (98 / 100 : ℝ) ^ k * base.variance) / δ)
      (𝓝[>] (0 : ℝ)) (𝓝 0) := by
  apply divisionContinuation_buffers_response hpath (anchor + 1) k _ i
  · intro δ
    rw [divisionContinuation_optimizer (hpath δ) anchor i, divisionContinuation_optimizer (hpath 0) anchor i,
      divisionExpandedRates_anchor hs hpath δ, divisionExpandedRates_anchor hs hpath 0]
    exact ⟨rfl, rfl⟩
  · exact fun j hj => divisionExpandedGradient_div_tendsto hs hpath j (hreg j hj) i

example {initial : DivisionAdamWState} (hs : divisionAdamWRun 2000 17 = some initial)
    (i : Coordinate 8 16 4) :=
  divisionExpandedBuffers_response (oldRate := fun _ => 1) (anchor := 0)
    hs (fun δ t => (divisionAdamWContinuation_total (divisionExpandedRates (fun _ => 1) 0 δ) t 17).choose_spec)
    0 (fun _ impossible => (Nat.not_lt_zero _ impossible).elim) i

example {initial : DivisionAdamWState} (hs : divisionAdamWRun 2000 11 = some initial)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      let v := divisionReciprocalRateWeights initial.weights (divisionNativeDirection initial 0) 0
      ZeroEpsilonRegular v a b ∧ ZeroEpsilonRowNonzeroGates v a b) (i : Coordinate 8 16 4) :=
  divisionExpandedGradient_div_tendsto (oldRate := fun _ => 1) (anchor := 0)
    hs (fun δ t => (divisionAdamWContinuation_total (divisionExpandedRates (fun _ => 1) 0 δ) t 11).choose_spec)
    0 (fun slot _ => hreg slot) i

end Transformer.Rotate90.CapriMicro
