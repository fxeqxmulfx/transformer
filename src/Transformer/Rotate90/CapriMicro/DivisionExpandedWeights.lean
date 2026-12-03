module

public import Transformer.Rotate90.CapriMicro.DivisionPairedRateRecovery
public import Transformer.Rotate90.CapriMicro.DivisionCycleFiniteTracking

/-!
# The large-weight direction over a finite AdamW window

Source: `review/flat_spectrum.md`, *Choosing the scale of the large-rate
direction*. After the large update, each rate-one step multiplies the
large-weight component by 0.99. The normalized weights approach the
same ray, and the regular scheduled gradients tend to zero.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Asymptotics
open scoped Topology

/-- Use the reached prefix, one large rate, and rate one on the window. -/
noncomputable def divisionExpandedRates (oldRate : ℕ → ℝ) (anchor : ℕ) (δ : ℝ) (t : ℕ) : ℝ :=
  if t < anchor then oldRate t else if t = anchor then δ⁻¹ else 1

/-- Undo the size and sign of the large rate, and the exact decay from
the subsequent rate-one updates. -/
noncomputable def divisionExpandedWeights (path : ℝ → ℕ → DivisionAdamWState)
    (anchor k : ℕ) (δ : ℝ) : Weights 8 16 4 :=
  fun i => -(δ / (99 / 100 : ℝ) ^ k) * (path δ (anchor + 1 + k)).weights i

variable {seed : UInt32} {oldRate : ℕ → ℝ} {anchor : ℕ}
variable {s : DivisionAdamWState} {path : ℝ → ℕ → DivisionAdamWState}

theorem divisionExpandedRates_anchor
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionExpandedRates oldRate anchor δ) t seed =
      some (path δ t)) (δ : ℝ) : path δ anchor = s := by
  apply Option.some.inj
  refine (hpath δ anchor).symm.trans ?_
  exact (divisionAdamWContinuation_eq_of_rates anchor
    (fun t ht => by simp only [divisionExpandedRates, ite_eq_left ht]) seed).trans hs

/-- At each fixed length of the window, the rescaled weights tend to the
first large-rate direction. The bound on native adaptive steps suffices,
independently of regularity of the forward pass. -/
theorem divisionExpandedWeights_tendsto
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionExpandedRates oldRate anchor δ) t seed =
      some (path δ t)) (k : ℕ) :
    Tendsto (divisionExpandedWeights path anchor k) (𝓝[>] (0 : ℝ))
      (𝓝 (divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0)) := by
  let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor)
  have hδ : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  have hto : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := nhdsWithin_le_nhds
  apply tendsto_pi_nhds.mpr
  intro i
  induction k with
  | zero =>
    have hv : Continuous (fun δ => v δ i) := continuous_const.sub (continuous_id.mul_const (s.weights i))
    apply hv.continuousAt.continuousWithinAt.tendsto.congr'
    filter_upwards [hδ] with δ hd
    change v δ i = -(δ / (99 / 100 : ℝ) ^ 0) * (path δ (anchor + 1)).weights i
    rw [divisionAdamW_weight_succ (hpath δ), divisionExpandedRates_anchor hs hpath]
    simp only [pow_zero, div_one, divisionExpandedRates, Nat.lt_irrefl, ite_false, ite_true,
      v, divisionReciprocalRateWeights]
    field_simp [hd.ne']
    ring
  | succ k ih =>
    let t := anchor + 1 + k
    have hscale : Tendsto (fun δ : ℝ => δ / (99 / 100 : ℝ) ^ (k + 1))
        (𝓝[>] (0 : ℝ)) (𝓝 0) := by simpa only [zero_div] using hto.div_const _
    have herr : Tendsto (fun δ => (δ / (99 / 100 : ℝ) ^ (k + 1)) *
        divisionNativeDirection (path δ t) t i) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
      apply squeeze_zero_norm' (a := fun δ => |δ / (99 / 100 : ℝ) ^ (k + 1)| * (17 / 10))
        ?_ (by simpa only [abs_zero, zero_mul] using hscale.abs.mul_const (17 / 10))
      apply Eventually.of_forall
      intro δ
      rw [Real.norm_eq_abs, abs_mul]
      exact mul_le_mul_of_nonneg_left (divisionNativeDirection_abs_le (hpath δ) t i) (abs_nonneg _)
    change Tendsto (fun δ => divisionExpandedWeights path anchor (k + 1) δ i) _ (𝓝 (v 0 i))
    rw [← add_zero (v 0 i)]
    apply (ih.add herr).congr'
    apply Eventually.of_forall
    intro δ
    have hr : divisionExpandedRates oldRate anchor δ t = 1 := by
      simp [divisionExpandedRates, t, show ¬ anchor + 1 + k < anchor by omega,
        show anchor + 1 + k ≠ anchor by omega]
    change -(δ / (99 / 100 : ℝ) ^ k) * (path δ t).weights i +
      δ / (99 / 100 : ℝ) ^ (k + 1) * divisionNativeDirection (path δ t) t i =
      -(δ / (99 / 100 : ℝ) ^ (k + 1)) * (path δ (t + 1)).weights i
    rw [divisionAdamW_weight_succ (hpath δ), hr, pow_succ]
    field_simp
    ring

/-- Uniform weight scaling relates the actual gradient to the normalized
gradient with scaled RMS epsilon. The batch belongs to the original sampler. -/
theorem divisionContinuationGradient_eq_negative_scale {seed : UInt32} {rate referenceRate : ℕ → ℝ}
    {state reference : ℕ → DivisionAdamWState}
    (hstate : ∀ t, divisionAdamWContinuation rate t seed = some (state t))
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    (t : ℕ) {scale : ℝ} (hscale : 0 < scale) (i : Coordinate 8 16 4) :
    divisionContinuationGradient (state t) t i =
      -scale * divisionBatchGradient (CapriMini.epsilon * scale ^ 2) (fun j => -scale * (state t).weights j)
        (divisionContinuationSample (reference t) t).2 i := by
  let w : Weights 8 16 4 := fun j => -scale * (state t).weights j
  have hsample := (divisionContinuation_sampler_independent hstate href t).2.2
  have hw : (state t).weights = -(fun j => scale⁻¹ * w j) := by
    funext j
    change (state t).weights j = -(scale⁻¹ * (-scale * (state t).weights j))
    field_simp [hscale.ne']
  change divisionContinuationGradient (state t) t i =
    -scale * divisionBatchGradient (CapriMini.epsilon * scale ^ 2) w (divisionContinuationSample (reference t) t).2 i
  conv_lhs => rw [divisionContinuationGradient, hsample, hw, divisionBatchGradient_neg, Pi.neg_apply,
    divisionBatchGradient_uniformScale (inv_pos.mpr hscale), inv_pow, div_inv_eq_mul, div_inv_eq_mul]
  ring

/-- The exact native minibatch gradient in the rate-one expanded window
is the scaled gradient at the normalized weights and RMS epsilon. -/
theorem divisionExpandedGradient_eq
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionExpandedRates oldRate anchor δ) t seed =
      some (path δ t)) (k : ℕ) {δ : ℝ} (hδ : 0 < δ) (i : Coordinate 8 16 4) :
    let t := anchor + 1 + k
    let a := δ / (99 / 100 : ℝ) ^ k
    let batch := (divisionContinuationSample (path 0 t) t).2
    divisionContinuationGradient (path δ t) t i =
      -a * divisionBatchGradient (CapriMini.epsilon * a ^ 2) (divisionExpandedWeights path anchor k δ) batch i := by
  exact divisionContinuationGradient_eq_negative_scale (hpath δ) (hpath 0) _ (by positivity) i

/-- The gradient on the actual scheduled batch tends to zero in the
large-weight window, provided the zero-epsilon direction is regular on
the rows of that batch. -/
theorem divisionExpandedGradient_tendsto
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionExpandedRates oldRate anchor δ) t seed =
      some (path δ t)) (k : ℕ)
    (hreg : ∀ slot ∈ (divisionContinuationSample (path 0 (anchor + 1 + k)) (anchor + 1 + k)).2,
      let (a, b) := Reference.operands slot
      ZeroEpsilonRegular (divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0) a b)
    (i : Coordinate 8 16 4) :
    Tendsto (fun δ => divisionContinuationGradient (path δ (anchor + 1 + k)) (anchor + 1 + k) i)
      (𝓝[>] (0 : ℝ)) (𝓝 0) := by
  let t := anchor + 1 + k
  let batch := (divisionContinuationSample (path 0 t) t).2
  let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
  let a (δ : ℝ) := δ / (99 / 100 : ℝ) ^ k
  let w := divisionExpandedWeights path anchor k
  have ha : Tendsto a (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    have ht : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := nhdsWithin_le_nhds
    simpa only [a, zero_div] using ht.div_const _
  have hε : Tendsto (fun δ => CapriMini.epsilon * a δ ^ 2) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    simpa using (ha.pow 2).const_mul CapriMini.epsilon
  have hg := boundedNear_zeroEpsilonBatchGradient (p := ((0 : ℝ), v))
    continuous_fst.continuousAt rfl continuous_snd.continuousAt batch hreg i
  have hg' := hg.comp_tendsto (hε.prodMk_nhds (divisionExpandedWeights_tendsto hs hpath k))
  have hn : Tendsto (fun δ => -a δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := by simpa only [neg_zero] using ha.neg
  have hp := isBoundedUnder_le_mul_tendsto_zero hg'.isBoundedUnder_le hn
  apply hp.congr'
  have hδ : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  filter_upwards [hδ] with δ hd
  change divisionBatchGradient (CapriMini.epsilon * a δ ^ 2) (w δ) batch i * -a δ =
    divisionContinuationGradient (path δ t) t i
  rw [divisionExpandedGradient_eq hpath k hd i]
  exact mul_comm _ _

example (k : ℕ) :
    ∃ (s : DivisionAdamWState) (path : ℝ → ℕ → DivisionAdamWState),
      divisionAdamWRun 2000 17 = some s ∧
      Tendsto (divisionExpandedWeights path 0 k) (𝓝[>] (0 : ℝ))
        (𝓝 (divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0)) := by
  choose path hpath using fun (δ : ℝ) t =>
    divisionAdamWContinuation_total (divisionExpandedRates (fun _ => 1) 0 δ) t 17
  have hs : divisionAdamWRun 2000 17 = some (path 0 0) := hpath 0 0
  exact ⟨path 0 0, path, hs,
    divisionExpandedWeights_tendsto (seed := 17) (oldRate := fun _ => 1) (anchor := 0) hs hpath k⟩

end Transformer.Rotate90.CapriMicro
