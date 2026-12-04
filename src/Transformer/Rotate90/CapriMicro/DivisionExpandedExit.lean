module

public import Transformer.Rotate90.CapriMicro.DivisionExpandedBuffers

/-!
# Retaining the state at the end of a large-weight window

Source: `review/flat_spectrum.md`, *Retaining the buffers at a finite window exit*.
After near-cancellation, the weights approach a finite affine function of
the chosen scale. The moments approach their post-launch values attenuated
by one further step. The following update uses the actual advanced sampler
and bias clock.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Grokking.AdamW
open scoped Topology

/-- The near-cancellation rate after a window of length `k`. -/
noncomputable def divisionExpandedExitRate (k : ℕ) (κ δ : ℝ) : ℝ :=
  100 * (1 + κ * (δ / (99 / 100 : ℝ) ^ k))

/-- Use the expanded schedule through the window and a near-cancellation
rate at continuation update `anchor + 1 + k`. -/
noncomputable def divisionExpandedExitRates (oldRate : ℕ → ℝ) (anchor k : ℕ) (κ δ : ℝ)
    (t : ℕ) : ℝ :=
  if t < anchor + 1 + k then divisionExpandedRates oldRate anchor δ t else divisionExpandedExitRate k κ δ

/-- The limiting numerical state of a finite near-cancellation exit.
The reference state supplies the table, sampler and clock at the exit. -/
noncomputable def divisionExpandedExitState (base reference : DivisionAdamWState)
    (direction : Weights 8 16 4) (k : ℕ) (κ : ℝ) : DivisionAdamWState :=
  { reference with optimizer := fun i =>
    { (reference.optimizer i) with
      parameter := κ * direction i - 100 * divisionExpandedDirectionLimit base k i
      moment := (9 / 10 : ℝ) ^ (k + 1) * (base.optimizer i).moment
      variance := (98 / 100 : ℝ) ^ (k + 1) * (base.optimizer i).variance } }

private theorem exitRate_tendsto (k : ℕ) (κ : ℝ) :
    Tendsto (divisionExpandedExitRate k κ) (𝓝[>] (0 : ℝ)) (𝓝 100) := by
  have hc : Continuous (divisionExpandedExitRate k κ) :=
    continuous_const.mul (continuous_const.add ((continuous_id.div_const _).const_mul κ))
  have h : Tendsto (divisionExpandedExitRate k κ) (𝓝[>] (0 : ℝ)) (𝓝 (divisionExpandedExitRate k κ 0)) :=
    hc.continuousAt.continuousWithinAt
  simpa only [divisionExpandedExitRate, zero_div, mul_zero, add_zero, mul_one] using h

/-- All sufficiently small positive inverse launch rates preserve the
specified prefix and give positive rates up to and through the exit. -/
theorem divisionExpandedExitRates_eventually {oldRate : ℕ → ℝ} {anchor : ℕ}
    (hpositive : ∀ t < anchor, 0 < oldRate t) (k : ℕ) (κ : ℝ) :
    ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ),
      (∀ t < anchor, divisionExpandedExitRates oldRate anchor k κ δ t = oldRate t) ∧
      (∀ t, 0 < divisionExpandedExitRates oldRate anchor k κ δ t) := by
  have hδ : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  filter_upwards [hδ, (exitRate_tendsto k κ).eventually_const_lt (show (0 : ℝ) < 100 by norm_num)] with δ hδ hcancel
  refine ⟨fun t ht => ?_, fun t => ?_⟩
  · simp [divisionExpandedExitRates, divisionExpandedRates, ht, show t < anchor + 1 + k by omega]
  · unfold divisionExpandedExitRates divisionExpandedRates
    split_ifs with ht ha he
    · exact hpositive t ha
    · exact inv_pos.mpr hδ
    · norm_num
    · exact hcancel

/-- The exit weights and both raw buffers have a joint limit along
actual continuations with a fixed window length. The exit step inserts
its own batch before the next optimizer direction is read. -/
theorem divisionExpandedExit_tendsto {seed : UInt32} {oldRate : ℕ → ℝ} {anchor : ℕ}
    {s : DivisionAdamWState} {path jump : ℝ → ℕ → DivisionAdamWState}
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionExpandedRates oldRate anchor δ) t seed =
      some (path δ t))
    (k : ℕ) (κ : ℝ)
    (hjump : ∀ δ t,
      divisionAdamWContinuation (divisionExpandedExitRates oldRate anchor k κ δ) t seed = some (jump δ t))
    (hreg : ∀ j ≤ k, ∀ slot ∈ (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2,
      let (a, b) := Reference.operands slot
      ZeroEpsilonRegular (divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0) a b) :
    let n := anchor + 1 + k + 1
    let target := divisionExpandedExitState (path 0 (anchor + 1)) (path 0 n)
      (divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0) k κ
    Tendsto (fun δ => (jump δ n).weights) (𝓝[>] (0 : ℝ)) (𝓝 target.weights) ∧
    ∀ i,
      Tendsto (fun δ => ((jump δ n).optimizer i).moment) (𝓝[>] (0 : ℝ)) (𝓝 (target.optimizer i).moment) ∧
      Tendsto (fun δ => ((jump δ n).optimizer i).variance) (𝓝[>] (0 : ℝ))
        (𝓝 (target.optimizer i).variance) := by
  let n := anchor + 1 + k
  have hsame (δ : ℝ) : jump δ n = path δ n := by
    apply Option.some.inj
    exact (hjump δ n).symm.trans ((divisionAdamWContinuation_eq_of_rates n
      (fun t ht => by
        change t < anchor + 1 + k at ht
        simp only [divisionExpandedExitRates, ht, ite_true]) seed).trans (hpath δ n))
  refine ⟨tendsto_pi_nhds.mpr fun i => ?_, fun i => ?_⟩
  · have hw := tendsto_pi_nhds.mp (divisionExpandedWeights_tendsto hs hpath k) i
    have hd := divisionExpandedDirection_tendsto hs hpath k hreg i
    apply ((hw.const_mul κ).sub ((exitRate_tendsto k κ).mul hd)).congr'
    apply Eventually.of_forall
    intro δ
    have hr : divisionExpandedExitRates oldRate anchor k κ δ n = divisionExpandedExitRate k κ δ := by
      simp only [divisionExpandedExitRates, n, Nat.lt_irrefl, ite_false]
    change κ * divisionExpandedWeights path anchor k δ i -
      divisionExpandedExitRate k κ δ * divisionNativeDirection (path δ n) n i = (jump δ (n + 1)).weights i
    rw [divisionAdamW_weight_succ (hjump δ), hsame, hr]
    change κ * (-(δ / (99 / 100 : ℝ) ^ k) * (path δ n).weights i) -
      divisionExpandedExitRate k κ δ * divisionNativeDirection (path δ n) n i = _
    unfold divisionExpandedExitRate
    ring
  · obtain ⟨hm, hv⟩ := divisionExpanded_buffers_tendsto hs hpath k (fun j hj => hreg j hj.le) i
    have hg := divisionExpandedGradient_tendsto hs hpath k (hreg k le_rfl) i
    have hfields (δ : ℝ) : (jump δ (n + 1)).optimizer i =
        scalarNativeStep (9 / 10) (98 / 100) (1 / 100000000) (1 / 100)
          (divisionExpandedExitRates oldRate anchor k κ δ n)
          ((path δ n).optimizer i) (divisionContinuationGradient (path δ n) n i) := by
      rw [← hsame δ]
      exact divisionContinuation_optimizer (hjump δ) n i
    have hm' := (hm.const_mul (9 / 10 : ℝ)).add (hg.const_mul (1 - 9 / 10 : ℝ))
    have hv' := (hv.const_mul (98 / 100 : ℝ)).add ((hg.pow 2).const_mul (1 - 98 / 100 : ℝ))
    simp only [mul_zero, add_zero] at hm'
    simp only [zero_pow (by decide : (2 : ℕ) ≠ 0), mul_zero, add_zero] at hv'
    dsimp only [divisionExpandedExitState]
    rw [pow_succ, mul_comm ((9 / 10 : ℝ) ^ k), mul_assoc,
      pow_succ, mul_comm ((98 / 100 : ℝ) ^ k), mul_assoc]
    exact ⟨hm'.congr' (Eventually.of_forall fun δ => (congrArg ScalarState.moment (hfields δ)).symm),
      hv'.congr' (Eventually.of_forall fun δ => (congrArg ScalarState.variance (hfields δ)).symm)⟩

example :=
  divisionExpandedExitRates_eventually (oldRate := fun _ => 1) (anchor := 0)
    (fun _ _ => zero_lt_one) 1 (-1)

example {initial : DivisionAdamWState} (hs : divisionAdamWRun 2000 17 = some initial)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular (divisionReciprocalRateWeights initial.weights (divisionNativeDirection initial 0) 0) a b) :=
  divisionExpandedExit_tendsto (oldRate := fun _ => 1) (anchor := 0)
    hs (fun δ t => (divisionAdamWContinuation_total (divisionExpandedRates (fun _ => 1) 0 δ) t 17).choose_spec)
    0 1
    (fun δ t => (divisionAdamWContinuation_total (divisionExpandedExitRates (fun _ => 1) 0 0 1 δ) t 17).choose_spec)
    (fun _ _ slot _ => hreg slot)

end Transformer.Rotate90.CapriMicro
