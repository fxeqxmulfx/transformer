module

public import Transformer.Rotate90.CapriMicro.DivisionExpandedBuffers
public import Transformer.Rotate90.CapriMicro.DivisionLargeRateRecovery

/-!
# Choosing the scale of the large-rate direction

Source: `review/flat_spectrum.md`, *Choosing the scale of the large-rate
direction*. A finite window at large weight scale lets the retained
moments shrink. A final rate near 100 can leave any prescribed multiple
of the large-rate direction in the limit of this construction.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter
open scoped Topology

/-- If the rescaled direction is regular, every open neighborhood of
any multiple of it contains a limit of a native positive continuation.
There is one large step followed by finitely many rate-one updates, a
near-cancellation step, and a vanishing positive tail. -/
theorem divisionContinuation_limit_mem_of_scaled_large_direction
    {seed : UInt32} {oldRate : ℕ → ℝ} {anchor : ℕ} {s : DivisionAdamWState}
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpositive : ∀ t < anchor, 0 < oldRate t)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular (divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0) a b)
    (κ : ℝ) {S : Set (Weights 8 16 4)} (hS : IsOpen S)
    (hmem : (fun i => κ * divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0 i) ∈ S) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧
      Tendsto rate atTop (𝓝 0) ∧ (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧ w ∈ S := by
  choose path hpath using fun (δ : ℝ) t =>
    divisionAdamWContinuation_total (divisionExpandedRates oldRate anchor δ) t seed
  let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
  let d := divisionExpandedDirectionLimit (path 0 (anchor + 1))
  let point (k : ℕ) : Weights 8 16 4 := fun i => κ * v i - 100 * d k i
  have hd := divisionExpandedDirectionLimit_tendsto_zero (path 0 (anchor + 1))
  have hline : Tendsto point atTop (𝓝 (fun i => κ * v i)) := by
    apply tendsto_pi_nhds.mpr
    intro i
    simpa only [point, Pi.zero_apply, mul_zero, sub_zero] using
      (tendsto_const_nhds (x := κ * v i)).sub ((tendsto_pi_nhds.mp hd i).const_mul (100 : ℝ))
  obtain ⟨k, hk⟩ := (hline.eventually_mem (hS.mem_nhds hmem)).exists
  let a (δ : ℝ) := δ / (99 / 100 : ℝ) ^ k
  let cancel (δ : ℝ) := 100 * (1 + κ * a δ)
  let n := anchor + 1 + k
  let rates (δ : ℝ) (t : ℕ) := if t < n then divisionExpandedRates oldRate anchor δ t else cancel δ
  choose jump hjump using fun (δ : ℝ) t => divisionAdamWContinuation_total (rates δ) t seed
  have hsame (δ : ℝ) : jump δ n = path δ n := by
    apply Option.some.inj
    exact (hjump δ n).symm.trans ((divisionAdamWContinuation_eq_of_rates n
      (fun t ht => by simp only [rates, ht, ite_true]) seed).trans (hpath δ n))
  have hcancel : Tendsto cancel (𝓝[>] (0 : ℝ)) (𝓝 100) := by
    have h : Continuous cancel :=
      continuous_const.mul (continuous_const.add ((continuous_id.div_const _).const_mul κ))
    have hlim : Tendsto cancel (𝓝[>] (0 : ℝ)) (𝓝 (cancel 0)) :=
      h.continuousAt.continuousWithinAt
    simpa only [cancel, a, zero_div, mul_zero, add_zero, mul_one] using hlim
  have hhit : Tendsto (fun δ => (jump δ (n + 1)).weights) (𝓝[>] (0 : ℝ)) (𝓝 (point k)) := by
    apply tendsto_pi_nhds.mpr
    intro i
    have hv := tendsto_pi_nhds.mp (divisionExpandedWeights_tendsto hs hpath k) i
    have hd' := divisionExpandedDirection_tendsto hs hpath (fun _ slot _ => hreg slot) k i
    apply ((hv.const_mul κ).sub (hcancel.mul hd')).congr'
    apply Eventually.of_forall
    intro δ
    have hr : rates δ n = cancel δ := by simp only [rates, Nat.lt_irrefl, ite_false]
    change κ * divisionExpandedWeights path anchor k δ i -
      cancel δ * divisionNativeDirection (path δ n) n i = (jump δ (n + 1)).weights i
    rw [divisionAdamW_weight_succ (hjump δ), hsame, hr]
    change κ * (-a δ * (path δ n).weights i) - cancel δ * divisionNativeDirection (path δ n) n i =
      (1 - cancel δ / 100) * (path δ n).weights i - cancel δ * divisionNativeDirection (path δ n) n i
    unfold cancel
    ring
  have hδ : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  have hpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < cancel δ := hcancel.eventually_const_lt (by norm_num)
  let _ : (𝓝[>] (0 : ℝ)).NeBot := nhdsWithin_Ioi_neBot le_rfl
  obtain ⟨δ, htarget, hδpos, hcancelpos⟩ := ((hhit.eventually_mem (hS.mem_nhds hk)).and
    (hδ.and hpos)).exists
  have hprefix (t : ℕ) (ht : t < anchor) : rates δ t = oldRate t := by
    simp [rates, divisionExpandedRates, ht, show t < n by dsimp [n]; omega]
  have hrate (t : ℕ) : 0 < rates δ t := by
    unfold rates divisionExpandedRates
    split_ifs with ht ha he
    · exact hpositive t ha
    · exact inv_pos.mpr hδpos
    · norm_num
    · exact hcancelpos
  obtain ⟨rate, state, w, hagree, hrun, _, _, hp, hzero, hlim, hw⟩ :=
    division_adamW_limit_mem_of_reached_open hS (hjump δ (n + 1)) (fun t _ => hrate t) htarget
  exact ⟨rate, state, w, fun t ht => (hagree t (by dsimp [n]; omega)).trans (hprefix t ht),
    hp, hzero, hrun, hlim, hw⟩

/-- A positive choice of RMS epsilon on the large-rate direction can
supply both spectral budgets and all signed comparisons at one native
limit. Each seed uses its own state after the original 2,000 updates. -/
theorem division_adamW_limit_of_scaled_large_rate_checkpoint
    {seed : UInt32} {s : DivisionAdamWState}
    (hs : divisionAdamWRun 2000 seed = some s) (χ : MulChar (ZMod 97) ℂ)
    {eps : ℝ} (heps : 0 < eps)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular (divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0) a b)
    (hcert : divisionLogitTable eps
      (divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0) ∈
      divisionStrictRecoveryLogitRegion χ (divisionObserved s.table)) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      let observed := divisionObserved (state 0).table
      w ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed w ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin := by
  let observed := divisionObserved s.table
  let S := divisionLogitTable CapriMini.epsilon ⁻¹' divisionStrictRecoveryLogitRegion χ observed
  have hS : IsOpen S := (isOpen_divisionStrictRecoveryLogitRegion χ observed).preimage
    continuous_divisionLogitTable_native
  let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0
  let κ := Real.sqrt (CapriMini.epsilon / eps)
  have hκ : 0 < κ := Real.sqrt_pos.2 (div_pos CapriNorm.epsilon_pos heps)
  have hscale : divisionLogitTable CapriMini.epsilon (fun i => κ * v i) = divisionLogitTable eps v := by
    funext a b
    unfold divisionLogitTable
    rw [capriLogits_uniformScale hκ, show CapriMini.epsilon / κ ^ 2 = eps by
      dsimp only [κ]
      rw [Real.sq_sqrt (div_nonneg CapriNorm.epsilon_pos.le heps.le)]
      field_simp [CapriNorm.epsilon_pos.ne', heps.ne']]
  have hgood : (fun i => κ * v i) ∈ S := by
    change divisionLogitTable CapriMini.epsilon (fun i => κ * v i) ∈
      divisionStrictRecoveryLogitRegion χ observed
    rwa [hscale]
  obtain ⟨rate, state, w, _, hpos, hzero, hrun, hlim, hw⟩ :=
    divisionContinuation_limit_mem_of_scaled_large_direction (oldRate := fun _ => 0) (anchor := 0)
      hs (fun _ ht => (Nat.not_lt_zero _ ht).elim) hreg κ hS hgood
  have hstate : state 0 = s := Option.some.inj ((hrun 0).symm.trans hs)
  obtain ⟨hspec, hrec⟩ := hw
  change w ∈ divisionStrictSpectralBounds observed χ at hspec
  change HasDivisionAffineRecovery χ observed w at hrec
  exact ⟨rate, state, w, hpos, hzero, hrun, hlim, by
    rw [hstate]
    exact ⟨hspec, hrec, division_heldoutMargin_of_affine_recovery χ observed w hrec⟩⟩

example {s : DivisionAdamWState} (hs : divisionAdamWRun 2000 11 = some s)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular (divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0) a b) :=
  divisionContinuation_limit_mem_of_scaled_large_direction (oldRate := fun _ => 1) (anchor := 0)
    hs (fun _ _ => zero_lt_one) hreg 1 isOpen_univ (Set.mem_univ _)

end Transformer.Rotate90.CapriMicro
