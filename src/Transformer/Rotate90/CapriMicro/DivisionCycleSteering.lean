module

public import Transformer.Rotate90.CapriMicro.DivisionCycleLimits
public import Transformer.Rotate90.CapriMicro.DivisionSamplerIndependence

/-!
# Reaching an open region by a frozen-phase AdamW step

Source: `review/flat_spectrum.md`, *The periodic sampler and a necessary
AdamW limit equation*. At fixed weights a long wait brings the direction
at a selected scheduled phase close to its periodic value. Finite rate
perturbations can realize that step to within an open target region.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set Grokking.AdamW
open scoped Topology

/-- A step of size `jump` at a fixed phase of the periodic moment stream,
with the native decoupled decay. -/
noncomputable def divisionFrozenPhaseStep (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (phase : ℕ) (jump : ℝ) : Weights 8 16 4 :=
  fun i => (1 - jump / 100) * w i - jump * divisionFrozenCycleDirection w p batch i phase

private theorem continuousAt_momentAt {w : Weights 8 16 4} (β : ℝ)
    {input : ℕ → Weights 8 16 4 → ℝ} (hinput : ∀ t, ContinuousAt (input t) w)
    {start : Weights 8 16 4 → ℝ} (hstart : ContinuousAt start w) (n : ℕ) :
    ContinuousAt (fun v => momentAt β (fun t => input t v) (start v) n) w := by
  induction n with
  | zero => exact hstart
  | succ n ih =>
    exact (ih.const_mul β).add ((hinput n).const_mul (1 - β))

private theorem continuousAt_periodicMoment {w : Weights 8 16 4} (β : ℝ) (p : ℕ)
    {input : ℕ → Weights 8 16 4 → ℝ} (hinput : ∀ t, ContinuousAt (input t) w) (n : ℕ) :
    ContinuousAt (fun v => periodicMoment β p (fun t => input t v) n) w :=
  continuousAt_momentAt β hinput
    ((continuousAt_momentAt β hinput continuousAt_const p).div_const (1 - β ^ p)) n

/-- The frozen phase step in *The periodic sampler and a necessary AdamW
limit equation* of `review/flat_spectrum.md` is continuous at a point of
continuity of the batch gradients, also in coordinates of zero variance. -/
theorem continuousAt_divisionFrozenPhaseStep (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (phase : ℕ) (jump : ℝ)
    (hgrad : ∀ t, ContinuousAt (fun v => divisionBatchGradient CapriMini.epsilon v (batch t)) w) :
    ContinuousAt (fun v => divisionFrozenPhaseStep v p batch phase jump) w := by
  apply continuousAt_pi.mpr
  intro i
  let g (t : ℕ) (v : Weights 8 16 4) := divisionBatchGradient CapriMini.epsilon v (batch t) i
  have hg (t : ℕ) : ContinuousAt (g t) w := continuousAt_pi.mp (hgrad t) i
  have hm := continuousAt_periodicMoment (9 / 10) p hg (phase + 1)
  have hv := continuousAt_periodicMoment (98 / 100) p (fun t => (hg t).pow 2) (phase + 1)
  have hc : ContinuousAt (fun v : Weights 8 16 4 => v i) w := (continuous_apply i).continuousAt
  have hden : Real.sqrt (periodicMoment (98 / 100) p (fun t => (g t w) ^ 2) (phase + 1)) +
      1 / 100000000 ≠ 0 :=
    (add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) (by norm_num)).ne'
  exact (hc.const_mul (1 - jump / 100)).sub
    ((hm.div (hv.sqrt.add continuousAt_const) hden).const_mul jump)

/-- At zero continuation rates only the sampler, buffers and clock move. -/
theorem divisionContinuation_weights_eq_of_zero_tail {seed : UInt32} {rate : ℕ → ℝ}
    {state : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (state t))
    {anchor : ℕ} (hzero : ∀ t ≥ anchor, rate t = 0) (t : ℕ) (ht : anchor ≤ t) :
    (state t).weights = (state anchor).weights := by
  induction t, ht using Nat.le_induction with
  | base => rfl
  | succ t ht ih =>
    rw [← ih]
    funext i
    simp [divisionAdamW_weight_succ hpath t i, hzero t ht]

/-- In the periodic sampler of `review/flat_spectrum.md`, the weights before
and after a selected phase jump can be approximated jointly by a positive
native prefix. The earlier rates and the jump rate are preserved exactly. -/
theorem divisionContinuation_reaches_open_pair_of_frozen_phase {seed : UInt32}
    {oldRate : ℕ → ℝ} {old : ℕ → DivisionAdamWState}
    (hold : ∀ t, divisionAdamWContinuation oldRate t seed = some (old t))
    {anchor : ℕ} (hpositive : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)}
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (old t) t).2) =ᶠ[atTop] batch)
    (hgrad : ∀ b : List (Fin 9312), ContinuousAt
      (fun w => divisionBatchGradient CapriMini.epsilon w b) (old anchor).weights)
    (phase : ℕ) {jump : ℝ} (hjump : 0 < jump)
    {S : Set (Weights 8 16 4 × Weights 8 16 4)} (hS : IsOpen S)
    (hmem : ((old anchor).weights, divisionFrozenPhaseStep (old anchor).weights p batch phase jump) ∈ S) :
    ∃ (rate : ℕ → ℝ) (before next : DivisionAdamWState) (n : ℕ),
      anchor ≤ n ∧ n % p = phase % p ∧
      (∀ t < anchor, rate t = oldRate t) ∧ rate n = jump ∧ (∀ t, 0 < rate t) ∧
      divisionAdamWContinuation rate n seed = some before ∧
      divisionAdamWContinuation rate (n + 1) seed = some next ∧ (before.weights, next.weights) ∈ S := by
  let frozenRate (t : ℕ) := if t < anchor then oldRate t else 0
  choose frozen hfrozen using fun t => divisionAdamWContinuation_total frozenRate t seed
  have hanchor : frozen anchor = old anchor :=
    Option.some.inj ((hfrozen anchor).symm.trans
      ((divisionAdamWContinuation_eq_of_rates anchor (fun t ht => ite_eq_left ht) seed).trans
        (hold anchor)))
  have hweight (t : ℕ) (ht : anchor ≤ t) : (frozen t).weights = (old anchor).weights := by
    rw [divisionContinuation_weights_eq_of_zero_tail hfrozen
      (fun k hk => ite_eq_right (Nat.not_lt.mpr hk)) t ht, hanchor]
  have hw : Tendsto (fun t => (frozen t).weights) atTop (𝓝 (old anchor).weights) :=
    tendsto_nhds_of_eventually_eq (eventually_atTop.mpr ⟨anchor, hweight⟩)
  have hbatchFrozen : (fun t => (divisionContinuationSample (frozen t) t).2) =ᶠ[atTop] batch := by
    filter_upwards [hbatch] with t ht
    exact (congrArg Prod.snd (divisionContinuation_sampler_independent hfrozen hold t).2.2).trans ht
  let index (k : ℕ) := k * p + phase
  let dest (k : ℕ) : Weights 8 16 4 := fun i =>
    (1 - jump / 100) * (old anchor).weights i -
      jump * divisionNativeDirection (frozen (index k)) (index k) i
  have hdest : Tendsto dest atTop
      (𝓝 (divisionFrozenPhaseStep (old anchor).weights p batch phase jump)) := by
    apply tendsto_pi_nhds.mpr
    intro i
    have hd := divisionContinuation_direction_tendsto_phase hfrozen hw hp hperiod hbatchFrozen
      (fun r _ => hgrad (batch r)) i phase
    exact tendsto_const_nhds.sub (hd.const_mul jump)
  have hpair := (tendsto_const_nhds (x := (old anchor).weights)).prodMk_nhds hdest
  obtain ⟨cut, hcut⟩ := eventually_atTop.mp (hpair.eventually (hS.mem_nhds hmem))
  let k := max anchor cut
  let n := index k
  have hn : anchor ≤ n := by
    calc
      anchor ≤ k := le_max_left _ _
      _ = k * 1 := (mul_one _).symm
      _ ≤ k * p := Nat.mul_le_mul_left _ hp
      _ ≤ n := Nat.le_add_right _ _
  have hmod : n % p = phase % p := by
    simp [n, index, Nat.add_mod]
  let rates (x : ℝ) (t : ℕ) :=
    if t < anchor then oldRate t else if t = n then jump else if t < n then x else 1
  have hjumpRate (x : ℝ) : rates x n = jump := by
    unfold rates
    rw [ite_eq_right (Nat.not_lt.mpr hn), ite_eq_left (show n = n from rfl)]
  choose state hstate using fun x t => divisionAdamWContinuation_total (rates x) t seed
  have hsame (t : ℕ) (ht : t ≤ n) : state 0 t = frozen t := by
    apply Option.some.inj
    rw [← hstate 0 t, ← hfrozen t]
    apply divisionAdamWContinuation_eq_of_rates t _ seed
    intro j hj
    have hjn : j < n := hj.trans_le ht
    simp only [rates, frozenRate, ite_eq_right (ne_of_lt hjn), ite_eq_left hjn]
  have hdestEq : (state 0 (n + 1)).weights = dest k := by
    funext i
    rw [divisionAdamW_weight_succ (hstate 0), hjumpRate, hsame n le_rfl, hweight n hn]
  have hrateCont (t : ℕ) : ContinuousAt (fun x => rates x t) 0 := by
    by_cases hta : t < anchor
    · simp only [rates, ite_eq_left hta, continuousAt_const]
    by_cases htn : t = n
    · simp only [rates, ite_eq_right hta, ite_eq_left htn, continuousAt_const]
    by_cases ht : t < n
    · simp only [rates, ite_eq_right hta, ite_eq_right htn, ite_eq_left ht]
      exact continuousAt_id
    · simp only [rates, ite_eq_right hta, ite_eq_right htn, ite_eq_right ht, continuousAt_const]
  have hcont (m : ℕ) (hm : m ≤ n + 1) : ContinuousAt (fun x => (state x m).weights) 0 :=
    (divisionAdamW_continuation_continuousAt_after hstate anchor
      (fun x t ht => by simp only [rates, ite_eq_left ht]) m (fun t _ => hrateCont t)
      (fun t ht ha _ b _ => by
        rw [hsame t (by omega), hweight t ha.le]
        exact hgrad b)).2.1
  have hnear : ∀ᶠ x in 𝓝 (0 : ℝ), ((state x n).weights, (state x (n + 1)).weights) ∈ S := by
    apply ((hcont n (Nat.le_succ _)).prodMk (hcont _ le_rfl)).eventually_mem
    apply hS.mem_nhds
    rw [hsame n le_rfl, hweight n hn, hdestEq]
    exact hcut k (le_max_right _ _)
  obtain ⟨radius, hr, hball⟩ := Metric.eventually_nhds_iff.mp hnear
  have hδ : 0 < radius / 2 := by positivity
  refine ⟨rates (radius / 2), state (radius / 2) n, state (radius / 2) (n + 1), n, hn, hmod,
    fun _ ht => ite_eq_left ht, hjumpRate _, ?_, hstate _ _, hstate _ _, hball ?_⟩
  · intro t
    by_cases hta : t < anchor
    · simpa only [rates, ite_eq_left hta] using hpositive t hta
    by_cases he : t = n
    · simpa only [rates, ite_eq_right hta, ite_eq_left he] using hjump
    by_cases ht : t < n
    · simpa only [rates, ite_eq_right hta, ite_eq_right he, ite_eq_left ht] using hδ
    · simp only [rates, ite_eq_right hta, ite_eq_right he, ite_eq_right ht, zero_lt_one]
  · rw [Real.dist_eq, sub_zero, abs_of_pos hδ]
    linarith

/-- In the native run of `review/flat_spectrum.md` (*The periodic sampler
and a necessary AdamW limit equation*), an open neighborhood of a frozen
phase step can be reached by a positive-rate prefix from the given state.
The earlier rates and the jump rate are preserved exactly. -/
theorem divisionContinuation_reaches_open_of_frozen_phase {seed : UInt32}
    {oldRate : ℕ → ℝ} {old : ℕ → DivisionAdamWState}
    (hold : ∀ t, divisionAdamWContinuation oldRate t seed = some (old t))
    {anchor : ℕ} (hpositive : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)}
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (old t) t).2) =ᶠ[atTop] batch)
    (hgrad : ∀ b : List (Fin 9312), ContinuousAt
      (fun w => divisionBatchGradient CapriMini.epsilon w b) (old anchor).weights)
    (phase : ℕ) {jump : ℝ} (hjump : 0 < jump)
    {S : Set (Weights 8 16 4)} (hS : IsOpen S)
    (hmem : divisionFrozenPhaseStep (old anchor).weights p batch phase jump ∈ S) :
    ∃ (rate : ℕ → ℝ) (next : DivisionAdamWState) (n : ℕ),
      anchor ≤ n ∧ n % p = phase % p ∧
      (∀ t < anchor, rate t = oldRate t) ∧ rate n = jump ∧ (∀ t, 0 < rate t) ∧
      divisionAdamWContinuation rate (n + 1) seed = some next ∧ next.weights ∈ S := by
  obtain ⟨rate, _, next, n, hn, hmod, hprefix, hrate, hpos, _, hnext, hS'⟩ :=
    divisionContinuation_reaches_open_pair_of_frozen_phase hold hpositive hp hperiod hbatch
      hgrad phase hjump (hS.preimage continuous_snd) hmem
  exact ⟨rate, next, n, hn, hmod, hprefix, hrate, hpos, hnext, hS'⟩

end Transformer.Rotate90.CapriMicro
