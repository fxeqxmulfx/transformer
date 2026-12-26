module

public import Transformer.CapriMilli.V3.ConvergenceSchedule
public import Transformer.CapriMilli.V3.StaysLyapunov
public import Transformer.Grokking.Protocol.AdamConvergence.RegionFaces

/-!
# A walled region keeps a run of AdamW with any schedule of small rates

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `wsd`, `adamw`, `Layout` and
`finish_backward`, which `experiments/capri_milli_v3` shares; `review/flat_spectrum.md`, items WD13
and WD17, for the energy. The theorems are not in the source.

`partialAdamPath_mem_of_crossings` keeps a run in a compact region while its steps meet the frontier
only at high energies. Its run has the warmup `(t - 1) / warmup` of openai/grok and then a constant
rate. The program's warmup is `t / warmup`, and its rate falls to `0` at the end. Here the same is
proved for every schedule of rates in `[0, rateBound]` (`exists_rateBound_mem_of_crossings`), and
`StaysEscape` draws the conclusion for a region with a wall.

The proof is shorter than for the warmup of openai/grok. The energy with the memory of the past
steps does not increase from the first update on (`exists_runEnergy_le`), and before the first
update there is no memory. So along the run the energy is at most that of the start, and a step
meets the frontier at an energy of at most `level + steepness · length · rateBound < barrier`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Grokking.Protocol.AdamConvergence

variable {ι : Type*} [Fintype ι] {decays : ι → Bool} {beta1 beta2 eps decay : ℝ}

/-- **The length of a step from a box** at any rate up to `top`: at most
`top · √card · (decay · radius + size / ε)` while the fields so far are at most `size`. -/
theorem dist_euclideanPath_succ_le {rates : ℕ → ℝ} {field : (ι → ℝ) → ι → ℝ} {path : ℕ → ι → ℝ}
    {step : ℕ} {top radius bound size : ℝ} (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (eps_pos : 0 < eps) (decay_nonneg : 0 ≤ decay) (radius_nonneg : 0 ≤ radius)
    (run : IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps (fun _ => field)
      path) (rate_nonneg : 0 ≤ rates (step + 1)) (rate_le : rates (step + 1) ≤ top)
    (member : euclideanPath path step ∈ coordinateBox (partialRadii decays radius bound))
    (size_nonneg : 0 ≤ size)
    (bounded : ∀ past ≤ step, ∀ coordinate, |field (path past) coordinate| ≤ size) :
    dist (euclideanPath path (step + 1)) (euclideanPath path step) ≤
      top * (√(Fintype.card ι) * (decay * radius + size / eps)) := by
  have top_nonneg : 0 ≤ top := rate_nonneg.trans rate_le
  rw [dist_eq_norm, mul_left_comm]
  refine norm_le_sqrt_card_mul (by positivity) fun coordinate => ?_
  change |path (step + 1) coordinate - path step coordinate| ≤ _
  rw [run step coordinate, sub_sub_cancel_left, abs_neg, abs_mul, abs_of_nonneg rate_nonneg]
  refine mul_le_mul rate_le ((abs_add_le _ _).trans ?_) (abs_nonneg _) top_nonneg
  rw [abs_mul, abs_of_nonneg (coordinateDecay_nonneg decay_nonneg decays coordinate)]
  exact add_le_add (coordinateDecay_mul_abs_le decay_nonneg (by positivity) member coordinate)
    (Grokking.AdamW.history_direction_prefix_abs_bound beta1 beta2 eps size _ (step + 1)
      beta1_nonneg beta1_lt eps_pos (Nat.succ_pos step) fun past before =>
        bounded past (Nat.lt_succ_iff.1 before) coordinate)

variable {loss : EuclideanSpace ℝ ι → ℝ} {damping : EuclideanSpace ℝ ι → ι → ℝ}

/-- **A run with any schedule of small rates is in the region while its steps meet the frontier only
at high energies.** The bound of the rates depends on neither the start nor the schedule. -/
theorem exists_rateBound_mem_of_crossings (analytic : ∀ point, AnalyticAt ℝ loss point)
    (damping_pos : ∀ point coordinate, 0 < damping point coordinate)
    (damping_le : ∀ point coordinate, damping point coordinate ≤ 1)
    (damping_decayed : ∀ point coordinate, decays coordinate → damping point coordinate = 1)
    (damping_lipschitz : ∀ coordinate, LocallyLipschitz fun point => damping point coordinate)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {region : Set (EuclideanSpace ℝ ι)} (compact : IsCompact region)
    (inside : ∀ point ∈ region, ∀ i, decays i → decay * |point i| < 1)
    {level barrier : ℝ} (gap : level < barrier) :
    ∃ rateBound > 0, ∀ rates : ℕ → ℝ, (∀ update, 0 ≤ rates update ∧ rates update ≤ rateBound) →
      ∀ path, IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps
        (fun _ => dampedField loss damping) path → euclideanPath path 0 ∈ region →
      energy loss decays eps decay (euclideanPath path 0) ≤ level →
      ∀ step, (∀ past < step, ∀ point ∈ frontier region,
        point ∈ segment ℝ (euclideanPath path past) (euclideanPath path (past + 1)) →
          barrier ≤ energy loss decays eps decay point) → euclideanPath path step ∈ region := by
  obtain ⟨radius, bound, margin, radius_nonneg, radius_lt, margin_pos, around⟩ :=
    exists_box_around_region decay_pos compact inside
  obtain ⟨size, size_nonneg, size_le⟩ := exists_abs_dampedField_le analytic damping_lipschitz
    (isCompact_coordinateBox (partialRadii decays radius bound))
  obtain ⟨steepness, steepness_nonneg, steep⟩ :=
    exists_partialPenalizedLoss_le_add analytic eps_pos.le decay_pos radius_lt decays bound
  obtain ⟨energyRate, energyRate_pos, falls⟩ := exists_runEnergy_le (weight := 1) analytic
    damping_pos damping_le damping_decayed damping_lipschitz beta1_nonneg beta1_lt beta2_nonneg
      beta2_lt eps_pos decay_pos radius_lt bound one_pos
  set length := √(Fintype.card ι) * (decay * radius + size / eps)
  have length_nonneg : 0 ≤ length := by positivity
  have height : 0 < barrier - level := sub_pos.2 gap
  set top := min energyRate
    (min (margin / (length + 1)) ((barrier - level) / (2 * (steepness * length + 1))))
  have top_pos : 0 < top := by positivity
  have top_margin : top * length ≤ margin := by
    have scaled := (le_div_iff₀ (by positivity)).1
      ((min_le_right _ _).trans (min_le_left _ _) : top ≤ margin / (length + 1))
    linarith
  have top_height : steepness * (top * length) < barrier - level := by
    have scaled := (le_div_iff₀ (by positivity)).1 ((min_le_right _ _).trans (min_le_right _ _) :
      top ≤ (barrier - level) / (2 * (steepness * length + 1)))
    nlinarith [mul_nonneg top_pos.le (mul_nonneg steepness_nonneg length_nonneg)]
  refine ⟨top, top_pos, fun rates rates_mem path run start_mem start_le step crossings => ?_⟩
  have region_subset : region ⊆ coordinateBox (partialRadii decays radius bound) :=
    fun point member => around point member point (by rw [dist_self]; exact margin_pos.le)
  induction step using Nat.strong_induction_on with
  | _ step earlier =>
  cases step with
  | zero => exact start_mem
  | succ step =>
    have visited : ∀ past ≤ step, euclideanPath path past ∈ region := fun past before =>
      earlier past (Nat.lt_succ_of_le before) fun older older_lt =>
        crossings older (older_lt.trans (Nat.lt_succ_of_le before))
    have boxed : ∀ past ≤ step, euclideanPath path past ∈
        coordinateBox (partialRadii decays radius bound) :=
      fun past before => region_subset (visited past before)
    have short : dist (euclideanPath path (step + 1)) (euclideanPath path step) ≤ top * length :=
      dist_euclideanPath_succ_le beta1_nonneg beta1_lt eps_pos decay_pos.le radius_nonneg run
        (rates_mem _).1 (rates_mem _).2 (boxed step le_rfl) size_nonneg
          fun past before => size_le _ (boxed past before)
    have next_mem := around _ (visited step le_rfl) _ (short.trans top_margin)
    have low : energy loss decays eps decay (euclideanPath path step) ≤ level := by
      have below := (falls rates (fun update => ⟨(rates_mem update).1,
        (rates_mem update).2.trans (min_le_left _ _)⟩) path run (fun coordinate decayed => by
          simpa [partialRadii, decayed] using boxed 0 (Nat.zero_le _) coordinate) 0 step
            (Nat.zero_le _) fun past before coordinate free => by
              simpa [partialRadii, free] using boxed past before coordinate).2
      beta_reduce at below
      rw [runEnergy_zero] at below
      exact (le_add_of_nonneg_right (mul_nonneg one_pos.le (sq_nonneg _))).trans
        (below.trans start_le)
    by_contra outside
    obtain ⟨crossing, between, on_frontier⟩ :=
      exists_mem_segment_frontier (visited step le_rfl) outside
    have near : dist crossing (euclideanPath path step) ≤ top * length := by
      rw [dist_eq_norm]
      exact (norm_sub_le_of_mem_segment between).trans ((dist_eq_norm _ _).symm.trans_le short)
    have crossing_le := (steep _ (boxed step le_rfl) _ ((convex_coordinateBox _).segment_subset
      (boxed step le_rfl) next_mem between)).trans
        (add_le_add low (mul_le_mul_of_nonneg_left near steepness_nonneg))
    have high := crossings step (Nat.lt_succ_self step) crossing on_frontier between
    change energy loss decays eps decay crossing ≤ _ at crossing_le
    linarith

/-! The witnesses: a run on two numbers of which the first is decayed, with the field `1`, one step
from `0`; and the loss `‖x‖² / 2` on two numbers with `ε = 1`, of which the first has the decay `1`
and the second has the capped gradient, in the ball of radius `1 / 2`. -/

example := dist_euclideanPath_succ_le (decays := fun index : Fin 2 => index = 0)
  (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1) (decay := 1) (field := fun _ _ => 1) (step := 0)
  (top := 1) (radius := 1) (bound := 1) (size := 1) (by norm_num) (by norm_num) one_pos zero_le_one
  zero_le_one (isMinibatchPath_scheduledAdamRun (fun _ => 1) _ _ _ _ _ 0) zero_le_one le_rfl
  (fun index => by
    fin_cases index <;> simp [partialRadii, euclideanPath, scheduledAdamRun]) zero_le_one
  fun _ _ _ => by simp

example := exists_rateBound_mem_of_crossings (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50)
  (eps := 1) (decay := 1) (decays := fun index => index = 0) analyticAt_half_mul_norm_sq
  (gradientCap_pos _ fun index => index = 1) (gradientCap_le_one _ _)
  (fun _ index first => gradientCap_of_not_capped _ _ (by simp_all))
  (locallyLipschitz_gradientCap analyticAt_half_mul_norm_sq _) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) one_pos one_pos (isCompact_closedBall 0 (1 / 2))
  (fun _ member index _ => one_mul_abs_lt_of_mem_closedBall_half member index) (level := 1 / 16)
  (barrier := 1 / 8) (by norm_num)

end Transformer.CapriMilli.V3
