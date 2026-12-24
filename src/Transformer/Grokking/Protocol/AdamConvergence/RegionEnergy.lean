module

public import Transformer.Grokking.Protocol.AdamConvergence.RegionBasin
public import Transformer.Grokking.Protocol.AdamConvergence.RegionLevel

/-!
# A start with less energy than every wrong stationary point ends at right answers

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` and `finish_backward`, which
`experiments/capri_milli_v3` shares; openai/grok at 3d64b1d8, `grok/training.py`,
`CustomAdamW.step`, for AdamW that decays every coordinate; `review/flat_spectrum.md`, items WD13
and WD17, for the energy. Let the loss be bounded below, let `good` be an open set of weights, and
let every stationary point of the energy with energy below `barrier` be in `good`. Then for every
small rate a run on the full batch whose start has an energy of at most `level < barrier` converges
to a point of `good` and is in `good` from some update on. No region has to be given: the weights
below the level `barrier` are one.

* `adamW_converges_to_good`: AdamW that decays every coordinate. The condition compares two numbers,
  the energy of the start and the least energy of a wrong stationary point.
* `partialAdamW_converges_to_good_of_level`: the program's AdamW, which leaves the offsets and the
  gains undecayed. Nothing pulls these back, so one more condition is needed: wherever one of them
  reaches `bound`, the energy is at least `barrier`. Only stationary points whose undecayed
  coordinates are at most `bound` count. For the network this condition is strong and is not shown:
  the energy of weights whose scores do not read a band does not change with the offset of the band.

What the condition is. The energy of a given start can be computed. The least energy of a wrong
stationary point is a property of the network and the task, and it is not computed here. The
condition is sufficient; nothing here says that it is necessary. It is strong. If the network can
fit the seen questions with wrong answers on others, one expects wrong stationary points of low
energy, and then a start from the initialization, whose loss is not small, is not below them. For
such a start the condition of `partialAdamW_converges_to_good` is weaker: it asks for a region that
keeps those points out. The rate must be below a bound that is not computed.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology

variable {ι : Type*} [Fintype ι]

/-- With every coordinate decayed the energy is `penalizedLoss`. -/
lemma energy_of_forall_decays (loss : EuclideanSpace ℝ ι → ℝ) (eps decay : ℝ) :
    energy loss (fun _ => true) eps decay = penalizedLoss loss eps decay := by
  funext point
  simp [energy, penalizedLoss]

/-- With every coordinate decayed the gradient of the energy is `penalizedGradient`. -/
lemma partialPenalizedGradient_of_forall_decays (loss : EuclideanSpace ℝ ι → ℝ) (eps decay : ℝ) :
    partialPenalizedGradient loss eps decay (fun _ => true) =
      penalizedGradient loss eps decay := by
  funext point
  simp [partialPenalizedGradient, penalizedGradient, coordinateDecay]

/-- **A start below every wrong stationary point ends at a good point**, for AdamW that decays only
some coordinates. The energy is at least `barrier` wherever an undecayed coordinate reaches `bound`,
and every stationary point with undecayed coordinates of at most `bound` and energy below `barrier`
is in the open set `good`. -/
theorem partialAdamW_converges_to_good_of_level {loss : EuclideanSpace ℝ ι → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) {floor : ℝ}
    (floor_le : ∀ point, floor ≤ loss point) (decays : ι → Bool)
    {damping : EuclideanSpace ℝ ι → ι → ℝ}
    (damping_pos : ∀ point i, 0 < damping point i) (damping_le : ∀ point i, damping point i ≤ 1)
    (damping_decayed : ∀ point i, decays i → damping point i = 1)
    (damping_lipschitz : ∀ i, LocallyLipschitz fun point => damping point i)
    {beta1 beta2 eps decay : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {level barrier bound : ℝ} (gap : level < barrier)
    (faces : ∀ point : EuclideanSpace ℝ ι, (∀ i, decays i → decay * |point i| < 1) →
      (∀ i, ¬ decays i → |point i| ≤ bound) → (∃ i, ¬ decays i ∧ |point i| = bound) →
        barrier ≤ energy loss decays eps decay point)
    {good : Set (EuclideanSpace ℝ ι)} (good_open : IsOpen good)
    (stationary_good : ∀ point : EuclideanSpace ℝ ι, (∀ i, decays i → decay * |point i| < 1) →
      (∀ i, ¬ decays i → |point i| ≤ bound) → energy loss decays eps decay point < barrier →
        partialPenalizedGradient loss eps decay decays point = 0 → point ∈ good) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ start : ι → ℝ,
      (∀ i, decays i → decay * |start i| < 1) → (∀ i, ¬ decays i → |start i| ≤ bound) →
      energy loss decays eps decay (WithLp.toLp 2 start) ≤ level →
      let path := partialAdamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays
        (dampedField loss damping) start
      ∃ limit ∈ good, Tendsto path atTop (𝓝 limit) ∧ ∀ᶠ step in atTop, path step ∈ good := by
  have continuous : Continuous loss :=
    continuous_iff_continuousAt.2 fun point => (analytic point).continuousAt
  obtain ⟨rateBound, rateBound_pos, runs⟩ := partialAdamW_converges_to_good analytic decays
    damping_pos damping_le damping_decayed damping_lipschitz warmup beta1_nonneg beta1_lt
      beta2_nonneg beta2_lt eps_pos decay_pos
      (isCompact_levelRegion continuous eps_pos decay_pos floor_le decays bound barrier)
      (fun _ member => member.1) gap (fun _ => le_energy_of_mem_frontier_levelRegion continuous
        eps_pos decay_pos floor_le faces) good_open
      fun point member => stationary_good point member.1 member.2.1
  exact ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt start inside free_le start_le =>
    (runs rate rate_pos rate_lt start ⟨inside, free_le, start_le.trans gap.le⟩ start_le).2⟩

/-- **A start with less energy than every wrong stationary point ends at a good point**, for
full-batch AdamW that decays every coordinate. If every stationary point of `loss + ε Σ h` in the
open box of the decay with energy below `barrier` is in the open set `good`, then for every small
rate a run from the box with an energy of at most `level < barrier` converges to a point of `good`
and is in `good` from some update on. -/
theorem adamW_converges_to_good {loss : EuclideanSpace ℝ ι → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) {floor : ℝ}
    (floor_le : ∀ point, floor ≤ loss point) {beta1 beta2 eps decay : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {level barrier : ℝ} (gap : level < barrier) {good : Set (EuclideanSpace ℝ ι)}
    (good_open : IsOpen good) (stationary_good : ∀ point ∈ decayBox ι decay,
      penalizedLoss loss eps decay point < barrier →
        penalizedGradient loss eps decay point = 0 → point ∈ good) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ start : ι → ℝ,
      WithLp.toLp 2 start ∈ decayBox ι decay →
      penalizedLoss loss eps decay (WithLp.toLp 2 start) ≤ level →
      let path := adamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ loss start
      ∃ limit ∈ good, Tendsto path atTop (𝓝 limit) ∧ ∀ᶠ step in atTop, path step ∈ good := by
  have energies := energy_of_forall_decays loss eps decay
  have gradients := partialPenalizedGradient_of_forall_decays loss eps decay
  obtain ⟨rateBound, rateBound_pos, runs⟩ := partialAdamW_converges_to_good_of_level analytic
    floor_le (fun _ => true) (damping := fun _ _ => 1) (fun _ _ => one_pos) (fun _ _ => le_rfl)
    (fun _ _ _ => rfl) (fun _ => LocallyLipschitz.const 1) warmup beta1_nonneg beta1_lt
    beta2_nonneg beta2_lt eps_pos decay_pos (bound := 0) gap
    (fun _ _ _ ⟨_, undecayed, _⟩ => absurd rfl undecayed) good_open
    fun point inside _ low stationary => stationary_good point (fun i => inside i rfl)
      (energies ▸ low) (gradients ▸ stationary)
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt start inside start_le => ?_⟩
  have same : partialAdamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ (fun _ => true)
      (dampedField loss fun _ _ => 1) start =
        adamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ loss start := by
    funext step
    have field : dampedField loss (fun _ _ => 1) = lossField loss := by
      funext point coordinate
      simp [dampedField, lossField]
    rw [partialAdamPath, partialAdamRun_of_forall_decays _ (fun _ => rfl), field, adamPath]
  exact same ▸ runs rate rate_pos rate_lt start (fun i _ => inside i)
    (fun _ undecayed => absurd rfl undecayed) (energies ▸ start_le)

/-! The witnesses: the loss `‖x‖² / 2` on two coordinates with `ε = 1`, whose energy has the one
stationary point `0`, and the ball of radius `1/8` as `good`. In the first the second coordinate has
no decay, the capped gradient and the bound `2`, and the starts have an energy of at most `1`; in
the second both have the decay `1`, and the starts have an energy of at most `10`. -/

example := energy_of_forall_decays (ι := Fin 2) (fun point => 1 / 2 * ‖point‖ ^ 2) 1 1

example := partialPenalizedGradient_of_forall_decays (ι := Fin 2)
  (fun point => 1 / 2 * ‖point‖ ^ 2) 1 1

example := partialAdamW_converges_to_good_of_level (ι := Fin 2) (beta1 := 9 / 10)
  (beta2 := 49 / 50) (eps := 1) (decay := 1) analyticAt_half_mul_norm_sq (floor := 0)
  (fun _ => by positivity) (fun index => index = 0) (gradientCap_pos _ fun index => index = 1)
  (gradientCap_le_one _ _) (fun _ index first => gradientCap_of_not_capped _ _ (by simp_all))
  (locallyLipschitz_gradientCap analyticAt_half_mul_norm_sq _) 10 (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) one_pos one_pos (level := 1) (barrier := 2) (bound := 2) one_lt_two
  (fun _ inside _ reaches => two_le_energy_half_mul_norm_sq inside reaches)
  (Metric.isOpen_ball (x := 0) (ε := 1 / 8)) fun _ inside _ _ stationary => by
    simp [eq_zero_of_partialPenalizedGradient_half inside stationary]

example := adamW_converges_to_good (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1)
  (decay := 1) analyticAt_half_mul_norm_sq (floor := 0) (fun _ => by positivity) 10 (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) one_pos one_pos (level := 10) (barrier := 11)
  (by norm_num) (Metric.isOpen_ball (x := 0) (ε := 1 / 8)) fun _ inside _ stationary => by
    simp [eq_zero_of_partialPenalizedGradient_half (fun index _ => inside index)
      ((congrFun (partialPenalizedGradient_of_forall_decays _ _ _) _).trans stationary)]

end Transformer.Grokking.Protocol.AdamConvergence
