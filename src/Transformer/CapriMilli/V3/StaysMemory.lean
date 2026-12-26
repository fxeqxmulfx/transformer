module

public import Transformer.CapriMilli.V3.StaysLyapunov

/-!
# Training keeps the right answers: the memory of the past steps is as small as wanted

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, `wsd` and `finish_backward`, which
Capri-Milli v3 shares; `review/flat_spectrum.md`, items WD13 and WD17. The setting is that of
`StaysLyapunov`.

The energy of `exists_runEnergy_le` has three parts: the loss, `ε` times the penalty of the decayed
numbers, and the squared memory of the past steps. The first two can be computed from the weights
after an update. The third cannot: it needs every step before. But a step is at most a constant
times its rate while the run is in the box, so with small rates the memory is below any tolerance,
after every update and from every start (`exists_rateBound_memory_le`). This leaves a statement
about the first two parts alone: for every margin above `0` there is a bound of the rates below
which `loss + ε Σ h` never rises by more than the margin (`exists_penalizedLoss_le`).

It is the rise over the whole run that is below the margin, and not the rise of one update.

**How small the rates have to be** for a margin is not computed, but the bound that this proof gives
is small. It is at most that of `exists_runEnergy_le` for the weight `1`, so at most
`ε (1 - ρ) / 8`. With the `ε = 10⁻⁸` and the `β = (0.9, 0.98)` of the ten seeds of
`experiments/capri_milli_convergence/task.md` this is below `1.3 · 10⁻¹¹`, some `8 · 10⁸` times
below their rate `0.01`. The rates of their `441047` updates would then add up to less than
`6 · 10⁻⁶`, and no number of the network would move by more than `2 · 10⁻⁵` (`StaysSpeed`). For a
run as long as theirs the theorems from here on speak of weights that hardly move.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.AdamW (historyDirection)
open Grokking.Protocol.AdamConvergence

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}
  {damping : EuclideanSpace ℝ ι → ι → ℝ} {decays : ι → Bool}
  {beta1 beta2 eps decay startRadius : ℝ}

/-- **The memory of the past steps is below any tolerance** for every schedule of small enough
rates, after every update, for as long as the undecayed numbers are at most `bound`. -/
theorem exists_rateBound_memory_le (analytic : ∀ point, AnalyticAt ℝ loss point)
    (damping_lipschitz : ∀ coordinate, LocallyLipschitz fun point => damping point coordinate)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (startRadius_lt : decay * startRadius < 1) (bound : ℝ) {tolerance : ℝ}
    (tolerance_pos : 0 < tolerance) :
    ∃ rateBound > 0, ∀ rates : ℕ → ℝ, (∀ update, 0 ≤ rates update ∧ rates update ≤ rateBound) →
      ∀ path, IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps
        (fun _ => dampedField loss damping) path →
      (∀ coordinate, decays coordinate → |path 0 coordinate| ≤ startRadius) → ∀ step,
        (∀ past ≤ step, ∀ coordinate, ¬ decays coordinate → |path past coordinate| ≤ bound) →
          geometricMemory (momentMemoryRatio beta1 beta2) (euclideanPath path) step ≤
            tolerance := by
  obtain ⟨radius, size, radius_lt, start_le, size_nonneg, room, bounded⟩ :=
    exists_partialRadius (decays := decays) (start := fun _ => max startRadius 0) analytic
      damping_lipschitz eps_pos decay_pos (fun _ _ => by
        rw [abs_of_nonneg (le_max_right _ _), mul_max_of_nonneg _ _ decay_pos.le, mul_zero]
        exact max_lt startRadius_lt one_pos) bound
  have compact := isCompact_coordinateBox (partialRadii decays radius bound)
  obtain ⟨smoothness, lipschitz⟩ := exists_lipschitzOnWith_dampedField analytic damping_lipschitz
    compact
  obtain ⟨wide, near_wide⟩ := Metric.isBounded_iff.1 compact.isBounded
  obtain ⟨boxRate, boxRate_pos, stays⟩ := exists_rateBound_mem_coordinateBox decays beta1_nonneg
    beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos lipschitz size_nonneg room bounded
  obtain ⟨ratio_nonneg, ratio_lt⟩ := momentMemoryRatio_mem beta1_nonneg beta1_lt beta2_lt
  set ratio := momentMemoryRatio beta1 beta2
  have forget : 0 < 1 - ratio := by linarith
  have border_nonneg : 0 ≤ decay * radius :=
    (by positivity : 0 ≤ size / (size + eps)).trans room.le
  set error := 2 * smoothness / eps * (max wide 0 / (1 - ratio))
  have error_nonneg : 0 ≤ error := by positivity
  set speed := √(Fintype.card ι) * (decay * radius + (error + decay * radius))
  have speed_nonneg : 0 ≤ speed := by positivity
  refine ⟨min boxRate (tolerance * (1 - ratio) / (speed + 1)), by positivity,
    fun rates rates_mem path run near step free => ?_⟩
  set top := min boxRate (tolerance * (1 - ratio) / (speed + 1))
  have top_nonneg : 0 ≤ top := (rates_mem 0).1.trans (rates_mem 0).2
  have top_speed : top * speed ≤ tolerance * (1 - ratio) := by
    have scaled := (le_div_iff₀ (by positivity)).1
      (min_le_right _ _ : top ≤ tolerance * (1 - ratio) / (speed + 1))
    linarith
  have member := stays rates (fun update => ⟨(rates_mem update).1, (rates_mem update).2.trans
    (min_le_left _ _)⟩) path run (fun coordinate decayed => (near coordinate decayed).trans
      ((le_max_left _ _).trans ((le_abs_self _).trans (start_le coordinate decayed)))) step free
  have short : ∀ past < step,
      dist (euclideanPath path (past + 1)) (euclideanPath path past) ≤ top * speed := by
    intro past before
    obtain ⟨current_nonneg, current_le⟩ := rates_mem (past + 1)
    rw [dist_eq_norm, mul_left_comm]
    refine norm_le_sqrt_card_mul (by positivity) fun coordinate => ?_
    change |path (past + 1) coordinate - path past coordinate| ≤ _
    rw [run past coordinate, sub_sub_cancel_left, abs_neg, abs_mul, abs_of_nonneg current_nonneg]
    refine mul_le_mul current_le ((abs_add_le _ _).trans (add_le_add ?_ ?_)) (abs_nonneg _)
      top_nonneg
    · rw [abs_mul, abs_of_nonneg (coordinateDecay_nonneg decay_pos.le decays coordinate)]
      exact coordinateDecay_mul_abs_le decay_pos.le border_nonneg (member past before.le) coordinate
    · have memory_le := geometricMemory_le (path := euclideanPath path) (step := past)
        ratio_nonneg ratio_lt (le_max_right wide 0) fun earlier less =>
          (near_wide (member _ (by omega)) (member _ (by omega))).trans (le_max_left _ _)
      have moments := abs_historyDirection_sub_le (step := past) beta1_nonneg beta1_lt beta2_nonneg
        beta2_lt eps_pos lipschitz (fun other less => member other (less.trans before.le))
          coordinate
      have slope_le : |normalizedSlope eps (dampedField loss damping (path past) coordinate)| ≤ _ :=
        abs_normalizedSlope_le eps_pos (bounded _ (member past before.le) coordinate)
      have error_le := moments.trans (mul_le_mul_of_nonneg_left memory_le (by positivity))
      have total := abs_add_le (historyDirection beta1 beta2 eps
        (seenGradient (fun _ => dampedField loss damping) path coordinate) (past + 1) -
          normalizedSlope eps (dampedField loss damping (path past) coordinate))
        (normalizedSlope eps (dampedField loss damping (path past) coordinate))
      rw [sub_add_cancel] at total
      linarith
  exact (geometricMemory_le ratio_nonneg ratio_lt (by positivity) short).trans
    ((div_le_iff₀ forget).2 top_speed)

/-- **The loss and the penalty together rise by at most the margin**, over a whole run and from any
update of it on, for every schedule of small enough rates and for as long as the undecayed numbers
are at most `bound`. Nothing here depends on the steps between the two updates, so the condition can
be read off the weights. `rateBound` depends on the loss, on `startRadius`, on `bound` and on the
margin, and the one of this proof is at most `eps (1 - max β₁ √β₂) / 8`: see the head of this file
for what this is at the constants of the seeds. -/
theorem exists_penalizedLoss_le (analytic : ∀ point, AnalyticAt ℝ loss point)
    (damping_pos : ∀ point coordinate, 0 < damping point coordinate)
    (damping_le : ∀ point coordinate, damping point coordinate ≤ 1)
    (damping_decayed : ∀ point coordinate, decays coordinate → damping point coordinate = 1)
    (damping_lipschitz : ∀ coordinate, LocallyLipschitz fun point => damping point coordinate)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (startRadius_lt : decay * startRadius < 1) (bound : ℝ) {margin : ℝ} (margin_pos : 0 < margin) :
    ∃ rateBound > 0, ∀ rates : ℕ → ℝ, (∀ update, 0 ≤ rates update ∧ rates update ≤ rateBound) →
      ∀ path, IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps
        (fun _ => dampedField loss damping) path →
      (∀ coordinate, decays coordinate → |path 0 coordinate| ≤ startRadius) →
      ∀ first last, first ≤ last →
        (∀ past ≤ last, ∀ coordinate, ¬ decays coordinate → |path past coordinate| ≤ bound) →
          partialPenalizedLoss loss eps decay decays (euclideanPath path last) ≤
            partialPenalizedLoss loss eps decay decays (euclideanPath path first) + margin := by
  obtain ⟨energyRate, energyRate_pos, falls⟩ := exists_runEnergy_le (decays := decays) analytic
    damping_pos damping_le damping_decayed damping_lipschitz beta1_nonneg beta1_lt beta2_nonneg
    beta2_lt eps_pos decay_pos startRadius_lt bound one_pos
  obtain ⟨memoryRate, memoryRate_pos, forgets⟩ := exists_rateBound_memory_le (decays := decays)
    analytic damping_lipschitz beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos
    startRadius_lt bound (Real.sqrt_pos.2 margin_pos)
  refine ⟨min energyRate memoryRate, lt_min energyRate_pos memoryRate_pos,
    fun rates rates_mem path run near first last before free => ?_⟩
  have below := (falls rates (fun update => ⟨(rates_mem update).1, (rates_mem update).2.trans
    (min_le_left _ _)⟩) path run near first last before free).2
  have memory_le := forgets rates (fun update => ⟨(rates_mem update).1, (rates_mem update).2.trans
    (min_le_right _ _)⟩) path run near first fun past earlier => free past (earlier.trans before)
  have square := pow_le_pow_left₀ (geometricMemory_nonneg
    (momentMemoryRatio_mem beta1_nonneg beta1_lt beta2_lt).1 _ _) memory_le 2
  rw [Real.sq_sqrt margin_pos.le] at square
  simp only [runEnergy, one_mul] at below
  linarith [sq_nonneg (geometricMemory (momentMemoryRatio beta1 beta2) (euclideanPath path) last)]

/-! The witnesses: the loss `‖x‖² / 2` on two numbers with `ε = 1`, of which the first has the
decay `1` and the second has the capped gradient and the bound `7`. -/

example := exists_rateBound_memory_le (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1)
  (decay := 1) (startRadius := 1 / 2) (decays := fun index => index = 0) analyticAt_half_mul_norm_sq
  (locallyLipschitz_gradientCap analyticAt_half_mul_norm_sq fun index => index = 1) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) one_pos one_pos (by norm_num) 7
  (tolerance := 1 / 100) (by norm_num)

example := exists_penalizedLoss_le (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1)
  (decay := 1) (startRadius := 1 / 2) (decays := fun index => index = 0)
  analyticAt_half_mul_norm_sq
  (gradientCap_pos _ fun index => index = 1) (gradientCap_le_one _ _)
  (fun _ index first => gradientCap_of_not_capped _ _ (by simp_all))
  (locallyLipschitz_gradientCap analyticAt_half_mul_norm_sq _) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) one_pos one_pos (by norm_num) 7 (margin := 1 / 100) (by norm_num)

end Transformer.CapriMilli.V3
