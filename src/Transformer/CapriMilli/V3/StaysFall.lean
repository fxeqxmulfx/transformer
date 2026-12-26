module

public import Transformer.CapriMilli.V3.StaysMemory
public import Transformer.CapriMilli.V3.StaysSpeed

/-!
# Training keeps the right answers: how fast the penalty falls

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` and `wsd`, which Capri-Milli v3
shares; `review/flat_spectrum.md`, item WD17, for the penalty `h` (`adamPenalty`).

`StaysWhile` keeps the right answers while `Σ h` over the decayed numbers has not fallen too far.
Here is how fast it can fall: between two updates by at most `penaltySpeed` times the sum of the
rates, and this speed is computed from the weights after the first update alone
(`sum_penalty_sub_le`). The batches and the gradients may be any. It needs the decayed numbers
inside of `decay |x| < 1` after both; for the full batch and small rates they are
(`exists_rateBound_inside`).

The bound has every number shrink as fast as it can. How fast the penalty of a trained network
falls is not said.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.AdamW (historyDirection native_original_direction_ceiling)
open Grokking.FlatSpectrum.Training (adamPenalty)
open Grokking.Protocol.AdamConvergence

variable {ι : Type*} {rates : ℕ → ℝ} {beta1 beta2 eps decay size : ℝ}
  {fields : ℕ → (ι → ℝ) → ι → ℝ} {path : ℕ → ι → ℝ}

/-- **The penalty of a number falls by at most its slope times what the number loses**, since it is
convex in `|x|`. The slope of `h` at `|x|` is `decay |x| / (1 - decay |x|)`. -/
theorem adamPenalty_sub_le {before after loss : ℝ} (decay_pos : 0 < decay)
    (inside_before : decay * |before| < 1) (inside_after : decay * |after| < 1)
    (lost : |before| - |after| ≤ loss) : adamPenalty decay before - adamPenalty decay after ≤
      decay * |before| / (1 - decay * |before|) * loss := by
  have room_before : 0 < 1 - decay * |before| := by linarith
  have room_after : 0 < 1 - decay * |after| := by linarith
  have logarithm := Real.log_le_sub_one_of_pos (div_pos room_after room_before)
  rw [Real.log_div room_after.ne' room_before.ne'] at logarithm
  have scaled := div_le_div_of_nonneg_right logarithm decay_pos.le
  have exact_slope : ((1 - decay * |after|) / (1 - decay * |before|) - 1) / decay =
      (|before| - |after|) + decay * |before| / (1 - decay * |before|) * (|before| - |after|) := by
    field_simp
    ring
  rw [exact_slope, sub_div] at scaled
  have slope_nonneg : 0 ≤ decay * |before| / (1 - decay * |before|) := by positivity
  have := mul_le_mul_of_nonneg_left lost slope_nonneg
  rw [adamPenalty, adamPenalty]
  linarith

variable [Fintype ι]

/-- **The speed at which `Σ h` can fall**, for a sum of the rates of `1`: over the decayed numbers,
the slope of `h` times `decay |x| + size`. -/
noncomputable def penaltySpeed (decays : ι → Bool) (decay size : ℝ) (point : ι → ℝ) : ℝ :=
  ∑ coordinate, if decays coordinate then
    decay * |point coordinate| / (1 - decay * |point coordinate|) *
      (decay * |point coordinate| + size) else 0

/-- With no decayed number above `radius` the speed is at most the count of the numbers times that
of one number of this size. -/
theorem penaltySpeed_le {decays : ι → Bool} {point : ι → ℝ} {radius : ℝ} (decay_nonneg : 0 ≤ decay)
    (size_nonneg : 0 ≤ size) (radius_nonneg : 0 ≤ radius) (radius_lt : decay * radius < 1)
    (small : ∀ coordinate, decays coordinate → |point coordinate| ≤ radius) :
    penaltySpeed decays decay size point ≤ Fintype.card ι *
      (decay * radius / (1 - decay * radius) * (decay * radius + size)) := by
  have room : 0 < 1 - decay * radius := by linarith
  refine (Finset.sum_le_card_nsmul _ _ _ fun coordinate _ => ?_).trans_eq
    (by rw [Finset.card_univ, nsmul_eq_mul])
  split_ifs with decayed
  · have scaled := mul_le_mul_of_nonneg_left (small coordinate decayed) decay_nonneg
    gcongr
  · positivity

/-- **`Σ h` falls by at most `penaltySpeed` times the sum of the rates** between two updates, for
any batches, while the decayed numbers are inside of `decay |x| < 1` after both. -/
theorem sum_penalty_sub_le {decays : ι → Bool} (decay_pos : 0 < decay)
    (run : IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps fields path)
    (rates_nonneg : ∀ update, 0 ≤ rates update) (keep : ∀ update, rates update * decay ≤ 1)
    (directions_le : ∀ coordinate step, |historyDirection beta1 beta2 eps
      (seenGradient fields path coordinate) (step + 1)| ≤ size) {first later : ℕ}
    (after : first ≤ later)
    (inside_first : ∀ coordinate, decays coordinate → decay * |path first coordinate| < 1)
    (inside_later : ∀ coordinate, decays coordinate → decay * |path later coordinate| < 1) :
    (∑ coordinate, if decays coordinate then adamPenalty decay (path first coordinate) else 0) -
        (∑ coordinate, if decays coordinate then adamPenalty decay (path later coordinate) else 0) ≤
      penaltySpeed decays decay size (path first) *
        ∑ past ∈ Finset.Ico first later, rates (past + 1) := by
  rw [← Finset.sum_sub_distrib, penaltySpeed, Finset.sum_mul]
  refine Finset.sum_le_sum fun coordinate _ => ?_
  split_ifs with decayed
  · have own : coordinateDecay decay decays coordinate = decay := by
      simp [coordinateDecay, decayed]
    have lost := abs_path_sub_le run rates_nonneg (own.symm ▸ decay_pos.le)
      (fun update => own.symm ▸ keep update) (directions_le coordinate) after
    rw [own] at lost
    rw [mul_assoc]
    exact adamPenalty_sub_le decay_pos (inside_first coordinate decayed)
      (inside_later coordinate decayed) lost
  · simp

/-- **The decayed numbers stay strictly inside `decay |x| < 1`** for every schedule of small enough
rates, for as long as the undecayed numbers are at most `bound`. -/
theorem exists_rateBound_inside {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}
    {damping : EuclideanSpace ℝ ι → ι → ℝ} {decays : ι → Bool}
    {beta1 beta2 eps decay startRadius : ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point)
    (damping_lipschitz : ∀ coordinate, LocallyLipschitz fun point => damping point coordinate)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (startRadius_lt : decay * startRadius < 1) (bound : ℝ) :
    ∃ rateBound > 0, ∀ rates : ℕ → ℝ, (∀ update, 0 ≤ rates update ∧ rates update ≤ rateBound) →
      ∀ path, IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps
        (fun _ => dampedField loss damping) path →
      (∀ coordinate, decays coordinate → |path 0 coordinate| ≤ startRadius) → ∀ step,
        (∀ past ≤ step, ∀ coordinate, ¬ decays coordinate → |path past coordinate| ≤ bound) →
          ∀ coordinate, decays coordinate → decay * |path step coordinate| < 1 := by
  obtain ⟨radius, size, radius_lt, start_le, size_nonneg, room, bounded⟩ :=
    exists_partialRadius (decays := decays) (start := fun _ => max startRadius 0) analytic
      damping_lipschitz eps_pos decay_pos (fun _ _ => by
        rw [abs_of_nonneg (le_max_right _ _), mul_max_of_nonneg _ _ decay_pos.le, mul_zero]
        exact max_lt startRadius_lt one_pos) bound
  obtain ⟨smoothness, lipschitz⟩ := exists_lipschitzOnWith_dampedField analytic damping_lipschitz
    (isCompact_coordinateBox (partialRadii decays radius bound))
  obtain ⟨boxRate, boxRate_pos, stays⟩ := exists_rateBound_mem_coordinateBox decays beta1_nonneg
    beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos lipschitz size_nonneg room bounded
  refine ⟨boxRate, boxRate_pos, fun rates rates_mem path run near step free => ?_⟩
  exact decay_mul_abs_lt_of_mem decay_pos.le radius_lt (stays rates rates_mem path run
    (fun coordinate decayed => (near coordinate decayed).trans ((le_max_left _ _).trans
      ((le_abs_self _).trans (start_le coordinate decayed)))) step free step le_rfl)

/-! The witnesses: the penalty at the decay `1` from `1/2` to `1/4`; the speed at the point
`(1/2, 7)` whose first number has the decay `1`; the first update at the rate `1/10` from `(1, 1)`,
of which the first number has the decay `1/2`, on a batch that asks for `-1`; and the loss
`‖x‖² / 2` on two numbers with `ε = 1`, of which the first has the decay `1` and the second has the
capped gradient. -/

example := adamPenalty_sub_le (decay := 1) (before := 1 / 2) (after := 1 / 4) (loss := 1 / 4)
  one_pos (by norm_num [abs_of_pos]) (by norm_num [abs_of_pos]) (by norm_num [abs_of_pos])

example := penaltySpeed_le (decays := fun index : Fin 2 => index = 0) (point := ![1 / 2, 7])
  (decay := 1) (size := 17 / 10) (radius := 1 / 2) one_pos.le (by norm_num) (by norm_num)
  (by norm_num) fun index first => by
    obtain rfl : index = 0 := of_decide_eq_true first
    norm_num [abs_of_pos]

example := exists_rateBound_inside (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1)
  (decay := 1) (startRadius := 1 / 2) (decays := fun index => index = 0) analyticAt_half_mul_norm_sq
  (locallyLipschitz_gradientCap analyticAt_half_mul_norm_sq fun index => index = 1) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) one_pos one_pos (by norm_num) 7

example := sum_penalty_sub_le (decays := fun index : Fin 2 => index = 0) (decay := 1 / 2)
  (size := 17 / 10) (by norm_num) (isMinibatchPath_scheduledAdamRun (fun _ => 1 / 10)
    (coordinateDecay (1 / 2) fun index : Fin 2 => index = 0) (9 / 10) (49 / 50) (1 / 10 ^ 8)
    (fun step point => point - fun _ => (-1) ^ step) 1) (fun _ => by norm_num)
  (fun _ => by norm_num) (fun _ step => (native_original_direction_ceiling _ _ _ (by norm_num)
    (Nat.succ_pos step)).le) (Nat.zero_le 1) (fun _ _ => by norm_num [scheduledAdamRun])
  fun index first => by
    obtain rfl : index = 0 := of_decide_eq_true first
    have grown := abs_path_le_add (coordinate := (0 : Fin 2)) (size := 17 / 10)
      (isMinibatchPath_scheduledAdamRun (fun _ => 1 / 10) (coordinateDecay (1 / 2) fun index =>
        index = 0) (9 / 10) (49 / 50) (1 / 10 ^ 8) (fun step point => point - fun _ => (-1) ^ step)
          1) (fun _ => by norm_num) (by norm_num [coordinateDecay])
      (fun _ => by norm_num [coordinateDecay]) (fun step => (native_original_direction_ceiling _ _ _
        (by norm_num) (Nat.succ_pos step)).le) (Nat.zero_le 1)
    norm_num [scheduledAdamRun] at grown ⊢
    linarith

end Transformer.CapriMilli.V3
