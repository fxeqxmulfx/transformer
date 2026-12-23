module

public import Transformer.CapriMilli.V3.StaysRun

/-!
# Training keeps the right answers: the box of a run with any schedule of rates

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` and `wsd`, which Capri-Milli v3
shares; `review/flat_spectrum.md`, items WD13 and WD17. Let every coordinate of the field be at
most `G` and `K`-Lipschitz on the box with `|x i| ≤ radius` at the decayed numbers and
`|x i| ≤ bound` at the others, and let `G / (G + ε) < decay · radius`. Then a run whose rates are
all below one bound stays in the box for as long as its undecayed numbers are at most `bound`
(`exists_rateBound_mem_coordinateBox`).

This is `partialAdamPath_mem_coordinateBox` with two differences. The rates may change from
update to update, so the warmup and the cooldown of the program are covered. And it holds up to
any step, so it also says something about a run whose undecayed numbers pass `bound` later. The
proof is the induction of that file: under the claim a step has length at most `rate · S` with
`S = √card · 2 · decay · radius`, the memory is at most `rate · S / (1 - ρ)`, and the direction is
within `rate · (2 K / ε) · S / (1 - ρ)` of the normalized field, which is at most `G / (G + ε)`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.AdamW (historyDirection)
open Grokking.Protocol.AdamConvergence
open scoped NNReal

variable {ι : Type*} [Fintype ι] {beta1 beta2 eps decay radius bound : ℝ}
  {field : (ι → ℝ) → ι → ℝ} {smoothness : ℝ≥0}

/-- **The box is kept while the undecayed numbers are below `bound`**, for every schedule of rates
in `[0, rateBound]` and up to every step. -/
theorem exists_rateBound_mem_coordinateBox (decays : ι → Bool) (beta1_nonneg : 0 ≤ beta1)
    (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) {size : ℝ}
    (lipschitz : ∀ coordinate, LipschitzOnWith smoothness
      (fun point : EuclideanSpace ℝ ι => field (WithLp.ofLp point) coordinate)
        (coordinateBox (partialRadii decays radius bound)))
    (size_nonneg : 0 ≤ size) (room : size / (size + eps) < decay * radius)
    (bounded : ∀ point ∈ coordinateBox (partialRadii decays radius bound), ∀ coordinate,
      |field (WithLp.ofLp point) coordinate| ≤ size) :
    ∃ rateBound > 0, ∀ rates : ℕ → ℝ, (∀ update, 0 ≤ rates update ∧ rates update ≤ rateBound) →
      ∀ path, IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps (fun _ => field)
        path → (∀ coordinate, decays coordinate → |path 0 coordinate| ≤ radius) → ∀ step,
        (∀ past ≤ step, ∀ coordinate, ¬ decays coordinate → |path past coordinate| ≤ bound) →
          ∀ past ≤ step,
            euclideanPath path past ∈ coordinateBox (partialRadii decays radius bound) := by
  obtain ⟨ratio_nonneg, ratio_lt⟩ := momentMemoryRatio_mem beta1_nonneg beta1_lt beta2_lt
  set ratio := momentMemoryRatio beta1 beta2
  have border_nonneg : 0 ≤ decay * radius :=
    (by positivity : 0 ≤ size / (size + eps)).trans room.le
  have forget : 0 < 1 - ratio := by linarith
  set length := √(Fintype.card ι) * (2 * (decay * radius))
  have length_nonneg : 0 ≤ length := by positivity
  set drift := 2 * smoothness / eps * (length / (1 - ratio))
  have drift_nonneg : 0 ≤ drift := by positivity
  have gap : 0 < decay * radius - size / (size + eps) := by linarith
  refine ⟨min (1 / decay) ((decay * radius - size / (size + eps)) / (drift + 1)), by positivity,
    fun rates rates_mem path run start_le last free => ?_⟩
  set top := min (1 / decay) ((decay * radius - size / (size + eps)) / (drift + 1)) with top_def
  have top_nonneg : 0 ≤ top := (rates_mem 0).1.trans (rates_mem 0).2
  have top_decay : top * decay ≤ 1 := (le_div_iff₀ decay_pos).1 (min_le_left _ _)
  have top_drift : top * (drift + 1) ≤ decay * radius - size / (size + eps) :=
    (le_div_iff₀ (by positivity)).1 (min_le_right _ _)
  suffices claim : ∀ past ≤ last,
      euclideanPath path past ∈ coordinateBox (partialRadii decays radius bound) ∧
      ∀ coordinate, |historyDirection beta1 beta2 eps
        (seenGradient (fun _ => field) path coordinate) (past + 1)| ≤ decay * radius from
    fun past before => (claim past before).1
  intro step before_last
  induction step using Nat.strong_induction_on with
  | _ step earlier =>
  have member : euclideanPath path step ∈ coordinateBox (partialRadii decays radius bound) := by
    intro coordinate
    rcases decision : decays coordinate
    · simpa [partialRadii, decision] using free step before_last coordinate (by simp [decision])
    simp only [partialRadii, decision, ite_true]
    cases step with
    | zero => exact start_le coordinate decision
    | succ step =>
      obtain ⟨inside, direction_le⟩ := earlier step (Nat.lt_succ_self step) (by omega)
      have position : |path step coordinate| ≤ radius := by
        simpa [partialRadii, decision] using inside coordinate
      obtain ⟨current_nonneg, current_le⟩ := rates_mem (step + 1)
      change |path (step + 1) coordinate| ≤ radius
      simp only [run step coordinate, coordinateDecay, decision, ite_true]
      set current := rates (step + 1)
      have keep : 0 ≤ 1 - current * decay := by
        nlinarith [mul_le_mul_of_nonneg_right current_le decay_pos.le]
      have split : path step coordinate - current * (decay * path step coordinate +
            historyDirection beta1 beta2 eps (seenGradient (fun _ => field) path coordinate)
              (step + 1)) = (1 - current * decay) * path step coordinate - current *
            historyDirection beta1 beta2 eps (seenGradient (fun _ => field) path coordinate)
              (step + 1) := by ring
      rw [split]
      calc _ ≤ (1 - current * decay) * radius + current * (decay * radius) := by
            refine (abs_sub _ _).trans (add_le_add ?_ ?_)
            · rw [abs_mul, abs_of_nonneg keep]
              exact mul_le_mul_of_nonneg_left position keep
            · rw [abs_mul, abs_of_nonneg current_nonneg]
              exact mul_le_mul_of_nonneg_left (direction_le coordinate) current_nonneg
        _ = radius := by ring
  refine ⟨member, fun coordinate => ?_⟩
  have visited : ∀ past ≤ step,
      euclideanPath path past ∈ coordinateBox (partialRadii decays radius bound) :=
    fun past before => before.lt_or_eq.elim (fun less => (earlier past less (by omega)).1)
      fun same => same ▸ member
  have short : ∀ past < step,
      dist (euclideanPath path (past + 1)) (euclideanPath path past) ≤ top * length := by
    intro past before
    obtain ⟨inside, direction_le⟩ := earlier past before (by omega)
    obtain ⟨current_nonneg, current_le⟩ := rates_mem (past + 1)
    rw [dist_eq_norm, mul_left_comm]
    refine norm_le_sqrt_card_mul (by positivity) fun other => ?_
    change |path (past + 1) other - path past other| ≤ _
    rw [run past other, sub_sub_cancel_left, abs_neg, abs_mul, abs_of_nonneg current_nonneg]
    refine mul_le_mul current_le ((abs_add_le _ _).trans ?_) (abs_nonneg _) top_nonneg
    rw [abs_mul, abs_of_nonneg (coordinateDecay_nonneg decay_pos.le decays other), two_mul]
    exact add_le_add (coordinateDecay_mul_abs_le decay_pos.le border_nonneg inside other)
      (direction_le other)
  have memory_le := geometricMemory_le ratio_nonneg ratio_lt (mul_nonneg top_nonneg length_nonneg)
    short
  have error := abs_historyDirection_sub_le beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos
    lipschitz visited coordinate
  have slope_le := abs_normalizedSlope_le eps_pos (bounded _ member coordinate)
  have drift_le : 2 * smoothness / eps * geometricMemory ratio (euclideanPath path) step ≤
      top * drift :=
    calc _ ≤ 2 * smoothness / eps * (top * length / (1 - ratio)) :=
          mul_le_mul_of_nonneg_left memory_le (by positivity)
      _ = top * drift := by ring
  have total := abs_add_le (historyDirection beta1 beta2 eps
    (seenGradient (fun _ => field) path coordinate) (step + 1) -
      normalizedSlope eps (field (path step) coordinate))
    (normalizedSlope eps (field (path step) coordinate))
  rw [sub_add_cancel] at total
  change |normalizedSlope eps (field (path step) coordinate)| ≤ _ at slope_le
  linarith [error.trans drift_le]

/-! The witness: two numbers of which the first is decayed, the field `x`, `ε = 1`, decay `1` and
the box with the radii `3/4` and `3/4`. -/

example := exists_rateBound_mem_coordinateBox (fun index : Fin 2 => index = 0) (beta1 := 9 / 10)
  (beta2 := 49 / 50) (eps := 1) (decay := 1) (radius := 3 / 4) (bound := 3 / 4) (size := 3 / 4)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) one_pos one_pos (field := id)
  (fun coordinate => lipschitzOnWith_coordinate coordinate _) (by norm_num) (by norm_num)
  fun _ member coordinate => (member coordinate).trans (by simp [partialRadii])

end Transformer.CapriMilli.V3
