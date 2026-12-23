module

public import Transformer.Grokking.Protocol.AdamConvergence.DescentStep
public import Transformer.Grokking.Protocol.AdamConvergence.PartialMoments

/-!
# A partially decayed run stays in its box while the undecayed coordinates do

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`; `review/flat_spectrum.md`, items
WD13 and WD17. Let every coordinate of the field be at most `G` and `K`-Lipschitz on the box with
`|x i| ≤ radius` at the decayed coordinates and `|x i| ≤ bound` at the others, and let
`G / (G + ε) < decay · radius`. Nothing pulls an undecayed coordinate back, so that it stays below
`bound` is a hypothesis. Then the decayed coordinates of a run with a small learning rate
stay below `radius`, and the run stays in the box (`partialAdamPath_mem_coordinateBox`).

The proof is an induction over the updates, with the claim that the path is in the box and that
every coordinate of the next direction is at most `decay · radius`. Under the claim a step has
length at most `rate · S` with `S = √card · 2 · decay · radius`, so the memory of the moments is at
most `rate · S / (1 - ratio)` and the direction is within `rate · (2 K / ε) · S / (1 - ratio)` of
the normalized field, which is at most `G / (G + ε)`. For a small rate the sum is at most
`decay · radius` again, and `|x i| (1 - rateₜ decay) + rateₜ decay radius ≤ radius`.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open scoped NNReal

variable {ι : Type*} {decays : ι → Bool} {eps decay radius bound size : ℝ}

/-- The decay of a point of the box is at most `decay · radius` at every coordinate. -/
lemma coordinateDecay_mul_abs_le (decay_nonneg : 0 ≤ decay) (room : 0 ≤ decay * radius)
    {point : EuclideanSpace ℝ ι} (member : point ∈ coordinateBox (partialRadii decays radius bound))
    (coordinate : ι) :
    coordinateDecay decay decays coordinate * |point coordinate| ≤ decay * radius := by
  have position := member coordinate
  rcases decision : decays coordinate
  · simpa [coordinateDecay, decision] using room
  · simp only [partialRadii, coordinateDecay, decision, ite_true] at position ⊢
    exact mul_le_mul_of_nonneg_left position decay_nonneg

variable [Fintype ι]

/-- **The length of a step** from a point of the box in a direction of coordinates at most
`decay · radius`. -/
theorem dist_partialAdamPath_succ_le {hyper : Hyper} (rate_nonneg : 0 ≤ hyper.rate)
    (decay_nonneg : 0 ≤ hyper.decay) (room : 0 ≤ hyper.decay * radius)
    {field : (ι → ℝ) → ι → ℝ} {start : ι → ℝ} {step : ℕ}
    (member : partialAdamPath hyper decays field start step ∈
      coordinateBox (partialRadii decays radius bound))
    (direction_le : ∀ coordinate,
      |partialAdamDirection hyper decays field start (step + 1) coordinate| ≤
        hyper.decay * radius) :
    dist (partialAdamPath hyper decays field start (step + 1))
        (partialAdamPath hyper decays field start step) ≤
      hyper.rate * (√(Fintype.card ι) * (2 * (hyper.decay * radius))) := by
  rw [dist_eq_norm, mul_left_comm]
  refine norm_le_sqrt_card_mul (by positivity) fun coordinate => ?_
  rw [PiLp.sub_apply, partialAdamPath_succ_apply, sub_sub_cancel_left, abs_neg, abs_mul,
    abs_of_nonneg (hyper.rateAt_nonneg rate_nonneg _)]
  refine mul_le_mul (hyper.rateAt_le rate_nonneg _) ((abs_add_le _ _).trans ?_) (abs_nonneg _)
    rate_nonneg
  rw [abs_mul, abs_of_nonneg (coordinateDecay_nonneg decay_nonneg decays coordinate), two_mul]
  exact add_le_add (coordinateDecay_mul_abs_le decay_nonneg room member coordinate)
    (direction_le coordinate)

/-- **Box invariance of the partially decayed AdamW**: a run with a small learning rate whose
undecayed coordinates never exceed `bound` stays in the box, whatever the warmup. -/
theorem partialAdamPath_mem_coordinateBox (decays : ι → Bool) {beta1 beta2 : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {field : (ι → ℝ) → ι → ℝ} {start : ι → ℝ} {smoothness : ℝ≥0}
    (lipschitz : ∀ coordinate, LipschitzOnWith smoothness
      (fun point : EuclideanSpace ℝ ι => field (WithLp.ofLp point) coordinate)
        (coordinateBox (partialRadii decays radius bound)))
    (start_le : ∀ coordinate, decays coordinate → |start coordinate| ≤ radius)
    (size_nonneg : 0 ≤ size) (room : size / (size + eps) < decay * radius)
    (bounded : ∀ point ∈ coordinateBox (partialRadii decays radius bound), ∀ coordinate,
      |field (WithLp.ofLp point) coordinate| ≤ size) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      let path := partialAdamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays field start
      (∀ step coordinate, ¬ decays coordinate → |path step coordinate| ≤ bound) →
        ∀ step, path step ∈ coordinateBox (partialRadii decays radius bound) := by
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
    fun rate rate_pos rate_lt => ?_⟩
  rw [lt_min_iff, lt_div_iff₀ decay_pos, lt_div_iff₀ (by positivity)] at rate_lt
  obtain ⟨rate_decay, rate_drift⟩ := rate_lt
  set hyper : Hyper := ⟨rate, warmup, beta1, beta2, eps, decay⟩ with hyper_def
  intro path free
  have regular : hyper.Regular :=
    ⟨rate_pos.ne', beta1_nonneg, beta1_lt, beta2_nonneg, beta2_lt, eps_pos⟩
  suffices claim : ∀ step, path step ∈ coordinateBox (partialRadii decays radius bound) ∧
      ∀ coordinate, |partialAdamDirection hyper decays field start (step + 1) coordinate| ≤
        decay * radius from fun step => (claim step).1
  intro step
  induction step using Nat.strong_induction_on with
  | _ step earlier =>
  have member : path step ∈ coordinateBox (partialRadii decays radius bound) := by
    intro coordinate
    rcases decision : decays coordinate
    · simpa [partialRadii, decision] using free step coordinate (by simp [decision])
    simp only [partialRadii, decision, ite_true]
    cases step with
    | zero => exact start_le coordinate decision
    | succ step =>
      obtain ⟨before, direction_le⟩ := earlier step (Nat.lt_succ_self step)
      have position : |path step coordinate| ≤ radius := by
        simpa [partialRadii, decision] using before coordinate
      have current_nonneg := hyper.rateAt_nonneg rate_pos.le (step + 1)
      have current_le := hyper.rateAt_le rate_pos.le (step + 1)
      simp only [path, partialAdamPath_succ_apply, coordinateDecay, decision, ite_true]
      set current := hyper.rateAt (step + 1)
      have keep : 0 ≤ 1 - current * decay := by
        nlinarith [mul_le_mul_of_nonneg_right current_le decay_pos.le]
      calc |path step coordinate - current * (decay * path step coordinate +
            partialAdamDirection hyper decays field start (step + 1) coordinate)|
          = |(1 - current * decay) * path step coordinate - current *
              partialAdamDirection hyper decays field start (step + 1) coordinate| := by ring_nf
        _ ≤ (1 - current * decay) * radius + current * (decay * radius) := by
            refine (abs_sub _ _).trans (add_le_add ?_ ?_)
            · rw [abs_mul, abs_of_nonneg keep]
              exact mul_le_mul_of_nonneg_left position keep
            · rw [abs_mul, abs_of_nonneg current_nonneg]
              exact mul_le_mul_of_nonneg_left (direction_le coordinate) current_nonneg
        _ = radius := by ring
  refine ⟨member, fun coordinate => ?_⟩
  have visited : ∀ past ≤ step, path past ∈ coordinateBox (partialRadii decays radius bound) :=
    fun past before => before.lt_or_eq.elim (fun less => (earlier past less).1)
      fun same => same ▸ member
  have memory_le := geometricMemory_le ratio_nonneg ratio_lt
    (mul_nonneg rate_pos.le length_nonneg) (path := path) (step := step) fun past before =>
      dist_partialAdamPath_succ_le (hyper := hyper) rate_pos.le decay_pos.le border_nonneg
        (earlier past before).1 (earlier past before).2
  have error := abs_partialAdamDirection_sub_le regular lipschitz visited coordinate
  have slope_le := abs_normalizedSlope_le eps_pos (bounded _ member coordinate)
  have drift_le : 2 * smoothness / eps * geometricMemory ratio path step ≤ rate * drift :=
    calc 2 * smoothness / eps * geometricMemory ratio path step
        ≤ 2 * smoothness / eps * (rate * length / (1 - ratio)) :=
          mul_le_mul_of_nonneg_left memory_le (by positivity)
      _ = rate * drift := by ring
  have total := abs_add_le (partialAdamDirection hyper decays field start (step + 1) coordinate -
    normalizedSlope eps (field (WithLp.ofLp (path step)) coordinate))
    (normalizedSlope eps (field (WithLp.ofLp (path step)) coordinate))
  rw [sub_add_cancel] at total
  linarith [error.trans drift_le]

/-! The witnesses: two coordinates of which the first is decayed, the field `x`, `ε = 1`, decay
`1`, the start `(1/2, 1/2)` and the box with the radii `3/4` and `3/4`. -/

example := coordinateDecay_mul_abs_le (decays := fun index : Fin 2 => index = 0) (decay := 1)
  (radius := 1) (bound := 1) (point := 0) zero_le_one (by norm_num)
  (fun index => by fin_cases index <;> norm_num [partialRadii]) 0

example := dist_partialAdamPath_succ_le (hyper := Hyper.source 1) (radius := 1) (bound := 1)
  (decays := fun index : Fin 2 => index = 0) (field := 0) (start := 0) (step := 0)
  (by norm_num [Hyper.source]) (by norm_num [Hyper.source]) (by norm_num [Hyper.source])
  (fun index => by fin_cases index <;> norm_num [partialRadii, partialAdamPath, partialAdamRun])
  fun _ => by simp [partialAdamDirection, partialAdamRun, partialAdamStep, adamStep, Hyper.source]

example := partialAdamPath_mem_coordinateBox (fun index : Fin 2 => index = 0) (beta1 := 9 / 10)
  (beta2 := 49 / 50) (eps := 1) (decay := 1) (radius := 3 / 4) (bound := 3 / 4) (size := 3 / 4) 10
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) one_pos one_pos (field := id)
  (start := fun _ => 1 / 2) (fun coordinate => lipschitzOnWith_coordinate coordinate _)
  (fun _ _ => by norm_num [abs_of_pos]) (by norm_num) (by norm_num)
  fun _ member coordinate => (member coordinate).trans (by simp [partialRadii])

end Transformer.Grokking.Protocol.AdamConvergence
