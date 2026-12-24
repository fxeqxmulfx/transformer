module

public import Transformer.Grokking.Protocol.AdamConvergence.DescentStep

/-!
# AdamW with a small learning rate stays in a closed box

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`;
`experiments/grok_division/PROTOCOL.md`, *The optimizer*; `review/flat_spectrum.md`, items WD13
and WD17. Let `G` bound the coordinates of the gradient on the closed box `|x i| ≤ radius`, let the
gradient be `K`-Lipschitz there, and let `G / (G + ε) < decay · radius`: on the border the decay
is stronger than the normalized gradient. Then a run that starts in the box does not leave it at a
small learning rate (`path_mem_closedBox`).

The proof is an induction over the updates. A step in the box has length at most `rate · S` with
`S = √card · (decay · radius + G / ε)`, so the memory of the moments is at most
`rate · S / (1 - ratio)`, and the direction differs from the normalized gradient by at most
`rate · (2 K / ε) · S / (1 - ratio)`. Once that is below the gap `decay · radius - G / (G + ε)`, the
direction is at most `decay · radius`, and with `rate · decay ≤ 1` the update gives
`|x i| (1 - rateₜ decay) + rateₜ decay radius ≤ radius`.

The learning rates of the warmup are between `0` and `rate`, which is all that is used of them.
Nothing here says that the run converges.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open scoped NNReal

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}
  {beta1 beta2 eps decay radius bound : ℝ}

/-- **Box invariance of AdamW.** On a box on whose border the decay is stronger than the normalized
gradient, a run with a small learning rate stays forever, whatever the warmup. -/
theorem path_mem_closedBox (warmup : ℕ) (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {start : ι → ℝ} {smoothness : ℝ≥0}
    (lipschitz : LipschitzOnWith smoothness (gradient loss) (closedBox ι radius))
    (start_le : ∀ coordinate, |start coordinate| ≤ radius)
    (bound_nonneg : 0 ≤ bound) (room : bound / (bound + eps) < decay * radius)
    (bounded : ∀ point ∈ closedBox ι radius, ∀ coordinate,
      |gradient loss point coordinate| ≤ bound) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ step,
      adamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ loss start step ∈ closedBox ι radius := by
  obtain ⟨ratio_nonneg, ratio_lt⟩ := momentMemoryRatio_mem beta1_nonneg beta1_lt beta2_lt
  set ratio := momentMemoryRatio beta1 beta2
  have quotient_nonneg : 0 ≤ bound / (bound + eps) := by positivity
  have radius_nonneg : 0 ≤ radius := by
    by_contra negative
    nlinarith [not_le.1 negative]
  set size := √(Fintype.card ι) * (decay * radius + bound / eps)
  have size_nonneg : 0 ≤ size := by positivity
  have forget : 0 < 1 - ratio := by linarith
  set drift := 2 * smoothness / eps * (size / (1 - ratio))
  have drift_nonneg : 0 ≤ drift := by positivity
  have gap : 0 < decay * radius - bound / (bound + eps) := by linarith
  refine ⟨min (1 / decay) ((decay * radius - bound / (bound + eps)) / (drift + 1)), by positivity,
    fun rate rate_pos rate_lt step => ?_⟩
  rw [lt_min_iff, lt_div_iff₀ decay_pos, lt_div_iff₀ (by positivity)] at rate_lt
  obtain ⟨rate_decay, rate_drift⟩ := rate_lt
  set hyper : Hyper := ⟨rate, warmup, beta1, beta2, eps, decay⟩ with hyper_def
  have regular : hyper.Regular :=
    ⟨rate_pos.ne', beta1_nonneg, beta1_lt, beta2_nonneg, beta2_lt, eps_pos⟩
  induction step using Nat.strong_induction_on with
  | _ step visited =>
  cases step with
  | zero => exact start_le
  | succ step =>
    have earlier : ∀ past ≤ step, adamPath hyper loss start past ∈ closedBox ι radius :=
      fun past before => visited past (Nat.lt_succ_of_le before)
    intro coordinate
    have memory_le := geometricMemory_le ratio_nonneg ratio_lt (mul_nonneg rate_pos.le size_nonneg)
      (path := adamPath hyper loss start) (step := step) fun past before =>
        dist_adamPath_succ_le regular rate_pos.le decay_pos.le
          (fun older older_le => earlier older (older_le.trans before.le)) radius_nonneg
          bound_nonneg bounded
    have error := abs_adamDirection_sub_le regular lipschitz earlier coordinate
    have slope_le := abs_normalizedSlope_le eps_pos (bounded _ (earlier step le_rfl) coordinate)
    have direction_le :
        |adamDirection hyper loss start (step + 1) coordinate| ≤ decay * radius := by
      have drift_le : 2 * smoothness / eps *
          geometricMemory ratio (adamPath hyper loss start) step ≤ rate * drift := by
        calc 2 * smoothness / eps * geometricMemory ratio (adamPath hyper loss start) step
            ≤ 2 * smoothness / eps * (rate * size / (1 - ratio)) :=
              mul_le_mul_of_nonneg_left memory_le (by positivity)
          _ = rate * drift := by ring
      have total := abs_add_le (adamDirection hyper loss start (step + 1) coordinate -
        normalizedSlope eps (gradient loss (adamPath hyper loss start step) coordinate))
        (normalizedSlope eps (gradient loss (adamPath hyper loss start step) coordinate))
      rw [sub_add_cancel] at total
      linarith [error.trans drift_le]
    have position := earlier step le_rfl coordinate
    have current_nonneg := hyper.rateAt_nonneg rate_pos.le (step + 1)
    have current_le := hyper.rateAt_le rate_pos.le (step + 1)
    rw [adamPath_succ_apply]
    set current := hyper.rateAt (step + 1)
    have keep : 0 ≤ 1 - current * decay := by
      nlinarith [mul_le_mul_of_nonneg_right current_le decay_pos.le]
    calc |adamPath hyper loss start step coordinate - current * (decay *
          adamPath hyper loss start step coordinate +
            adamDirection hyper loss start (step + 1) coordinate)|
        = |(1 - current * decay) * adamPath hyper loss start step coordinate -
            current * adamDirection hyper loss start (step + 1) coordinate| := by ring_nf
      _ ≤ (1 - current * decay) * radius + current * (decay * radius) := by
          refine (abs_sub _ _).trans (add_le_add ?_ ?_)
          · rw [abs_mul, abs_of_nonneg keep]
            exact mul_le_mul_of_nonneg_left position keep
          · rw [abs_mul, abs_of_nonneg current_nonneg]
            exact mul_le_mul_of_nonneg_left direction_le current_nonneg
      _ = radius := by ring

/-! The witness: the loss `‖x‖² / 2` on two coordinates with `ε = 1`, decay `1`, the start
`(1/2, 1/2)` and the box of radius `3/4`, where the gradient `x` has coordinates of at most
`3/4` and `(3/4) / (3/4 + 1) = 3/7 < 3/4`. -/

example := path_mem_closedBox (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1)
  (decay := 1) (radius := 3 / 4) (bound := 3 / 4) 10 (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) one_pos one_pos (start := fun _ => 1 / 2)
  (lipschitzOnWith_gradient_half_mul_norm_sq _) (fun _ => by norm_num [abs_of_pos]) (by norm_num)
  (by norm_num) fun _ => abs_gradient_half_mul_norm_sq_le

end Transformer.Grokking.Protocol.AdamConvergence
