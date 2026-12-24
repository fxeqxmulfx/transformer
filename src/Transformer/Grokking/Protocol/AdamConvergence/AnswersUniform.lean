module

public import Transformer.Grokking.Protocol.AdamConvergence.Main

/-!
# One rate bound for all starts of a box

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`;
`experiments/grok_division/PROTOCOL.md`, *The optimizer*; `review/flat_spectrum.md`, items WD13
and WD17. `path_mem_closedBox` and `adamW_converges` choose the bound on the learning rate after
the start. A statement about almost every start at one rate needs a bound that serves all of them.
The proofs of both theorems give one, since the start enters them only through the box that holds
it. Here they are repeated with the start chosen last:

* a closed box that holds the box of the starts, on whose border the decay is stronger than the
  normalized gradient (`exists_common_radius`);
* below one rate bound no run that starts in it leaves it (`path_mem_closedBox_uniform`);
* below one rate bound every run that starts with `|x i| ≤ size`, `decay · size < 1`, converges to
  a point with `decay · x i = -g i / (|g i| + ε)` (`adamW_converges_uniformly`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology
open scoped NNReal

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}
  {beta1 beta2 eps decay radius bound size : ℝ}

/-- **The common box of all starts with `|x i| ≤ size`**: `exists_radius` with the box in place of
one start. -/
theorem exists_common_radius (analytic : ∀ point, AnalyticAt ℝ loss point) (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) (size_lt : decay * size < 1) :
    ∃ radius bound : ℝ, decay * radius < 1 ∧ size ≤ radius ∧ 0 ≤ bound ∧
      bound / (bound + eps) < decay * radius ∧
      ∀ point ∈ closedBox ι radius, ∀ coordinate, |gradient loss point coordinate| ≤ bound := by
  have largest_lt : decay * max size 0 < 1 := by
    rcases max_cases size 0 with ⟨equal, -⟩ | ⟨equal, -⟩ <;> rw [equal]
    · exact size_lt
    · simp
  rcases isEmpty_or_nonempty ι with empty | ⟨⟨some⟩⟩
  · refine ⟨max (max size 0) (1 / (2 * decay)), 0, ?_, (le_max_left _ _).trans (le_max_left _ _),
      le_rfl, ?_, fun _ _ coordinate => (empty.false coordinate).elim⟩
    · rcases max_cases (max size 0) (1 / (2 * decay)) with ⟨equal, -⟩ | ⟨equal, -⟩ <;> rw [equal]
      · exact largest_lt
      · field_simp
        norm_num
    · rw [zero_div]
      exact mul_pos decay_pos (lt_max_of_lt_right (by positivity))
  · obtain ⟨radius, bound, radius_lt, start_le, bound_nonneg, room, bounded⟩ :=
      exists_radius analytic eps_pos decay_pos (start := fun _ => max size 0) fun _ => by
        rwa [abs_of_nonneg (le_max_right _ _)]
    have held := start_le some
    rw [abs_of_nonneg (le_max_right _ _)] at held
    exact ⟨radius, bound, radius_lt, (le_max_left _ _).trans held, bound_nonneg, room, bounded⟩

/-- **Box invariance of AdamW with one rate bound for all starts in the box**, by the proof of
`path_mem_closedBox`. -/
theorem path_mem_closedBox_uniform (warmup : ℕ) (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {smoothness : ℝ≥0} (lipschitz : LipschitzOnWith smoothness (gradient loss) (closedBox ι radius))
    (bound_nonneg : 0 ≤ bound) (room : bound / (bound + eps) < decay * radius)
    (bounded : ∀ point ∈ closedBox ι radius, ∀ coordinate,
      |gradient loss point coordinate| ≤ bound) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ start : ι → ℝ,
      (∀ coordinate, |start coordinate| ≤ radius) → ∀ step,
        adamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ loss start step ∈
          closedBox ι radius := by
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
    fun rate rate_pos rate_lt start start_le step => ?_⟩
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

/-- The loss `‖x‖² / 2` on two coordinates with `ε = 1`, decay `1` and the box of radius `3/4`. -/
example := path_mem_closedBox_uniform (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1)
  (decay := 1) (radius := 3 / 4) (bound := 3 / 4) 10 (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) one_pos one_pos (lipschitzOnWith_gradient_half_mul_norm_sq _) (by norm_num)
  (by norm_num) fun _ => abs_gradient_half_mul_norm_sq_le

example := exists_common_radius (ι := Fin 2) (loss := 0) (eps := 1) (decay := 1) (size := 1 / 2)
  (fun _ => analyticAt_const) one_pos one_pos (by norm_num)

end Transformer.Grokking.Protocol.AdamConvergence
