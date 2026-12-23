module

public import Transformer.CapriMilli.Wide.JointMemory

/-!
# A much wider Capri-Milli, all weights trained together: a run with memory in the basin

A run whose updates obey the three bounds of `JointMemory.lean` while it is in a ball around the
center, and which starts close enough to the center, stays in the ball and converges to a point
whose decayed weights are all `0` (`tendsto_of_memory`). How close depends on the number of warmup
updates and on `gain / decay`, and not on the rate, which only has to be at most `1 / decay`.

Source: a direct estimate, made here.
-/

@[expose] public section

open Filter Topology

namespace Transformer.CapriMilli.Wide

variable {index : Type*} [Fintype index] {decayed : index → Bool}

/-- **A basin with memory.** A run whose updates obey the three bounds of the head of this file, and
which starts at a distance below `wide / memoryShare` from the center with the memory `0`, stays in
the ball of radius `wide` and converges to a point whose decayed weights are all `0`. -/
theorem tendsto_of_memory {point : ℕ → EuclideanSpace ℝ index} {memory rates : ℕ → ℝ}
    {center : EuclideanSpace ℝ index} {wide rate decay gain keep leak : ℝ} {warm : ℕ}
    (rate_pos : 0 < rate) (decay_pos : 0 < decay) (small : rate * decay ≤ 1)
    (rates_nonneg : ∀ step, 0 ≤ rates step) (rates_le : ∀ step, rates step ≤ rate)
    (settled : ∀ step, warm ≤ step → rates step = rate) (gain_nonneg : 0 ≤ gain)
    (keep_lt : keep < 1) (leak_nonneg : 0 ≤ leak) (leak_le_one : leak ≤ 1)
    (leak_le : (gain + memoryWeight gain keep) * leak ≤ decay / 2)
    (memory_nonneg : ∀ step, 0 ≤ memory step) (memory_zero : memory 0 = 0)
    (center_zero : decayedPart decayed center = 0)
    (memory_le : ∀ step, point step ∈ Metric.ball center wide →
      memory (step + 1) ≤ keep * memory step + leak * ‖decayedPart decayed (point step)‖)
    (size_le : ∀ step, ‖decayedPart decayed (point (step + 1))‖ ≤ (1 - rates step * decay) *
      ‖decayedPart decayed (point step)‖ + rates step * gain * memory (step + 1))
    (length_le : ∀ step, ‖point (step + 1) - point step‖ ≤ rates step * decay *
      ‖decayedPart decayed (point step)‖ + rates step * gain * memory (step + 1))
    (near : memoryShare (gain / decay) keep warm * ‖point 0 - center‖ < wide) :
    (∀ step, point step ∈ Metric.ball center wide) ∧
      ∃ limit, decayedPart decayed limit = 0 ∧ Tendsto point atTop (𝓝 limit) := by
  set top := gain / decay with top_eq
  set distance := ‖point 0 - center‖ with distance_eq
  have distance_nonneg : 0 ≤ distance := norm_nonneg _
  have top_nonneg : 0 ≤ top := by positivity
  have weight_nonneg := memoryWeight_nonneg top_nonneg keep_lt
  have rate_gain_le : rate * gain ≤ top := by
    rw [top_eq, le_div_iff₀ decay_pos]
    nlinarith
  have size_le_away (step : ℕ) : ‖decayedPart decayed (point step)‖ ≤ ‖point step - center‖ := by
    have shift : decayedPart decayed (point step) = decayedPart decayed (point step - center) := by
      rw [map_sub, center_zero, sub_zero]
    rw [shift]
    exact norm_decayedPart_le _
  set start := (3 + top) ^ warm * distance with start_eq
  have start_nonneg : 0 ≤ start := by positivity
  have whole : (4 + 3 * memoryWeight top keep) * start < wide := by
    rwa [memoryShare, mul_assoc] at near
  have start_lt : start < wide := by nlinarith
  have warming (step : ℕ) (early : step ≤ warm) :
      ‖point step - center‖ + memory step ≤ start ∧ point step ∈ Metric.ball center wide := by
    have grown : ‖point step - center‖ + memory step ≤ (3 + top) ^ step * distance := by
      induction step with
      | zero => simp [memory_zero, distance_eq]
      | succ step induct =>
        have before := induct (Nat.le_of_succ_le early)
        have inside : point step ∈ Metric.ball center wide := by
          rw [mem_ball_iff_norm]
          refine lt_of_le_of_lt ?_ start_lt
          refine (le_add_of_nonneg_right (memory_nonneg step)).trans (before.trans ?_)
          exact mul_le_mul_of_nonneg_right (pow_le_pow_right₀ (by linarith)
            (Nat.le_of_succ_le early)) distance_nonneg
        have triangle := norm_add_le (point (step + 1) - point step) (point step - center)
        rw [sub_add_sub_cancel] at triangle
        have one := warm_step_le ((mul_le_mul_of_nonneg_right (rates_le step) decay_pos.le).trans
          small) (mul_nonneg (rates_nonneg step) gain_nonneg) ((mul_le_mul_of_nonneg_right
            (rates_le step) gain_nonneg).trans rate_gain_le) keep_lt.le leak_le_one
              (norm_nonneg _) (size_le_away step) (memory_nonneg step) (memory_le step inside)
                (length_le step) (next_away := ‖point (step + 1) - center‖) (by linarith)
        rw [pow_succ', mul_assoc]
        exact one.trans (mul_le_mul_of_nonneg_left before (by positivity))
    have close := grown.trans (mul_le_mul_of_nonneg_right (pow_le_pow_right₀
      (by linarith : 1 ≤ 3 + top) early) distance_nonneg)
    refine ⟨close, ?_⟩
    rw [mem_ball_iff_norm]
    linarith [memory_nonneg step]
  set weight := memoryWeight (rate * gain) keep with weight_eq
  have weight_le : weight ≤ memoryWeight top keep := by
    rw [weight_eq, memoryWeight, memoryWeight]
    have := sub_pos.2 keep_lt
    gcongr
  have weight_pos : 0 ≤ weight := memoryWeight_nonneg (by positivity) keep_lt
  have rate_leak : (rate * gain + weight) * leak ≤ rate * decay / 2 := by
    have scaled : weight = rate * memoryWeight gain keep := by
      rw [weight_eq, memoryWeight, memoryWeight]
      ring
    rw [scaled]
    linarith [mul_le_mul_of_nonneg_left leak_le rate_pos.le]
  set energy : ℕ → ℝ := fun step => ‖decayedPart decayed (point (warm + step))‖ +
    weight * memory (warm + step) with energy_eq
  have energy_nonneg (step : ℕ) : 0 ≤ energy step :=
    add_nonneg (norm_nonneg _) (mul_nonneg weight_pos (memory_nonneg _))
  obtain ⟨warmed, -⟩ := warming warm le_rfl
  have energy_le : energy 0 ≤ (1 + memoryWeight top keep) * start := by
    have first := (size_le_away warm).trans ((le_add_of_nonneg_right
      (memory_nonneg warm)).trans warmed)
    have second := mul_le_mul weight_le ((le_add_of_nonneg_left
      (norm_nonneg (point warm - center))).trans warmed) (memory_nonneg warm) weight_nonneg
    simp only [energy_eq, add_zero]
    linarith
  have full (step : ℕ) (inside : point (warm + step) ∈ Metric.ball center wide) :
      rate * decay / 2 * ‖decayedPart decayed (point (warm + step))‖ ≤
          energy step - energy (step + 1) ∧
        ‖point (warm + (step + 1)) - point (warm + step)‖ ≤
          3 * (energy step - energy (step + 1)) := by
    have rate_at := settled (warm + step) (Nat.le_add_right _ _)
    have shorter := size_le (warm + step)
    have longer := length_le (warm + step)
    rw [rate_at] at shorter longer
    exact memory_step_le (by positivity) keep_lt (norm_nonneg _) (memory_nonneg _) leak_nonneg
      rate_leak (memory_le _ inside) shorter longer
  have inside (step : ℕ) (moved : ‖point (warm + step) - point warm‖ ≤
      3 * (energy 0 - energy step)) : point (warm + step) ∈ Metric.ball center wide := by
    have triangle := norm_add_le (point (warm + step) - point warm) (point warm - center)
    rw [sub_add_sub_cancel] at triangle
    rw [mem_ball_iff_norm]
    linarith [energy_nonneg step, memory_nonneg warm]
  have stays (step : ℕ) : ‖point (warm + step) - point warm‖ ≤ 3 * (energy 0 - energy step) := by
    induction step with
    | zero => simp
    | succ step induct =>
      have triangle := norm_add_le (point (warm + (step + 1)) - point (warm + step))
        (point (warm + step) - point warm)
      rw [sub_add_sub_cancel] at triangle
      linarith [(full step (inside step induct)).2]
  have each (step : ℕ) := full step (inside step (stays step))
  have telescope (count : ℕ) :
      ∑ step ∈ Finset.range count, (energy step - energy (step + 1)) ≤ energy 0 := by
    rw [Finset.sum_range_sub']
    linarith [energy_nonneg count]
  have cauchy : CauchySeq fun step => point (warm + step) := by
    refine cauchySeq_of_summable_dist (summable_of_sum_range_le (c := 3 * energy 0)
      (fun _ => dist_nonneg) fun count => ?_)
    refine (Finset.sum_le_sum fun step _ => ?_).trans ((Finset.mul_sum _ _ _).symm.trans_le
      (mul_le_mul_of_nonneg_left (telescope count) zero_le_three))
    rw [dist_comm, dist_eq_norm]
    exact (each step).2
  have shrinks : Tendsto (fun step => decayedPart decayed (point (warm + step))) atTop (𝓝 0) := by
    have pull_pos : 0 < rate * decay / 2 := by positivity
    have summable : Summable fun step => rate * decay / 2 *
        ‖decayedPart decayed (point (warm + step))‖ :=
      summable_of_sum_range_le (c := energy 0) (fun _ => by positivity) fun count =>
        (Finset.sum_le_sum fun step _ => (each step).1).trans (telescope count)
    exact tendsto_zero_iff_norm_tendsto_zero.2
      ((summable_mul_left_iff pull_pos.ne').1 summable).tendsto_atTop_zero
  obtain ⟨limit, converges⟩ := cauchySeq_tendsto_of_complete cauchy
  refine ⟨fun step => ?_, limit, tendsto_nhds_unique
    (((decayedPart decayed).continuous.tendsto limit).comp converges) shrinks,
      (tendsto_add_atTop_iff_nat warm).1 (by simpa only [add_comm] using converges)⟩
  rcases le_total step warm with early | late
  · exact (warming step early).2
  · obtain ⟨later, rfl⟩ := Nat.exists_eq_add_of_le late
    exact inside later (stays later)

/-! The witness: a run that rests at the center. -/

example := tendsto_of_memory (decayed := fun entry : Fin 2 => entry = 0) (point := fun _ => 0)
  (memory := fun _ => 0) (rates := fun _ => 1) (center := 0) (wide := 1) (rate := 1) (decay := 1)
  (gain := 0) (keep := 0) (leak := 0) (warm := 0) one_pos one_pos (by norm_num)
  (fun _ => zero_le_one) (fun _ => le_rfl) (fun _ _ => rfl) le_rfl one_pos le_rfl
  zero_le_one (by norm_num) (fun _ => le_rfl) rfl (map_zero _) (fun _ _ => by simp)
  (fun _ => by simp) (fun _ => by simp) (by simp)

end Transformer.CapriMilli.Wide
