module

public import Transformer.Grokking.AdamW.ScheduledBalance

/-!
# Learning-rate-weighted balance of native AdamW

This extends `review/flat_spectrum.md`, WD13, to variable rates and
arbitrary gradient streams. Summing the actual native parameter updates
over a window gives a balance for the adaptive directions. The window
bound applies to changing minibatches, including when their gradients
and moments have no individual limits.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Filter
open scoped Topology BigOperators

/-- The native direction used before the next scheduled parameter update. -/
noncomputable def scalarUpdateDirection (b1 b2 eps : ℝ) (state : ScalarState)
    (gradient : ℝ) : ℝ :=
  nextBufferDirection b1 b2 eps state.moment state.variance gradient state.clock

variable {b1 b2 eps decay : ℝ} {rate gradient : ℕ → ℝ} {state : ℕ → ScalarState}

/-- Integrating decay and the actual adaptive direction over a finite window
gives the parameter displacement. Source: WD13 and the scheduled native
recurrence. The starting state includes its retained moments and clock. -/
theorem scalar_scheduled_window_displacement
    (hstep : ∀ t, state (t + 1) =
      scalarNativeStep b1 b2 eps decay (rate t) (state t) (gradient t)) (start count : ℕ) :
    (∑ j ∈ Finset.range count, rate (start + j) *
      (decay * (state (start + j)).parameter +
        scalarUpdateDirection b1 b2 eps (state (start + j)) (gradient (start + j)))) =
      (state start).parameter - (state (start + count)).parameter := by
  calc
    _ = ∑ j ∈ Finset.range count,
        ((state (start + j)).parameter - (state (start + (j + 1))).parameter) := by
      apply Finset.sum_congr rfl
      intro j hj
      rw [← Nat.add_assoc, hstep (start + j)]
      dsimp only [scalarNativeStep, scalarUpdateDirection]
      ring
    _ = _ := by simpa only [Nat.add_zero] using
      Finset.sum_range_sub' (fun j => (state (start + j)).parameter) count

/-- In a window contained within radius `radius` of `parameter`, the
learning-rate-weighted mean of the native direction is approximately
`-decay * parameter`. The bound uses the total learning rate in the window
and the radius. Source: the native update in WD13. -/
theorem scalar_scheduled_window_balance
    (hstep : ∀ t, state (t + 1) =
      scalarNativeStep b1 b2 eps decay (rate t) (state t) (gradient t))
    (start count : ℕ) {parameter radius : ℝ}
    (hrate : ∀ j < count, 0 ≤ rate (start + j))
    (htube : ∀ j ≤ count, |(state (start + j)).parameter - parameter| ≤ radius)
    (hmass : 0 < ∑ j ∈ Finset.range count, rate (start + j)) :
    |(∑ j ∈ Finset.range count, rate (start + j) *
      scalarUpdateDirection b1 b2 eps (state (start + j)) (gradient (start + j))) /
        (∑ j ∈ Finset.range count, rate (start + j)) + decay * parameter| ≤
      2 * radius / (∑ j ∈ Finset.range count, rate (start + j)) + |decay| * radius := by
  let window := Finset.range count
  let mass := ∑ j ∈ window, rate (start + j)
  let direction := ∑ j ∈ window, rate (start + j) *
    scalarUpdateDirection b1 b2 eps (state (start + j)) (gradient (start + j))
  let correction := ∑ j ∈ window, rate (start + j) *
    (decay * (parameter - (state (start + j)).parameter))
  let displacement := (state start).parameter - (state (start + count)).parameter
  change |direction / mass + decay * parameter| ≤ 2 * radius / mass + |decay| * radius
  have hspread : |displacement| ≤ 2 * radius := by
    change |(state start).parameter - (state (start + count)).parameter| ≤ _
    have hleft := htube 0 (Nat.zero_le count)
    have hright := htube count le_rfl
    rw [Nat.add_zero] at hleft
    calc
      _ ≤ |(state start).parameter - parameter| + |(state (start + count)).parameter - parameter| := by
        simpa only [sub_sub_sub_cancel_right] using
          abs_sub ((state start).parameter - parameter) ((state (start + count)).parameter - parameter)
      _ ≤ _ := by linarith
  have hcorrection : |correction| ≤ mass * (|decay| * radius) := by
    calc
      _ ≤ ∑ j ∈ window, |rate (start + j) *
          (decay * (parameter - (state (start + j)).parameter))| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ j ∈ window, rate (start + j) * (|decay| * radius) := by
        apply Finset.sum_le_sum
        intro j hj
        have hlt : j < count := Finset.mem_range.mp hj
        rw [abs_mul, abs_mul, abs_of_nonneg (hrate j hlt), abs_sub_comm parameter]
        exact mul_le_mul_of_nonneg_left
          (mul_le_mul_of_nonneg_left (htube j hlt.le) (abs_nonneg decay)) (hrate j hlt)
      _ = _ := (Finset.sum_mul _ _ _).symm
  have htel := scalar_scheduled_window_displacement hstep start count
  have hsplit : direction + mass * (decay * parameter) = displacement + correction := by
    dsimp only [direction, mass, displacement, correction, window]
    rw [← htel, Finset.sum_mul, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro j hj
    ring
  calc
    _ = |displacement + correction| / mass := by
      have hmass' : mass ≠ 0 := ne_of_gt hmass
      have hdivide : direction / mass + decay * parameter =
          (direction + mass * (decay * parameter)) / mass := by field_simp
      rw [hdivide, hsplit, abs_div, abs_of_pos hmass]
    _ ≤ (2 * radius + mass * (|decay| * radius)) / mass :=
      div_le_div_of_nonneg_right ((abs_add_le _ _).trans (add_le_add hspread hcorrection)) hmass.le
    _ = _ := by
      have hmass' : mass ≠ 0 := ne_of_gt hmass
      field_simp

/-- A convergent native run balances decay on every sufficiently late
window with at least one unit of total learning rate. The statement is
uniform in the window length and uses the actual retained directions.
Source: the scheduled extension of the native update in WD13. -/
theorem scalar_scheduled_limit_window_balance
    (hstep : ∀ t, state (t + 1) =
      scalarNativeStep b1 b2 eps decay (rate t) (state t) (gradient t))
    (hrate : ∀ t, 0 ≤ rate t) {parameter : ℝ}
    (hp : Tendsto (fun t => (state t).parameter) atTop (𝓝 parameter)) :
    ∀ tolerance > (0 : ℝ), ∃ cutoff : ℕ, ∀ start ≥ cutoff, ∀ count : ℕ,
      1 ≤ (∑ j ∈ Finset.range count, rate (start + j)) →
      |(∑ j ∈ Finset.range count, rate (start + j) *
        scalarUpdateDirection b1 b2 eps (state (start + j)) (gradient (start + j))) /
          (∑ j ∈ Finset.range count, rate (start + j)) + decay * parameter| < tolerance := by
  intro tolerance htolerance
  let radius := tolerance / (2 * (2 + |decay|))
  have hradius : 0 < radius := by dsimp [radius]; positivity
  obtain ⟨cutoff, hcutoff⟩ := Metric.tendsto_atTop.mp hp radius hradius
  refine ⟨cutoff, fun start hstart count hmass => ?_⟩
  have htube (j : ℕ) : |(state (start + j)).parameter - parameter| ≤ radius :=
    le_of_lt (by simpa only [Real.dist_eq] using hcutoff (start + j) (by omega))
  have hpositive : 0 < ∑ j ∈ Finset.range count, rate (start + j) := zero_lt_one.trans_le hmass
  have hbound := scalar_scheduled_window_balance hstep start count (fun j _ => hrate (start + j))
    (fun j _ => htube j) hpositive
  have hdivide : 2 * radius / (∑ j ∈ Finset.range count, rate (start + j)) ≤ 2 * radius :=
    div_le_self (by positivity) hmass
  have hsmall : (2 + |decay|) * radius = tolerance / 2 := by
    dsimp only [radius]
    field_simp
  apply hbound.trans_lt
  calc
    _ ≤ 2 * radius + |decay| * radius := add_le_add hdivide le_rfl
    _ = tolerance / 2 := by linarith only [hsmall]
    _ < tolerance := by linarith

private theorem zero_window_steps (t : ℕ) :
    zeroScalarStateAt (t + 1) =
      scalarNativeStep (9 / 10) (49 / 50) 1 (1 / 100) 1 (zeroScalarStateAt t) 0 :=
  (scalar_native_zero_step _ _ _ _ _ t).symm

example := scalar_scheduled_window_displacement zero_window_steps 20 5

example := scalar_scheduled_window_balance zero_window_steps 20 5 (parameter := 0)
  (radius := 1) (fun _ _ => by norm_num) (fun _ _ => by norm_num [zeroScalarStateAt]) (by simp)

example := scalar_scheduled_limit_window_balance zero_window_steps (fun _ => by norm_num)
  (parameter := 0) tendsto_const_nhds

end Transformer.Grokking.AdamW
