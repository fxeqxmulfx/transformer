module

public import Transformer.Grokking.AdamW.PeriodicMoments
public import Transformer.Grokking.AdamW.SquareDirection
public import Mathlib.Analysis.Asymptotics.SpecificAsymptotics

/-!
# Adaptive directions and averages on periodic input

Source: `review/flat_spectrum.md`, *The periodic sampler and a necessary AdamW limit equation*.
A periodic reference supplies the limiting normalized direction at each
residue. Averaging entire blocks gives its exact period mean.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Filter Finset
open scoped Topology

/-- The limiting adaptive direction for a phase of a repeated
gradient stream. The input at that phase has already been inserted. -/
noncomputable def periodicDirection (b₁ b₂ epsilon : ℝ) (period : ℕ)
    (input : ℕ → ℝ) (phase : ℕ) : ℝ :=
  periodicMoment b₁ period input (phase + 1) /
    (Real.sqrt (periodicMoment b₂ period (fun t => input t ^ 2) (phase + 1)) + epsilon)

/-- Actual moment histories and a diverging bias clock give this
phase limit when real and reference inputs track in both recurrences. -/
theorem direction_tendsto_phase (b₁ b₂ epsilon : ℝ) (period : ℕ)
    (initialM initialV : ℝ) (clock : ℕ → ℕ) (input reference : ℕ → ℝ)
    (hp : 0 < period) (h₁ : 0 ≤ b₁ ∧ b₁ < 1) (h₂ : 0 ≤ b₂ ∧ b₂ < 1) (he : 0 < epsilon)
    (hc : Tendsto clock atTop atTop) (hperiod : Function.Periodic reference period)
    (hinput : Tendsto (fun t => input t - reference t) atTop (𝓝 0))
    (hsquare : Tendsto (fun t => input t ^ 2 - reference t ^ 2) atTop (𝓝 0)) (r : ℕ) :
    Tendsto (fun n =>
      let t := n * period + r
      (momentAt b₁ input initialM (t + 1) / (1 - b₁ ^ clock t)) /
        (Real.sqrt (momentAt b₂ (fun t => input t ^ 2) initialV (t + 1) / (1 - b₂ ^ clock t)) + epsilon))
      atTop (𝓝 (periodicDirection b₁ b₂ epsilon period reference r)) := by
  have hm := momentAt_tendsto_phase b₁ period input reference initialM hp h₁.1 h₁.2 hperiod hinput (r + 1)
  have hs : Function.Periodic (fun t => reference t ^ 2) period :=
    fun t => congrArg (fun x : ℝ => x ^ 2) (hperiod t)
  have hv := momentAt_tendsto_phase b₂ period (fun t => input t ^ 2) (fun t => reference t ^ 2)
    initialV hp h₂.1 h₂.2 hs hsquare (r + 1)
  have htime : Tendsto (fun n : ℕ => n * period + r) atTop atTop :=
    tendsto_atTop_mono (fun _ => Nat.le_add_right _ _) (tendsto_id.atTop_mul_const' hp)
  have hclock := hc.comp htime
  have hmc := corrected_buffer_clock_tendsto b₁ _ _ _ h₁.1 h₁.2 hm hclock
  have hvc := corrected_buffer_clock_tendsto b₂ _ _ _ h₂.1 h₂.2 hv hclock
  have hden : Real.sqrt (periodicMoment b₂ period (fun t => reference t ^ 2) (r + 1)) + epsilon ≠ 0 :=
    (add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) he).ne'
  simpa only [Pi.div_def, Function.comp_apply, ← Nat.add_assoc, periodicDirection] using
    hmc.div (hvc.sqrt.add_const epsilon) hden

/-- The original direction bound passes to every phase of any periodic
gradient stream. Source: `review/flat_spectrum.md`, *A bounded region for phase descent*. -/
theorem periodic_original_direction_ceiling (epsilon : ℝ) (he : 0 < epsilon)
    {p : ℕ} (hp : 0 < p) (g : ℕ → ℝ) (hper : Function.Periodic g p) (r : ℕ) :
    |periodicDirection (9 / 10) (49 / 50) epsilon p g r| ≤ (17 / 10 : ℝ) := by
  have hd := direction_tendsto_phase (9 / 10) (49 / 50) epsilon p 0 0 (fun t => t + 1) g g hp
    (by norm_num) (by norm_num) he (tendsto_add_atTop_nat 1) hper
    (by simp only [sub_self]; exact tendsto_const_nhds)
    (by simp only [sub_self]; exact tendsto_const_nhds) r
  have hdir : Tendsto (fun n => historyDirection (9 / 10) (49 / 50) epsilon g (n * p + r + 1))
      atTop (𝓝 (periodicDirection (9 / 10) (49 / 50) epsilon p g r)) := hd
  exact le_of_tendsto hdir.abs <| Eventually.of_forall fun n =>
    (native_original_direction_ceiling epsilon g (n * p + r + 1) he (Nat.succ_pos _)).le

example :
    |periodicDirection (9 / 10) (49 / 50) 1 1 (fun _ => 2) 0| ≤ (17 / 10 : ℝ) :=
  periodic_original_direction_ceiling 1 zero_lt_one zero_lt_one (fun _ => 2) (fun _ => rfl) 0

private theorem sum_mul_blocks (f : ℕ → ℝ) (p n : ℕ) :
    (∑ k ∈ range (n * p), f k) = ∑ b ∈ range n, ∑ r ∈ range p, f (b * p + r) := by
  induction n with
  | zero => simp
  | succ n ih => rw [Nat.succ_mul, sum_range_add, ih, sum_range_succ]

/-- The Cesàro average sampled at full periods converges to the mean
of the phase limits. -/
theorem tendsto_mean_at_period_multiples (f ref : ℕ → ℝ) {p : ℕ}
    (hf : ∀ r < p, Tendsto (fun n => f (n * p + r)) atTop (𝓝 (ref r))) :
    Tendsto (fun n => (∑ k ∈ range (n * p), f k) / ((n * p : ℕ) : ℝ)) atTop
      (𝓝 ((∑ r ∈ range p, ref r) / p)) := by
  have he := (tendsto_finsetSum (range p) (fun r hr => hf r (mem_range.mp hr))).div_const (p : ℝ)
  apply he.cesaro.congr
  intro n
  rw [sum_mul_blocks, Nat.cast_mul, ← sum_div]
  ring

example : Tendsto (fun n => (∑ k ∈ range (n * 2), (fun _ : ℕ => (3 : ℝ)) k) /
    ((n * 2 : ℕ) : ℝ)) atTop (𝓝 ((∑ _ ∈ range 2, (3 : ℝ)) / 2)) :=
  tendsto_mean_at_period_multiples _ _ (p := 2) (fun _ _ => tendsto_const_nhds)

end Transformer.Grokking.AdamW
