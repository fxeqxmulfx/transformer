module

public import Transformer.Grokking.AdamW.WindowBalance
public import Mathlib.Analysis.PSeries
public import Mathlib.Analysis.SpecialFunctions.Exp
public import Mathlib.Topology.Algebra.InfiniteSum.Real

/-!
# Native AdamW convergence at infinite total learning rate

This extends the native recurrence in `review/flat_spectrum.md`, WD13.
When the adaptive direction tends to a common value, decoupled decay
drives each coordinate to an explicit limit. The total learning rate
must diverge, even when the individual rates tend to zero. Both
retained AdamW buffers and the completed-update clock are used.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Filter
open scoped Topology BigOperators

/-- A contraction whose gain has infinite sum absorbs an error tending
to zero. In the decay update of WD13 the gain is rate times decay.
The estimate on any tail uses the sum of its gains. -/
theorem tendsto_of_scheduled_contraction {gain error noise : ℕ → ℝ}
    (hgain : ∀ t, gain t ∈ Set.Icc 0 1) (hsum : ¬ Summable gain)
    (herror : ∀ t, 0 ≤ error t) (hnoise : Tendsto noise atTop (𝓝 0))
    (hstep : ∀ t, error (t + 1) ≤ (1 - gain t) * error t + gain t * noise t) :
    Tendsto error atTop (𝓝 0) := by
  apply Metric.tendsto_atTop.mpr
  intro tolerance ht
  let radius := tolerance / 2
  have hradius : 0 < radius := by dsimp [radius]; positivity
  obtain ⟨start, hstart⟩ := eventually_atTop.mp (hnoise.eventually_lt_const hradius)
  let S (k : ℕ) := ∑ j ∈ Finset.range k, gain (start + j)
  have hS : Tendsto S atTop atTop :=
    (not_summable_iff_tendsto_nat_atTop_of_nonneg (fun j => (hgain _).1)).mp
      (fun hs => hsum ((summable_nat_add_iff start).mp (by simpa only [Nat.add_comm] using hs)))
  have hbound (k : ℕ) : error (start + k) ≤ radius + error start * Real.exp (-S k) := by
    induction k with
    | zero =>
      simp only [Nat.add_zero, S, Finset.range_zero, Finset.sum_empty, neg_zero, Real.exp_zero, mul_one]
      linarith
    | succ k ih =>
      let a := gain (start + k)
      have ha : 0 ≤ a := (hgain _).1
      have hkeep : 0 ≤ 1 - a := sub_nonneg.mpr (hgain _).2
      have htail : noise (start + k) ≤ radius := (hstart _ (by omega)).le
      have hcontract : 1 - a ≤ Real.exp (-a) := by
        simpa only [sub_eq_add_neg, add_comm] using Real.add_one_le_exp (-a)
      have hsumStep : S (k + 1) = S k + a := Finset.sum_range_succ _ _
      calc
        _ ≤ (1 - a) * error (start + k) + a * noise (start + k) := by
          rw [← Nat.add_assoc]
          exact hstep _
        _ ≤ (1 - a) * (radius + error start * Real.exp (-S k)) + a * radius :=
          add_le_add (mul_le_mul_of_nonneg_left ih hkeep) (mul_le_mul_of_nonneg_left htail ha)
        _ = radius + (error start * Real.exp (-S k)) * (1 - a) := by ring
        _ ≤ radius + (error start * Real.exp (-S k)) * Real.exp (-a) :=
          add_le_add le_rfl
            (mul_le_mul_of_nonneg_left hcontract (mul_nonneg (herror start) (Real.exp_pos _).le))
        _ = _ := by rw [hsumStep, neg_add, Real.exp_add]; ring
  have hexp : Tendsto (fun k => error start * Real.exp (-S k)) atTop (𝓝 0) := by
    simpa only [mul_zero, Function.comp_apply] using
      (Real.tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp hS)).const_mul (error start)
  obtain ⟨cutoff, hcutoff⟩ := eventually_atTop.mp (hexp.eventually_lt_const hradius)
  refine ⟨start + cutoff, fun n hn => ?_⟩
  let k := n - start
  have hk : cutoff ≤ k := by dsimp [k]; omega
  have hn' : n = start + k := by dsimp [k]; omega
  have hs := hbound k
  have hsmall := hcutoff k hk
  rw [Real.dist_eq, sub_zero, abs_of_nonneg (herror n), hn']
  calc
    _ ≤ radius + error start * Real.exp (-S k) := hs
    _ < tolerance := by dsimp [radius] at *; linarith

example : Tendsto (fun _ : ℕ => (0 : ℝ)) atTop (𝓝 0) :=
  tendsto_of_scheduled_contraction (gain := fun _ => 1 / 2) (noise := fun _ => 0)
    (fun _ => by constructor <;> norm_num)
    (fun h => (by norm_num : (1 / 2 : ℝ) ≠ 0) ((summable_const_iff _).mp h)) (fun _ => le_rfl)
    tendsto_const_nhds (fun _ => by norm_num)

/-- Convergent actual AdamW gradients yield a weight limit for any
nonnegative schedule of infinite total learning rate with nonnegative
remaining decay. The limiting weight is minus the normalized gradient
divided by decay. This proves convergence in the common-gradient regime
of WD13 and allows retained initial buffers at an arbitrary clock. -/
theorem scalar_scheduled_tendsto_of_gradient_limit
    {b1 b2 eps decay : ℝ} {rate gradient : ℕ → ℝ} {state : ℕ → ScalarState}
    (hstep : ∀ t, state (t + 1) =
      scalarNativeStep b1 b2 eps decay (rate t) (state t) (gradient t))
    (hb1 : 0 ≤ b1) (h1 : b1 < 1) (hb2 : 0 ≤ b2) (h2 : b2 < 1)
    (heps : 0 < eps) (hdecay : 0 < decay)
    (hrate : ∀ t, 0 ≤ rate t ∧ rate t * decay ≤ 1) (hsum : ¬ Summable rate)
    {value : ℝ} (hg : Tendsto gradient atTop (𝓝 value)) :
    Tendsto (fun t => (state t).parameter) atTop (𝓝 (-(value / (|value| + eps)) / decay)) := by
  let direction t := scalarUpdateDirection b1 b2 eps (state t) (gradient t)
  let limitDirection := value / (|value| + eps)
  let target := -limitDirection / decay
  have htarget : decay * target = -limitDirection := by
    dsimp only [target]
    field_simp
  have hd : Tendsto direction atTop (𝓝 limitDirection) :=
    scalar_scheduled_direction_tendsto b1 b2 eps decay value rate gradient state hstep hb1 h1 hb2 h2 heps hg
  have hnoise : Tendsto (fun t => |direction t - limitDirection| / decay) atTop (𝓝 0) := by
    simpa only [sub_self, abs_zero, zero_div] using (hd.sub_const limitDirection).abs.div_const decay
  have hgain : ∀ t, rate t * decay ∈ Set.Icc 0 1 :=
    fun t => ⟨mul_nonneg (hrate t).1 hdecay.le, (hrate t).2⟩
  have hdiverge : ¬ Summable (fun t => rate t * decay) :=
    fun h => hsum ((summable_mul_right_iff hdecay.ne').mp h)
  have habs : Tendsto (fun t => |(state t).parameter - target|) atTop (𝓝 0) := by
    apply tendsto_of_scheduled_contraction hgain hdiverge (fun _ => abs_nonneg _) hnoise
    intro t
    have hu : (state (t + 1)).parameter - target =
        (1 - rate t * decay) * ((state t).parameter - target) -
          rate t * (direction t - limitDirection) := by
      rw [hstep t]
      change (1 - rate t * decay) * (state t).parameter - rate t * direction t - target = _
      calc
        _ = (1 - rate t * decay) * ((state t).parameter - target) -
            rate t * (direction t + decay * target) := by ring
        _ = _ := by rw [htarget, ← sub_eq_add_neg]
    calc
      _ ≤ |(1 - rate t * decay) * ((state t).parameter - target)| +
          |rate t * (direction t - limitDirection)| := by rw [hu]; exact abs_sub _ _
      _ = _ := by
        rw [abs_mul, abs_mul, abs_of_nonneg (sub_nonneg.mpr (hrate t).2),
          abs_of_nonneg (hrate t).1]
        field_simp
  apply Metric.tendsto_atTop.mpr
  intro tolerance ht
  obtain ⟨cutoff, hcutoff⟩ := Metric.tendsto_atTop.mp habs tolerance ht
  refine ⟨cutoff, fun t h => ?_⟩
  simpa only [Real.dist_eq, sub_zero, abs_abs] using hcutoff t h

example :
    let rate (t : ℕ) := 1 / ((t : ℝ) + 2)
    let state (t : ℕ) : ScalarState := ⟨1 / ((t : ℝ) + 1), 0, 0, t⟩
    Tendsto rate atTop (𝓝 0) ∧ Tendsto (fun t => (state t).parameter) atTop (𝓝 (0 : ℝ)) := by
  dsimp only
  refine ⟨?_, ?_⟩
  · simpa only [Nat.cast_add, Nat.cast_ofNat] using
      (tendsto_add_atTop_iff_nat 2).mpr (tendsto_const_div_atTop_nhds_zero_nat (1 : ℝ))
  have hsum : ¬ Summable (fun t : ℕ => 1 / ((t : ℝ) + 2)) := by
    intro h
    apply Real.not_summable_one_div_natCast
    exact (summable_nat_add_iff 2).mp (by simpa only [Nat.cast_add, Nat.cast_ofNat] using h)
  simpa only [abs_zero, zero_div, neg_zero] using
    scalar_scheduled_tendsto_of_gradient_limit
      (b1 := 9 / 10) (b2 := 49 / 50) (eps := 1) (decay := 1)
      (rate := fun t => 1 / ((t : ℝ) + 2)) (gradient := fun _ => 0)
      (state := fun t => ⟨1 / ((t : ℝ) + 1), 0, 0, t⟩)
      (by
        intro t
        have h1 : (t : ℝ) + 1 ≠ 0 := by positivity
        have h2 : (t : ℝ) + 2 ≠ 0 := by positivity
        push_cast
        congr 1
        · simp only [nextBufferDirection, mul_zero, zero_pow (by decide : (2 : ℕ) ≠ 0),
            add_zero, zero_div, sub_zero, mul_one]
          have heq : (t : ℝ) + 1 + 1 = (t : ℝ) + 2 := by ring
          rw [heq]
          field_simp
          ring
        · simp
        · simp)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (fun t => ⟨by positivity, by
        rw [mul_one]
        exact (div_le_iff₀ (by positivity)).mpr (by linarith [Nat.cast_nonneg (α := ℝ) t])⟩)
      hsum tendsto_const_nhds

end Transformer.Grokking.AdamW
