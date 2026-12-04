module

public import Transformer.Grokking.AdamW.PeriodicMoments
public import Transformer.Grokking.AdamW.ScheduledConvergence

/-!
# Tracking periodic moments while the parameters move

Source: `review/flat_spectrum.md`, *Tracking the periodic AdamW direction at moving weights*.
A periodic reference moment has the same uniform difference bound as
its batch inputs. The error against a moving reference contracts in
the old buffer and is forced by the displacement of the weights.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Filter
open scoped Topology

/-- A common input bound holds between the corresponding moments of
the two periodic reference histories, at every phase. -/
theorem abs_periodicMoment_sub_le {beta bound : ℝ} {period : ℕ} (g f : ℕ → ℝ)
    (hp : 0 < period) (hb : 0 ≤ beta) (hβ : beta < 1)
    (hinput : ∀ k, |g k - f k| ≤ bound) (n : ℕ) :
    |periodicMoment beta period g n - periodicMoment beta period f n| ≤ bound := by
  let d := 1 - beta ^ period
  have hd : 0 < d := sub_pos.mpr (pow_lt_one₀ hb hβ hp.ne')
  have hc := moment_different_prefix_bound beta 0 0 bound g f period hb hβ.le
    (fun k _ => hinput k)
  simp only [sub_self, abs_zero, mul_zero, zero_add] at hc
  have h0 : |momentAt beta g 0 period / d - momentAt beta f 0 period / d| ≤ bound := by
    rw [← sub_div, abs_div, abs_of_pos hd]
    exact (div_le_iff₀ hd).mpr (by
      change |momentAt beta g 0 period - momentAt beta f 0 period| ≤ bound * (1 - beta ^ period)
      rwa [mul_comm])
  change |momentAt beta g (momentAt beta g 0 period / d) n -
    momentAt beta f (momentAt beta f 0 period / d) n| ≤ bound
  calc
    _ ≤ beta ^ n * |momentAt beta g 0 period / d - momentAt beta f 0 period / d| +
        (1 - beta ^ n) * bound :=
      moment_different_prefix_bound beta _ _ bound g f n hb hβ.le (fun k _ => hinput k)
    _ ≤ beta ^ n * bound + (1 - beta ^ n) * bound :=
      add_le_add (mul_le_mul_of_nonneg_left h0 (pow_nonneg hb n)) le_rfl
    _ = _ := by ring

private theorem periodicMoment_zero (beta : ℝ) (period n : ℕ) :
    periodicMoment beta period (fun _ => 0) n = 0 := by
  simp only [periodicMoment, moment_constant, mul_zero, add_zero, zero_div]

/-- A uniform gradient bound also bounds the reference first moment. -/
theorem abs_periodicMoment_le {beta bound : ℝ} {period : ℕ} (g : ℕ → ℝ)
    (hp : 0 < period) (hb : 0 ≤ beta) (hβ : beta < 1)
    (hinput : ∀ k, |g k| ≤ bound) (n : ℕ) :
    |periodicMoment beta period g n| ≤ bound := by
  simpa only [periodicMoment_zero, sub_zero] using
    abs_periodicMoment_sub_le g (fun _ => 0) hp hb hβ (fun k => by simpa using hinput k) n

/-- The reference variance built from squared gradients is nonnegative. -/
theorem periodicMoment_sq_nonneg {beta : ℝ} {period : ℕ} (g : ℕ → ℝ)
    (hp : 0 < period) (hb : 0 ≤ beta) (hβ : beta < 1) (n : ℕ) :
    0 ≤ periodicMoment beta period (fun k => g k ^ 2) n := by
  let f (k : ℕ) := g k ^ 2
  let q := momentAt beta f 0 period / (1 - beta ^ period)
  have hinit : 0 ≤ q :=
    div_nonneg (second_moment_nonneg beta g period hb hβ.le)
      (sub_nonneg.mpr (pow_lt_one₀ hb hβ hp.ne').le)
  change 0 ≤ momentAt beta f q n
  induction n with
  | zero => exact hinit
  | succ n ih =>
    exact add_nonneg (mul_nonneg hb ih) (mul_nonneg (sub_nonneg.mpr hβ.le) (sq_nonneg (g n)))

/-- Vanishing uniform changes of input let an actual raw buffer track the moving periodic reference. -/
theorem periodicMoment_moving_tendsto_of_input_bounds {X : Type*} [PseudoMetricSpace X]
    {beta : ℝ} {period : ℕ} (path : ℕ → X) (input : X → ℕ → ℝ) (m error : ℕ → ℝ)
    (hp : 0 < period) (hb : 0 ≤ beta) (hβ : beta < 1)
    (herror : Tendsto error atTop (𝓝 0))
    (hinput : ∀ᶠ t in atTop, ∀ k, |input (path t) k - input (path (t + 1)) k| ≤ error t)
    (hrec : ∀ᶠ t in atTop, m (t + 1) = beta * m t + (1 - beta) * input (path t) t) :
    Tendsto (fun t => m (t + 1) - periodicMoment beta period (input (path t)) (t + 1)) atTop (𝓝 0) := by
  let M (x : X) := periodicMoment beta period (input x)
  let E (t : ℕ) := |m t - M (path t) t|
  let noise (t : ℕ) := error t / (1 - beta)
  have hb' : 0 < 1 - beta := sub_pos.mpr hβ
  have he : ∀ᶠ t in atTop, m (t + 1) - M (path t) (t + 1) = beta * (m t - M (path t) t) := by
    filter_upwards [hrec] with t ht
    rw [ht]
    change beta * m t + (1 - beta) * input (path t) t -
      (beta * M (path t) t + (1 - beta) * input (path t) t) = _
    ring
  have hstep : ∀ᶠ t in atTop, E (t + 1) ≤ (1 - (1 - beta)) * E t + (1 - beta) * noise t := by
    filter_upwards [he, hinput] with t ht hlip
    have hdist := abs_periodicMoment_sub_le (input (path t)) (input (path (t + 1)))
      hp hb hβ hlip (t + 1)
    calc
      E (t + 1) ≤ |m (t + 1) - M (path t) (t + 1)| +
          |M (path t) (t + 1) - M (path (t + 1)) (t + 1)| := by
        exact abs_sub_le _ _ _
      _ ≤ beta * E t + error t := by
        rw [ht, abs_mul, abs_of_nonneg hb]
        exact add_le_add le_rfl hdist
      _ = _ := by
        dsimp only [noise]
        rw [← mul_div_assoc, mul_div_cancel_left₀ _ hb'.ne']
        ring
  obtain ⟨cut, hcut⟩ := eventually_atTop.mp hstep
  have hnoise : Tendsto noise atTop (𝓝 0) := by
    simpa only [zero_div] using herror.div_const (1 - beta)
  have hE : Tendsto E atTop (𝓝 0) := by
    apply (tendsto_add_atTop_iff_nat cut).mp
    apply tendsto_of_scheduled_contraction (gain := fun _ => 1 - beta)
      (noise := fun t => noise (t + cut))
    · exact fun _ => ⟨hb'.le, by linarith only [hb]⟩
    · exact fun h => hb'.ne' ((summable_const_iff _).mp h)
    · exact fun _ => abs_nonneg _
    · exact (tendsto_add_atTop_iff_nat cut).mpr hnoise
    · intro t
      simpa only [add_right_comm t 1 cut] using hcut (t + cut) (by omega)
  have hraw : Tendsto (fun t => m t - M (path t) t) atTop (𝓝 0) :=
    tendsto_zero_iff_norm_tendsto_zero.mpr (by simpa only [Real.norm_eq_abs] using hE)
  refine Tendsto.congr' ?_ (by simpa only [mul_zero] using hraw.const_mul beta)
  exact he.mono fun t ht => ht.symm

/-- If the input changes by at most `L` times the weight displacement,
the retained moment approaches the periodic reference evaluated at the
moving weights. The comparison uses the old weights for the current
batch insertion. -/
theorem periodicMoment_moving_tendsto {X : Type*} [PseudoMetricSpace X]
    {beta L : ℝ} {period : ℕ} (path : ℕ → X) (input : X → ℕ → ℝ) (m : ℕ → ℝ)
    (hp : 0 < period) (hb : 0 ≤ beta) (hβ : beta < 1)
    (hmove : Tendsto (fun t => dist (path t) (path (t + 1))) atTop (𝓝 0))
    (hinput : ∀ᶠ t in atTop, ∀ k, |input (path t) k - input (path (t + 1)) k| ≤ L * dist (path t) (path (t + 1)))
    (hrec : ∀ᶠ t in atTop, m (t + 1) = beta * m t + (1 - beta) * input (path t) t) :
    Tendsto (fun t => m (t + 1) - periodicMoment beta period (input (path t)) (t + 1)) atTop (𝓝 0) := by

  exact periodicMoment_moving_tendsto_of_input_bounds path input m
    (fun t => L * dist (path t) (path (t + 1))) hp hb hβ
    (by simpa only [mul_zero] using hmove.const_mul L) hinput hrec

example (q : ℝ) (t : ℕ) :
    |periodicMoment (9 / 10) 3 (fun _ => q) t| ≤ |q| :=
  abs_periodicMoment_le (fun _ => q) (by decide) (by norm_num) (by norm_num) (fun _ => le_rfl) t

example (q : ℝ) (t : ℕ) :
    0 ≤ periodicMoment (98 / 100) 3 (fun _ => q ^ 2) t :=
  periodicMoment_sq_nonneg (fun _ => q) (by decide) (by norm_num) (by norm_num) t

example :
    Tendsto (fun t : ℕ => (fun _ => (0 : ℝ)) (t + 1) -
      periodicMoment (9 / 10) 3 (fun _ => 0) (t + 1)) atTop (𝓝 0) := by
  apply periodicMoment_moving_tendsto (L := 0) (path := fun _ => (0 : ℝ)) (input := fun _ _ => 0) (m := fun _ => 0)
    (by decide) (by norm_num) (by norm_num)
  · simpa only [dist_self] using (tendsto_const_nhds (x := (0 : ℝ)))
  · exact Eventually.of_forall fun _ _ => by simp
  · exact Eventually.of_forall fun _ => by simp

end Transformer.Grokking.AdamW
