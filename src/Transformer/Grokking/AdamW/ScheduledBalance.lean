module

public import Transformer.Grokking.AdamW.ScalarLimits

/-!
# Limit balance for a scheduled native AdamW rate

The moment buffers and bias clock do not depend on the current rate.
The exact-real native update of ScalarRecurrence therefore has the
same normalized direction limit under a rate that tends to a positive
constant. This also covers a schedule with a constant positive tail.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Filter

/-- The actual native direction tends to the normalized gradient limit for
any learning-rate schedule. The buffers and completed clock obey the
same recurrence at every rate. Source: the update in WD13. -/
theorem scalar_scheduled_direction_tendsto (b1 b2 eps decay value : ℝ)
    (rate gradient : ℕ → ℝ) (state : ℕ → ScalarState)
    (hstep : ∀ k, state (k + 1) = scalarNativeStep b1 b2 eps decay (rate k) (state k) (gradient k))
    (hb1 : 0 ≤ b1) (h1 : b1 < 1) (hb2 : 0 ≤ b2) (h2 : b2 < 1)
    (he : 0 < eps) (hg : Tendsto gradient atTop (nhds value)) :
    Tendsto (fun n => nextBufferDirection b1 b2 eps (state n).moment (state n).variance
      (gradient n) (state n).clock) atTop (nhds (value / (|value| + eps))) := by
  let buffers (n : ℕ) : ScalarState := { state n with parameter := 0 }
  have hbuf (n : ℕ) : buffers (n + 1) =
      scalarNativeStep b1 b2 eps decay 0 (buffers n) (gradient n) := by
    dsimp only [buffers]
    rw [hstep n]
    simp [scalarNativeStep]
  exact scalar_direction_tendsto b1 b2 eps decay 0 value buffers gradient hbuf hb1 h1 hb2 h2 he hg

example : Tendsto (fun n => nextBufferDirection (9 / 10) (49 / 50) 1
    (zeroScalarStateAt n).moment (zeroScalarStateAt n).variance 0 (zeroScalarStateAt n).clock)
    atTop (nhds (0 / (|0| + 1))) :=
  scalar_scheduled_direction_tendsto _ _ _ (1 / 100) 0 (fun n => 1 / ((n : ℝ) + 2)) (fun _ => 0)
    zeroScalarStateAt (fun n => (scalar_native_zero_step _ _ _ _ _ n).symm)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) tendsto_const_nhds

/-- A positive limiting rate forces the native coordinate balance.
The update is the retained-buffer AdamW of ScalarRecurrence, with the
same gradient and completed clock on every step. -/
theorem scalar_schedule_limit_balance (b1 b2 eps decay limitRate parameter value : ℝ)
    (rate gradient : ℕ → ℝ) (state : ℕ → ScalarState)
    (hstep : ∀ k, state (k + 1) = scalarNativeStep b1 b2 eps decay (rate k) (state k) (gradient k))
    (hb1 : 0 ≤ b1) (h1 : b1 < 1) (hb2 : 0 ≤ b2) (h2 : b2 < 1)
    (he : 0 < eps) (hη : 0 < limitRate)
    (hrate : Tendsto rate atTop (nhds limitRate))
    (hp : Tendsto (fun n => (state n).parameter) atTop (nhds parameter))
    (hg : Tendsto gradient atTop (nhds value)) :
    decay * parameter + value / (|value| + eps) = 0 := by
  have hd :=
    scalar_scheduled_direction_tendsto b1 b2 eps decay value rate gradient state hstep hb1 h1 hb2 h2 he hg
  have hn : Tendsto (fun n => (state (n + 1)).parameter) atTop (nhds parameter) := by
    simpa only [Function.comp_def] using hp.comp (tendsto_add_atTop_nat 1)
  have hscale := (tendsto_const_nhds (x := (1 : ℝ))).sub (hrate.mul_const decay)
  have hUpdate := (hscale.mul hp).sub (hrate.mul hd)
  have hLimit : Tendsto (fun n => (state (n + 1)).parameter) atTop
      (nhds ((1 - limitRate * decay) * parameter - limitRate * (value / (|value| + eps)))) := by
    apply Tendsto.congr _ hUpdate
    intro n
    rw [hstep n]
    rfl
  have heq := tendsto_nhds_unique hn hLimit
  have hz : limitRate * (decay * parameter + value / (|value| + eps)) = 0 := by
    nlinarith only [heq]
  exact (mul_eq_zero.mp hz).resolve_left hη.ne'

example : (1 / 2 : ℝ) * 1 + (-1) / (|-1| + 1) = 0 := by
  apply scalar_schedule_limit_balance (b1 := 0) (b2 := 0) (limitRate := 1)
    (rate := fun n => 1 + 1 / ((n : ℝ) + 1)) (gradient := fun _ => -1)
    (state := fun n => ⟨1, -1, 1, n⟩)
  · intro n
    simp only [scalarNativeStep, nextBufferDirection, zero_pow (by omega : n + 1 ≠ 0)]
    norm_num
  · norm_num
  · norm_num
  · norm_num
  · norm_num
  · norm_num
  · norm_num
  · have h := (tendsto_const_div_atTop_nhds_zero_nat (1 : ℝ)).comp (tendsto_add_atTop_nat 1)
    simpa only [Function.comp_def, Nat.cast_add, Nat.cast_one, add_zero] using h.const_add (1 : ℝ)
  · exact tendsto_const_nhds
  · exact tendsto_const_nhds

end Transformer.Grokking.AdamW
