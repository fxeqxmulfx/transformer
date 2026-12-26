module

public import Transformer.TwoBases.AdaptiveStandstill.Defs

/-!
# A mode under AdamW, with a signal, noise, a rate, a decay and a batch

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. The mode is
a direction of weights whose scale the scores do not see. All numbers are for one weight.

* `along` is the part of the weights along the mode, `size` the root mean square of all weights, and
  `share = along / size`. For a direction picked blindly the mean square of the share is `1`; the
  mode is all of the weights when it is their number.
* The batch gives along the mode the slope `signal * share + spread / √batch * noise`, up to the
  factor `1 / size` that all slopes of such weights have. AdamW divides it by `root`, the root of its
  second moment, in which that factor cancels.
* An update multiplies the weights by `1 - rate * decay` and adds `rate` times the quotient. Its step
  has the mean square `rate ^ 2` and is at a right angle to the weights, which gives the law of the
  size (`WeightSize`).
* `wear` is what an update takes from the mode besides. In a network the steps of the other weights
  also turn what the mode is made of. With `wear = 0` the size alone wears the share down.
* `clearness` is the signal over the noise of one batch, `signal * √batch / spread`.

**What is put in by hand**: the law of the size, though the mean slope of a batch may point along the
weights once the share is large; one `root` for the mode, fixed by the past, where AdamW has a root for
each weight that holds the slope of the update itself with the share `1 - β₂`; and one `spread` for
the whole run, so the noise of a window does not change during the standstill. Momentum is left out;
`Momentum` has it for a root that does not change. The signal and the root may change from update to
update and hang on all that went before.

* `IsModeRun.share_grows`: the share is multiplied by `shareGrowth` and kicked by `shareKick`.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

variable {Ω : Type*} {space : MeasurableSpace Ω}

/-- A run of AdamW along one mode of the loss, with the size of the weights beside it. -/
structure IsModeRun (μ : Measure Ω) (past : Filtration ℕ space) (bound : ℝ) (noise : ℕ → Ω → ℝ)
    (rate : ℕ → ℝ) (decay : ℝ) (wear : ℕ → ℝ) (spread : ℝ) (batch : ℕ) (signal root : ℕ → Ω → ℝ)
    (size : ℕ → ℝ) (along : ℕ → Ω → ℝ) : Prop where
  fresh : IsFreshNoise μ past bound noise
  start_known : StronglyMeasurable[past 0] (along 0)
  signal_known : ∀ time, StronglyMeasurable[past time] (signal time)
  root_known : ∀ time, StronglyMeasurable[past time] (root time)
  size_step : ∀ time, size (time + 1) =
    √(((1 - rate time * decay) * size time) ^ 2 + rate time ^ 2)
  step : ∀ time ω, along (time + 1) ω = (1 - wear time) * ((1 - rate time * decay) * along time ω +
    rate time * ((signal time ω * (along time ω / size time) + spread / √batch * noise time ω) /
      root time ω))

/-- The weight along the mode over the root mean square of the weights. -/
noncomputable def share (size : ℕ → ℝ) (along : ℕ → Ω → ℝ) (time : ℕ) (ω : Ω) : ℝ :=
  along time ω / size time

/-- The signal of the mode over the noise of one batch. -/
noncomputable def clearness (signal spread : ℝ) (batch : ℕ) : ℝ := signal * √batch / spread

lemma clearness_nonneg {signal spread : ℝ} (signal_nonneg : 0 ≤ signal) (spread_pos : 0 < spread)
    (batch : ℕ) : 0 ≤ clearness signal spread batch :=
  div_nonneg (mul_nonneg signal_nonneg (Real.sqrt_nonneg _)) spread_pos.le

lemma clearness_sq (signal spread : ℝ) (batch : ℕ) :
    clearness signal spread batch ^ 2 = batch * (signal / spread) ^ 2 := by
  rw [clearness, div_pow, mul_pow, Real.sq_sqrt (Nat.cast_nonneg _), div_pow]
  ring

/-- How far an update stretches the weights: the square root of what the shrink leaves of their
square and of what the step adds, for steps of the length `turn` beside the weights. -/
noncomputable def stretch (shrink turn : ℝ) : ℝ := √(shrink ^ 2 + turn ^ 2)

/-- The factor of the share at an update: `pull` is the signal over the root. -/
noncomputable def shareGrowth (shrink turn pull : ℝ) : ℝ := (shrink + turn * pull) / stretch shrink turn

/-- The kick of the share at an update: `quiet` is the noise of the batch over the root. -/
noncomputable def shareKick (shrink turn quiet : ℝ) : ℝ := turn * quiet / stretch shrink turn

variable {μ : Measure Ω} {past : Filtration ℕ space} {bound decay spread : ℝ} {batch : ℕ}
  {rate wear size : ℕ → ℝ} {noise signal root along : ℕ → Ω → ℝ}

lemma stretch_pos {shrink : ℝ} (turn : ℝ) (shrink_pos : 0 < shrink) : 0 < stretch shrink turn :=
  Real.sqrt_pos.2 (by positivity)

namespace IsModeRun

variable (run : IsModeRun μ past bound noise rate decay wear spread batch signal root size along)

include run

/-- The weights never vanish, as long as an update does not take them away whole. -/
lemma size_pos (size_start : 0 < size 0) (shrinks : ∀ time, rate time * decay < 1) (time : ℕ) :
    0 < size time := by
  induction time with
  | zero => exact size_start
  | succ time positive =>
    have left : 0 < 1 - rate time * decay := by linarith [shrinks time]
    rw [run.size_step]
    exact Real.sqrt_pos.2 (by positivity)

/-- An update multiplies the size of the weights by the stretch of its step. -/
lemma size_succ (size_start : 0 < size 0) (shrinks : ∀ time, rate time * decay < 1) (time : ℕ) :
    size (time + 1) =
      size time * stretch (1 - rate time * decay) (rate time / size time) := by
  have positive := run.size_pos size_start shrinks time
  rw [run.size_step, stretch, ← Real.sqrt_sq positive.le, ← Real.sqrt_mul (sq_nonneg _),
    Real.sqrt_sq positive.le]
  congr 1
  field_simp

/-- **The share grows by a factor and is kicked by the noise.** Both depend on the step only beside
the weights, `rate / size`. -/
theorem share_grows (size_start : 0 < size 0) (shrinks : ∀ time, rate time * decay < 1) :
    IsNoisyGrowth μ past bound noise
      (fun time ω => (1 - wear time) * shareGrowth (1 - rate time * decay) (rate time / size time)
        (signal time ω / root time ω))
      (fun time ω => (1 - wear time) * shareKick (1 - rate time * decay) (rate time / size time)
        (spread / √batch / root time ω))
      (share size along) where
  fresh := run.fresh
  start_known := run.start_known.mul_const (size 0)⁻¹
  growth_known time := ((((((run.signal_known time).measurable.div
    (run.root_known time).measurable).const_mul _).const_add _).mul_const
      (stretch (1 - rate time * decay) (rate time / size time))⁻¹).const_mul _).stronglyMeasurable
  kick_known time := ((((measurable_const.div (run.root_known time).measurable).const_mul _).mul_const
    (stretch (1 - rate time * decay) (rate time / size time))⁻¹).const_mul _).stronglyMeasurable
  step time ω := by
    have positive := run.size_pos size_start shrinks time
    have left : 0 < 1 - rate time * decay := by linarith [shrinks time]
    have stretched := stretch_pos (rate time / size time) left
    rw [share, share, run.size_succ size_start shrinks, run.step, shareGrowth, shareKick]
    field_simp
    ring

end IsModeRun

end Transformer.TwoBases.AdaptiveStandstill
