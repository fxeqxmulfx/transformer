module

public import Transformer.TwoBases.AdaptiveStandstill.Threshold

/-!
# The plain run: a signal of the share, and the exact root mean square of the slope

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. The simplest
case of `IsModeRun`. The signal is a function of the share, a constant one for a quadratic bend and a
power for a saddle of higher order. The root by which AdamW divides is the exact root mean square
of the slope of the batch over all weights, given the past. Its mean part points along the mode and
is shared by all `weights`, and the noise has the same size in each of them.

* `exactRoot`: this root, `√((signal * share) ^ 2 / weights + spread ^ 2 / batch)`.
* `le_exactRoot`, `exactRoot_le`: it holds the noise of the batch, and at most `√(1 + clearness ^ 2)`
  times this noise, as long as the share is at most all of the weights.
* `isModeRun_plain`: with it, every fresh noise and every start give a run of the model.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

/-- The root mean square over all weights of a slope whose mean is `signal * share` along the mode
and whose noise is `spread / √batch` in each weight. -/
noncomputable def exactRoot (signal spread : ℝ) (batch : ℕ) (weights share : ℝ) : ℝ :=
  √((signal * share) ^ 2 / weights + spread ^ 2 / batch)

/-- **The root holds at least the noise of the batch.** -/
lemma le_exactRoot (signal : ℝ) {spread : ℝ} (batch : ℕ) {weights : ℝ} (share : ℝ)
    (spread_nonneg : 0 ≤ spread) (weights_nonneg : 0 ≤ weights) :
    spread / √batch ≤ exactRoot signal spread batch weights share := by
  rw [exactRoot, ← Real.sqrt_sq (div_nonneg spread_nonneg (Real.sqrt_nonneg _)), div_pow,
    Real.sq_sqrt (Nat.cast_nonneg _)]
  exact Real.sqrt_le_sqrt (le_add_of_nonneg_left (by positivity))

/-- **It holds hardly more while the signal is small beside the noise**: the mode is at most all of
the weights. -/
lemma exactRoot_le {signal spread weights share : ℝ} {batch : ℕ} (spread_pos : 0 < spread)
    (batch_pos : 0 < batch) (weights_pos : 0 < weights) (share_le : share ^ 2 ≤ weights) :
    exactRoot signal spread batch weights share ≤
      √(1 + clearness signal spread batch ^ 2) * (spread / √batch) := by
  have count_pos : (0 : ℝ) < batch := Nat.cast_pos.2 batch_pos
  have root_pos : 0 < √(batch : ℝ) := Real.sqrt_pos.2 count_pos
  rw [exactRoot, Real.sqrt_le_left (by positivity),
    mul_pow (√(1 + clearness signal spread batch ^ 2)), Real.sq_sqrt (by positivity),
    clearness_sq, div_pow spread, Real.sq_sqrt count_pos.le]
  have ratio : share ^ 2 / weights ≤ 1 := (div_le_one weights_pos).2 share_le
  have scaled := mul_le_mul_of_nonneg_left ratio (sq_nonneg signal)
  have form : (1 + batch * (signal / spread) ^ 2) * (spread ^ 2 / batch) =
      signal ^ 2 * 1 + spread ^ 2 / batch := by
    field_simp
    ring
  rw [form, mul_pow, mul_div_assoc]
  gcongr

/-- The size of the weights under a schedule of rates, by the law of `IsModeRun`. -/
noncomputable def plainSize (rate : ℕ → ℝ) (decay start : ℝ) : ℕ → ℝ
  | 0 => start
  | time + 1 => √(((1 - rate time * decay) * plainSize rate decay start time) ^ 2 + rate time ^ 2)

variable {Ω : Type*}

/-- The part of the weights along the mode, with a signal of the share and the exact root. -/
noncomputable def plainAlong (rate : ℕ → ℝ) (decay : ℝ) (signal : ℝ → ℝ) (spread : ℝ) (batch : ℕ)
    (weights : ℝ) (size : ℕ → ℝ) (noise : ℕ → Ω → ℝ) (start : Ω → ℝ) : ℕ → Ω → ℝ
  | 0 => start
  | time + 1 => fun ω =>
      let along := plainAlong rate decay signal spread batch weights size noise start time ω
      (1 - rate time * decay) * along + rate time *
        ((signal (along / size time) * (along / size time) + spread / √batch * noise time ω) /
          exactRoot (signal (along / size time)) spread batch weights (along / size time))

/-- **Every fresh noise gives a plain run**, from every start that the past knows, for every
continuous signal of the share. -/
theorem isModeRun_plain {space : MeasurableSpace Ω} {μ : Measure Ω} {past : Filtration ℕ space}
    {bound : ℝ} {noise : ℕ → Ω → ℝ} (fresh : IsFreshNoise μ past bound noise) {start : Ω → ℝ}
    (known : StronglyMeasurable[past 0] start) {signal : ℝ → ℝ} (smooth : Continuous signal)
    (rate : ℕ → ℝ) (decay spread : ℝ) (batch : ℕ) (weights size : ℝ) :
    let sizes := plainSize rate decay size
    let along := plainAlong rate decay signal spread batch weights sizes noise start
    IsModeRun μ past bound noise rate decay spread batch
      (fun time ω => signal (share sizes along time ω))
      (fun time ω => exactRoot (signal (share sizes along time ω)) spread batch weights
        (share sizes along time ω)) sizes along := by
  intro sizes along
  have continuous : Continuous fun part =>
      exactRoot (signal part) spread batch weights part := by
    unfold exactRoot
    fun_prop
  have along_known : ∀ time, StronglyMeasurable[past time] (along time) := fun time => by
    induction time with
    | zero => exact known
    | succ time before =>
      have old := before.mono (past.mono time.le_succ)
      have shared := old.mul_const (sizes time)⁻¹
      have slope := ((smooth.comp_stronglyMeasurable shared).mul shared).add
        ((fresh.known time).const_mul (spread / √batch))
      exact ((old.const_mul (1 - rate time * decay)).measurable.add ((slope.measurable.div
        (continuous.comp_stronglyMeasurable shared).measurable).const_mul
          (rate time))).stronglyMeasurable
  exact {
    fresh := fresh
    start_known := known
    signal_known := fun time => smooth.comp_stronglyMeasurable
      ((along_known time).mul_const (sizes time)⁻¹)
    root_known := fun time => continuous.comp_stronglyMeasurable
      ((along_known time).mul_const (sizes time)⁻¹)
    size_step := fun _ => rfl
    step := fun _ _ => rfl }

end Transformer.TwoBases.AdaptiveStandstill
