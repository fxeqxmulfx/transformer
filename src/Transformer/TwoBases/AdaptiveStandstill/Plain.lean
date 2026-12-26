module

public import Mathlib.Probability.BorelCantelli
public import Mathlib.Probability.Independence.InfinitePi
public import Transformer.TwoBases.AdaptiveStandstill.Threshold
public import Transformer.TwoBases.SelfFedCoins

/-!
# The plain run: a signal of the share, a root near that of the slope, and coins for the noise

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. The simplest
case of `IsModeRun`. The signal is a function of the share, a constant one for a quadratic bend and a
power for a saddle of higher order.

* `exactRoot`: the root mean square of the slope of the batch over all weights, given the past. Of the
  mean slope it holds the part along the mode, shared by all `weights`, and the noise has the same
  size in each of them.
* `le_exactRoot`, `exactRoot_le`: it is at least the noise of the batch, and at most
  `√(1 + clearness ^ 2)` times this noise, as long as the share is at most all of the weights.
* `isModeRun_plain`: a root that is `exactRoot` times a `swing`, which the past has fixed, gives a run
  of the model for every fresh noise and every start. With the swing `1` it is `exactRoot` itself.
* `isFreshNoise_coinDraw`: a closed case of the noise. Every window throws a fair coin, `1` or `-1`.
  The coin `0` is left for the start.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory ProbabilityTheory

/-- The root mean square over all weights of a slope whose mean is `signal * share` along the mode
and whose noise is `spread / √batch` in each weight. -/
noncomputable def exactRoot (signal spread : ℝ) (batch : ℕ) (weights share : ℝ) : ℝ :=
  √((signal * share) ^ 2 / weights + spread ^ 2 / batch)

/-- **The root is at least the noise of the batch.** -/
lemma le_exactRoot (signal : ℝ) {spread : ℝ} (batch : ℕ) {weights : ℝ} (share : ℝ)
    (spread_nonneg : 0 ≤ spread) (weights_nonneg : 0 ≤ weights) :
    spread / √batch ≤ exactRoot signal spread batch weights share := by
  rw [exactRoot, ← Real.sqrt_sq (div_nonneg spread_nonneg (Real.sqrt_nonneg _)), div_pow,
    Real.sq_sqrt (Nat.cast_nonneg _)]
  exact Real.sqrt_le_sqrt (le_add_of_nonneg_left (by positivity))

/-- **It is hardly more while the signal is small beside the noise**: the mode is at most all of the
weights. -/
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

/-- The part of the weights along the mode, with a signal of the share and a swinging root. -/
noncomputable def plainAlong (rate : ℕ → ℝ) (decay : ℝ) (wear : ℕ → ℝ) (signal : ℝ → ℝ)
    (swing : ℕ → Ω → ℝ) (spread : ℝ) (batch : ℕ) (weights : ℝ) (size : ℕ → ℝ) (noise : ℕ → Ω → ℝ)
    (start : Ω → ℝ) : ℕ → Ω → ℝ
  | 0 => start
  | time + 1 => fun ω =>
      let along := plainAlong rate decay wear signal swing spread batch weights size noise start time ω
      (1 - wear time) * ((1 - rate time * decay) * along + rate time *
        ((signal (along / size time) * (along / size time) + spread / √batch * noise time ω) /
          (swing time ω * exactRoot (signal (along / size time)) spread batch weights
            (along / size time))))

/-- **Every fresh noise gives a plain run**, from every start that the past knows, for every
continuous signal of the share and every swing of the root that the past knows. -/
theorem isModeRun_plain {space : MeasurableSpace Ω} {μ : Measure Ω} {past : Filtration ℕ space}
    {bound : ℝ} {noise : ℕ → Ω → ℝ} (fresh : IsFreshNoise μ past bound noise) {start : Ω → ℝ}
    (known : StronglyMeasurable[past 0] start) {signal : ℝ → ℝ} (smooth : Continuous signal)
    {swing : ℕ → Ω → ℝ} (swing_known : ∀ time, StronglyMeasurable[past time] (swing time))
    (rate : ℕ → ℝ) (decay : ℝ) (wear : ℕ → ℝ) (spread : ℝ) (batch : ℕ) (weights size : ℝ) :
    let sizes := plainSize rate decay size
    let along := plainAlong rate decay wear signal swing spread batch weights sizes noise start
    IsModeRun μ past bound noise rate decay wear spread batch
      (fun time ω => signal (share sizes along time ω))
      (fun time ω => swing time ω * exactRoot (signal (share sizes along time ω)) spread batch weights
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
      have root := ((swing_known time).mono (past.mono time.le_succ)).mul
        (continuous.comp_stronglyMeasurable shared)
      exact (((old.const_mul (1 - rate time * decay)).measurable.add ((slope.measurable.div
        root.measurable).const_mul (rate time))).const_mul (1 - wear time)).stronglyMeasurable
  exact {
    fresh := fresh
    start_known := known
    signal_known := fun time => smooth.comp_stronglyMeasurable
      ((along_known time).mul_const (sizes time)⁻¹)
    root_known := fun time => (swing_known time).mul (continuous.comp_stronglyMeasurable
      ((along_known time).mul_const (sizes time)⁻¹))
    size_step := fun _ => rfl
    step := fun _ _ => rfl }

/-! ### Coins for the noise -/

/-- A fair coin for each window, all independent. -/
noncomputable def allCoins : Measure (ℕ → Bool) := Measure.infinitePi fun _ => coin

instance : IsProbabilityMeasure allCoins := by
  unfold allCoins
  infer_instance

/-- The coin of a place, as `1` or `-1`. -/
def coinSide (place : ℕ) (faces : ℕ → Bool) : ℝ := side (faces place)

lemma stronglyMeasurable_coinSide (place : ℕ) : StronglyMeasurable (coinSide place) :=
  ((measurable_of_countable side).comp (measurable_pi_apply place)).stronglyMeasurable

/-- What is known after the first coins. -/
def coinsSeen : Filtration ℕ (MeasurableSpace.pi : MeasurableSpace (ℕ → Bool)) :=
  Filtration.natural coinSide stronglyMeasurable_coinSide

/-- The draw of a window: its coin. The coin `0` is left for the start. -/
def coinDraw (window : ℕ) : (ℕ → Bool) → ℝ := coinSide (window + 1)

lemma integral_allCoins (place : ℕ) (function : Bool → ℝ) :
    ∫ faces, function (faces place) ∂allCoins = (function true + function false) / 2 := by
  have law := (measurePreserving_eval_infinitePi (fun _ : ℕ => coin) place).map_eq
  rw [← integral_coin function, ← law]
  exact (integral_map (measurable_pi_apply place).aemeasurable
    (measurable_of_countable function).aestronglyMeasurable).symm

/-- **The coins are a fresh noise** of at most `1`. -/
theorem isFreshNoise_coinDraw : IsFreshNoise allCoins coinsSeen 1 coinDraw := by
  have square : ∀ window faces, coinDraw window faces ^ 2 = 1 := fun window faces => by
    rw [coinDraw, coinSide]
    cases faces (window + 1) <;> norm_num [side]
  have independent : iIndepFun coinSide allCoins :=
    iIndepFun_infinitePi (X := fun _ face => side face) fun _ => measurable_of_countable side
  refine ⟨fun window => ?_, fun window faces => ?_, fun window => ?_, fun window => ?_⟩
  · exact Filtration.stronglyAdapted_natural stronglyMeasurable_coinSide (window + 1)
  · exact abs_le_of_sq_le_sq (by rw [square, one_pow]) zero_le_one
  · refine (independent.condExp_natural_ae_eq_of_lt stronglyMeasurable_coinSide
      window.lt_succ_self).trans (.of_forall fun faces => ?_)
    have mean := integral_allCoins (window + 1) side
    norm_num [side] at mean
    exact mean
  · simp only [square]
    exact (condExp_const (coinsSeen.le window) (1 : ℝ)).eventuallyEq

end Transformer.TwoBases.AdaptiveStandstill
