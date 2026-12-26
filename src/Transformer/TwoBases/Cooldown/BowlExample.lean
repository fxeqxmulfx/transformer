module

public import Transformer.TwoBases.AdaptiveStandstill.Plain
public import Transformer.TwoBases.Cooldown.Main

/-!
# A closed case of AdamW near a minimum

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`, *The model*.

* `isBowlRun_bowlPlace`: every loss whose slope over the distance is continuous and every root that is a
  continuous function of the place give a run of `Bowl`, for every fresh noise.
* `isBowlRun_coins`: a case with numbers. The loss is no parabola, its slope over the distance goes from
  `16` to `11` units of the noise of a batch; the root swings by a tenth; every update throws a coin; and
  the rate falls from `0.01` over 10,000 updates.

The examples are the theorems of `Bowl`, `Seldom` and `Main` for this case.
-/

@[expose] public section

namespace Transformer.TwoBases.Cooldown

open MeasureTheory AdaptiveStandstill

variable {Ω : Type*}

/-- The distance from the minimum, for a slope over the distance and a root that hang on the place. -/
noncomputable def bowlPlace (rate : ℕ → ℝ) (decay spread : ℝ) (batch : ℕ) (bend root : ℝ → ℝ)
    (noise : ℕ → Ω → ℝ) (start : Ω → ℝ) : ℕ → Ω → ℝ
  | 0 => start
  | time + 1 => fun ω =>
      let place := bowlPlace rate decay spread batch bend root noise start time ω
      place - rate time * (decay * place +
        (bend place * place + spread / √batch * noise time ω) / root place)

/-- **Every bowl gives a run**, for every fresh noise and every start that the past knows. -/
theorem isBowlRun_bowlPlace {space : MeasurableSpace Ω} {μ : Measure Ω} {past : Filtration ℕ space}
    {bound : ℝ} {noise : ℕ → Ω → ℝ} (fresh : IsFreshNoise μ past bound noise) {start : Ω → ℝ}
    (known : StronglyMeasurable[past 0] start) {bend root : ℝ → ℝ} (bend_continuous : Continuous bend)
    (root_continuous : Continuous root) (rate : ℕ → ℝ) (decay spread : ℝ) (batch : ℕ) :
    let place := bowlPlace rate decay spread batch bend root noise start
    IsBowlRun μ past bound noise rate decay spread batch (fun time ω => bend (place time ω))
      (fun time ω => root (place time ω)) place := by
  intro place
  have place_known : ∀ time, StronglyMeasurable[past time] (place time) := fun time => by
    induction time with
    | zero => exact known
    | succ time before =>
      have old := before.mono (past.mono time.le_succ)
      have slope := ((bend_continuous.comp_stronglyMeasurable old).mul old).add
        ((fresh.known time).const_mul (spread / √batch))
      exact (old.measurable.sub (((old.const_mul decay).measurable.add (slope.measurable.div
        (root_continuous.comp_stronglyMeasurable old).measurable)).const_mul
          (rate time))).stronglyMeasurable
  exact {
    fresh := fresh
    start_known := known
    bend_known := fun time => bend_continuous.comp_stronglyMeasurable (place_known time)
    root_known := fun time => root_continuous.comp_stronglyMeasurable (place_known time)
    step := fun _ _ => rfl }

/-- The slope over the distance of the loss `(11 * x ^ 2 + 5 * log (1 + x ^ 2)) / (2 * √2048)`. -/
noncomputable def coinBend (place : ℝ) : ℝ := (11 + 5 / (1 + place ^ 2)) / √(2048 : ℕ)

/-- A root that is up to a tenth larger than the noise of the batch, the more so the farther away. -/
noncomputable def coinRoot (place : ℝ) : ℝ := (1 + place ^ 2 / (1 + place ^ 2) / 10) / √(2048 : ℕ)

/-- The case with numbers: the start is `0.01` to one or the other side, by the coin `0`. -/
noncomputable def coinPlace : ℕ → (ℕ → Bool) → ℝ :=
  bowlPlace (cooling (1 / 100) 10000) (1 / 100) 1 2048 coinBend coinRoot coinDraw
    fun faces => 1 / 100 * coinSide 0 faces

theorem isBowlRun_coins : IsBowlRun allCoins coinsSeen 1 coinDraw (cooling (1 / 100) 10000) (1 / 100) 1
    2048 (fun time faces => coinBend (coinPlace time faces))
      (fun time faces => coinRoot (coinPlace time faces)) coinPlace :=
  isBowlRun_bowlPlace isFreshNoise_coinDraw
    ((Filtration.stronglyAdapted_natural stronglyMeasurable_coinSide 0).const_mul _)
    (by unfold coinBend; fun_prop (disch := intros; positivity))
    (by unfold coinRoot; fun_prop (disch := intros; positivity)) _ _ _ _

lemma sq_coinPlace_zero (faces : ℕ → Bool) : coinPlace 0 faces ^ 2 = 1 / 10000 := by
  change (1 / 100 * coinSide 0 faces) ^ 2 = _
  rw [coinSide]
  cases faces 0 <;> norm_num [side]

lemma abs_coinPlace_zero (faces : ℕ → Bool) : |coinPlace 0 faces| ≤ 1 / 100 :=
  abs_le_of_sq_le_sq (by rw [sq_coinPlace_zero]; norm_num) (by norm_num)

lemma integral_sq_coinPlace_zero : ∫ faces, coinPlace 0 faces ^ 2 ∂allCoins = 1 / 10000 := by
  simp [sq_coinPlace_zero]

/-- The pull is between `10` and `80`. The last number is far above what occurs, so that the stalls in the
examples are whole numbers. -/
lemma coin_pull_mem (time : ℕ) (faces : ℕ → Bool) :
    10 ≤ 1 / 100 + coinBend (coinPlace time faces) / coinRoot (coinPlace time faces) ∧
      1 / 100 + coinBend (coinPlace time faces) / coinRoot (coinPlace time faces) ≤ 80 := by
  generalize coinPlace time faces = place
  have root_pos : 0 < √((2048 : ℕ) : ℝ) := by positivity
  have part_nonneg : 0 ≤ place ^ 2 / (1 + place ^ 2) := by positivity
  have part_le : place ^ 2 / (1 + place ^ 2) ≤ 1 := (div_le_one (by positivity)).2 (by linarith)
  have bend_nonneg : 0 ≤ 5 / (1 + place ^ 2) := by positivity
  have bend_le : 5 / (1 + place ^ 2) ≤ 5 := div_le_self (by norm_num) (by nlinarith)
  rw [coinBend, coinRoot, div_div_div_cancel_right₀ root_pos.ne']
  constructor
  · have := (le_div_iff₀ (by positivity : 0 < 1 + place ^ 2 / (1 + place ^ 2) / 10)).2
      (by linarith : 10 * (1 + place ^ 2 / (1 + place ^ 2) / 10) ≤ 11 + 5 / (1 + place ^ 2))
    linarith
  · have := (div_le_iff₀ (by positivity : 0 < 1 + place ^ 2 / (1 + place ^ 2) / 10)).2
      (by linarith : 11 + 5 / (1 + place ^ 2) ≤ 16 * (1 + place ^ 2 / (1 + place ^ 2) / 10))
    linarith

/-- The kick is between `10 / 11` and `1`. -/
lemma coin_kick_mem (time : ℕ) (faces : ℕ → Bool) :
    10 / 11 ≤ 1 / √(2048 : ℕ) / coinRoot (coinPlace time faces) ∧
      1 / √(2048 : ℕ) / coinRoot (coinPlace time faces) ≤ 1 := by
  generalize coinPlace time faces = place
  have root_pos : 0 < √((2048 : ℕ) : ℝ) := by positivity
  have part_nonneg : 0 ≤ place ^ 2 / (1 + place ^ 2) := by positivity
  have part_le : place ^ 2 / (1 + place ^ 2) ≤ 1 := (div_le_one (by positivity)).2 (by linarith)
  rw [coinRoot, div_div_div_cancel_right₀ root_pos.ne']
  exact ⟨by rw [div_le_div_iff₀ (by norm_num) (by positivity)]; linarith,
    (div_le_one (by positivity)).2 (by linarith)⟩

/-- The first rate of this cooldown is more than a tenth of the peak. -/
lemma le_cooling_coins : 14 / 10000 ≤ cooling (1 / 100) 10000 0 := by
  refine le_trans ?_ ((le_cosineRate (peak := 1 / 100) (length := 10000) (left := 2500) (by norm_num)
    (by norm_num) (by norm_num)).trans (cosineRate_mono (by norm_num) (by norm_num) (by norm_num)))
  norm_num
  nlinarith [Real.pi_gt_d4]

lemma coin_start_mem : (10 / 11) ^ 2 * cooling (1 / 100) 10000 0 / (2 * 80) ≤
      ∫ faces, coinPlace 0 faces ^ 2 ∂allCoins ∧
    ∫ faces, coinPlace 0 faces ^ 2 ∂allCoins ≤
      1 ^ 2 * cooling (1 / 100) 10000 0 / (10 * (1 - 10 * (1 / 100))) := by
  have low := le_cooling_coins
  have high := cooling_le_peak (by norm_num : (0 : ℝ) ≤ 1 / 100) 10000 0
  rw [integral_sq_coinPlace_zero]
  constructor <;> linarith

/-! ### The theorems for this case -/

example := isBowlRun_coins.mean_sq_mem abs_coinPlace_zero (cooling_nonneg (by norm_num) 10000)
  (fun time => (mul_le_mul_of_nonneg_right (cooling_le_peak (by norm_num) 10000 time)
    (by norm_num)).trans (by norm_num)) (by norm_num) coin_pull_mem coin_kick_mem

example := isBowlRun_coins.rest_le_mean_sq abs_coinPlace_zero (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) coin_pull_mem coin_kick_mem coin_start_mem.1

/-- The place follows the rate until 1,000 updates before the end. -/
example := isBowlRun_coins.mean_sq_le_rest abs_coinPlace_zero (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) coin_pull_mem coin_kick_mem (left := 1000) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) coin_start_mem.2 (time := 9000) (by norm_num)

example : ∫ faces, coinPlace 10000 faces ^ 2 ∂allCoins ≤
    5 * (1 ^ 2 * (1 / 100) * (1000 / (10000 : ℕ)) ^ 2 / 10) +
      Real.exp (-(10 * (1 / 100) * ((10000 : ℕ) - 1))) * ∫ faces, coinPlace 0 faces ^ 2 ∂allCoins :=
  isBowlRun_coins.mean_sq_end_le abs_coinPlace_zero (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) coin_pull_mem coin_kick_mem (by norm_num) (by norm_num) (by norm_num)
    (by norm_num)

example : 1 / 5 * ((10 / 11) ^ 2 * (1 / 100) * (500 / (10000 : ℕ)) ^ 2 / 80) ≤
    ∫ faces, coinPlace 10000 faces ^ 2 ∂allCoins :=
  isBowlRun_coins.le_mean_sq_end abs_coinPlace_zero (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) coin_pull_mem coin_kick_mem (by norm_num) (by norm_num) (by norm_num)

/-- The chance to be farther than any `margin` after any update. -/
example (margin : ℝ) (margin_nonneg : 0 ≤ margin) (time : ℕ) :
    allCoins.real {faces | margin ≤ |coinPlace time faces|} ≤ 2 * Real.exp (-margin ^ 2 /
      (2 * meanSquare (cooling (1 / 100) 10000) 10 (1 * 1) ((1 / 100) ^ 2) time)) := by
  have rate_le := cooling_le_peak (by norm_num : (0 : ℝ) ≤ 1 / 100) 10000
  have positive := meanSquare_pos (rate := cooling (1 / 100) 10000) (pull := 10) (kick := 1 * 1)
    (start := (1 / 100) ^ 2) (by norm_num) (fun other => by linarith [rate_le other]) time
  refine isBowlRun_coins.far_le (isFreshNoise_coinDraw.hasTail (margin / meanSquare
    (cooling (1 / 100) 10000) 10 (1 * 1) ((1 / 100) ^ 2) time * (1 / 100))) (highPull := 80)
    abs_coinPlace_zero (cooling_nonneg (by norm_num) 10000) (fun other => by linarith [rate_le other])
    (by norm_num) coin_pull_mem (fun other faces => ?_) margin_nonneg time positive fun other => ?_
  · have := coin_kick_mem other faces
    rw [abs_of_nonneg (by linarith)]
    exact this.2
  · rw [mul_one (cooling _ _ _)]
    exact mul_le_mul_of_nonneg_left (rate_le other) (div_nonneg margin_nonneg positive.le)

end Transformer.TwoBases.Cooldown
