module

public import Transformer.CapriMilli.Wide.JointRateNear

/-!
# A much wider Capri-Milli, all weights trained together: rates that fall slowly

The weight decay does not act on the offsets and the gains, so nothing keeps them bounded, and the
bound of the rate below which every step lowers the loss may shrink as they grow. After the time
`t`, the sum of the rates of the steps made, no weight is farther than `√(2 t E₀)` from its start,
for a start with the loss `E₀`. So a rate that falls slowly enough with the time keeps every step
below its bound, for ever:

* there is a ceiling, a positive number for each time that only falls, such that along every
  sequence of rates below it the loss never rises (`exists_ceiling`, `CeilingFor.lowers`);
* there are such sequences whose sum grows without a bound, and among them one that stays at a given
  small rate up to a given time (`exists_rates_below`). So the training does not come to a stop.

The program of `experiments/capri_milli_v3` has one rate with a warmup and a cooldown to `0`. The
schedule here is chosen by hand, and the ceiling is not computed.
-/

@[expose] public section

open Filter Topology

namespace Transformer.CapriMilli.Wide

variable {index : Type*} [Fintype index] {loss : EuclideanSpace ℝ index → ℝ}
  {decayed : index → Bool}

/-- A ceiling for the rates: a positive number for each time, which only falls. At any rate below
the ceiling of the time `t`, a step lowers the loss from every point with a loss of at most `level`
whose undecayed weights are at most `size + √(2 t level)` in size. -/
structure CeilingFor (loss : EuclideanSpace ℝ index → ℝ) (decayed : index → Bool)
    (size level : ℝ) (ceiling : ℝ → ℝ) : Prop where
  positive : ∀ time, 0 < ceiling time
  antitone : Antitone ceiling
  step : ∀ time rate, 0 ≤ rate → rate ≤ ceiling time → ∀ pace : index → ℝ,
    (∀ coordinate, 0 ≤ pace coordinate ∧ pace coordinate ≤ 1) → ∀ point, loss point ≤ level →
    (∀ coordinate, ¬ decayed coordinate → |point coordinate| ≤ size + √(2 * time * level)) →
      loss (pacedStep loss rate pace point) + rate / 2 * pacedSquares pace (gradient loss point) ≤
        loss point

/-- A lower ceiling does as well. -/
theorem CeilingFor.min {size level : ℝ} {ceiling : ℝ → ℝ}
    (below : CeilingFor loss decayed size level ceiling) {top : ℝ} (top_pos : 0 < top) :
    CeilingFor loss decayed size level fun time => min (ceiling time) top where
  positive time := lt_min (below.positive time) top_pos
  antitone _ _ later := min_le_min_right _ (below.antitone later)
  step time rate rate_nonneg rate_le :=
    below.step time rate rate_nonneg (rate_le.trans (min_le_left _ _))

/-- **There is a ceiling** for every loss that bounds the decayed weights, below every level. -/
theorem exists_ceiling (smooth : ContDiff ℝ 2 loss) (nonneg : ∀ point, 0 ≤ loss point)
    {pull : ℝ} (pull_pos : 0 < pull)
    (pulls : ∀ point coordinate, decayed coordinate → pull * point coordinate ^ 2 ≤ loss point)
    (size level : ℝ) : ∃ ceiling, CeilingFor loss decayed size level ceiling := by
  choose rateBound rateBound_pos lowers using fun time : ℕ =>
    exists_rate_lowers smooth nonneg pull_pos pulls level (size + √(2 * time * level))
  have some_time (last : ℕ) : (Finset.range (last + 1)).Nonempty := ⟨0, by simp⟩
  set least : ℕ → ℝ := fun last => (Finset.range (last + 1)).inf' (some_time last) rateBound
    with least_eq
  have least_pos (last : ℕ) : 0 < least last :=
    (Finset.lt_inf'_iff _).2 fun time _ => rateBound_pos time
  have least_anti : Antitone least := fun first second later =>
    Finset.inf'_mono _ (Finset.range_mono (Nat.succ_le_succ later)) _
  refine ⟨fun time => least ⌈time⌉₊ / 2, fun time => half_pos (least_pos _),
    fun first second later =>
      div_le_div_of_nonneg_right (least_anti (Nat.ceil_le_ceil later)) zero_le_two,
    fun time rate rate_nonneg rate_le pace pace_mem point below inside => ?_⟩
  have level_nonneg : 0 ≤ level := (nonneg point).trans below
  refine lowers ⌈time⌉₊ rate rate_nonneg ((rate_le.trans_lt (half_lt_self (least_pos _))).trans_le
    (Finset.inf'_le _ (by simp))) pace pace_mem point below fun coordinate undecayed =>
      (inside coordinate undecayed).trans ?_
  have := Nat.le_ceil time
  gcongr

/-- **Below the ceiling no step ever raises the loss**, however long the run is. -/
theorem CeilingFor.lowers {size level : ℝ} {ceiling : ℝ → ℝ}
    (below : CeilingFor loss decayed size level ceiling) (nonneg : ∀ point, 0 ≤ loss point)
    {rates : ℕ → ℝ} (rates_mem : ∀ step, 0 < rates step ∧ rates step ≤ ceiling (elapsed rates step))
    {pace : ℕ → index → ℝ}
    (pace_mem : ∀ step coordinate, 0 ≤ pace step coordinate ∧ pace step coordinate ≤ 1)
    {start : EuclideanSpace ℝ index} (low : loss start ≤ level)
    (inside : ∀ coordinate, ¬ decayed coordinate → |start coordinate| ≤ size) (step : ℕ) :
    loss (ratedRun loss rates pace start (step + 1)) + rates step / 2 *
        pacedSquares (pace step) (gradient loss (ratedRun loss rates pace start step)) ≤
      loss (ratedRun loss rates pace start step) :=
  (near_of_lowers (bound := fun step => size + √(2 * elapsed rates step * level)) nonneg
    (fun step => (rates_mem step).1.le) (fun step _ => below.step _ _ (rates_mem step).1.le
      (rates_mem step).2) pace_mem low inside (last := step + 1) fun _ _ => le_rfl).2 step
        (Nat.lt_succ_self step)

/-- The loss of a later step is at most that of an earlier one. -/
theorem CeilingFor.antitone_loss {size level : ℝ} {ceiling : ℝ → ℝ}
    (below : CeilingFor loss decayed size level ceiling) (nonneg : ∀ point, 0 ≤ loss point)
    {rates : ℕ → ℝ} (rates_mem : ∀ step, 0 < rates step ∧ rates step ≤ ceiling (elapsed rates step))
    {pace : ℕ → index → ℝ}
    (pace_mem : ∀ step coordinate, 0 ≤ pace step coordinate ∧ pace step coordinate ≤ 1)
    {start : EuclideanSpace ℝ index} (low : loss start ≤ level)
    (inside : ∀ coordinate, ¬ decayed coordinate → |start coordinate| ≤ size) :
    Antitone fun step => loss (ratedRun loss rates pace start step) :=
  antitone_nat_of_succ_le fun step => (le_add_of_nonneg_right (mul_nonneg
    (div_nonneg (rates_mem step).1.le zero_le_two)
      (pacedSquares_nonneg (fun place => (pace_mem step place).1) _))).trans
        (below.lowers nonneg rates_mem pace_mem low inside step)

/-- The time when each step is made at the ceiling, but never faster than `top`. -/
noncomputable def ceilingTime (ceiling : ℝ → ℝ) (top : ℝ) : ℕ → ℝ
  | 0 => 0
  | step + 1 => ceilingTime ceiling top step + min top (ceiling (ceilingTime ceiling top step))

/-- **Rates below a ceiling whose sum grows without a bound.** They fall, and they stay at `top` for
as long as the ceiling allows. -/
theorem exists_rates_below {ceiling : ℝ → ℝ} (positive : ∀ time, 0 < ceiling time)
    (antitone : Antitone ceiling) {top : ℝ} (top_pos : 0 < top) :
    ∃ rates : ℕ → ℝ, (∀ step, 0 < rates step ∧ rates step ≤ ceiling (elapsed rates step)) ∧
      Antitone rates ∧ Tendsto (elapsed rates) atTop atTop ∧
      ∀ step, top ≤ ceiling (elapsed rates step) → rates step = top := by
  set times := ceilingTime ceiling top with times_eq
  set rates : ℕ → ℝ := fun step => min top (ceiling (times step)) with rates_eq
  have next (step : ℕ) : times (step + 1) = times step + rates step := rfl
  have rates_pos (step : ℕ) : 0 < rates step := lt_min top_pos (positive _)
  have same (step : ℕ) : elapsed rates step = times step := by
    induction step with
    | zero => exact elapsed_zero _
    | succ step previous => rw [elapsed_succ, previous, next]
  have times_mono : Monotone times := monotone_nat_of_le_succ fun step => by
    rw [next]
    exact le_add_of_nonneg_right (rates_pos step).le
  refine ⟨rates, fun step => ⟨rates_pos step, by rw [same]; exact min_le_right _ _⟩,
    fun first second later => min_le_min_left _ (antitone (times_mono later)), ?_,
      fun step allowed => min_eq_left (by rwa [same] at allowed)⟩
  rw [funext same]
  refine tendsto_atTop_atTop_of_monotone times_mono fun bound => ?_
  by_contra short
  push Not at short
  have stride_pos : 0 < min top (ceiling bound) := lt_min top_pos (positive _)
  have far (step : ℕ) : step * min top (ceiling bound) ≤ times step := by
    induction step with
    | zero => simp [times_eq, ceilingTime]
    | succ step previous =>
      rw [next]
      push_cast
      have : min top (ceiling bound) ≤ rates step := min_le_min_left _ (antitone (short step).le)
      linarith
  obtain ⟨many, enough⟩ := exists_nat_ge (bound / min top (ceiling bound))
  rw [div_le_iff₀ stride_pos] at enough
  exact (short many).not_ge (enough.trans (far many))

/-! The witnesses: two weights of which the first is decayed, and the loss `x₀²`. -/

private theorem exists_ceiling_first : ∃ ceiling,
    CeilingFor (fun point : EuclideanSpace ℝ (Fin 2) => point 0 ^ 2)
      (fun coordinate => coordinate = 0) 1 1 ceiling :=
  exists_ceiling ((PiLp.proj (𝕜 := ℝ) 2 (fun _ : Fin 2 => ℝ) 0).contDiff.pow 2)
    (fun _ => sq_nonneg _) one_pos (fun point coordinate decays => by simp_all) 1 1

example : ∃ rates : ℕ → ℝ, Tendsto (elapsed rates) atTop atTop ∧
    Antitone fun step => ratedRun (fun point : EuclideanSpace ℝ (Fin 2) => point 0 ^ 2) rates
      (fun _ _ => 1) (WithLp.toLp 2 1) step 0 ^ 2 := by
  obtain ⟨ceiling, below⟩ := exists_ceiling_first
  obtain ⟨rates, rates_mem, -, endless, -⟩ :=
    exists_rates_below (below.min one_pos).positive (below.min one_pos).antitone one_pos
  exact ⟨rates, endless, (below.min one_pos).antitone_loss (fun _ => sq_nonneg _) rates_mem
    (fun _ _ => ⟨zero_le_one, le_rfl⟩) (by simp) (by simp)⟩

end Transformer.CapriMilli.Wide
