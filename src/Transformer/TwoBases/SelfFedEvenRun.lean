module

public import Transformer.Landscape.GlobalFlow.Existence
public import Transformer.TwoBases.SelfFedEven
public import Transformer.TwoBases.TakeoverLaw
public import Mathlib.Analysis.Calculus.Deriv.Prod

/-!
# A run of the clock and the table under cross-entropy, from every start

Source: `experiments/capri_milli_mixed/README.md`, § *What makes the clock grow by its share*, on
the model of `SelfFedEven.lean`. The seen pairs have right labels and ask by the cross-entropy over
`rivals + 1` candidates, `seenLoss`, for the margin that the clock and their own entry give.

* `exists_isBlurred`: from every clock and table above 0 the flow of this model exists for all
  times, and both stay above 0. So the hypotheses of `SelfFedEven.lean` hold for cross-entropy at
  all gains, blurs and numbers of pairs.
* `exists_even_run`: on such a run the even law holds at all times.
-/

@[expose] public section

namespace Transformer.TwoBases

open Finset Set

variable {Pair : Type*} [Fintype Pair] {rivals clockGain tableGain clockBlur tableBlur : ℝ}

/-- The pull of each seen pair, its share of the mean cross-entropy, at a clock and a table. -/
noncomputable def pairPull (rivals clockGain tableGain : ℝ) (state : ℝ × (Pair → ℝ)) (pair : Pair) :
    ℝ :=
  seenPull rivals (clockGain * state.1 ^ 2 + tableGain * state.2 pair ^ 2) / Fintype.card Pair

/-- The field of the flow. -/
noncomputable def blurredField (rivals clockGain tableGain clockBlur tableBlur : ℝ)
    (state : ℝ × (Pair → ℝ)) : ℝ × (Pair → ℝ) :=
  ((2 * clockGain * ∑ pair, pairPull rivals clockGain tableGain state pair - clockBlur) * state.1,
    fun pair => (2 * tableGain * pairPull rivals clockGain tableGain state pair - tableBlur) *
      state.2 pair)

lemma contDiff_pairPull (hrivals : 0 ≤ rivals) (pair : Pair) :
    ContDiff ℝ 1 fun state => pairPull rivals clockGain tableGain state pair := by
  have hentry : ContDiff ℝ 1 fun state : ℝ × (Pair → ℝ) => state.2 pair := by
    fun_prop
  exact ((contDiff_seenPull hrivals).comp ((contDiff_const.mul (contDiff_fst.pow 2)).add
    (contDiff_const.mul (hentry.pow 2)))).div_const _

lemma contDiff_blurredField (hrivals : 0 ≤ rivals) : ContDiff ℝ 1
    (blurredField (Pair := Pair) rivals clockGain tableGain clockBlur tableBlur) := by
  refine ContDiff.prodMk ?_ (contDiff_pi.mpr fun pair => ?_)
  · exact ((contDiff_const.mul (ContDiff.sum fun pair _ => contDiff_pairPull hrivals pair)).sub
      contDiff_const).mul contDiff_fst
  · exact ((contDiff_const.mul (contDiff_pairPull hrivals pair)).sub contDiff_const).mul
      (by fun_prop)

lemma abs_pairPull_le (hrivals : 0 ≤ rivals) (state : ℝ × (Pair → ℝ)) (pair : Pair) :
    |pairPull rivals clockGain tableGain state pair| ≤ 1 := by
  have hcard : (1 : ℝ) ≤ Fintype.card Pair := by
    exact_mod_cast Fintype.card_pos_iff.mpr ⟨pair⟩
  rw [pairPull, abs_of_nonneg (div_nonneg (seenPull_nonneg hrivals _) (by positivity))]
  exact (div_le_one (by positivity)).mpr ((seenPull_le_one hrivals _).trans hcard)

/-- A rate of a part is bounded. -/
private lemma abs_rate_le {gain blur total bound : ℝ} (htotal : |total| ≤ bound) :
    |2 * gain * total - blur| ≤ 2 * |gain| * bound + |blur| := by
  refine (abs_sub _ _).trans (add_le_add_left ?_ _)
  rw [abs_mul, abs_mul, abs_two]
  gcongr

lemma norm_blurredField_le (hrivals : 0 ≤ rivals) (state : ℝ × (Pair → ℝ)) :
    ‖blurredField rivals clockGain tableGain clockBlur tableBlur state‖ ≤
      ((2 * |clockGain| * Fintype.card Pair + |clockBlur|) + (2 * |tableGain| * 1 + |tableBlur|)) *
        ‖state‖ := by
  have hsum : |∑ pair, pairPull rivals clockGain tableGain state pair| ≤ Fintype.card Pair := by
    refine (abs_sum_le_sum_abs _ _).trans
      ((sum_le_sum fun pair _ => abs_pairPull_le hrivals state pair).trans_eq ?_)
    simp
  refine norm_prod_le_iff.mpr ⟨?_, (pi_norm_le_iff_of_nonneg (by positivity)).mpr fun pair => ?_⟩
  · rw [blurredField, Real.norm_eq_abs, abs_mul]
    exact mul_le_mul ((abs_rate_le hsum).trans (le_add_of_nonneg_right (by positivity)))
      (norm_fst_le state) (abs_nonneg _) (by positivity)
  · rw [blurredField, Real.norm_eq_abs, abs_mul]
    exact mul_le_mul ((abs_rate_le (abs_pairPull_le hrivals state pair)).trans
      (le_add_of_nonneg_left (by positivity)))
        ((norm_le_pi_norm state.2 pair).trans (norm_snd_le state)) (abs_nonneg _) (by positivity)

/-- **From every start there is a run** under the cross-entropy of the seen pairs, for all times, on
which the clock and the entries stay above 0. -/
theorem exists_isBlurred (hrivals : 0 ≤ rivals) (clockGain tableGain clockBlur tableBlur : ℝ)
    {clockStart : ℝ} {tableStart : Pair → ℝ} (hclock : 0 < clockStart)
    (htable : ∀ pair, 0 < tableStart pair) : ∃ (clock : ℝ → ℝ) (table : Pair → ℝ → ℝ),
      clock 0 = clockStart ∧ (∀ pair, table pair 0 = tableStart pair) ∧
      (∀ t, 0 ≤ t → 0 < clock t) ∧ (∀ pair t, 0 ≤ t → 0 < table pair t) ∧
      IsBlurred (fun pair t => seenPull rivals (clockGain * clock t ^ 2 + tableGain *
        table pair t ^ 2) / Fintype.card Pair) clockGain tableGain clockBlur tableBlur
          (fun _ => 1) clock table := by
  obtain ⟨state, hstart, hstate⟩ := Landscape.GlobalFlow.exists_global
    (contDiff_blurredField (Pair := Pair) (clockGain := clockGain) (tableGain := tableGain)
      (clockBlur := clockBlur) (tableBlur := tableBlur) hrivals).locallyLipschitz (by positivity)
    (norm_blurredField_le hrivals) (clockStart, tableStart)
  have hcontinuous : Continuous state :=
    continuous_iff_continuousAt.mpr fun t => (hstate t).continuousAt
  have hpull : ∀ pair, Continuous fun t => pairPull rivals clockGain tableGain (state t) pair :=
    fun pair => (contDiff_pairPull hrivals pair).continuous.comp hcontinuous
  have hfirst : ∀ t, HasDerivAt (fun t => (state t).1) ((2 * clockGain *
      ∑ pair, pairPull rivals clockGain tableGain (state t) pair - clockBlur) * (state t).1) t :=
    fun t => (hstate t).fst
  have hsecond : ∀ pair t, HasDerivAt (fun t => (state t).2 pair) ((2 * tableGain *
      pairPull rivals clockGain tableGain (state t) pair - tableBlur) * (state t).2 pair) t :=
    fun pair t => (hasDerivAt_pi.mp (hstate t).snd) pair
  refine ⟨fun t => (state t).1, fun pair t => (state t).2 pair, by simp [hstart],
    fun pair => by simp [hstart], fun t ht => ?_, fun pair t ht => ?_,
    fun t _ => by simpa [pairPull] using hfirst t,
    fun pair t _ => by simpa [pairPull] using hsecond pair t⟩
  · have hrate : Continuous fun t => 2 * clockGain *
        ∑ pair, pairPull rivals clockGain tableGain (state t) pair - clockBlur := by fun_prop
    change 0 < (state t).1
    rw [eq_mul_exp_integral hrate.continuousOn (fun t _ => hfirst t) ht, hstart]
    exact mul_pos hclock (Real.exp_pos _)
  · change 0 < (state t).2 pair
    rw [eq_mul_exp_integral (((continuous_const.mul (hpull pair)).sub
      continuous_const).continuousOn) (fun t _ => hsecond pair t) ht, hstart]
    exact mul_pos (htable pair) (Real.exp_pos _)

/-- **On every such run the even law holds**: under cross-entropy too the logs of the clock and of
the entries are tied by a line in the time, at every size of the clock. -/
theorem exists_even_run (hrivals : 0 ≤ rivals) (clockGain tableGain clockBlur tableBlur : ℝ)
    {clockStart : ℝ} {tableStart : Pair → ℝ} (hclock : 0 < clockStart)
    (htable : ∀ pair, 0 < tableStart pair) : ∃ (clock : ℝ → ℝ) (table : Pair → ℝ → ℝ),
      clock 0 = clockStart ∧ (∀ pair, table pair 0 = tableStart pair) ∧
      IsBlurred (fun pair t => seenPull rivals (clockGain * clock t ^ 2 + tableGain *
        table pair t ^ 2) / Fintype.card Pair) clockGain tableGain clockBlur tableBlur
          (fun _ => 1) clock table ∧
      ∀ t, 0 ≤ t → tableGain * (Real.log (clock t) - Real.log clockStart) -
          clockGain * ∑ pair, (Real.log (table pair t) - Real.log (tableStart pair)) =
        (clockGain * Fintype.card Pair * tableBlur - tableGain * clockBlur) * t := by
  obtain ⟨clock, table, hclock0, htable0, hclockPos, htablePos, hrun⟩ :=
    exists_isBlurred hrivals clockGain tableGain clockBlur tableBlur hclock htable
  refine ⟨clock, table, hclock0, htable0, hrun, fun t ht => ?_⟩
  simpa [hclock0, htable0] using
    hrun.even_law hclockPos htablePos (fun t _ => hasDerivAt_id t) le_rfl ht

/-- Two pairs of Capri's 97 candidates, and a clock whose step takes eight times as much as the
table's. -/
example := exists_even_run (Pair := Fin 2) (rivals := 96) (by norm_num) 3 1 8 1
  (clockStart := 1 / 10) (tableStart := ![1, 2]) (by norm_num) (by
    intro pair
    fin_cases pair <;> norm_num)

/-- The clock and an entry go down the mean cross-entropy of two pairs. -/
example := hasDerivAt_seenMean_clock (Pair := Fin 2) (hasDerivAt_seenLoss (rivals := 96)
  (by norm_num)) 3 1 (1 / 10) ![1, 2]

example := hasDerivAt_seenMean_table (Pair := Fin 2) (hasDerivAt_seenLoss (rivals := 96)
  (by norm_num)) 3 1 (1 / 10) ![1, 2] 0

/-- Under a pull that stays the same the clock `e^{3t}` and the entry `e^{−t}` grow and fall by the
same in both legs. -/
example : ∑ _pair : Fin 1, (Real.log (Real.exp (-1)) - Real.log (Real.exp (-0))) ≤
    ∑ _pair : Fin 1, (Real.log (Real.exp (-2)) - Real.log (Real.exp (-1))) :=
  IsBlurred.no_speed_up (Pair := Fin 1) (pull := fun _ _ => 1) (clockGain := 2) (tableGain := 1)
    (clockBlur := 1) (tableBlur := 3) (pace := fun _ => 1) (clock := fun t => Real.exp (3 * t))
    (table := fun _ t => Real.exp (-t)) (elapsed := id) (first := 0) (last := 1) (again := 1)
    (finish := 2)
    ⟨fun t _ => ((hasDerivAt_const_mul (3 : ℝ)).exp).congr_deriv (by norm_num [mul_comm]),
      fun _ t _ => ((hasDerivAt_neg t).exp).congr_deriv (by norm_num)⟩
    (fun _ _ => Real.exp_pos _) (fun _ _ _ => Real.exp_pos _) (fun t _ => hasDerivAt_id t)
    two_pos zero_le_one le_rfl zero_le_one zero_le_one one_le_two (by norm_num) (by norm_num)

end Transformer.TwoBases
