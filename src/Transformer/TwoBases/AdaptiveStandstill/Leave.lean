module

public import Transformer.TwoBases.AdaptiveStandstill.Climb

/-!
# The most time to leave, on the mean

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. A place whose
square grows by at least `excess` of itself an update, and that is kicked by noise, leaves from
every start, `0` included.

* `IsNoisyGrowth.sum_stays_le`: the probabilities to have stayed up to an update add up to at most
  `8 / 7 * (log ((seed + reach ^ 2) / (seed + near ^ 2)) + 9) / excess`. This sum is the mean number
  of updates before the run leaves.
* `IsNoisyGrowth.stays_le_of_sum`: so the probability to have stayed for `time` updates is at most
  that number over `time + 1`.
* `ae_leaves`: and almost every run leaves.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

variable {Ω : Type*} {space : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
  {past : Filtration ℕ space} {bound flatness finish largest excess : ℝ}
  {noise growth kick place : ℕ → Ω → ℝ}

omit [IsProbabilityMeasure μ] in
/-- The runs that stay get fewer. -/
lemma stays_antitone (place : ℕ → Ω → ℝ) (finish : ℝ) : Antitone (stays place finish) :=
  antitone_nat_of_succ_le (stays_succ_subset place finish)

/-- If the probabilities to have stayed add up to at most `most`, that for `time` updates is at most
`most / (time + 1)`. -/
lemma stays_le_of_sum {most : ℝ}
    (sum_le : ∀ count, ∑ time ∈ Finset.range count, μ.real (stays place finish time) ≤ most)
    (time : ℕ) : μ.real (stays place finish time) ≤ most / (time + 1) := by
  rw [le_div_iff₀ (by positivity), mul_comm]
  refine le_trans ?_ (sum_le (time + 1))
  have least := Finset.card_nsmul_le_sum (Finset.range (time + 1))
    (fun earlier => μ.real (stays place finish earlier)) (μ.real (stays place finish time))
    fun earlier member => measureReal_mono
      (stays_antitone place finish (Nat.lt_succ_iff.1 (Finset.mem_range.1 member)))
  simpa using least

/-- **Then almost every run leaves.** -/
theorem ae_leaves {most : ℝ}
    (sum_le : ∀ count, ∑ time ∈ Finset.range count, μ.real (stays place finish time) ≤ most) :
    ∀ᵐ ω ∂μ, ∃ time, finish ≤ |place time ω| := by
  have never : μ.real {ω | ¬∃ time, finish ≤ |place time ω|} ≤ 0 := by
    have shrinks : Filter.Tendsto (fun time : ℕ => most / ((time : ℝ) + 1)) Filter.atTop (nhds 0) :=
      by simpa [Function.comp_def] using ((tendsto_const_div_atTop_nhds_zero_nat most).comp
        (Filter.tendsto_add_atTop_nat 1))
    refine ge_of_tendsto' shrinks fun time => ?_
    have subset : {ω | ¬∃ time, finish ≤ |place time ω|} ⊆ stays place finish time :=
      fun ω member earlier _ => lt_of_not_ge fun large => member ⟨earlier, large⟩
    exact (measureReal_mono subset).trans (stays_le_of_sum sum_le time)
  exact (measureReal_eq_zero_iff).1 (le_antisymm never measureReal_nonneg)

namespace IsNoisyGrowth

variable (run : IsNoisyGrowth μ past bound noise growth kick place)

include run

/-- **The run leaves, and on the mean after at most this number of updates.** Let the square of the
place grow by at least `excess` of itself an update and by at most a two-hundredth. Let the square of
the kick be between a half and all of `largest ^ 2`, and `excess * flatness` at most `1 / 200`. Then
the probabilities to have stayed below `finish` add up, over any number of updates, to at most
`8 / 7 * (log ((seed + reach ^ 2) / (seed + near ^ 2)) + 9) / excess`. Here `seed` is
`5 * largest ^ 2 / excess`, the start is between `near` and `finish`, and `reach` is as far as one
update gets from below `finish`. -/
theorem sum_stays_le {near reach : ℝ} (excess_pos : 0 < excess) (largest_pos : 0 < largest)
    (flat : HasFlatness μ past flatness noise)
    (flatness_nonneg : 0 ≤ flatness) (calm : excess * flatness ≤ 1 / 200) (near_nonneg : 0 ≤ near)
    (near_le : ∀ ω, near ≤ |place 0 ω|) (start_lt : ∀ ω, |place 0 ω| < finish)
    (reach_ge : 201 / 200 * finish + largest * bound ≤ reach)
    (excess_le : ∀ time, ∀ ω ∈ stays place finish time, excess ≤ growth time ω ^ 2 - 1)
    (growth_le : ∀ time, ∀ ω ∈ stays place finish time, growth time ω ^ 2 - 1 ≤ 1 / 200)
    (kick_le : ∀ time, ∀ ω ∈ stays place finish time, kick time ω ^ 2 ≤ largest ^ 2)
    (le_kick : ∀ time, ∀ ω ∈ stays place finish time, largest ^ 2 ≤ 2 * kick time ω ^ 2)
    (count : ℕ) :
    ∑ time ∈ Finset.range count, μ.real (stays place finish time) ≤
      8 / 7 * (Real.log ((5 * largest ^ 2 / excess + reach ^ 2) /
        (5 * largest ^ 2 / excess + near ^ 2)) + 9) / excess := by
  have seed_pos : 0 < 5 * largest ^ 2 / excess := by positivity
  set seed := 5 * largest ^ 2 / excess with seed_eq
  set top := Real.log (seed + reach ^ 2) with top_eq
  have bound_ge := run.fresh.one_le_bound
  have finish_pos : 0 < finish := by
    obtain ⟨ω⟩ := nonempty_of_isProbabilityMeasure μ
    exact (abs_nonneg _).trans_lt (start_lt ω)
  have below_top : ∀ {value : ℝ}, |value| ≤ reach → potential seed value ≤ top :=
      fun {value} small => by
    rw [potential, top_eq]
    have squares := pow_le_pow_left₀ (abs_nonneg _) small 2
    rw [sq_abs] at squares
    have logarithm := Real.log_le_log (by positivity) (add_le_add_right squares seed)
    have share : 0 ≤ seed / (seed + value ^ 2) := by positivity
    linarith
  have whole : stays place finish 0 = Set.univ := Set.eq_univ_of_forall fun ω earlier before => by
    rw [Nat.le_zero.1 before]
    exact start_lt ω
  have rise := fun time => run.rise_of_stays (time := time) excess_pos largest_pos flat
    flatness_nonneg calm (excess_le time) (growth_le time) (kick_le time) (le_kick time)
  rw [← seed_eq] at rise
  have climbed : ∀ count, Real.log (seed + near ^ 2) - 9 + 7 / 8 * excess *
      ∑ time ∈ Finset.range count, μ.real (stays place finish time) ≤
        ∫ ω in stays place finish count, potential seed (place count ω) ∂μ +
          top * μ.real (stays place finish count)ᶜ := fun count => by
    induction count with
    | zero =>
      obtain ⟨integrable, -, -⟩ := rise 0
      rw [whole] at integrable ⊢
      rw [setIntegral_univ, Set.compl_univ, measureReal_empty, Finset.range_zero, Finset.sum_empty,
        mul_zero, mul_zero, add_zero, add_zero]
      refine le_of_eq_of_le ?_ (integral_mono (μ := μ)
        (integrable_const (Real.log (seed + near ^ 2) - 9)) (integrableOn_univ.1 integrable)
        fun ω => ?_)
      · simp
      · have squares := pow_le_pow_left₀ near_nonneg (near_le ω) 2
        rw [sq_abs] at squares
        have logarithm := Real.log_le_log (by positivity) (add_le_add_right squares seed)
        have share : seed / (seed + place 0 ω ^ 2) ≤ 1 :=
          (div_le_one (by positivity)).2 (by linarith [sq_nonneg (place 0 ω)])
        dsimp only [potential]
        linarith
    | succ count previous =>
      obtain ⟨-, integrable, higher⟩ := rise count
      have leave := leave_step (stays_succ_subset place finish count)
        (run.stays_measurable finish count) (run.stays_measurable finish (count + 1))
        integrable.neg (level := -top) fun ω member => by
          refine neg_le_neg (below_top ?_)
          have growth_abs : |growth count ω| ≤ 201 / 200 := abs_le_of_sq_le_sq
            (by linarith [growth_le count ω member.1]) (by norm_num)
          rw [run.step]
          refine ((abs_add_le _ _).trans ?_).trans reach_ge
          rw [abs_mul, abs_mul]
          exact add_le_add (mul_le_mul growth_abs (abs_lt_of_mem_stays member.1).le (abs_nonneg _)
            (by norm_num)) (mul_le_mul (abs_le_of_sq_le_sq (kick_le count ω member.1) largest_pos.le)
              (run.fresh.abs_le count ω) (abs_nonneg _) largest_pos.le)
      simp only [Pi.neg_apply, integral_neg] at leave
      rw [Finset.sum_range_succ, mul_add]
      linarith
  have last : ∫ ω in stays place finish count, potential seed (place count ω) ∂μ +
      top * μ.real (stays place finish count)ᶜ ≤ top := by
    have near_reach : finish ≤ reach := by nlinarith
    have mean : ∫ ω in stays place finish count, potential seed (place count ω) ∂μ ≤
        ∫ _ in stays place finish count, top ∂μ :=
      setIntegral_mono_on (rise count).1 (integrable_const _) (run.stays_measurable finish count)
        fun ω member => below_top ((abs_lt_of_mem_stays member).le.trans near_reach)
    rw [setIntegral_const, smul_eq_mul] at mean
    rw [probReal_compl_eq_one_sub (run.stays_measurable finish count)]
    linarith
  have total := (climbed count).trans last
  rw [le_div_iff₀ excess_pos, Real.log_div (by positivity) (by positivity)]
  linarith

end IsNoisyGrowth

end Transformer.TwoBases.AdaptiveStandstill
