module

public import Mathlib.Analysis.SpecificLimits.Basic
public import Transformer.TwoBases.AdaptiveStandstill.Defs

/-!
# Below the threshold a place does not die out

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. Where every
update shrinks the place by a factor below `1`, the noise still kicks it.

* `IsNoisyGrowth.mean_sq_eq`, `IsNoisyGrowth.tendsto_mean_sq`: with one factor and one kick the mean
  square of the place goes to `kick ^ 2 / (1 - growth ^ 2)`, whatever the start is. So the place
  rests at the size that the noise keeps up.
* `IsNoisyGrowth.mean_sq_le`: with a factor and a kick that change from update to update, the mean
  square over the runs that stay is never above that of the start or this number for the largest factor
  and the largest kick.

`restSquare` is that number times the square of the tail of the noise. `Never` measures with it how
seldom the place is carried far. Near the threshold, where the factor is hardly below `1`, it is
large.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

/-- The mean square that kicks of at most `largest` keep up in a place that shrinks by `shrink`, times
the square of the tail of the noise. -/
noncomputable def restSquare (shrink largest tail : ℝ) : ℝ := (largest * tail) ^ 2 / (1 - shrink ^ 2)

lemma restSquare_pos {shrink largest tail : ℝ} (shrink_nonneg : 0 ≤ shrink) (shrink_lt : shrink < 1)
    (moves : 0 < largest * tail) : 0 < restSquare shrink largest tail :=
  div_pos (by positivity) (by nlinarith)

variable {Ω : Type*} {space : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
  {past : Filtration ℕ space} {bound start : ℝ} {noise place : ℕ → Ω → ℝ}

namespace IsNoisyGrowth

section Steady

variable {factor push : ℝ}
  (run : IsNoisyGrowth μ past bound noise (fun _ _ => factor) (fun _ _ => push) place)
  (start_le : ∀ ω, |place 0 ω| ≤ start)

include run start_le

/-- **The mean square after an update**, for one factor and one kick. -/
lemma mean_sq_succ (time : ℕ) : ∫ ω, place (time + 1) ω ^ 2 ∂μ =
    factor ^ 2 * ∫ ω, place time ω ^ 2 ∂μ + push ^ 2 := by
  -- Up to every update the place is bounded, so all runs stay below some mark.
  have bounded : ∀ time, ∃ most, ∀ ω, ∀ earlier ≤ time, |place earlier ω| < most := fun time => by
    induction time with
    | zero =>
      refine ⟨start + 1, fun ω earlier before => ?_⟩
      rw [Nat.le_zero.1 before]
      linarith [start_le ω]
    | succ time previous =>
      obtain ⟨most, small⟩ := previous
      refine ⟨max most (|factor| * most + |push| * bound + 1), fun ω earlier before => ?_⟩
      rcases Nat.le_succ_iff.1 before with old | rfl
      · exact (small ω earlier old).trans_le (le_max_left _ _)
      · refine lt_of_le_of_lt ?_ ((lt_add_one _).trans_le (le_max_right _ _))
        rw [run.step]
        refine (abs_add_le _ _).trans ?_
        rw [abs_mul, abs_mul]
        exact add_le_add (mul_le_mul_of_nonneg_left (small ω time le_rfl).le (abs_nonneg _))
          (mul_le_mul_of_nonneg_left (run.fresh.abs_le time ω) (abs_nonneg _))
  obtain ⟨most, small⟩ := bounded time
  have whole : stays place most time = Set.univ := Set.eq_univ_of_forall small
  have mean := (run.setIntegral_next_sq (finish := most) (time := time) (fun _ _ => le_rfl)
    fun _ _ => le_rfl).1
  have square : Integrable (fun ω => place time ω ^ 2) μ := Integrable.of_bound
    (((run.place_known time).mono (past.le time)).pow 2).aestronglyMeasurable (most ^ 2)
      (.of_forall fun ω => by
        rw [norm_pow]
        exact pow_le_pow_left₀ (norm_nonneg _) (small ω time le_rfl).le 2)
  rw [whole, setIntegral_univ, setIntegral_univ] at mean
  simp only [mul_pow] at mean
  rw [mean, integral_add (square.const_mul _) (integrable_const _), integral_const_mul,
    integral_const, probReal_univ, one_smul]

/-- **The mean square at every update**: what is left of the start, and what the noise keeps up. -/
theorem mean_sq_eq (steady : factor ^ 2 ≠ 1) (time : ℕ) : ∫ ω, place time ω ^ 2 ∂μ =
    push ^ 2 / (1 - factor ^ 2) +
      (factor ^ 2) ^ time * (∫ ω, place 0 ω ^ 2 ∂μ - push ^ 2 / (1 - factor ^ 2)) := by
  have nonzero : 1 - factor ^ 2 ≠ 0 := sub_ne_zero.2 steady.symm
  induction time with
  | zero => simp
  | succ time previous =>
    rw [run.mean_sq_succ start_le, previous, pow_succ]
    field_simp
    ring

/-- **A place that shrinks does not die out**: its mean square goes to that of the noise alone. -/
theorem tendsto_mean_sq (shrinks : |factor| < 1) :
    Filter.Tendsto (fun time => ∫ ω, place time ω ^ 2 ∂μ) Filter.atTop
      (nhds (push ^ 2 / (1 - factor ^ 2))) := by
  have small : factor ^ 2 < 1 := (sq_lt_one_iff_abs_lt_one factor).2 shrinks
  refine Filter.Tendsto.congr (fun time => (run.mean_sq_eq start_le small.ne time).symm) ?_
  simpa using ((tendsto_pow_atTop_nhds_zero_of_lt_one (sq_nonneg factor) small).mul_const
    (∫ ω, place 0 ω ^ 2 ∂μ - push ^ 2 / (1 - factor ^ 2))).const_add (push ^ 2 / (1 - factor ^ 2))

end Steady

/-- **With a factor and a kick that change it rests at that size at most**: if every update shrinks the
place by `shrink` at least and kicks it by at most `largest` while the run stays, the mean square over
the runs that stay is never above that of the start or `restSquare`, whichever is larger. -/
theorem mean_sq_le {growth kick : ℕ → Ω → ℝ} {finish shrink largest : ℝ}
    (run : IsNoisyGrowth μ past bound noise growth kick place) (shrink_nonneg : 0 ≤ shrink)
    (shrink_lt : shrink < 1) (start_le : ∀ ω, |place 0 ω| ≤ start)
    (growth_le : ∀ time, ∀ ω ∈ stays place finish time, |growth time ω| ≤ shrink)
    (kick_le : ∀ time, ∀ ω ∈ stays place finish time, |kick time ω| ≤ largest) (time : ℕ) :
    ∫ ω in stays place finish time, place time ω ^ 2 ∂μ ≤
      max (start ^ 2) (restSquare shrink largest 1) := by
  set most := max (start ^ 2) (restSquare shrink largest 1)
  have most_nonneg : 0 ≤ most := (sq_nonneg start).trans (le_max_left _ _)
  have small : shrink ^ 2 < 1 := pow_lt_one₀ shrink_nonneg shrink_lt two_ne_zero
  have kicked : largest ^ 2 ≤ most * (1 - shrink ^ 2) := by
    have least : largest ^ 2 / (1 - shrink ^ 2) ≤ most :=
      le_trans (by rw [restSquare, mul_one]) (le_max_right (start ^ 2) _)
    rwa [div_le_iff₀ (by linarith)] at least
  -- A square that is at most `most` everywhere has a mean of at most `most` over any event.
  have limited : ∀ {event : Set Ω} {value : ℝ}, 0 ≤ value → μ.real event * value ≤ value :=
    fun nonneg => mul_le_of_le_one_left nonneg measureReal_le_one
  induction time with
  | zero =>
    have mean : ∫ ω in stays place finish 0, place 0 ω ^ 2 ∂μ ≤
        ∫ _ in stays place finish 0, start ^ 2 ∂μ :=
      integral_mono_of_nonneg (.of_forall fun ω => sq_nonneg _) (integrable_const _)
        (.of_forall fun ω => by
          dsimp only
          rw [← sq_abs]
          exact pow_le_pow_left₀ (abs_nonneg _) (start_le ω) 2)
    rw [setIntegral_const, smul_eq_mul] at mean
    exact mean.trans ((limited (sq_nonneg _)).trans (le_max_left _ _))
  | succ time previous =>
    have wide := run.stays_measurable finish time
    obtain ⟨mean, integrable, -⟩ := run.setIntegral_next_sq (growth_le time) (kick_le time)
    have old : IntegrableOn (fun ω => place time ω ^ 2) (stays place finish time) μ :=
      integrableOn_of_abs_le (((run.place_known time).mono (past.le time)).pow 2) wide
        (most := finish ^ 2) fun ω member => by
          rw [abs_pow]
          exact pow_le_pow_left₀ (abs_nonneg _) (abs_lt_of_mem_stays member).le 2
    calc ∫ ω in stays place finish (time + 1), place (time + 1) ω ^ 2 ∂μ
        ≤ ∫ ω in stays place finish time, place (time + 1) ω ^ 2 ∂μ :=
          setIntegral_mono_set integrable (.of_forall fun ω => sq_nonneg _)
            (.of_forall (stays_succ_subset place finish time))
      _ ≤ ∫ ω in stays place finish time, (shrink ^ 2 * place time ω ^ 2 + largest ^ 2) ∂μ := by
          rw [mean]
          refine integral_mono_of_nonneg (.of_forall fun ω => by positivity)
            ((old.const_mul _).add (integrable_const _)) ((ae_restrict_iff' wide).2
              (.of_forall fun ω member => ?_))
          dsimp only
          rw [mul_pow, ← sq_abs (growth time ω), ← sq_abs (kick time ω)]
          exact add_le_add (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (abs_nonneg _)
            (growth_le time ω member) 2) (sq_nonneg _)) (pow_le_pow_left₀ (abs_nonneg _)
              (kick_le time ω member) 2)
      _ ≤ shrink ^ 2 * most + largest ^ 2 := by
          rw [integral_add (old.const_mul _) (integrable_const _), integral_const_mul,
            setIntegral_const, smul_eq_mul]
          exact add_le_add (mul_le_mul_of_nonneg_left previous (sq_nonneg _))
            (limited (sq_nonneg _))
      _ ≤ most := by linarith

end IsNoisyGrowth

end Transformer.TwoBases.AdaptiveStandstill
