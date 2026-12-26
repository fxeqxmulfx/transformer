module

public import Transformer.TwoBases.TableAtRest.DescentExists
public import Transformer.TwoBases.TableAtRest.RaceDecay

/-!
# The race under the cross-entropy

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3, on the model of
`Race.lean` with the cross-entropy of 97 candidates whose wrong ones all have one score
(`leadLoss`).

* `exists_race`: from every start there is a race.
* `IsRace.leadShare_monotoneOn`: the share of a block that is ahead never falls while the loss falls
  with the lead, as this one does.

Whether anything stands at the end is `RaceDies.lean`.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Set Filter Topology
open scoped RealInnerProductSpace

lemma contDiff_leadLoss : ContDiff ℝ 2 leadLoss := by
  unfold leadLoss
  exact ContDiff.log (by fun_prop) fun lead => by positivity

lemma leadLoss_nonneg (lead : ℝ) : 0 ≤ leadLoss lead := Real.log_nonneg (by
  have := Real.exp_pos (-lead)
  linarith)

/-- **From every start there is a race** under the cross-entropy, for any gains and any positive
decay. -/
theorem exists_race (clockGain tableGain : ℝ) {decay : ℝ} (decays : 0 < decay) (first second : ℝ) :
    ∃ clock table : ℝ → ℝ, clock 0 = first ∧ table 0 = second ∧
      IsRace (fun t => leadPull (commonLead clockGain tableGain (clock t) (table t))) clockGain
        tableGain decay clock table := by
  set function : EuclideanSpace ℝ (Fin 2) → ℝ := fun lengths =>
    sharedObjective leadLoss clockGain tableGain decay (lengths 0) (lengths 1) with function_def
  have entry : ∀ role : Fin 2, ContDiff ℝ 2 fun lengths : EuclideanSpace ℝ (Fin 2) => lengths role :=
    fun role => (EuclideanSpace.proj (𝕜 := ℝ) role : EuclideanSpace ℝ (Fin 2) →L[ℝ] ℝ).contDiff
  have smooth : ContDiff ℝ 2 function :=
    (contDiff_leadLoss.comp ((contDiff_const.mul ((entry 0).pow 3)).add
      (contDiff_const.mul ((entry 1).pow 3)))).add
        (contDiff_const.mul (((entry 0).pow 2).add ((entry 1).pow 2)))
  obtain ⟨flow, start, moves⟩ := exists_gradient_flow smooth (start := !₂[first, second])
    (radius := √(2 * function !₂[first, second] / decay)) fun place low => by
      refine Real.le_sqrt_of_sq_le ?_
      rw [EuclideanSpace.norm_sq_eq, Fin.sum_univ_two, le_div_iff₀ decays]
      simp only [Real.norm_eq_abs, sq_abs]
      have nonneg := leadLoss_nonneg (clockGain * place 0 ^ 3 + tableGain * place 1 ^ 3)
      simp only [function_def, sharedObjective] at low ⊢
      linarith
  -- Each length moves against its own derivative.
  have part : ∀ (role : Fin 2) (slope : ℝ) (t : ℝ), 0 ≤ t →
      HasDerivAt (fun step : ℝ => function (flow t + step • EuclideanSpace.single role 1)) slope 0 →
        HasDerivAt (fun t => flow t role) (-slope) t := fun role slope t after along => by
    have line : HasDerivAt (fun step : ℝ => flow t + step • EuclideanSpace.single role (1 : ℝ))
        (EuclideanSpace.single role 1) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (EuclideanSpace.single role (1 : ℝ))).const_add
        (flow t)
    have same := (hasDerivAt_along smooth line).unique along
    rw [zero_smul, add_zero] at same
    have own := (EuclideanSpace.proj (𝕜 := ℝ) role :
      EuclideanSpace ℝ (Fin 2) →L[ℝ] ℝ).hasFDerivAt.comp_hasDerivAt t (moves t after).1
    refine (by simpa [Function.comp_def] using own : HasDerivAt _ _ t).congr_deriv ?_
    rw [← same, EuclideanSpace.inner_single_right]
    simp
  have slope := fun t => hasDerivAt_sharedObjective hasDerivAt_leadLoss clockGain tableGain decay
    (flow t 0) (flow t 1)
  refine ⟨fun t => flow t 0, fun t => flow t 1, by simp [start], by simp [start],
    fun t after => ?_, fun t after => ?_⟩
  · refine (part 0 _ t after ?_).congr_deriv (neg_neg _)
    have inner : HasDerivAt (fun step : ℝ => flow t 0 + step) 1 0 := by
      simpa using (hasDerivAt_id (0 : ℝ)).const_add (flow t 0)
    have h := HasDerivAt.comp (0 : ℝ) (by simpa using (slope t).1) inner
    simpa [Function.comp_def, function_def, commonLead] using h
  · refine (part 1 _ t after ?_).congr_deriv (neg_neg _)
    have inner : HasDerivAt (fun step : ℝ => flow t 1 + step) 1 0 := by
      simpa using (hasDerivAt_id (0 : ℝ)).const_add (flow t 1)
    have h := HasDerivAt.comp (0 : ℝ) (by simpa using (slope t).2) inner
    simpa [Function.comp_def, function_def, commonLead] using h

namespace IsRace

variable {pull : ℝ → ℝ} {clockGain tableGain decay : ℝ} {clock table : ℝ → ℝ}

/-- **A clock that is ahead gains share as long as the loss does not rise with the lead.** With a loss
that falls at every lead, as the cross-entropy does, it never loses any. For a clock that is behind
exchange the names (`IsRace.swap`): then the table never loses any. -/
theorem leadShare_monotoneOn (race : IsRace pull clockGain tableGain decay clock table)
    (continuous : ContinuousOn pull (Ici 0)) (clock_gain : 0 < clockGain)
    (table_gain : 0 < tableGain) (clock_start : 0 < clock 0) (table_start : 0 < table 0)
    (ahead : tableGain * table 0 < clockGain * clock 0) (falls : ∀ t, 0 ≤ t → 0 ≤ pull t) :
    MonotoneOn (fun t => leadShare clockGain tableGain (clock t) (table t)) (Ici 0) := by
  have clock_lead : ∀ t, 0 ≤ t → 0 < clockGain * clock t ^ 3 := fun t after =>
    mul_pos clock_gain (pow_pos (race.clock_pos continuous clock_start after) 3)
  have table_lead : ∀ t, 0 ≤ t → 0 < tableGain * table t ^ 3 := fun t after =>
    mul_pos table_gain (pow_pos (race.table_pos continuous table_start after) 3)
  have moves := fun t (after : 0 ≤ t) => race.hasDerivAt_log_ratio clock_gain table_gain after
    (race.clock_pos continuous clock_start after) (race.table_pos continuous table_start after)
  have logs : MonotoneOn (fun t => Real.log (clockGain * clock t ^ 3) -
      Real.log (tableGain * table t ^ 3)) (Ici 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici 0)
      (fun t after => (moves t after).continuousAt.continuousWithinAt)
      (fun t inside => (moves t (interior_subset inside)).differentiableAt.differentiableWithinAt)
      fun t inside => ?_
    have after : 0 ≤ t := interior_subset inside
    rw [(moves t after).deriv]
    exact mul_nonneg (mul_nonneg (by norm_num) (falls t after)) (sub_nonneg.mpr
      ((race.ahead_iff continuous clock_gain table_gain clock_start table_start after).mpr ahead).le)
  intro first after second later le
  have h := logs after later le
  simp only at h
  rw [← Real.log_div (clock_lead _ after).ne' (table_lead _ after).ne',
    ← Real.log_div (clock_lead _ later).ne' (table_lead _ later).ne',
    Real.log_le_log_iff (div_pos (clock_lead _ after) (table_lead _ after))
      (div_pos (clock_lead _ later) (table_lead _ later)),
    div_le_div_iff₀ (table_lead _ after) (table_lead _ later)] at h
  simp only [leadShare]
  rw [div_le_div_iff₀ (add_pos (clock_lead _ after) (table_lead _ after))
    (add_pos (clock_lead _ later) (table_lead _ later))]
  linarith

end IsRace

/-- A race that a clock wins, under the cross-entropy: the lead `1` costs the clock the weight decay
`1` and the table `2`, and the decay is `1`. The lengths start at `1.6` and `0.01`. -/
lemma low_start : 2 ^ (-(3 / 2) : ℝ) * (1 / 100) < (1 : ℝ) ^ (-(3 / 2) : ℝ) * (8 / 5) ∧
    sharedObjective leadLoss (1 ^ (-(3 / 2) : ℝ)) (2 ^ (-(3 / 2) : ℝ)) 1 (8 / 5) (1 / 100) <
      leadLoss 0 := by
  have gain : (2 : ℝ) ^ (-(3 / 2) : ℝ) ≤ 1 :=
    Real.rpow_le_one_of_one_le_of_nonpos one_le_two (by norm_num)
  have positive : (0 : ℝ) < 2 ^ (-(3 / 2) : ℝ) := Real.rpow_pos_of_pos two_pos _
  have more : leadLoss (1 ^ (-(3 / 2) : ℝ) * (8 / 5) ^ 3 + 2 ^ (-(3 / 2) : ℝ) * (1 / 100) ^ 3) ≤
      leadLoss (512 / 125) := antitone_leadLoss (by
    rw [Real.one_rpow]
    norm_num
    positivity)
  have low := leadLoss_low
  refine ⟨by rw [Real.one_rpow]; linarith, ?_⟩
  rw [sharedObjective, leadLoss_zero]
  linarith

/-- The clock takes over, and its share never falls on the way. -/
example : ∃ clock table : ℝ → ℝ, clock 0 = 8 / 5 ∧ table 0 = 1 / 100 ∧ Tendsto table atTop (𝓝 0) ∧
    MonotoneOn (fun t => leadShare (1 ^ (-(3 / 2) : ℝ)) (2 ^ (-(3 / 2) : ℝ)) (clock t) (table t))
      (Ici 0) := by
  obtain ⟨clock, table, clock_start, table_start, race⟩ := exists_race (1 ^ (-(3 / 2) : ℝ))
    (2 ^ (-(3 / 2) : ℝ)) one_pos (8 / 5) (1 / 100)
  have positive : (0 : ℝ) < 2 ^ (-(3 / 2) : ℝ) := Real.rpow_pos_of_pos two_pos _
  obtain ⟨ahead, low⟩ := low_start
  rw [← clock_start, ← table_start] at ahead low
  have continuous : ContinuousOn (fun t => leadPull (commonLead (1 ^ (-(3 / 2) : ℝ))
      (2 ^ (-(3 / 2) : ℝ)) (clock t) (table t))) (Ici 0) :=
    continuous_leadPull.comp_continuousOn ((continuousOn_const.mul (ContinuousOn.pow
      (fun s hs => (race.clock s hs).continuousAt.continuousWithinAt) 3)).add
        (continuousOn_const.mul (ContinuousOn.pow
          (fun s hs => (race.table s hs).continuousAt.continuousWithinAt) 3)))
  exact ⟨clock, table, clock_start, table_start, (race.clock_takes_over hasDerivAt_leadLoss
    continuous_leadPull (by norm_num) positive one_pos (by rw [table_start]; norm_num) ahead low).1,
    race.leadShare_monotoneOn continuous (by norm_num) positive (by rw [clock_start]; norm_num)
      (by rw [table_start]; norm_num) ahead fun t _ => (leadPull_pos _).le⟩

/-- With the names exchanged it is a race in which the table stays and the clock dies. -/
example : ∃ clock table : ℝ → ℝ, clock 0 = 1 / 100 ∧ table 0 = 8 / 5 ∧
    Tendsto clock atTop (𝓝 0) := by
  obtain ⟨clock, table, clock_start, table_start, race⟩ := exists_race (2 ^ (-(3 / 2) : ℝ))
    (1 ^ (-(3 / 2) : ℝ)) one_pos (1 / 100) (8 / 5)
  obtain ⟨behind, low⟩ := low_start
  refine ⟨clock, table, clock_start, table_start, (race.table_stays hasDerivAt_leadLoss
    continuous_leadPull (Real.rpow_pos_of_pos two_pos _) (by norm_num) one_pos
    (by rw [clock_start]; norm_num) (by rwa [clock_start, table_start]) ?_).1⟩
  rw [clock_start, table_start]
  simpa only [sharedObjective, add_comm] using low

end Transformer.TwoBases.TableAtRest
