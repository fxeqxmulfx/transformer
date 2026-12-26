module

public import Transformer.TwoBases.TableAtRest.RaceEnds

/-!
# The winner of the race stands

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3, on the model of
`Race.lean`. A small block of three factors dies by itself, so both the clock and the table may die.
They do not if loss plus decay is lower at the start than it is with no weights.

* `IsRace.sharedObjective_le`: along the flow the objective falls.
* `IsRace.clock_takes_over`: from a share of the lead above `leastShare` the share goes to one and
  the clock keeps a lead.
* `IsRace.table_stays`: from a share below `leastShare` the share goes to nothing, and the table
  keeps a lead.

The last two ask for a start that is better than no weights (`low`). Under the cross-entropy that is
possible only at small decays (`none_lowest`). The clock of eight waves alone is better than no
weights only below the decay `0.00234`, and the cheapest table of units that read one pair each alone
only below `0.00011` (`decays_that_hold`). At the recorded coefficient `0.01` no start satisfies `low`
for these two. Races that do satisfy it are in `RaceFlow.lean`.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Set Filter Topology

/-- The lead of the answer at a seen pair. -/
def commonLead (clockGain tableGain clock table : ℝ) : ℝ :=
  clockGain * clock ^ 3 + tableGain * table ^ 3

namespace IsRace

variable {loss pull : ℝ → ℝ} {clockGain tableGain decay : ℝ} {clock table : ℝ → ℝ}

/-- **The objective never rises along the flow.** -/
theorem sharedObjective_le (slope : ∀ lead, HasDerivAt loss (-pull lead) lead)
    (race : IsRace (fun t => pull (commonLead clockGain tableGain (clock t) (table t))) clockGain
      tableGain decay clock table) {t : ℝ} (after : 0 ≤ t) :
    sharedObjective loss clockGain tableGain decay (clock t) (table t) ≤
      sharedObjective loss clockGain tableGain decay (clock 0) (table 0) := by
  have moves : ∀ s, 0 ≤ s → HasDerivAt
      (fun s => sharedObjective loss clockGain tableGain decay (clock s) (table s))
      (-(((3 * clockGain * pull (commonLead clockGain tableGain (clock s) (table s)) * clock s -
        decay) * clock s) ^ 2 + ((3 * tableGain * pull (commonLead clockGain tableGain (clock s)
          (table s)) * table s - decay) * table s) ^ 2)) s := fun s hs => by
    have first := race.clock s hs
    have second := race.table s hs
    have lead := ((first.fun_pow 3).const_mul clockGain).add ((second.fun_pow 3).const_mul tableGain)
    have price := ((first.fun_pow 2).add (second.fun_pow 2)).const_mul (decay / 2)
    refine (((slope _).comp s lead).add price).congr_deriv ?_
    simp only [commonLead, Pi.add_apply]
    push_cast
    ring
  refine antitoneOn_of_deriv_nonpos (convex_Ici 0)
    (fun s hs => (moves s hs).continuousAt.continuousWithinAt)
    (fun s hs => (moves s (interior_subset hs)).differentiableAt.differentiableWithinAt)
    (fun s hs => ?_) self_mem_Ici after after
  rw [(moves s (interior_subset hs)).deriv]
  exact neg_nonpos.mpr (by positivity)

/-- **Not everything dies**: a start that is better than no weights keeps some lead. -/
theorem exists_floor (slope : ∀ lead, HasDerivAt loss (-pull lead) lead)
    (race : IsRace (fun t => pull (commonLead clockGain tableGain (clock t) (table t))) clockGain
      tableGain decay clock table) (decays : 0 ≤ decay)
    (positive : ∀ t, 0 ≤ t → 0 < commonLead clockGain tableGain (clock t) (table t))
    (low : sharedObjective loss clockGain tableGain decay (clock 0) (table 0) < loss 0) :
    ∃ floor > 0, ∀ t, 0 ≤ t → floor ≤ commonLead clockGain tableGain (clock t) (table t) := by
  obtain ⟨floor, floor_pos, near⟩ := Metric.eventually_nhds_iff.mp
    ((slope 0).continuousAt.eventually (lt_mem_nhds low))
  refine ⟨floor, floor_pos, fun t after => ?_⟩
  by_contra! small
  have above := near (y := commonLead clockGain tableGain (clock t) (table t)) (by
    rwa [Real.dist_eq, sub_zero, abs_of_pos (positive t after)])
  have falls := race.sharedObjective_le slope after
  have price : 0 ≤ decay / 2 * (clock t ^ 2 + table t ^ 2) := by positivity
  rw [sharedObjective, ← commonLead] at falls
  linarith

/-- **From a share above the least share the clock takes over.** The clock starts ahead, which is a
share of the lead above `leastShare` (`leastShare_lt_iff`), and loss plus decay starts below the
loss without weights. Then the table dies, the clock's share of the lead goes to one, and from some
time on the clock's lead stays above a positive number.

It is gradient flow of two numbers, each block with its shape held, and any loss of the lead with a
continuous slope. Where the clock's length settles is not said. With much decay no start has `low`
(`none_lowest`), and then the clock may die as well (`IsRace.both_die`). -/
theorem clock_takes_over (slope : ∀ lead, HasDerivAt loss (-pull lead) lead)
    (race : IsRace (fun t => pull (commonLead clockGain tableGain (clock t) (table t))) clockGain
      tableGain decay clock table) (continuous : Continuous pull) (clock_gain : 0 < clockGain)
    (table_gain : 0 < tableGain) (decays : 0 < decay) (table_start : 0 < table 0)
    (ahead : tableGain * table 0 < clockGain * clock 0)
    (low : sharedObjective loss clockGain tableGain decay (clock 0) (table 0) < loss 0) :
    Tendsto table atTop (𝓝 0) ∧
      Tendsto (fun t => leadShare clockGain tableGain (clock t) (table t)) atTop (𝓝 1) ∧
        ∃ floor > 0, ∀ᶠ t in atTop, floor ≤ clockGain * clock t ^ 3 := by
  have clock_start : 0 < clock 0 :=
    pos_of_mul_pos_right ((mul_pos table_gain table_start).trans ahead) clock_gain.le
  have on_time : ContinuousOn
      (fun t => pull (commonLead clockGain tableGain (clock t) (table t))) (Ici 0) := by
    have first : ContinuousOn clock (Ici 0) := fun s hs =>
      (race.clock s hs).continuousAt.continuousWithinAt
    have second : ContinuousOn table (Ici 0) := fun s hs =>
      (race.table s hs).continuousAt.continuousWithinAt
    exact continuous.comp_continuousOn
      ((continuousOn_const.mul (first.pow 3)).add (continuousOn_const.mul (second.pow 3)))
  have dies := race.table_tendsto_zero on_time clock_gain table_gain decays table_start ahead
  have positive : ∀ t, 0 ≤ t → 0 < commonLead clockGain tableGain (clock t) (table t) :=
    fun t after => add_pos
      (mul_pos clock_gain (pow_pos (race.clock_pos on_time clock_start after) 3))
      (mul_pos table_gain (pow_pos (race.table_pos on_time table_start after) 3))
  obtain ⟨floor, floor_pos, above⟩ := race.exists_floor slope decays.le positive low
  have lead_dies : Tendsto (fun t => tableGain * table t ^ 3) atTop (𝓝 0) := by
    simpa using (dies.pow 3).const_mul tableGain
  refine ⟨dies, ?_, floor / 2, half_pos floor_pos, ?_⟩
  · have rest : Tendsto (fun t => tableGain * table t ^ 3 /
        commonLead clockGain tableGain (clock t) (table t)) atTop (𝓝 0) := by
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
        (by simpa using lead_dies.div_const floor) ?_ ?_
      · filter_upwards [eventually_ge_atTop 0] with t after
        exact div_nonneg (mul_nonneg table_gain.le
          (pow_nonneg (race.table_pos on_time table_start after).le 3)) (positive t after).le
      · filter_upwards [eventually_ge_atTop 0] with t after
        exact div_le_div_of_nonneg_left (mul_nonneg table_gain.le
          (pow_nonneg (race.table_pos on_time table_start after).le 3)) floor_pos (above t after)
    refine Tendsto.congr' ?_ (by simpa using rest.const_sub 1)
    filter_upwards [eventually_ge_atTop 0] with t after
    rw [leadShare, ← commonLead, eq_div_iff (positive t after).ne', sub_mul, one_mul,
      div_mul_cancel₀ _ (positive t after).ne', commonLead, add_sub_cancel_right]
  · filter_upwards [eventually_ge_atTop 0, lead_dies.eventually (gt_mem_nhds (half_pos floor_pos))]
      with t after small
    have h := above t after
    rw [commonLead] at h
    linarith

/-- **From a share below the least share the table stays.** The clock starts behind, and loss plus
decay starts below the loss without weights. Then the clock dies, its share of the lead goes to
nothing, and from some time on the table's lead stays above a positive number. Where the table's
length settles is not said, and `low` asks for a small decay (`none_lowest`). -/
theorem table_stays (slope : ∀ lead, HasDerivAt loss (-pull lead) lead)
    (race : IsRace (fun t => pull (commonLead clockGain tableGain (clock t) (table t))) clockGain
      tableGain decay clock table) (continuous : Continuous pull) (clock_gain : 0 < clockGain)
    (table_gain : 0 < tableGain) (decays : 0 < decay) (clock_start : 0 < clock 0)
    (behind : clockGain * clock 0 < tableGain * table 0)
    (low : sharedObjective loss clockGain tableGain decay (clock 0) (table 0) < loss 0) :
    Tendsto clock atTop (𝓝 0) ∧
      Tendsto (fun t => leadShare clockGain tableGain (clock t) (table t)) atTop (𝓝 0) ∧
        ∃ floor > 0, ∀ᶠ t in atTop, floor ≤ tableGain * table t ^ 3 := by
  have exchanged : ∀ first second, commonLead tableGain clockGain second first =
      commonLead clockGain tableGain first second := fun _ _ => add_comm _ _
  obtain ⟨dies, share, stands⟩ := clock_takes_over (loss := loss) (pull := pull) slope
    (by simpa only [exchanged] using race.swap) continuous table_gain clock_gain decays clock_start
    behind (by rwa [sharedObjective, ← commonLead, exchanged, add_comm (table 0 ^ 2)])
  refine ⟨dies, ?_, stands⟩
  have stands_apart : ∀ᶠ t in atTop, leadShare clockGain tableGain (clock t) (table t) =
      1 - leadShare tableGain clockGain (table t) (clock t) := by
    obtain ⟨floor, floor_pos, above⟩ := stands
    have lead_dies : Tendsto (fun t => clockGain * clock t ^ 3) atTop (𝓝 0) := by
      simpa using (dies.pow 3).const_mul clockGain
    filter_upwards [above, lead_dies.eventually (lt_mem_nhds (neg_lt_zero.mpr floor_pos))]
      with t high near
    have total : clockGain * clock t ^ 3 + tableGain * table t ^ 3 ≠ 0 := by linarith
    rw [leadShare, leadShare, add_comm (tableGain * table t ^ 3), eq_sub_iff_add_eq, ← add_div,
      div_self total]
  exact Tendsto.congr' (stands_apart.mono fun _ h => h.symm) (by simpa using share.const_sub 1)

end IsRace

end Transformer.TwoBases.TableAtRest
