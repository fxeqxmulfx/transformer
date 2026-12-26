module

public import Transformer.TwoBases.TableAtRest.RaceFlow

/-!
# At the recorded coefficient of the decay both blocks die

Source: `experiments/capri_milli_convergence/task.md`, *What is known*: the decay `0.01`. The least
share of a clock beside a table does not depend on the coefficient of the decay (`Pass.lean`). But
whether the winner stands does. The loss is that of `RaceDecay.lean`, and the layers with numbers are
those of `ShareNumbers.lean`: the clock of eight waves needs the weight decay `1,252` for the lead
`1`, the cheapest table of one unit for each of 8,909 pairs `26,634`, and the silent layer `4,140`.

* `IsRace.both_die`: if `decay` times the weight decay that each block needs for the lead `1` is at
  least `10`, both blocks die from every start, whoever is ahead.
* `recorded_race_dies`: so it is at the decay `0.01` for the clock and either table.
* `BeatsNone`, `decays_that_hold`: at which decays one block alone is better than no weights at some
  length. For the clock up to `0.0022` and not from `0.00234` on, for the silent layer up to `0.00067`
  and not from `0.00071` on, and for the table of one unit a pair up to `0.000105` and not from
  `0.00011` on.

So the race says nothing of a run whose decay is `0.01` and a term of this loss: there is no table to
stay with. The recorded decay is no term of the loss, and the networks do keep a table under it.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Set Filter Topology

/-- What the loss pulls at a lead, against its weight decay. -/
lemma leadPull_mul_le {lead side : ℝ} (nonneg : 0 ≤ lead) (side_nonneg : 0 ≤ side)
    (most : lead ≤ side ^ 3) : leadPull lead * lead ≤ 3 * side ^ 2 := by
  obtain ⟨root, root_nonneg, cube⟩ : ∃ root : ℝ, 0 ≤ root ∧ root ^ 3 = lead :=
    ⟨lead ^ (1 / 3 : ℝ), Real.rpow_nonneg nonneg _, by
      rw [← Real.rpow_natCast, ← Real.rpow_mul nonneg]
      norm_num⟩
  have small : root ≤ side := le_of_pow_le_pow_left₀ three_ne_zero side_nonneg (by rwa [cube])
  have pull := leadPull_le lead
  have positive := leadPull_pos lead
  have part : leadPull lead * root ≤ 3 := by
    rcases le_total root 3 with low | high
    · nlinarith
    · have grows := Real.quadratic_le_exp_of_nonneg nonneg
      have five : (3 : ℝ) ^ 5 ≤ root ^ 5 := pow_le_pow_left₀ (by norm_num) high 5
      refine (mul_le_mul_of_nonneg_right pull.2 root_nonneg).trans ?_
      rw [Real.exp_neg, ← div_eq_mul_inv, div_mul_eq_mul_div, div_le_iff₀ (Real.exp_pos _)]
      have six : root ^ 6 / 2 ≤ Real.exp lead := by
        refine le_trans ?_ grows
        rw [← cube]
        nlinarith [pow_nonneg root_nonneg 3]
      nlinarith [mul_le_mul_of_nonneg_right five root_nonneg]
  calc leadPull lead * lead = leadPull lead * root * root ^ 2 := by rw [← cube]; ring
    _ ≤ 3 * side ^ 2 := by gcongr

/-- **With much decay both blocks die**, whoever is ahead. The loss is the cross-entropy, and `decay`
times the weight decay that each block needs for the lead `1` is at least `10`. How a block that
needs less than that fares is not said. -/
theorem IsRace.both_die {clockDecay tableDecay decay : ℝ} {clock table : ℝ → ℝ}
    (clock_pos : 0 < clockDecay) (table_pos : 0 < tableDecay) (clock_dear : 10 ≤ decay * clockDecay)
    (table_dear : 10 ≤ decay * tableDecay)
    (race : IsRace (fun t => leadPull (commonLead (clockDecay ^ (-(3 / 2) : ℝ))
      (tableDecay ^ (-(3 / 2) : ℝ)) (clock t) (table t))) (clockDecay ^ (-(3 / 2) : ℝ))
        (tableDecay ^ (-(3 / 2) : ℝ)) decay clock table)
    (clock_start : 0 < clock 0) (table_start : 0 < table 0) :
    Tendsto clock atTop (𝓝 0) ∧ Tendsto table atTop (𝓝 0) := by
  have decays : 0 < decay := pos_of_mul_pos_left (by linarith) clock_pos.le
  have clock_continuous : ContinuousOn clock (Ici 0) := fun s hs =>
    (race.clock s hs).continuousAt.continuousWithinAt
  have table_continuous : ContinuousOn table (Ici 0) := fun s hs =>
    (race.table s hs).continuousAt.continuousWithinAt
  have on_time : ContinuousOn (fun t => leadPull (commonLead (clockDecay ^ (-(3 / 2) : ℝ))
      (tableDecay ^ (-(3 / 2) : ℝ)) (clock t) (table t))) (Ici 0) :=
    continuous_leadPull.comp_continuousOn ((continuousOn_const.mul (clock_continuous.pow 3)).add
      (continuousOn_const.mul (table_continuous.pow 3)))
  have falls : AntitoneOn (fun t => (clock t ^ 2 + table t ^ 2) * Real.exp (decay / 5 * t))
      (Ici 0) := by
    have step := fun t (after : 0 ≤ t) =>
      (((race.clock t after).fun_pow 2).fun_add ((race.table t after).fun_pow 2)).fun_mul
        (((hasDerivAt_id' t).const_mul (decay / 5)).exp)
    refine antitoneOn_of_deriv_nonpos (convex_Ici 0)
      (fun t after => (step t after).continuousAt.continuousWithinAt)
      (fun t inside => (step t (interior_subset inside)).differentiableAt.differentiableWithinAt)
      fun t inside => ?_
    have after : 0 ≤ t := interior_subset inside
    have clock_now := (race.clock_pos on_time clock_start after).le
    have table_now := (race.table_pos on_time table_start after).le
    obtain ⟨side, nonneg, square, some, most⟩ := exists_side clock_pos table_pos clock_now table_now
    have pull := leadPull_mul_le some nonneg most
    have price : ∀ {own length : ℝ}, 0 < own → 10 ≤ decay * own →
        length ^ 2 / own ≤ decay / 10 * length ^ 2 := fun {own length} positive dear => by
      rw [div_le_iff₀ positive]
      nlinarith [mul_nonneg (sq_nonneg length) (sub_nonneg.mpr dear)]
    have clock_price := price (length := clock t) clock_pos clock_dear
    have table_price := price (length := table t) table_pos table_dear
    rw [(step t after).deriv]
    rw [square] at pull
    simp only [commonLead] at pull ⊢
    have grows := Real.exp_pos (decay / 5 * t)
    simp only [mul_one, Nat.cast_ofNat, Nat.add_one_sub_one, pow_one]
    have total : 6 * (3 * side ^ 2) ≤ 9 / 5 * decay * (clock t ^ 2 + table t ^ 2) := by
      rw [square]
      linarith
    have own := mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr total) grows.le
    rw [square] at own
    nlinarith [mul_le_mul_of_nonneg_right pull grows.le]
  have bound : ∀ t, 0 ≤ t → clock t ^ 2 + table t ^ 2 ≤
      (clock 0 ^ 2 + table 0 ^ 2) * Real.exp (-(decay / 5 * t)) := fun t after => by
    have h := falls self_mem_Ici after after
    simp only [mul_zero, Real.exp_zero, mul_one] at h
    rwa [Real.exp_neg, ← div_eq_mul_inv, le_div_iff₀ (Real.exp_pos _)]
  have dies : Tendsto (fun t => (clock 0 ^ 2 + table 0 ^ 2) * Real.exp (-(decay / 5 * t))) atTop
      (𝓝 0) := by
    simpa using (Real.tendsto_exp_neg_atTop_nhds_zero.comp
      (tendsto_id.const_mul_atTop (by positivity : 0 < decay / 5))).const_mul _
  have root : ∀ length : ℝ → ℝ, (∀ t, length t ^ 2 ≤ clock t ^ 2 + table t ^ 2) →
      Tendsto length atTop (𝓝 0) := fun length part => by
    have square : Tendsto (fun t => length t ^ 2) atTop (𝓝 0) :=
      tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds dies
        (.of_forall fun t => sq_nonneg _)
        ((eventually_ge_atTop 0).mono fun t after => (part t).trans (bound t after))
    refine squeeze_zero_norm (fun t => ?_) (by simpa using square.sqrt)
    rw [Real.norm_eq_abs, Real.sqrt_sq_eq_abs]
  exact ⟨root clock fun t => le_add_of_nonneg_right (sq_nonneg _),
    root table fun t => le_add_of_nonneg_left (sq_nonneg _)⟩

/-- **At the decay `0.01` both blocks die**, if each needs a weight decay of `1,000` or more for the
lead `1`, as the clock and the tables of `ShareNumbers.lean` do. It holds from every start, on
whichever side of the least share. -/
theorem recorded_race_dies {clockDecay tableDecay : ℝ} {clock table : ℝ → ℝ}
    (clock_dear : 1000 ≤ clockDecay) (table_dear : 1000 ≤ tableDecay)
    (race : IsRace (fun t => leadPull (commonLead (clockDecay ^ (-(3 / 2) : ℝ))
      (tableDecay ^ (-(3 / 2) : ℝ)) (clock t) (table t))) (clockDecay ^ (-(3 / 2) : ℝ))
        (tableDecay ^ (-(3 / 2) : ℝ)) (1 / 100) clock table)
    (clock_start : 0 < clock 0) (table_start : 0 < table 0) :
    Tendsto clock atTop (𝓝 0) ∧ Tendsto table atTop (𝓝 0) :=
  race.both_die (by linarith) (by linarith) (by linarith) (by linarith) clock_start table_start

/-- **A block alone is better than no weights**: it has the lead `1` at the weight decay `own`, and at
some length its loss plus decay is below the loss without weights. -/
def BeatsNone (own decay : ℝ) : Prop :=
  ∃ length : ℝ, 0 ≤ length ∧
    leadLoss (own ^ (-(3 / 2) : ℝ) * length ^ 3) + decay / 2 * length ^ 2 < leadLoss 0

/-- It does where `decay · own` is at most `2.8`, and not from `2.92` on. -/
lemma beatsNone_range {own decay : ℝ} (positive : 0 < own) :
    (decay * own ≤ 28 / 10 → BeatsNone own decay) ∧
      (292 / 100 ≤ decay * own → ¬BeatsNone own decay) := by
  constructor
  · intro cheap
    refine ⟨16 / 10 * √own, by positivity, ?_⟩
    simpa [sharedObjective] using exists_lower positive cheap 0
  · rintro dear ⟨length, nonneg, low⟩
    have h := none_lowest positive positive dear dear nonneg le_rfl
    refine absurd low (not_lt.mpr ?_)
    simpa [sharedObjective] using h

/-- **The decays at which the layers of `ShareNumbers.lean` are better than no weights**, by the
weight decay that they need for the lead `1`. The recorded coefficient is `0.01`. -/
theorem decays_that_hold {clock silent table decay : ℝ} (clock_range : 1252 < clock ∧ clock < 1253)
    (silent_range : 4140 < silent ∧ silent < 4142) (table_range : 26634 < table ∧ table < 26635)
    (decays : 0 < decay) :
    ((decay ≤ 22 / 10000 → BeatsNone clock decay) ∧
      (234 / 100000 ≤ decay → ¬BeatsNone clock decay)) ∧
    ((decay ≤ 67 / 100000 → BeatsNone silent decay) ∧
      (71 / 100000 ≤ decay → ¬BeatsNone silent decay)) ∧
    (decay ≤ 105 / 1000000 → BeatsNone table decay) ∧
      (11 / 100000 ≤ decay → ¬BeatsNone table decay) := by
  refine ⟨⟨fun small => (beatsNone_range (by linarith)).1 ?_,
    fun large => (beatsNone_range (by linarith)).2 ?_⟩,
    ⟨fun small => (beatsNone_range (by linarith)).1 ?_,
      fun large => (beatsNone_range (by linarith)).2 ?_⟩,
    fun small => (beatsNone_range (by linarith)).1 ?_,
    fun large => (beatsNone_range (by linarith)).2 ?_⟩ <;> nlinarith

/-- A race at the decay `0.01` in which the clock is far ahead, and dies with the table. -/
example : ∃ clock table : ℝ → ℝ, clock 0 = 100 ∧ table 0 = 1 ∧ Tendsto clock atTop (𝓝 0) ∧
    Tendsto table atTop (𝓝 0) := by
  obtain ⟨clock, table, clock_start, table_start, race⟩ :=
    exists_race (1252 ^ (-(3 / 2) : ℝ)) (26634 ^ (-(3 / 2) : ℝ)) (decay := 1 / 100) (by norm_num) 100 1
  exact ⟨clock, table, clock_start, table_start, recorded_race_dies (by norm_num) (by norm_num) race
    (by rw [clock_start]; norm_num) (by rw [table_start]; norm_num)⟩

example := decays_that_hold (clock := 1252.5) (silent := 4141) (table := 26634.5) (decay := 1 / 1000)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num)

end Transformer.TwoBases.TableAtRest
