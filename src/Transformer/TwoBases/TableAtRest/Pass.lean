module

public import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
public import Transformer.TwoBases.TableAtRest.RaceEnds

/-!
# From a table to a clock beside it: the weight decay goes up first

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 3. Two layers of product
units lead by `1` at the seen pairs. Side by side the first gives the part `share` of the lead and
the second the rest (`mix` in `PassLayers.lean`).

* `passDecay`: their weight decay together,
  `share ^ (2/3) * clockDecay + (1 - share) ^ (2/3) * tableDecay`.
* `turnShare`: the share `C³ / (C³ + T³)`, where `C` and `T` are the two weight decays.
* `strictMonoOn_passDecay`, `strictAntiOn_passDecay`: up to it the weight decay rises, and from it on
  it falls all the way to the clock.
* `passDecay_turnShare`: there it is `(C³ + T³) ^ (1/3)`.
* `leastShare_eq_turnShare`: it is the share that decides the race of `RaceEnds.lean`.

The third power comes from the three factors: the scores of a unit go with the cube of its length and
the decay with the square.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Set

/-- The weight decay of two layers side by side that share a lead of `1`, if each alone has it at
the given weight decay. -/
noncomputable def passDecay (clockDecay tableDecay share : ℝ) : ℝ :=
  share ^ (2 / 3 : ℝ) * clockDecay + (1 - share) ^ (2 / 3 : ℝ) * tableDecay

/-- The share of the lead at which the weight decay turns. -/
noncomputable def turnShare (clockDecay tableDecay : ℝ) : ℝ :=
  clockDecay ^ 3 / (clockDecay ^ 3 + tableDecay ^ 3)

variable {clockDecay tableDecay : ℝ}

lemma turnShare_mem (clock_pos : 0 < clockDecay) (table_pos : 0 < tableDecay) :
    0 < turnShare clockDecay tableDecay ∧ turnShare clockDecay tableDecay < 1 := by
  have first := pow_pos clock_pos 3
  have second := pow_pos table_pos 3
  exact ⟨by rw [turnShare]; positivity, (div_lt_one (by positivity)).mpr (by linarith)⟩

lemma one_sub_turnShare (clock_pos : 0 < clockDecay) (table_pos : 0 < tableDecay) :
    1 - turnShare clockDecay tableDecay = turnShare tableDecay clockDecay := by
  have total : clockDecay ^ 3 + tableDecay ^ 3 ≠ 0 := by positivity
  rw [turnShare, turnShare, add_comm (tableDecay ^ 3), eq_div_iff total, sub_mul,
    div_mul_cancel₀ _ total]
  ring

lemma continuous_passDecay : Continuous (passDecay clockDecay tableDecay) := by
  unfold passDecay
  exact ((Real.continuous_rpow_const (by norm_num)).mul continuous_const).add
    (((Real.continuous_rpow_const (by norm_num)).comp (continuous_const.sub continuous_id)).mul
      continuous_const)

/-- How the weight decay moves with the share. -/
lemma hasDerivAt_passDecay {share : ℝ} (low : 0 < share) (high : share < 1) :
    HasDerivAt (passDecay clockDecay tableDecay)
      (2 / 3 * (clockDecay * share ^ (-(1 / 3) : ℝ) -
        tableDecay * (1 - share) ^ (-(1 / 3) : ℝ))) share := by
  have first := (Real.hasDerivAt_rpow_const (x := share) (p := 2 / 3) (.inl low.ne')).mul_const
    clockDecay
  have second := (((hasDerivAt_id share).const_sub 1).rpow_const (p := 2 / 3)
    (.inl (sub_pos.mpr high).ne')).mul_const tableDecay
  refine (first.add second).congr_deriv ?_
  rw [show (2 / 3 - 1 : ℝ) = -(1 / 3) by norm_num, id]
  ring

/-- Which of the two slopes is larger is a matter of cubes. -/
lemma slope_lt_iff {first second share other : ℝ} (first_pos : 0 < first) (second_pos : 0 < second)
    (share_pos : 0 < share) (other_pos : 0 < other) :
    first * share ^ (-(1 / 3) : ℝ) < second * other ^ (-(1 / 3) : ℝ) ↔
      first ^ 3 * other < second ^ 3 * share := by
  have cube : ∀ {value : ℝ}, 0 < value → (value ^ (-(1 / 3) : ℝ)) ^ 3 = value⁻¹ := fun positive => by
    rw [← Real.rpow_natCast, ← Real.rpow_mul positive.le, ← Real.rpow_neg_one]
    norm_num
  rw [← pow_lt_pow_iff_left₀ (n := 3) (by positivity) (by positivity) three_ne_zero, mul_pow,
    mul_pow, cube share_pos, cube other_pos, ← div_eq_mul_inv, ← div_eq_mul_inv,
    div_lt_div_iff₀ share_pos other_pos]

/-- **Up to the turn the weight decay rises**: a clock with less than this share of the lead costs
more than it takes off the table. -/
theorem strictMonoOn_passDecay (clock_pos : 0 < clockDecay) (table_pos : 0 < tableDecay) :
    StrictMonoOn (passDecay clockDecay tableDecay) (Icc 0 (turnShare clockDecay tableDecay)) := by
  refine strictMonoOn_of_deriv_pos (convex_Icc _ _) continuous_passDecay.continuousOn
    fun share inside => ?_
  rw [interior_Icc] at inside
  have high := inside.2.trans (turnShare_mem clock_pos table_pos).2
  rw [(hasDerivAt_passDecay inside.1 high).deriv]
  refine mul_pos (by norm_num) (sub_pos.mpr
    ((slope_lt_iff table_pos clock_pos (sub_pos.mpr high) inside.1).mpr ?_))
  have h := (lt_div_iff₀ (by positivity)).mp inside.2
  linarith

/-- **From the turn on it falls all the way to the clock.** -/
theorem strictAntiOn_passDecay (clock_pos : 0 < clockDecay) (table_pos : 0 < tableDecay) :
    StrictAntiOn (passDecay clockDecay tableDecay) (Icc (turnShare clockDecay tableDecay) 1) := by
  refine strictAntiOn_of_deriv_neg (convex_Icc _ _) continuous_passDecay.continuousOn
    fun share inside => ?_
  rw [interior_Icc] at inside
  have low := (turnShare_mem clock_pos table_pos).1.trans inside.1
  rw [(hasDerivAt_passDecay low inside.2).deriv]
  refine mul_neg_of_pos_of_neg (by norm_num) (sub_neg.mpr
    ((slope_lt_iff clock_pos table_pos low (sub_pos.mpr inside.2)).mpr ?_))
  have h := (div_lt_iff₀ (by positivity)).mp inside.1
  linarith

/-- **The height of the pass**: at the turn the weight decay is `(C³ + T³) ^ (1/3)`. -/
theorem passDecay_turnShare (clock_pos : 0 < clockDecay) (table_pos : 0 < tableDecay) :
    passDecay clockDecay tableDecay (turnShare clockDecay tableDecay) =
      (clockDecay ^ 3 + tableDecay ^ 3) ^ (1 / 3 : ℝ) := by
  have total : 0 < clockDecay ^ 3 + tableDecay ^ 3 := by positivity
  have part : ∀ {value : ℝ}, 0 < value → (value ^ 3 / (clockDecay ^ 3 + tableDecay ^ 3)) ^
      (2 / 3 : ℝ) * value = value ^ 3 / (clockDecay ^ 3 + tableDecay ^ 3) ^ (2 / 3 : ℝ) :=
    fun {value} positive => by
      rw [Real.div_rpow (by positivity) total.le, ← Real.rpow_natCast value 3,
        ← Real.rpow_mul positive.le, div_mul_eq_mul_div, show ((3 : ℕ) : ℝ) * (2 / 3) = (2 : ℕ) by
          norm_num, Real.rpow_natCast, Real.rpow_natCast]
      ring
  rw [passDecay, one_sub_turnShare clock_pos table_pos, turnShare, turnShare, part clock_pos,
    add_comm (tableDecay ^ 3), part table_pos, ← add_div, div_eq_iff (by positivity),
    ← Real.rpow_add total]
  norm_num

/-- **The turn decides the race too.** A block that has the lead `1` at the weight decay `C` has at
the length `1` the lead `C ^ (-3/2)`, and with these gains the least share of the race is the
turn. -/
theorem leastShare_eq_turnShare (clock_pos : 0 < clockDecay) (table_pos : 0 < tableDecay) :
    leastShare (clockDecay ^ (-(3 / 2) : ℝ)) (tableDecay ^ (-(3 / 2) : ℝ)) =
      turnShare clockDecay tableDecay := by
  have square : ∀ {value : ℝ}, 0 < value → (value ^ (-(3 / 2) : ℝ)) ^ 2 = (value ^ 3)⁻¹ :=
    fun positive => by
      rw [← Real.rpow_natCast, ← Real.rpow_mul positive.le,
        show (-(3 / 2) : ℝ) * (2 : ℕ) = -(3 : ℕ) by norm_num, Real.rpow_neg positive.le,
        Real.rpow_natCast]
  rw [leastShare, turnShare, square clock_pos, square table_pos]
  field_simp
  ring

example := strictMonoOn_passDecay one_pos two_pos

example := strictAntiOn_passDecay one_pos two_pos

example : turnShare 1 2 = 1 / 9 := by norm_num [turnShare]

end Transformer.TwoBases.TableAtRest
