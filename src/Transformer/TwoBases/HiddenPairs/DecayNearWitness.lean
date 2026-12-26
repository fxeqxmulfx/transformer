module

public import Transformer.TwoBases.HiddenPairs.DecayClock

/-!
# The witnesses for the layers near the least weight decay

Source: the witnesses of `VolumeNear`, `DecayChange`, `DecayNear`, `DecayObjective` and `DecayClock`. Modulo
11 the pair `(0, 0)` is hidden. The layers are the clock of `SelfFound.exists_least_decay` and a global
minimum of loss and weight decay, or any layer whatever where the theorem allows it.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.Grokking.FlatSpectrum
open Transformer.TwoBases.SelfFound

/-- All pairs modulo 11 but `(0, 0)`. -/
def allButZeroPair : Finset (ZMod 11 × ZMod 11) := {((0 : ZMod 11), (0 : ZMod 11))}ᶜ

lemma few_allButZeroPair (direction : Fin 3) (line : ZMod 11) :
    10 * #(hiddenOn allButZeroPair direction line) ≤ Fintype.card (ZMod 11) := few_hidden_eleven direction line

lemma readable_allButZeroPair : Readable allButZeroPair (0, 0) 240 :=
  readable_of_few_hidden few_allButZeroPair (by simp [allButZeroPair])

lemma power_eleven : (Fintype.card (ZMod 11) : ℝ) ^ (4 / 3 : ℝ) ≤ 121 := by
  rw [ZMod.card]
  refine (Real.rpow_le_rpow_of_exponent_le (z := (2 : ℝ)) (by norm_num) (by norm_num)).trans_eq ?_
  norm_num

/-- The witness of `size_disturbedMeeting_le` and `exists_change`, for any layer and any shift. -/
example (left right out : Fin 5 → ZMod 11 → ℂ) (shift : ZMod 11) :
    ∃ (reads : Fin 5 → ZMod 11 → ℂ) (change : Matrix (ZMod 11) (ZMod 11) ℂ) (scale : ℂ), scale ≠ 0 ∧
      (∀ j, size (reads j) ≤ √(Fintype.card (ZMod 11)) * (size (left j) * size (right j))) ∧
      readTable reads out = ((Fintype.card (ZMod 11) : ℝ) : ℂ) • 1 + change ∧
      √(frobeniusSq change) ≤ √2 * Fintype.card (ZMod 11) * √(misfit allButZeroPair left right out) +
        ‖scale‖ * √(∑ candidate, ‖error left right out 0 0 candidate‖ ^ 2) := by
  obtain ⟨weight, trade, spread, reach, balanced, traded, spread_nonneg, reach_nonneg, steady, small⟩ :=
    readable_allButZeroPair
  have part_pos : 0 < √(Fintype.card (ZMod 11) : ℝ) / 240 := by
    rw [ZMod.card]
    positivity
  have norm_scale : ‖((√(Fintype.card (ZMod 11) : ℝ) / 240 : ℝ) : ℂ)‖ =
      √(Fintype.card (ZMod 11) : ℝ) / 240 := by
    rw [Complex.norm_real, Real.norm_of_nonneg part_pos.le]
  have small_scale := small
  rw [← norm_scale] at small_scale
  obtain ⟨change, table, size_le, -⟩ := exists_change (pair := (0, 0)) balanced traded (by simp [allButZeroPair])
    spread_nonneg reach_nonneg small_scale steady left right out shift
  exact ⟨_, change, _, Complex.ofReal_ne_zero.mpr part_pos.ne', fun j => size_disturbedMeeting_le
    balanced traded.toZeroSums spread_nonneg reach_nonneg small_scale steady shift (left j) (right j),
    table, size_le⟩

/-- The witness of `trace_le_weightDecay`: the clock, with nothing changed. -/
example : ∃ left right out : Fin 11 → ZMod 11 → ℂ,
    2 * ((0 : Matrix (ZMod 11) (ZMod 11) ℂ).trace.re / Fintype.card (ZMod 11)) -
        5 * (frobeniusSq (0 : Matrix (ZMod 11) (ZMod 11) ℂ) / Fintype.card (ZMod 11) ^ 2) ≤
      weightDecay left right out / (Fintype.card (ZMod 11) : ℝ) ^ (1 / 3 : ℝ) -
        3 * Fintype.card (ZMod 11) := by
  obtain ⟨left, right, out, fits, -⟩ := exists_least_decay (G := ZMod 11) (k := Fin 11) (by simp)
  obtain ⟨weight, balanced, -, steady⟩ := exists_balanced_of_few_hidden few_allButZeroPair
  refine ⟨left, right, out, trace_le_weightDecay (fun j => size_weightedMeeting_le balanced
    (by norm_num) (by norm_num) steady (left j) (right j)) ?_ (by simp [frobeniusSq])⟩
  rw [add_zero]
  exact readTable_of_fits balanced (fitsSeen_of_fitsLabels fits _)

/-- A global minimum of loss and weight decay with `11` units, for a small coefficient. -/
lemma exists_objective_eleven : ∃ (decay : ℝ) (left right out : Fin 11 → ZMod 11 → ℂ), 0 < decay ∧
    750 * (decay * (Fintype.card (ZMod 11) : ℝ) ^ (4 / 3 : ℝ)) ≤ 1 ∧
      misfit allButZeroPair left right out / 2 + decay * weightDecay left right out ≤
        decay * (3 * (Fintype.card (ZMod 11) : ℝ) ^ (4 / 3 : ℝ)) := by
  obtain ⟨left, right, out, least⟩ := exists_minimum_seen (k := Fin 11) (decay := 1 / 90750) allButZeroPair
    (by norm_num)
  exact ⟨_, left, right, out, by norm_num, by linarith [power_eleven],
    objective_of_minimum (by simp) least⟩

/-- The witness of `misfit_le_of_objective` and `norm_error_le_of_objective`. -/
example : ∃ (decay part : ℝ) (left right out : Fin 11 → ZMod 11 → ℂ), 0 < decay ∧ 0 < part ∧
    misfit allButZeroPair left right out ≤ 1 / 125 ∧
    ∀ candidate, part * ‖error left right out 0 0 candidate‖ ≤
      9 / 4 * (decay * (Fintype.card (ZMod 11) : ℝ) ^ (4 / 3 : ℝ)) := by
  obtain ⟨decay, left, right, out, decay_pos, decay_small, objective⟩ := exists_objective_eleven
  obtain ⟨weight, trade, spread, reach, balanced, traded, spread_nonneg, reach_nonneg, steady, small⟩ :=
    readable_allButZeroPair
  have part_pos : 0 < √(Fintype.card (ZMod 11) : ℝ) / 240 := by
    rw [ZMod.card]
    positivity
  exact ⟨decay, _, left, right, out, decay_pos, part_pos,
    misfit_le_of_objective decay_pos decay_small objective,
    norm_error_le_of_objective (pair := (0, 0)) balanced traded (by simp [allButZeroPair]) spread_nonneg
      reach_nonneg part_pos.le small steady decay_pos decay_small objective⟩

/-- The witness of `lead_pos_of_readable_of_objective`. -/
example : ∃ left right out : Fin 11 → ZMod 11 → ℂ, ∀ x y candidate, candidate ≠ x + y →
    0 < lead left right out x y candidate := by
  obtain ⟨decay, left, right, out, decay_pos, decay_small, objective⟩ := exists_objective_eleven
  have root : (3 : ℝ) ≤ √(Fintype.card (ZMod 11)) := by
    rw [ZMod.card]
    exact Real.le_sqrt_of_sq_le (by norm_num)
  have enough : 9 / 2 * 240 * (decay * (Fintype.card (ZMod 11) : ℝ) ^ (4 / 3 : ℝ)) <
      √(Fintype.card (ZMod 11)) := by linarith
  have readable (pair : ZMod 11 × ZMod 11) (outside : pair ∉ allButZeroPair) :=
    readable_of_few_hidden few_allButZeroPair outside
  exact ⟨left, right, out, fun x y _ => lead_pos_of_readable_of_objective (by norm_num) readable decay_pos
    decay_small enough objective x y⟩

/-- The witness of `price_of_error`: the clock. -/
example : ∃ (left right out : Fin 11 → ZMod 11 → ℂ) (part : ℝ), 0 < part ∧ ∀ best,
    2 * (part * ‖error left right out 0 0 best‖ / Fintype.card (ZMod 11)) + 3 * Fintype.card (ZMod 11) ≤
      weightDecay left right out / (Fintype.card (ZMod 11) : ℝ) ^ (1 / 3 : ℝ) +
        2 * (√2 * √(misfit allButZeroPair left right out)) + 5 * (√2 * √(misfit allButZeroPair left right out) +
          part * ‖error left right out 0 0 best‖ / √(Fintype.card (ZMod 11))) ^ 2 := by
  obtain ⟨left, right, out, fits, -⟩ := exists_least_decay (G := ZMod 11) (k := Fin 11) (by simp)
  obtain ⟨weight, trade, spread, reach, balanced, traded, spread_nonneg, reach_nonneg, steady, small⟩ :=
    readable_allButZeroPair
  have part_pos : 0 < √(Fintype.card (ZMod 11) : ℝ) / 240 := by
    rw [ZMod.card]
    positivity
  have none (candidate : ZMod 11) : error left right out 0 0 candidate = 0 := by
    rw [error, fits, sub_self]
  refine ⟨left, right, out, _, part_pos, fun best => price_of_error (pair := (0, 0)) balanced traded
    (by simp [allButZeroPair]) spread_nonneg reach_nonneg part_pos.le small steady best (fun candidate => ?_) ?_⟩
  · simp only [none, le_refl]
  · simp only [none, misfit_eq_zero (fitsSeen_of_fitsLabels fits allButZeroPair)]
    norm_num

/-- The witness of `characters_of_small_weightDecay`: some global minimum with `12` units is within `1` of a
layer with one unit for each of the `11` characters, in every weight. -/
example : ∃ (left _right _out left' right' out' : Fin 12 → ZMod 11 → ℂ)
    (unit : AddChar (ZMod 11) ℂ ↪ Fin 12),
    (∀ character, IsCharacterUnit left' right' out' (unit character) character) ∧
      ∀ j x, ‖left j x - left' j x‖ < 1 := by
  obtain ⟨weight, balanced, -, steady⟩ := exists_balanced_of_few_hidden few_allButZeroPair
  obtain ⟨small, small_pos, near⟩ := characters_of_small_weightDecay (k := Fin 12) balanced (by norm_num)
    (by norm_num) steady (by simp) one_pos
  obtain ⟨left, right, out, least⟩ := exists_minimum_seen (k := Fin 12) allButZeroPair (half_pos small_pos)
  obtain ⟨left', right', out', unit, -, characters, -, close, -⟩ :=
    near (small / 2) (half_pos small_pos) (half_lt_self small_pos) left right out least
  exact ⟨left, right, out, left', right', out', unit, characters, close⟩

end Transformer.TwoBases.HiddenPairs
