module

public import Transformer.TwoBases.Standstill.Mode
public import Transformer.TwoBases.Standstill.Readings
public import Transformer.TwoBases.Standstill.Ray

/-!
# With only the readings of `a` and `b` missing, the wait is a logarithm

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*, hypotheses A and B, for the
units of `Readings`: the parts behind the quotient are there and are held, and the readings of `a`
and `b` are trained beside the tables of any two of the numbers.

* `reading_time_ge`: every start of the size `start` (`partMean`) needs at least the time
  `log (finish / start) / √97` to reach the size `finish`.
* `reading_mode_grows`: along a character, in one unit, this takes at most
  `log (finish / start) / (√97 - finish ^ 2)`. As in `OneMode`, one unit takes at most `48.5` of the
  442,320 of the loss, so this is the time for its readings to grow, and not for the loss to leave
  the standstill.

With all six parts missing one mode takes the time `1 / (4 · √97 · start ^ 4)` (`OneMode`). So for
one mode the size of a small start matters little once the parts behind the quotient stand, and very
much before.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Finset InnerProductSpace
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum (fact97)

attribute [local instance] fact97

variable {k : Type*} [Fintype k] {summand out : k → ZMod 97 → ℂ} {duration start finish : ℝ}

/-- **The least time for the readings to grow when only they are missing.** The units may be any
number, and their held functions any of the size `1`. Halving the start adds `log 2 / √97 ≈ 0.07` to
the wait, in the time of the error summed over all questions. -/
theorem reading_time_ge {table : ℝ → PairTables} {weights : ℝ → ReadingWeights k}
    (summand_one : ∀ unit, partSize (summand unit) = 1) (out_one : ∀ unit, partSize (out unit) = 1)
    (flows : IsJointFlow (readingLoss summand out) duration table weights) (rests : table 0 = 0)
    (small : partMean 2 (weights 0) ≤ start) (start_pos : 0 < start)
    (finish_pos : 0 < finish) (large : finish ≤ partMean 2 (weights duration))
    (duration_nonneg : 0 ≤ duration) :
    Real.log (finish / start) ≤ √97 * duration := by
  by_contra! early
  have ratio_pos : 0 < finish / start := div_pos finish_pos start_pos
  have begins : ‖weights 0‖ ^ 2 / (2 : ℕ) + ‖table 0‖ ^ 2 ≤ start ^ 2 := by
    rw [rests, norm_zero]
    simpa using (Real.sqrt_le_iff.1 small).2
  have between := (stands_still_log differentiable_readingTable readingTable_smul
    inner_missedTable_pairScores (Real.sqrt_nonneg 97)
    (inner_missedTable_readingTable_le summand_one out_one) flows start_pos
    (mul_pos start_pos (Real.exp_pos (√97 * duration))) begins
    (by rw [mul_div_cancel_left₀ _ start_pos.ne', Real.log_exp]) duration_nonneg).1
  have reached : partMean 2 (weights duration) ≤ start * Real.exp (√97 * duration) :=
    Real.sqrt_le_iff.2 ⟨by positivity, (le_add_of_nonneg_right (sq_nonneg _)).trans between⟩
  have above := (div_le_iff₀' start_pos).2 (large.trans reached)
  exact ((Real.log_le_iff_le_exp ratio_pos).2 above).not_gt early

variable [DecidableEq k] {character : ZMod 96} {wave : ZMod 97}

/-- The unit `first` reads the quotient in a character, turned so that it helps. -/
noncomputable def readingMode (character : ZMod 96) (wave : ZMod 97) (first : k) :
    ReadingWeights k :=
  WithLp.toLp 2 fun
    | (unit, .inl number) =>
      if unit = first then modePhase character wave * characterPart character number else 0
    | (unit, .inr number) => if unit = first then conj (characterPart character number) else 0

/-- The scores of the mode are one way through the network. -/
lemma readingTable_readingMode {first : k}
    (adds : summand first = fun number => conj (wavePart wave number))
    (writes : out first = wavePart wave) :
    readingTable summand out (readingMode character wave first) = modePhase character wave •
      wayTable (characterPart character) (fun number => conj (characterPart character number))
        (fun number => conj (wavePart wave number)) (wavePart wave) := by
  rw [readingTable, Fintype.sum_eq_single first fun unit other => ?_]
  · ext place
    simp only [wayTable, readingMode, adds, writes, ite_true, WithLp.ofLp_smul, Pi.smul_apply,
      smul_eq_mul]
    ring
  · ext place
    simp [wayTable, readingMode, other]

/-- The readings of the mode have `partMean = 1`. -/
lemma norm_sq_readingMode (character_ne : character ≠ 0) (wave_ne : wave ≠ 0) (first : k) :
    ‖readingMode character wave first‖ ^ 2 = (2 : ℕ) := by
  have front : ∑ number, ‖modePhase character wave * characterPart character number‖ ^ 2 = 1 := by
    simp only [norm_mul, norm_modePhase character_ne wave_ne, one_mul]
    rw [← sq_partSize, partSize_characterPart, one_pow]
  have below : ∑ number : (ZMod 97)ˣ, ‖conj (characterPart character number)‖ ^ 2 = 1 := by
    rw [← sq_partSize fun number : (ZMod 97)ˣ => conj (characterPart character number),
      partSize_denominator, one_pow]
  rw [EuclideanSpace.norm_sq_eq, Fintype.sum_prod_type, Fintype.sum_eq_single first
    fun unit other => by
    simp [readingMode, other], Fintype.sum_sum_type]
  simp only [readingMode, ite_true]
  rw [front, below]
  norm_num

/-- **The time in which the readings of one unit grow, from both sides.** Let one unit
read `c` and write the candidate in a nonconstant wave, and let the readings of `a` and `b` start at
`start` times a nontrivial character. Then gradient flow of the readings and the tables together
reaches `finish` times the character after a time between `log (finish / start) / √97` and
`log (finish / start) / (√97 - finish ^ 2)`. The lower bound holds for every start of this size. -/
theorem reading_mode_grows (character_ne : character ≠ 0) (wave_ne : wave ≠ 0) {first : k}
    (summand_one : ∀ unit, partSize (summand unit) = 1) (out_one : ∀ unit, partSize (out unit) = 1)
    (adds : summand first = fun number => conj (wavePart wave number))
    (writes : out first = wavePart wave) (start_pos : 0 < start) (start_le : start ≤ finish)
    (below : finish ^ 2 < √97) :
    ∃ (path : ℝ → ℝ) (duration : ℝ), 0 ≤ duration ∧ path 0 = start ∧ path duration = finish ∧
      IsJointFlow (readingLoss summand out) duration (fun _ => (0 : PairTables))
        (fun time => path time • readingMode character wave first) ∧
      Real.log (finish / start) ≤ √97 * duration ∧
      (√97 - finish ^ 2) * duration ≤ Real.log (finish / start) := by
  have scores := readingTable_readingMode (character := character) adds writes
  have full : unitTable (outMode character wave first first) =
      readingTable summand out (readingMode character wave first) := by
    rw [unitTable_outMode, scores]
  have long := norm_sq_readingMode character_ne wave_ne first
  obtain ⟨path, duration, nonneg, begins, ends, flows, fast⟩ := exists_ray_log
    differentiable_readingTable inner_missedTable_pairScores
    (inner_missedTable_readingTable_le summand_one out_one)
    (norm_readingTable_le summand_one out_one)
    readingTable_smul long (by
      rw [← full]
      exact inner_missedTable_outMode character_ne wave_ne _ _)
    (by rw [← full]; exact norm_unitTable_outMode character_ne wave_ne _ _)
    (by rw [← full]; exact inner_unitTable_outMode_pairScores character_ne wave_ne _ _)
    start_pos start_le below
  have finish_pos := start_pos.trans_le start_le
  have mean {size : ℝ} (size_nonneg : 0 ≤ size) :
      partMean 2 (size • readingMode character wave first) = size :=
    partMean_smul two_pos long size_nonneg
  refine ⟨path, duration, nonneg, begins, ends, flows, ?_, fast⟩
  exact reading_time_ge summand_one out_one flows rfl (by rw [begins, mean start_pos.le]) start_pos
    finish_pos (by rw [ends, mean finish_pos.le]) nonneg

example := reading_mode_grows (k := Fin 2) (character := 1) (wave := 1) (first := 0)
  (summand := fun _ number => conj (wavePart 1 number)) (out := fun _ => wavePart 1) (by decide)
  (by decide) (fun _ => (partSize_conj _).trans (partSize_wavePart 1))
  (fun _ => partSize_wavePart 1)
  rfl rfl (start := 1 / 10) (finish := 1) (by norm_num) (by norm_num)
  (by rw [one_pow]; exact Real.lt_sqrt_of_sq_lt (by norm_num))

end Transformer.TwoBases.Standstill
