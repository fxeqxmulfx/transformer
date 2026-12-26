module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.CrossEntropyAnswers
public import Transformer.Grokking.FlatSpectrum.DivisionSum.ExplicitDecayLower
public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.FitsRecorded
public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Rank

/-!
# A limit whose codes leave 31 dimensions free answers every seen question

Source: the task `(a / b + c) mod 97` of `experiments/capri_milli_v3/README.md`;
`review/flat_spectrum.md`, items WD10 and WD20. The statements are not there.

The table has a row for each of the `97` summands and a column for each of the `9312` pairs, and the
wave `ψ(a / b + c)` in its cells (`waveTable`). The readout has complex numbers and the codes real
ones. `answers_of_rank_code` puts the pieces together: at a second-order limit at which the rank of
the codes is at most `width - 31`, every seen question is answered. The set of the seen questions is
any set here; the rank is a hypothesis, and `answers_of_quotients` removes it for sets that are given
by the quotient `a / b` and the summand.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol.AdamConvergence

attribute [local instance] fact97

/-- The wave `ψ(a / b + c)` with a row for each summand and a column for each pair. -/
noncomputable def waveTable : Matrix (ZMod 97) Pair ℂ :=
  vecMulVec (fun summand => ZMod.stdAddChar summand)
    fun pair => ZMod.stdAddChar (pair.1 / (pair.2 : ZMod 97))

lemma waveTable_apply (summand : ZMod 97) (pair : Pair) :
    waveTable summand pair = ZMod.stdAddChar (answer (pair, summand)) := by
  rw [waveTable, vecMulVec_apply, answer, AddChar.map_add_eq_mul, mul_comm]

variable {width : Type*} [Fintype width] {seen : Set (ZMod 97 × Pair)} {eps decay : ℝ}
  {readout : Matrix (ZMod 97) width ℂ} {code : Matrix Pair width ℝ}

/-- **The squared error of a seen question is below `0.001`** at a second-order limit whose codes
leave `31` dimensions of the width free, if `85 · decay ≤ ε`, `decay ≤ 1 / 1000` and
`ε · decay ≤ 10⁻⁵`. -/
theorem norm_sub_sq_lt_of_rank_code (decay_pos : 0 < decay) (ratio : 85 * decay ≤ eps)
    (decay_le : decay ≤ 1 / 1000) (strength_le : eps * decay ≤ 1 / 10 ^ 5)
    (room : code.rank + 31 ≤ Fintype.card width)
    (limit : RealLimit seen waveTable eps decay readout code)
    (curved : RealCurved seen waveTable eps decay (eps * decay / 100) readout code)
    {summand : ZMod 97} {pair : Pair} (member : (summand, pair) ∈ seen) :
    ‖(readout * (asComplex code)ᴴ) summand pair - waveTable summand pair‖ ^ 2 < 1 / 1000 := by
  have eps_pos : 0 < eps := by linarith
  have strength_pos : 0 < eps * decay := mul_pos eps_pos decay_pos
  obtain ⟨vectors, isFrame⟩ := exists_real_frame_of_rank code room
  have left_unit (summand : ZMod 97) : ‖(ZMod.stdAddChar summand : ℂ)‖ = 1 := by simp
  have right_unit (pair : Pair) : ‖(ZMod.stdAddChar (pair.1 / (pair.2 : ZMod 97)) : ℂ)‖ = 1 := by simp
  have pairs : (Fintype.card Pair : ℝ) = 9312 := by rw [card_pair]; norm_num
  have dimensions : (Fintype.card (Fin 31) : ℝ) = 31 := by norm_num
  have ratio_ge : 85 ≤ eps / decay := (le_div_iff₀ decay_pos).2 ratio
  have inverse_le : decay / eps ≤ 1 / 85 := (div_le_iff₀ eps_pos).2 (by linarith)
  have inverse_pos : 0 < decay / eps := div_pos decay_pos eps_pos
  have fits : RealRowsFit (Fintype.card Pair) (Fintype.card (Fin 31)) (eps / decay) (1 / 100) := by
    rw [pairs, dimensions]
    exact realRowsFit_of_ratio ratio_ge
  unfold waveTable at limit curved ⊢
  have paid (row : Pair) := (sum_codeCost_le isFrame eps_pos decay_pos left_unit right_unit limit
    row).trans (mul_le_mul_of_nonneg_left (a := eps * decay) (c := 64) (by
      rw [ZMod.card, dimensions]
      push_cast
      nlinarith) strength_pos.le)
  have sent := sum_sent_le isFrame (by simp) eps_pos decay_pos (by norm_num) left_unit right_unit
    limit curved fits paid
  have costs (summand : ZMod 97) := (exists_summand_bound isFrame (by simp) eps_pos decay_pos
    left_unit right_unit summand (limit.readouts summand) fits).2.2 2 (274 / 10) two_pos
      (by rw [pairs]; linarith)
  have total := pair_errors_le isFrame eps_pos decay_pos (by positivity) curved
    (most := eps * decay * 2513) (by positivity) (fun summand => (costs summand).trans (by
      rw [dimensions]
      refine mul_le_mul_of_nonneg_left ?_ strength_pos.le
      unfold costLevel
      norm_num)) pair
  rw [dimensions] at total
  rw [pairs] at sent
  have single := Finset.single_le_sum (f := fun column => ‖mask seen (readout * (asComplex code)ᴴ -
    vecMulVec (fun summand => (ZMod.stdAddChar summand : ℂ)) fun pair : Pair =>
      ZMod.stdAddChar (pair.1 / (pair.2 : ZMod 97))) column pair‖ ^ 2)
        (fun column _ => sq_nonneg _) (Finset.mem_univ summand)
  have entry : mask seen (readout * (asComplex code)ᴴ -
      vecMulVec (fun summand => (ZMod.stdAddChar summand : ℂ)) fun pair : Pair =>
        ZMod.stdAddChar (pair.1 / (pair.2 : ZMod 97))) summand pair =
      (readout * (asComplex code)ᴴ) summand pair - vecMulVec
        (fun summand => (ZMod.stdAddChar summand : ℂ)) (fun pair : Pair =>
          ZMod.stdAddChar (pair.1 / (pair.2 : ZMod 97))) summand pair := by
    simp [mask, member]
  rw [← entry]
  have square : decay / eps * (eps * decay) = decay ^ 2 := by field_simp
  have small : decay ^ 2 ≤ 1 / 10 ^ 6 := by nlinarith
  have sent_le := sent.trans (show _ ≤ (9 : ℝ) by
    have : 4 / 27 * (decay / eps * (9312 * (eps * decay * 64)) / (1 / 100)) =
        4 / 27 * 9312 * 6400 * (decay / eps * (eps * decay)) := by ring
    rw [this, square]
    nlinarith)
  have bounded := total.trans (mul_le_mul_of_nonneg_left (add_le_add sent_le (paid pair))
    (by positivity))
  have last : eps * decay * 2513 * (9 + eps * decay * 64) ≤ 1 / 4 := by nlinarith
  linarith

/-- **A second-order limit whose codes have a rank of at most `width - 31` answers every seen
question**, whatever set of questions is seen, if `85 · decay ≤ ε`, `decay ≤ 1 / 1000` and
`ε · decay ≤ 10⁻⁵`. Here `ε` is the number of the questions times the `ε` of AdamW. -/
theorem answers_of_rank_code (decay_pos : 0 < decay) (ratio : 85 * decay ≤ eps)
    (decay_le : decay ≤ 1 / 1000) (strength_le : eps * decay ≤ 1 / 10 ^ 5)
    (room : code.rank + 31 ≤ Fintype.card width)
    (limit : RealLimit seen waveTable eps decay readout code)
    (curved : RealCurved seen waveTable eps decay (eps * decay / 100) readout code)
    {question : Question} (member : question.swap ∈ seen) :
    Answers (readout * (asComplex code)ᴴ)ᵀ question := by
  have close := norm_sub_sq_lt_of_rank_code decay_pos ratio decay_le strength_le room limit curved
    member
  refine answers_of_norm_sub_lt_mul_sin (size := 1) ?_
  rw [Complex.ofReal_one, one_mul, one_mul, transpose_apply]
  rw [waveTable_apply] at close
  have sine := sin_pi_div_bounds.1
  refine lt_of_pow_lt_pow_left₀ 2 (by linarith) (close.trans ?_)
  nlinarith

/-- **From the width `128` on the rank is no condition for a set given by quotients.** If a question
is seen or not according to `a / b` and `c`, the codes of a limit have a rank of at most `97`, and
`97 + 31 = 128`. -/
theorem answers_of_quotients {asked : Set (ZMod 97 × ZMod 97)} (decay_pos : 0 < decay)
    (ratio : 85 * decay ≤ eps) (decay_le : decay ≤ 1 / 1000)
    (strength_le : eps * decay ≤ 1 / 10 ^ 5) (wide : 128 ≤ Fintype.card width)
    (seen_iff : ∀ summand pair, (summand, pair) ∈ seen ↔
      (pair.1 / (pair.2 : ZMod 97), summand) ∈ asked)
    (limit : RealLimit seen waveTable eps decay readout code)
    (curved : RealCurved seen waveTable eps decay (eps * decay / 100) readout code)
    {question : Question} (member : question.swap ∈ seen) :
    Answers (readout * (asComplex code)ᴴ)ᵀ question := by
  have small := rank_code_le (fun pair : Pair => pair.1 / (pair.2 : ZMod 97)) (by linarith) decay_pos
    limit (fun first second same column => by rw [seen_iff, seen_iff, same])
      fun first second same column => by simp only [waveTable, vecMulVec_apply, same]
  rw [ZMod.card] at small
  exact answers_of_rank_code decay_pos ratio decay_le strength_le (by omega) limit curved member

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
