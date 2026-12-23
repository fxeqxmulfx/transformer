module

public import Transformer.TwoBases.ConditionErrors

/-!
# What the clock's share alone does not say

Source: `experiments/capri_milli_mixed/README.md`, § *Reading a trained model*, for the clock's
share of the scores' mean square, `clockShare answer (centredScores scores)` here. The examples are
made up and are not the scores of a trained model.

* `exists_clockShare_one_all_wrong`: a share of 1 with every answer wrong.
* `exists_clockShare_le_all_right`: every answer right with a share of at most `4 / N`, for `N`
  questions: `4 / 903264` for the whole table of `a / b + c`.

So no share of the clock, however large, makes the answers right, and right answers do not need a
large one. What right answers do need is a clock that is right (`clockMean_lt_of_right`).
-/

@[expose] public section

namespace Transformer.TwoBases

open Finset

variable {Question Residue : Type*} [Fintype Residue] [AddCommGroup Residue] [Fintype Question]

/-- **A share of 1 answers nothing by itself**: the clock may point away from the answer. -/
theorem exists_clockShare_one_all_wrong [Nonempty Question] [Nontrivial Residue]
    (answer : Question → Residue) : ∃ scores : Question → Residue → ℝ,
      clockShare answer (centredScores scores) = 1 ∧
        ∀ question, ¬ RightAt answer scores question := by
  classical
  obtain ⟨other, nonzero⟩ := exists_ne (0 : Residue)
  let clock : Residue → ℝ := fun distance => if distance = 0 then -1 else 0
  refine ⟨fun question candidate => clock (candidate - answer question), ?_,
    fun question right => ?_⟩
  · rw [centredScores_clock]
    refine clockShare_clock (clock := fun distance => clock distance -
      (∑ rival, clock rival) / Fintype.card Residue) answer fun zero => ?_
    have at_answer := congrFun zero 0
    have at_rival := congrFun zero other
    simp only [clock, nonzero, ite_true, ite_false, Pi.zero_apply] at at_answer at_rival
    linarith
  · have beaten := rightAt_iff_distance.mp right other nonzero
    norm_num [clock, nonzero] at beaten

/-- The share of scores that are one clock, times a height of each question. -/
theorem clockShare_mul_clock [Nonempty Question] (answer : Question → Residue)
    (height : Question → ℝ) {clock : Residue → ℝ} (nonzero : clock ≠ 0) :
    clockShare answer
        (fun question candidate => height question * clock (candidate - answer question)) =
      (∑ question, height question) ^ 2 /
        (Fintype.card Question * ∑ question, height question ^ 2) := by
  have count : (Fintype.card Question : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have power : ∑ distance, clock distance ^ 2 ≠ 0 := (sum_sq_pos nonzero).ne'
  have mean : ∀ distance, clockMean answer
      (fun question candidate => height question * clock (candidate - answer question)) distance =
        (∑ question, height question) / Fintype.card Question * clock distance := fun distance => by
    simp only [clockMean, add_sub_cancel_left, ← sum_mul]
    ring
  have row : ∀ question, ∑ candidate, clock (candidate - answer question) ^ 2 =
      ∑ distance, clock distance ^ 2 := fun question =>
    sum_sub_answer answer question fun distance => clock distance ^ 2
  simp only [clockShare, mean, mul_pow, ← mul_sum, row, ← sum_mul]
  rw [← mul_assoc, mul_div_mul_right _ _ power]
  field_simp

/-- **Every answer can be right at a share near 0**: at most `4 / N` for `N` questions. One
question has scores `N` times as large as the others, and the clock, a mean, has little of them. -/
theorem exists_clockShare_le_all_right [Nonempty Question] [Nontrivial Residue]
    (answer : Question → Residue) : ∃ scores : Question → Residue → ℝ,
      clockShare answer (centredScores scores) ≤ 4 / Fintype.card Question ∧
        ∀ question, RightAt answer scores question := by
  classical
  obtain ⟨other, nonzero⟩ := exists_ne (0 : Residue)
  obtain ⟨loud⟩ := ‹Nonempty Question›
  let clock : Residue → ℝ := fun distance =>
    (if distance = 0 then 1 else 0) - if distance = other then 1 else 0
  let height : Question → ℝ := fun question =>
    1 + if question = loud then (Fintype.card Question : ℝ) else 0
  have count : (1 : ℝ) ≤ Fintype.card Question := by
    exact_mod_cast Fintype.card_pos_iff.mpr ⟨loud⟩
  have centred : centredScores (fun question candidate =>
      height question * clock (candidate - answer question)) =
        fun question candidate => height question * clock (candidate - answer question) := by
    funext question candidate
    rw [centredScores, ← mul_sum, sum_sub_answer answer question clock]
    simp [clock]
  refine ⟨fun question candidate => height question * clock (candidate - answer question), ?_,
    fun question => rightAt_iff_distance.mpr fun distance far => ?_⟩
  · rw [centred, clockShare_mul_clock answer height fun zero => by
      simpa [clock, nonzero.symm] using congrFun zero 0]
    have total : ∑ question, height question = 2 * Fintype.card Question := by
      simp only [height, sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, mul_one, sum_ite_eq',
        mem_univ, ite_true]
      ring
    have large : (Fintype.card Question : ℝ) ^ 2 ≤ ∑ question, height question ^ 2 :=
      le_trans (by simp only [height, ite_true]; nlinarith) <|
        single_le_sum (f := fun question => height question ^ 2) (fun _ _ => sq_nonneg _)
          (mem_univ loud)
    have positive : (0 : ℝ) < Fintype.card Question := by linarith
    rw [total, div_le_div_iff₀ (mul_pos positive ((pow_pos positive 2).trans_le large)) positive]
    nlinarith [mul_le_mul_of_nonneg_left large positive.le]
  · have positive : 0 < height question := by simp only [height]; split_ifs <;> linarith
    simp only [add_sub_cancel_left, sub_self]
    refine mul_lt_mul_of_pos_left ?_ positive
    simp only [clock, far, nonzero.symm, ite_true, ite_false]
    split_ifs <;> norm_num

/-! The witnesses, on the pairs `(x, c)` modulo 97 with the answer `x + c`. -/

example :=
  haveI : Fact (1 < 97) := ⟨by decide⟩
  exists_clockShare_one_all_wrong fun pair : ZMod 97 × ZMod 97 => pair.1 + pair.2

example :=
  haveI : Fact (1 < 97) := ⟨by decide⟩
  exists_clockShare_le_all_right fun pair : ZMod 97 × ZMod 97 => pair.1 + pair.2

example := clockShare_mul_clock (fun pair : ZMod 97 × ZMod 97 => pair.1 + pair.2)
  (fun pair => if pair.1 = 0 then 2 else 1) answerClock_ne_zero

end Transformer.TwoBases
