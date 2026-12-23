module

public import Transformer.TwoBases.ConditionShare

/-!
# The clock's share and the wrong answers

Source: `experiments/capri_milli_mixed/README.md`, § *Reading a trained model*, for the clock's share
of the scores' mean square, `clockShare answer (centredScores scores)` here. The bounds and the
examples are not in that file.

* `card_mul_sq_le`: a wrong answer costs the rest at least half the square of the clock's gap. So the
  wrong questions are at most `2 (1 − share) · (squares of the scores) / gap²`, and their part of all
  questions at most `2 (1 − share) / share · (squares of the clock) / gap²` (`card_div_card_le`).
* `right_of_clockShare`: when that count is below 1, every question is right.

The share alone is not enough, either way (`ConditionShareLimits`): a bound needs the clock's gap too.
The README's tables give the share, so they are evidence of how a model answers and no proof that it
answers right.
-/

@[expose] public section

namespace Transformer.TwoBases

open Finset

variable {Question Residue : Type*} [Fintype Residue] [AddCommGroup Residue] [Fintype Question]
  {answer : Question → Residue} {scores : Question → Residue → ℝ}

/-- **A wrong answer costs the rest half the square of the clock's gap.** If the clock leads by `gap`
at each distance, any set of wrong questions has at most `2 (1 − share) · squares / gap²` of them. -/
theorem card_mul_sq_le {gap : ℝ} (nonneg : 0 ≤ gap)
    (leads : ∀ distance, distance ≠ 0 →
      gap ≤ clockMean answer scores 0 - clockMean answer scores distance)
    {wrong : Finset Question} (not_right : ∀ question ∈ wrong, ¬ RightAt answer scores question) :
    wrong.card * gap ^ 2 ≤ 2 * ((1 - clockShare answer scores) *
      ∑ question, ∑ candidate, scores question candidate ^ 2) := by
  classical
  rw [one_sub_clockShare_mul, mul_sum, ← nsmul_eq_mul]
  refine (card_nsmul_le_sum wrong _ _ fun question mem => ?_).trans
    (sum_le_sum_of_subset_of_nonneg (subset_univ _) fun _ _ _ => by positivity)
  have fails := not_right question mem
  rw [rightAt_iff] at fails
  push Not at fails
  obtain ⟨candidate, differs, beaten⟩ := fails
  have lead := (leads _ (sub_ne_zero.mpr differs)).trans beaten
  have two := sum_le_sum_of_subset_of_nonneg (subset_univ {candidate, answer question})
    fun other _ _ => sq_nonneg (clockRest answer scores question other)
  rw [sum_pair differs] at two
  nlinarith [sq_nonneg (clockRest answer scores question candidate +
    clockRest answer scores question (answer question))]

/-- **The part of the questions that is wrong**: at most
`2 (1 − share) / share · (squares of the clock) / gap²`, for a clock that leads by `gap`. -/
theorem card_div_card_le [Nonempty Question] [Nontrivial Residue] {gap : ℝ} (positive : 0 < gap)
    (leads : ∀ distance, distance ≠ 0 →
      gap ≤ clockMean answer scores 0 - clockMean answer scores distance)
    {wrong : Finset Question} (not_right : ∀ question ∈ wrong, ¬ RightAt answer scores question) :
    (wrong.card : ℝ) / Fintype.card Question ≤
      2 * ((1 - clockShare answer scores) / clockShare answer scores) *
        ((∑ distance, clockMean answer scores distance ^ 2) / gap ^ 2) := by
  have count : (0 : ℝ) < Fintype.card Question := Nat.cast_pos.mpr Fintype.card_pos
  have clock : 0 < ∑ distance, clockMean answer scores distance ^ 2 := by
    obtain ⟨distance, nonzero⟩ := exists_ne (0 : Residue)
    refine lt_of_le_of_ne (by positivity) fun zero => ?_
    have none := (sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _).mp zero.symm
    have at_answer := pow_eq_zero_iff two_ne_zero |>.mp (none 0 (mem_univ _))
    have at_rival := pow_eq_zero_iff two_ne_zero |>.mp (none distance (mem_univ _))
    linarith [leads distance nonzero]
  have share_eq := clockShare_mul answer scores
  have share_ne : clockShare answer scores ≠ 0 := fun zero => by
    rw [zero, zero_mul] at share_eq
    exact (mul_pos count clock).ne share_eq
  have squares : ∑ question, ∑ candidate, scores question candidate ^ 2 =
      Fintype.card Question * (∑ distance, clockMean answer scores distance ^ 2) /
        clockShare answer scores := by
    rw [← share_eq, mul_div_cancel_left₀ _ share_ne]
  have bound := card_mul_sq_le positive.le leads not_right
  rw [squares] at bound
  rw [div_le_iff₀ count, ← mul_le_mul_iff_left₀ (pow_pos positive 2)]
  refine bound.trans_eq ?_
  field_simp

/-- **A share close enough to 1 answers every question**: when `2 (1 − share) · squares` is below the
square of the clock's gap. -/
theorem right_of_clockShare {gap : ℝ} (nonneg : 0 ≤ gap)
    (leads : ∀ distance, distance ≠ 0 →
      gap ≤ clockMean answer scores 0 - clockMean answer scores distance)
    (enough : 2 * ((1 - clockShare answer scores) *
      ∑ question, ∑ candidate, scores question candidate ^ 2) < gap ^ 2) (question : Question) :
    RightAt answer scores question := by
  by_contra not_right
  have bound := card_mul_sq_le nonneg leads (wrong := {question}) (by simpa using not_right)
  rw [card_singleton, Nat.cast_one, one_mul] at bound
  exact bound.not_gt enough

/-! The witnesses: the clock that is 1 at the answer, on the pairs `(x, c)` modulo 97, with share 1. -/

lemma answerClock_leads (distance : ZMod 97) (nonzero : distance ≠ 0) : (1 : ℝ) ≤
    clockMean (fun pair : ZMod 97 × ZMod 97 => pair.1 + pair.2)
        (fun pair candidate => answerClock (candidate - (pair.1 + pair.2))) 0 -
      clockMean (fun pair : ZMod 97 × ZMod 97 => pair.1 + pair.2)
        (fun pair candidate => answerClock (candidate - (pair.1 + pair.2))) distance := by
  rw [clockMean_clock (fun pair : ZMod 97 × ZMod 97 => pair.1 + pair.2) answerClock]
  simp [answerClock, nonzero]

example (question : ZMod 97 × ZMod 97) :=
  right_of_clockShare zero_le_one answerClock_leads (by
    rw [clockShare_clock (fun pair : ZMod 97 × ZMod 97 => pair.1 + pair.2) answerClock_ne_zero]
    norm_num) question

/-- The tilt of `ConditionTilt`: the pair `(0, 0)` leans against its answer, `(0, 1)` towards it. -/
def twoTilts (pair : ZMod 97 × ZMod 97) : ℝ :=
  (if pair = (0, 0) then 1 else 0) - if pair = (0, 1) then 1 else 0

lemma sum_twoTilts : ∑ pair, twoTilts pair = 0 := by simp [twoTilts]

lemma twoTilts_leads (distance : ZMod 97) (nonzero : distance ≠ 0) : (2 : ℝ) ≤
    clockMean (fun pair => pair.1 + pair.2) (tiltedScores (fun pair => pair.1 + pair.2) 2 twoTilts) 0 -
      clockMean (fun pair => pair.1 + pair.2)
        (tiltedScores (fun pair => pair.1 + pair.2) 2 twoTilts) distance := by
  rw [clockMean_tiltedScores sum_twoTilts, clockMean_tiltedScores sum_twoTilts]
  simp [nonzero]

lemma twoTilts_wrong : ∀ pair ∈ ({(0, 0)} : Finset (ZMod 97 × ZMod 97)),
    ¬ RightAt (fun pair => pair.1 + pair.2)
      (tiltedScores (fun pair => pair.1 + pair.2) 2 twoTilts) pair := by
  have : Fact (1 < 97) := ⟨by decide⟩
  intro pair mem
  rw [mem_singleton.mp mem, rightAt_tiltedScores]
  simp [twoTilts]

/-- One pair wrong at a gap of 2. -/
example := card_mul_sq_le zero_le_two twoTilts_leads twoTilts_wrong

example :=
  haveI : Fact (1 < 97) := ⟨by decide⟩
  card_div_card_le zero_lt_two twoTilts_leads twoTilts_wrong

end Transformer.TwoBases
