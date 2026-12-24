module

public import Transformer.CapriMilli.V3.RightConditions

/-!
# Weights whose clock beats the rest exist at the trained shape

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference` and `train_division`, for
the network; `experiments/capri_milli_mixed/README.md`, § *Reading a trained model*, for the clock.
The theorems are not in those files.

`ClockBeatsRest` asks one number `spread` that is at least all that the rest of the scores gives a
candidate over the answer, and below the clock's gap at every distance. Scores with the same height
at every answer and at most a base elsewhere satisfy it as soon as at each distance one question has
the base itself (`exists_spread_of_heights`): the clock is then above `base - height` there by at
least `height / N`, for `N` questions.

The hand-written weights of `Exists.lean` have such scores. Each residue has a letter, and a wrong
class loses `height` only if its letter is opposite to that of the answer. The letter of `48` has no
opposite, so a question with the answer `48` has the base at every distance
(`exists_trained_clock`). The offsets are `0` and the gains `1`.

This shows that the condition is not empty, and nothing about training: the weights are found by a
limit, their size is not bounded, and nothing here compares their clock with that of a run.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Finset
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open TwoBases

variable {activationBound : ℝ}

/-- **Equal heights make a clock that beats its rest.** Let every answer have the score
`base + height` and every other candidate one between `base - height` and `base`, up to `tolerance`,
and at each distance let some question have at least `base`. If `6 N · tolerance < height` for the
`N` questions, some number is at least all that the rest gives a candidate over an answer and below
the clock's gap at every distance. -/
theorem exists_spread_of_heights {Question Residue : Type*} [Fintype Question]
    [AddCommGroup Residue] {answer : Question → Residue} {scores : Question → Residue → ℝ}
    {base height tolerance : ℝ}
    (height_nonneg : 0 ≤ height) (tolerance_nonneg : 0 ≤ tolerance)
    (top : ∀ question, |scores question (answer question) - (base + height)| ≤ tolerance)
    (above : ∀ question candidate, base - height - tolerance ≤ scores question candidate)
    (below : ∀ question candidate, candidate ≠ answer question →
      scores question candidate ≤ base + tolerance)
    (free : ∀ distance, distance ≠ 0 → ∃ question,
      base - tolerance ≤ scores question (answer question + distance))
    (small : 6 * Fintype.card Question * tolerance < height) :
    ∃ spread, (∀ question candidate, clockRest answer scores question candidate -
        clockRest answer scores question (answer question) ≤ spread) ∧
      ∀ distance, distance ≠ 0 →
        spread < clockMean answer scores 0 - clockMean answer scores distance := by
  classical
  rcases isEmpty_or_nonempty Question with empty | nonempty
  · refine ⟨-1, fun question => empty.elim question, fun distance _ => ?_⟩
    simp [clockMean]
  have one_le : (1 : ℝ) ≤ Fintype.card Question := Nat.one_le_cast.2 Fintype.card_pos
  have count : (0 : ℝ) < Fintype.card Question := one_pos.trans_le one_le
  have zero_score (question : Question) :
      scores question (answer question + 0) = scores question (answer question) := by
    rw [add_zero]
  have constant (value : ℝ) : ∑ _question : Question, value = value * Fintype.card Question := by
    rw [sum_const, card_univ, nsmul_eq_mul, mul_comm]
  have zero_ge : base + height - tolerance ≤ clockMean answer scores 0 := by
    rw [clockMean, le_div_iff₀ count, ← constant]
    exact sum_le_sum fun question _ => by
      linarith [(abs_le.1 (top question)).1, zero_score question]
  have zero_le : clockMean answer scores 0 ≤ base + height + tolerance := by
    rw [clockMean, div_le_iff₀ count, ← constant]
    exact sum_le_sum fun question _ => by
      linarith [(abs_le.1 (top question)).2, zero_score question]
  have away_le (distance : Residue) (nonzero : distance ≠ 0) :
      clockMean answer scores distance ≤ base + tolerance := by
    rw [clockMean, div_le_iff₀ count, ← constant]
    exact sum_le_sum fun question _ => below question _ (by simpa using nonzero)
  have away_ge (distance : Residue) (nonzero : distance ≠ 0) :
      base - height - tolerance + height / Fintype.card Question ≤
        clockMean answer scores distance := by
    obtain ⟨special, high⟩ := free distance nonzero
    rw [clockMean, le_div_iff₀ count, add_mul, div_mul_cancel₀ _ count.ne', ← constant,
      ← add_sum_erase _ _ (mem_univ special), ← add_sum_erase univ (fun question =>
        scores question (answer question + distance)) (mem_univ special)]
    have rest := sum_le_sum fun question (_ : question ∈ univ.erase special) =>
      above question (answer question + distance)
    linarith
  rw [mul_right_comm, mul_comm _ (Fintype.card Question : ℝ), ← lt_div_iff₀' count] at small
  have share_le : height / Fintype.card Question ≤ height := div_le_self height_nonneg one_le
  refine ⟨height - height / Fintype.card Question + 4 * tolerance, fun question candidate => ?_,
    fun distance nonzero => ?_⟩
  · by_cases same : candidate = answer question
    · rw [same, sub_self]
      linarith
    · rw [clockRest_answer, clockRest]
      linarith [below question candidate same, away_ge _ (sub_ne_zero.2 same),
        (abs_le.1 (top question)).1]
  · linarith [away_le distance nonzero]

/-- A letter times a letter is at least `-1`. -/
theorem neg_one_le_sum_code_mul (first second : ZMod 97) :
    -1 ≤ ∑ index, code first index * code second index := by
  rw [Finset.sum_eq_single ⟨first.val % 49, Nat.mod_lt _ (by decide)⟩
    (fun other _ away => by rw [code, Pi.single_eq_of_ne away, zero_mul]) (by simp),
    code, code, Pi.single_eq_same, Pi.single_apply]
  split_ifs <;> norm_num

/-- The letter of `48` has no opposite. -/
theorem sum_code_forty_eight_mul {other : ZMod 97} (different : other ≠ 48) :
    ∑ index, code 48 index * code other index = 0 := by
  have value : (48 : ZMod 97).val = 48 := by decide
  have other_lt := ZMod.val_lt other
  have values : other.val ≠ 48 := fun same =>
    different (ZMod.val_injective 97 (same.trans value.symm))
  have apart : (⟨(48 : ZMod 97).val % 49, Nat.mod_lt _ (by decide)⟩ : Fin 49) ≠
      ⟨other.val % 49, Nat.mod_lt _ (by decide)⟩ := by
    rw [ne_eq, Fin.mk.injEq, value]
    omega
  rw [Finset.sum_eq_single ⟨(48 : ZMod 97).val % 49, Nat.mod_lt _ (by decide)⟩
    (fun index _ away => by rw [code, Pi.single_eq_of_ne away, zero_mul]) (by simp),
    code, code, Pi.single_eq_same, Pi.single_eq_of_ne apart, mul_zero]

attribute [local instance] Grokking.FlatSpectrum.DivisionSum.fact97 in
/-- **Weights whose clock beats the rest exist at the trained shape**, with offsets `0` and gains
`1`, for every positive bound of the activation. -/
theorem exists_trained_clock (bound_pos : 0 < activationBound) :
    ∃ weights : Weights trainedShape, (∀ band, weights (.offset band) = 0) ∧
      (∀ block head, weights (.gain block head) = 1) ∧
        ClockBeatsRest (shape := trainedShape) activationBound weights := by
  have width : ((trainedShape.width : ℕ) : ℝ) = 128 := by exact_mod_cast width_trainedShape
  have layers : ((trainedShape.layers : ℕ) : ℝ) = 4 := by exact_mod_cast rfl
  have count : (0 : ℝ) < Fintype.card Question := Nat.cast_pos.2 Fintype.card_pos
  obtain ⟨weights, offsets, gains, near⟩ := exists_weights_logits_code (shape := trainedShape) rfl
    (by decide) (by decide) (by decide) (by decide) bound_pos (letter := 1) (push := 1)
    (by rw [width]; norm_num) (by rw [width, layers]; norm_num) (by rw [width, layers]; norm_num)
    (tolerance := 1 / (7 * Fintype.card Question)) (by positivity)
  simp only [mul_one, one_mul] at near
  replace near : ∀ question candidate, |questionScores (shape := trainedShape) activationBound
      weights question candidate - (∑ index, code (answer question) index * code candidate index +
        1)| < 1 / (7 * Fintype.card Question) := near
  refine ⟨weights, offsets, gains, exists_spread_of_heights (base := 1) (height := 1)
    (tolerance := 1 / (7 * Fintype.card Question)) zero_le_one (by positivity) (fun question => ?_)
    (fun question candidate => ?_) (fun question candidate wrong => ?_) (fun distance nonzero =>
      ⟨((48, 1), 0), ?_⟩) ?_⟩
  · have right := (near question (answer question)).le
    rwa [sum_code_mul_self] at right
  · linarith [(abs_lt.1 (near question candidate)).1,
      neg_one_le_sum_code_mul (answer question) candidate]
  · linarith [(abs_lt.1 (near question candidate)).2, sum_code_mul_le (Ne.symm wrong)]
  · have right : answer ((48, 1), 0) = 48 := by simp [answer]
    have score := near ((48, 1), 0) (answer ((48, 1), 0) + distance)
    rw [right, sum_code_forty_eight_mul (by simpa using nonzero)] at score
    rw [right]
    linarith [(abs_lt.1 score).1]
  · field_simp
    norm_num

/-! The witnesses, at the trained shape; for the first theorem, the scores `1` at the answer and `0`
elsewhere on the three questions modulo `3` that are their own answers. -/

example := exists_trained_clock (activationBound := 6) (by norm_num)

example := sum_code_forty_eight_mul (other := 3) (by decide)

example := exists_spread_of_heights (Question := ZMod 3) (answer := id)
  (scores := fun question candidate => if candidate = question then 1 else 0) (base := 0)
  (height := 1) (tolerance := 0) zero_le_one le_rfl (by simp)
  (fun question candidate => by split_ifs <;> norm_num)
  (fun question candidate wrong => by simp_all) (fun distance _ => ⟨0, by split_ifs <;> norm_num⟩)
  (by norm_num)

end Transformer.CapriMilli.V3
