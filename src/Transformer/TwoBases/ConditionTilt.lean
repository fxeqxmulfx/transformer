module

public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Tactic.Ring
public import Transformer.TwoBases.ConditionClock

/-!
# Scores that go against their answers: two is the best constant

Source: `experiments/capri_milli_mixed/README.md`, § *Reading a trained model*, for the clock and
its rest; the scores here are made up and are not those of a trained model.

`tiltedScores` have the height `h − t` at the answer of a question of tilt `t` and `t` at every
other candidate. If the tilts sum to 0 over the questions, the clock is `h` at the answer and 0
elsewhere (`clockMean_tiltedScores`), the rest at every candidate is as large as the tilt
(`abs_clockRest_tiltedScores`), and the question is right exactly when `2 t < h`
(`rightAt_tiltedScores`). So the gap `2 · |rest|` is not enough for a right answer
(`exists_gap_eq_two_mul`), and the constant of `right_of_two_mul_lt` is the best. Nor is that
condition needed: every question can be right with a gap of 4 and a rest of `N − 1` at one of the
`N` questions (`exists_right_large_rest`).
-/

@[expose] public section

namespace Transformer.TwoBases

open Finset

variable {Question Residue : Type*} [DecidableEq Residue] {answer : Question → Residue}
  {height : ℝ} {tilt : Question → ℝ}

/-- The scores with the height `height` at the answer and a tilt of each question that goes against
its answer: `height − tilt` at the answer, `tilt` at every other candidate. -/
def tiltedScores (answer : Question → Residue) (height : ℝ) (tilt : Question → ℝ)
    (question : Question) (candidate : Residue) : ℝ :=
  if candidate = answer question then height - tilt question else tilt question

/-- A tilted question is right exactly when twice its tilt is below the height. -/
theorem rightAt_tiltedScores [Nontrivial Residue] {question : Question} :
    RightAt answer (tiltedScores answer height tilt) question ↔ 2 * tilt question < height := by
  constructor
  · intro right
    obtain ⟨candidate, wrong⟩ := exists_ne (answer question)
    have lt := right candidate wrong
    rw [tiltedScores, tiltedScores, ite_eq_right wrong, ite_eq_left rfl] at lt
    linarith
  · intro low candidate wrong
    rw [tiltedScores, tiltedScores, ite_eq_right wrong, ite_eq_left rfl]
    linarith

/-- The answer of a tilted question leads every other candidate by its height less twice its
tilt. -/
theorem lead_tiltedScores (question : Question) {candidate : Residue}
    (wrong : candidate ≠ answer question) :
    tiltedScores answer height tilt question (answer question) -
      tiltedScores answer height tilt question candidate = height - 2 * tilt question := by
  rw [tiltedScores, tiltedScores, ite_eq_right wrong, ite_eq_left rfl]
  ring

variable [AddCommGroup Residue] [Fintype Question] [Nonempty Question]

/-- If the tilts sum to 0, the clock is the height at 0 and 0 elsewhere. -/
theorem clockMean_tiltedScores (balanced : ∑ question, tilt question = 0) (distance : Residue) :
    clockMean answer (tiltedScores answer height tilt) distance =
      if distance = 0 then height else 0 := by
  by_cases zero : distance = 0 <;> simp [clockMean, tiltedScores, zero, balanced]

/-- If the tilts sum to 0, the rest is as large as the tilt at every candidate. -/
theorem abs_clockRest_tiltedScores (balanced : ∑ question, tilt question = 0) (question : Question)
    (candidate : Residue) :
    |clockRest answer (tiltedScores answer height tilt) question candidate| = |tilt question| := by
  rw [clockRest, clockMean_tiltedScores balanced, tiltedScores]
  by_cases right : candidate = answer question <;> simp [right, sub_eq_zero]

omit [DecidableEq Residue] [Nonempty Question] in
/-- **Two is the best constant.** For any two questions and any `delta ≥ 0` there are scores with
the rest at most `delta` everywhere and the clock's gap exactly `2 delta` at each distance, that
answer the first question wrong: a rival ties with its answer. -/
theorem exists_gap_eq_two_mul [Nontrivial Residue] (answer : Question → Residue)
    {first second : Question} (different : first ≠ second) {delta : ℝ} (nonneg : 0 ≤ delta) :
    ∃ scores : Question → Residue → ℝ,
      (∀ question candidate, |clockRest answer scores question candidate| ≤ delta) ∧
      (∀ distance, distance ≠ 0 →
        clockMean answer scores 0 - clockMean answer scores distance = 2 * delta) ∧
      ¬ RightAt answer scores first := by
  classical
  have : Nonempty Question := ⟨first⟩
  let tilt : Question → ℝ := fun question =>
    if question = first then delta else if question = second then -delta else 0
  have balanced : ∑ question, tilt question = 0 := by
    rw [Fintype.sum_eq_add first second different fun question others => by
      simp [tilt, others.1, others.2]]
    simp [tilt, different.symm]
  refine ⟨tiltedScores answer (2 * delta) tilt, fun question candidate => ?_,
    fun distance nonzero => ?_, ?_⟩
  · rw [abs_clockRest_tiltedScores balanced]
    simp only [tilt]
    split_ifs <;> simp [abs_of_nonneg nonneg, nonneg]
  · rw [clockMean_tiltedScores balanced, clockMean_tiltedScores balanced, ite_eq_left rfl,
      ite_eq_right nonzero, sub_zero]
  · rw [rightAt_tiltedScores]
    simp [tilt]

omit [DecidableEq Residue] in
/-- **A small rest is not needed.** There are scores that answer every question right, with the
clock's gap 4 at each distance, whose rest at one question is as large as the number of the
others. -/
theorem exists_right_large_rest [Nontrivial Residue] (answer : Question → Residue)
    (first : Question) : ∃ scores : Question → Residue → ℝ,
      (∀ question, RightAt answer scores question) ∧
      (∀ distance, distance ≠ 0 →
        clockMean answer scores 0 - clockMean answer scores distance = 4) ∧
      ∀ candidate, |clockRest answer scores first candidate| = Fintype.card Question - 1 := by
  classical
  let tilt : Question → ℝ := fun question =>
    1 - if question = first then (Fintype.card Question : ℝ) else 0
  have balanced : ∑ question, tilt question = 0 := by simp [tilt, sum_sub_distrib]
  have count : (1 : ℝ) ≤ Fintype.card Question := by
    exact_mod_cast Fintype.card_pos_iff.mpr ⟨first⟩
  refine ⟨tiltedScores answer 4 tilt, fun question => rightAt_tiltedScores.mpr ?_,
    fun distance nonzero => ?_, fun candidate => ?_⟩
  · simp only [tilt]
    split_ifs <;> linarith
  · rw [clockMean_tiltedScores balanced, clockMean_tiltedScores balanced, ite_eq_left rfl,
      ite_eq_right nonzero, sub_zero]
  · rw [abs_clockRest_tiltedScores balanced, abs_sub_comm]
    simp only [ite_true]
    exact abs_of_nonneg (by linarith)

/-! The witnesses, on the pairs `(x, c)` modulo 97 with the answer `x + c`: `(0, 0)` leans against
its answer by 1, `(0, 1)` towards it. -/

example : tiltedScores (fun pair : ZMod 97 × ZMod 97 => pair.1 + pair.2) 5 (fun _ => 1) (3, 4) 7 -
    tiltedScores (fun pair : ZMod 97 × ZMod 97 => pair.1 + pair.2) 5 (fun _ => 1) (3, 4) 8 =
      5 - 2 * 1 :=
  lead_tiltedScores (answer := fun pair : ZMod 97 × ZMod 97 => pair.1 + pair.2) (3, 4)
    (candidate := 8) (by decide)

example := clockMean_tiltedScores (answer := fun pair : ZMod 97 × Fin 2 => pair.1) (height := 5)
  (tilt := fun pair => if pair.2 = 0 then 1 else -1)
  (by simp [Fintype.sum_prod_type, Fin.sum_univ_two]) 3

example := abs_clockRest_tiltedScores (answer := fun pair : ZMod 97 × Fin 2 => pair.1) (height := 5)
  (tilt := fun pair => if pair.2 = 0 then 1 else -1)
  (by simp [Fintype.sum_prod_type, Fin.sum_univ_two]) (3, 0) 4

example :=
  haveI : Fact (1 < 97) := ⟨by decide⟩
  exists_gap_eq_two_mul (fun pair : ZMod 97 × ZMod 97 => pair.1 + pair.2)
    (first := (0, 0)) (second := (0, 1)) (by decide) zero_le_one

example :=
  haveI : Fact (1 < 97) := ⟨by decide⟩
  exists_right_large_rest (fun pair : ZMod 97 × ZMod 97 => pair.1 + pair.2) (0, 0)

end Transformer.TwoBases
