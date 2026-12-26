module

public import Transformer.CapriMilli.Renaming.Training

/-!
# Capri-Milli v3: which renamings keep the task `a / b + c`

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`: the windows `a, b, c` with
the answer `q = a / b + c` at `c`, one table for all four. The page
`experiments/capri_milli_convergence/tracks/clock-waves.md` (commit `53e4a9965`, branch
`why-clock-waves`) says: "For `m ≠ 0`,
`(a, b, c, q) → (m a, b, m c, m q)` maps the table on itself […]. So the law of the whole run is the
same after the map, and each of the 48 frequencies wins with one probability." The first sentence is
true of the triples. The conclusion does not follow for this network, because the map is no renaming
of its table: the row of a token would have to move for its places `a`, `c` and `q` and to stay for
its place `b`.

* `names_eq_refl_of_keeps_task`: **no renaming but the identity carries the task to itself.** Such a
  renaming would keep sums and quotients, so it would be an automorphism of the field of `97`
  elements, and that has none. `move_eq_id_of_renames` says it for the map of the triples, so for
  the one above and for `(a, b, c, q) → (m a, m b, c, q)` too.
* What multiplication by `m` does: it carries `n (a / b) + c` to `m n (a / b) + c`
  (`questionLesson_scaled`). So these `96` tasks are one task for the program, up to the names of
  the rows. `Multiplied` has the law of their training.

So the symmetry of the program compares different tasks. It says nothing of two waves in one run on
`a / b + c`. `WavesTasks` has what it does say, and `Kept` tasks and tables for which the
conclusion of the page is true. For the recorded program the first half of the conclusion, that the
law of the whole run is the same after the map, is false for all first rates but isolated ones
(`FirstUpdate`). The second half, that the 48 frequencies win with one probability, does not follow
from the names and is open.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Capri (Token)
open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open TwoBases (quotientOf)

variable {shape : Shape}

/-- The residues are the tokens. -/
noncomputable def residueEquiv (shape : Shape) : ZMod 97 ≃ Token (divisionShape shape).toShape :=
  Equiv.ofBijective residueToken ⟨residueToken_injective, residueToken_surjective⟩

/-- A renaming of the residues as one of the tokens. -/
noncomputable def residueNames (names : Equiv.Perm (ZMod 97)) :
    Equiv.Perm (Token (divisionShape shape).toShape) :=
  (Equiv.equivCongr (residueEquiv shape) (residueEquiv shape)) names

theorem residueNames_token (names : Equiv.Perm (ZMod 97)) (residue : ZMod 97) :
    residueNames names (residueToken residue : Token (divisionShape shape).toShape) =
      residueToken (names residue) :=
  congrArg (fun other => residueEquiv shape (names other))
    ((residueEquiv shape).symm_apply_apply residue)

/-- The names of the tokens multiplied by `multiplier`. -/
noncomputable def scaledNames (multiplier : (ZMod 97)ˣ) :
    Equiv.Perm (Token (divisionShape shape).toShape) :=
  residueNames (Units.mulLeft multiplier)

theorem scaledNames_token (multiplier : (ZMod 97)ˣ) (residue : ZMod 97) :
    scaledNames multiplier (residueToken residue : Token (divisionShape shape).toShape) =
      residueToken (multiplier * residue) :=
  residueNames_token _ _

/-- The triple `(m a, m b, m c)`. -/
def scaledQuestion (multiplier : (ZMod 97)ˣ) : Equiv.Perm Question :=
  ((Units.mulLeft multiplier).prodCongr (Equiv.mulLeft multiplier)).prodCongr
    (Units.mulLeft multiplier)

/-- The task `n (a / b) + c`. -/
def multipliedAnswer (multiplier : (ZMod 97)ˣ) (question : Question) : ZMod 97 :=
  multiplier * quotientOf question + question.2

theorem multipliedAnswer_one : multipliedAnswer 1 = answer := by
  funext question
  rw [multipliedAnswer, Units.val_one, one_mul]
  rfl

attribute [local instance] fact97 in
theorem quotientOf_scaled (multiplier : (ZMod 97)ˣ) (question : Question) :
    quotientOf (scaledQuestion multiplier question) = quotientOf question :=
  mul_div_mul_left _ _ multiplier.ne_zero

/-- Multiplication by `m` multiplies the answer and turns the task `n (a / b) + c` into
`m n (a / b) + c`. -/
theorem multipliedAnswer_scaled (multiplier factor : (ZMod 97)ˣ) (question : Question) :
    multipliedAnswer (multiplier * factor) (scaledQuestion multiplier question) =
      multiplier * multipliedAnswer factor question := by
  rw [multipliedAnswer, quotientOf_scaled, multipliedAnswer, Units.val_mul, mul_add, mul_assoc]
  rfl

/-- **Multiplication by `m` carries the task `n (a / b) + c` to `m n (a / b) + c`.** -/
theorem questionLesson_scaled (multiplier factor : (ZMod 97)ˣ) (question : Question) :
    questionLesson (shape := shape) (multipliedAnswer (multiplier * factor))
        (scaledQuestion multiplier question) =
      (questionLesson (multipliedAnswer factor) question).renamed (scaledNames multiplier) := by
  have tokens : questionTokens (shape := shape) (scaledQuestion multiplier question) =
      scaledNames multiplier ∘ questionTokens question := by
    funext place
    fin_cases place <;> exact (scaledNames_token multiplier _).symm
  rw [questionLesson, tokens, multipliedAnswer_scaled, ← scaledNames_token]
  rfl

attribute [local instance] fact97 in
/-- A map of the residues that keeps `a / b + c`, and takes no `b ≠ 0` to `0`, is the identity. -/
theorem eq_self_of_keeps_answer {names : ZMod 97 → ZMod 97}
    (nonzero : ∀ residue, residue ≠ 0 → names residue ≠ 0)
    (keeps : ∀ numerator denominator summand, denominator ≠ 0 →
      names (numerator / denominator + summand) =
        names numerator / names denominator + names summand) (residue : ZMod 97) :
    names residue = residue := by
  have one := nonzero 1 one_ne_zero
  have zero : names 0 = 0 := by
    have value := keeps 0 1 0 one_ne_zero
    rw [zero_div, add_zero, right_eq_add] at value
    exact (div_eq_zero_iff.1 value).resolve_right one
  have unit : names 1 = 1 := by
    have value := keeps 1 1 0 one_ne_zero
    rwa [div_one, add_zero, zero, add_zero, div_self one] at value
  have sums (first second : ZMod 97) : names (first + second) = names first + names second := by
    have value := keeps first 1 second one_ne_zero
    rwa [div_one, unit, div_one] at value
  have naturals (number : ℕ) : names number = number := by
    induction number with
    | zero => rw [Nat.cast_zero, zero]
    | succ number previous => rw [Nat.cast_succ, sums, previous, unit]
  rw [← ZMod.natCast_zmod_val residue, naturals]

attribute [local instance] fact97 in
/-- **No renaming but the identity carries the task `a / b + c` to itself.** If, under some new
names of the tokens, the window of every triple with its answer is again the window of a triple with
its answer, then the new names are the old ones. This is about the program's one table for `a`,
`b`, `c` and the answer. -/
theorem names_eq_refl_of_keeps_task {names : Equiv.Perm (Token (divisionShape shape).toShape)}
    (keeps : ∀ question, ∃ other, questionLesson answer other =
      (questionLesson answer question).renamed names) : names = Equiv.refl _ := by
  let residues := (Equiv.equivCongr (residueEquiv shape) (residueEquiv shape)).symm names
  have moved (residue : ZMod 97) : names (residueToken residue) = residueToken (residues residue) :=
    ((residueEquiv shape).apply_symm_apply _).symm
  have each (question : Question) : ∃ other : Question, other.1.1 = residues question.1.1 ∧
      (other.1.2 : ZMod 97) = residues question.1.2 ∧ other.2 = residues question.2 ∧
        answer other = residues (answer question) := by
    obtain ⟨other, same⟩ := keeps question
    have tokens := congrArg Lesson.tokens same
    exact ⟨other, residueToken_injective ((congrFun tokens 0).trans (moved _)),
      residueToken_injective ((congrFun tokens 1).trans (moved _)),
      residueToken_injective ((congrFun tokens 2).trans (moved _)),
      residueToken_injective ((congrArg Lesson.right same).trans (moved _))⟩
  have same := eq_self_of_keeps_answer (names := residues) (fun residue nonzero => by
    obtain ⟨other, _, unit, _⟩ := each ((0, Units.mk0 residue nonzero), 0)
    exact unit ▸ other.1.2.ne_zero) fun numerator denominator summand nonzero => by
      obtain ⟨other, first, second, third, right⟩ :=
        each ((numerator, Units.mk0 denominator nonzero), summand)
      rw [answer, first, second, third] at right
      exact right.symm
  refine Equiv.ext fun token => ?_
  obtain ⟨residue, rfl⟩ := residueToken_surjective token
  rw [moved, same]
  rfl

/-- **A map of the triples that renames their tokens and keeps the answers moves no triple.** So
neither `(a, b, c, q) → (m a, b, m c, m q)` nor `(a, b, c, q) → (m a, m b, c, q)` is a renaming of
the program's table, unless `m = 1`. -/
theorem move_eq_id_of_renames {names : Equiv.Perm (Token (divisionShape shape).toShape)}
    {move : Question → Question} (renames : ∀ question, questionLesson answer (move question) =
      (questionLesson answer question).renamed names) (question : Question) :
    move question = question := by
  have same := names_eq_refl_of_keeps_task fun question => ⟨move question, renames question⟩
  have tokens := congrArg Lesson.tokens (renames question)
  rw [same] at tokens
  exact Prod.ext (Prod.ext (residueToken_injective (congrFun tokens 0))
    (Units.ext (residueToken_injective (congrFun tokens 1))))
      (residueToken_injective (congrFun tokens 2))

/-! The witness: the names that stay the same keep the task. By the theorem no others do. -/

example := names_eq_refl_of_keeps_task (shape := trainedShape) (names := Equiv.refl _)
  fun question => ⟨question, rfl⟩

example (question : Question) := move_eq_id_of_renames (shape := trainedShape)
  (names := Equiv.refl _) (move := id) (fun _ => rfl) question

example (residue : ZMod 97) := eq_self_of_keeps_answer (names := id) (fun _ => id)
  (fun _ _ _ _ => rfl) residue

end Transformer.CapriMilli.Renaming
