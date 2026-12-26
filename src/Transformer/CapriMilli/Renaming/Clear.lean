module

public import Transformer.CapriMilli.Renaming.Kept

/-!
# Capri-Milli v3: with the quotient in the clear all waves are as likely

Source: the arms `clear-first` and `clear-second` of
`experiments/capri_milli_convergence/tracks/division-first.md` (commit `4184e7cee`, branch
`why-division-first`): the windows `x, b, c` and `a, x, c`
with `x = a / b`, asked `q = x + c`, with the network, the halves and the hidden pairs of the plain
runs. The theorems are not in the source.

With the quotient in the clear the task is a sum, and multiplication keeps sums. So the names keep
the task with the program's one table: `(x, b, c, q)` goes to `(m x, m b, m c, m q)`, and
`(a, x, c, q)` to `(m a, m x, m c, m q)`. After every update of either training all waves `k ≠ 0`
are as likely among the waves that a rule reads, for every rule that moves with the names
(`chance_wave_clearFirst`, `chance_wave_clearSecond`). The leading waves of the clock are such a
rule (`mem_clearFirstClock_scaled`, `mem_clearSecondClock_scaled`), and those of the table are
(`Waves`).

For the plain windows `a, b, c` this does not follow (`Tasks`).
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Landscape.Neural (silu)
open TwoBases (quotientOf)

variable {shape : Shape} {position : Type*} [Fintype position]

/-- The lesson of `clear-first`: the window `x, b, c` with `x = a / b`, asked `x + c`. -/
def clearFirstLesson (question : Question) : Lesson (divisionShape shape) 2 :=
  ⟨![residueToken (quotientOf question), residueToken (question.1.2 : ZMod 97),
    residueToken question.2], residueToken (answer question)⟩

/-- The lesson of `clear-second`: the window `a, x, c` with `x = a / b`, asked `x + c`. -/
def clearSecondLesson (question : Question) : Lesson (divisionShape shape) 2 :=
  ⟨![residueToken question.1.1, residueToken (quotientOf question), residueToken question.2],
    residueToken (answer question)⟩

/-- The triple `(m a, n b, m c)` with the quotient `(m / n) (a / b)`. -/
def movedQuestion (numerator denominator summand : (ZMod 97)ˣ) : Equiv.Perm Question :=
  ((Units.mulLeft numerator).prodCongr (Equiv.mulLeft denominator)).prodCongr
    (Units.mulLeft summand)

/-- Both numbers of a pair are multiplied. -/
def bothScaled (multiplier : (ZMod 97)ˣ) : Equiv.Perm (ZMod 97 × ZMod 97) :=
  (Units.mulLeft multiplier).prodCongr (Units.mulLeft multiplier)

attribute [local instance] fact97 in
theorem quotientOf_moved (multiplier denominator : (ZMod 97)ˣ) (question : Question) :
    quotientOf (movedQuestion (multiplier * denominator) denominator multiplier question) =
      multiplier * quotientOf question := by
  have nonzero := denominator.ne_zero
  have unit := question.1.2.ne_zero
  change ((multiplier * denominator : (ZMod 97)ˣ) : ZMod 97) * question.1.1 /
    ((denominator * question.1.2 : (ZMod 97)ˣ) : ZMod 97) =
      multiplier * (question.1.1 / (question.1.2 : ZMod 97))
  rw [Units.val_mul, Units.val_mul]
  field_simp

theorem pairOf_moved (multiplier denominator : (ZMod 97)ˣ) (question : Question) :
    pairOf (movedQuestion (multiplier * denominator) denominator multiplier question) =
      bothScaled multiplier (pairOf question) :=
  Prod.ext (quotientOf_moved multiplier denominator question) rfl

/-- When the quotient and the summand are multiplied, so is the answer. -/
theorem answer_moved (multiplier denominator : (ZMod 97)ˣ) (question : Question) :
    answer (movedQuestion (multiplier * denominator) denominator multiplier question) =
      multiplier * answer question := by
  change quotientOf _ + multiplier * question.2 = multiplier * (quotientOf question + question.2)
  rw [quotientOf_moved, mul_add]

theorem clearFirstLesson_moved (multiplier : (ZMod 97)ˣ) (question : Question) :
    clearFirstLesson (shape := shape)
        (movedQuestion (multiplier * multiplier) multiplier multiplier question) =
      (clearFirstLesson question).renamed (scaledNames multiplier) := by
  have tokens : (clearFirstLesson (shape := shape)
      (movedQuestion (multiplier * multiplier) multiplier multiplier question)).tokens =
        scaledNames multiplier ∘ (clearFirstLesson question).tokens := by
    funext place
    fin_cases place
    · exact (congrArg residueToken (quotientOf_moved multiplier multiplier question)).trans
        (scaledNames_token multiplier _).symm
    · exact (scaledNames_token multiplier _).symm
    · exact (scaledNames_token multiplier _).symm
  exact congrArg₂ Lesson.mk tokens ((congrArg residueToken
    (answer_moved multiplier multiplier question)).trans (scaledNames_token multiplier _).symm)

theorem clearSecondLesson_moved (multiplier : (ZMod 97)ˣ) (question : Question) :
    clearSecondLesson (shape := shape) (movedQuestion (multiplier * 1) 1 multiplier question) =
      (clearSecondLesson question).renamed (scaledNames multiplier) := by
  have tokens : (clearSecondLesson (shape := shape)
      (movedQuestion (multiplier * 1) 1 multiplier question)).tokens =
        scaledNames multiplier ∘ (clearSecondLesson question).tokens := by
    funext place
    fin_cases place
    · exact (congrArg (fun other : (ZMod 97)ˣ => residueToken ((other : ZMod 97) * question.1.1))
        (mul_one multiplier)).trans (scaledNames_token multiplier _).symm
    · exact (congrArg residueToken (quotientOf_moved multiplier 1 question)).trans
        (scaledNames_token multiplier _).symm
    · exact (scaledNames_token multiplier _).symm
  exact congrArg₂ Lesson.mk tokens ((congrArg residueToken
    (answer_moved multiplier 1 question)).trans (scaledNames_token multiplier _).symm)

/-- The leading waves of the clock of `clear-first` move with the names. -/
theorem mem_clearFirstClock_scaled (activation : ℝ → ℝ) (share : ℝ) (multiplier : (ZMod 97)ˣ)
    (weights : Weights (divisionShape shape)) (frequency : ZMod 97) :
    frequency ∈ leadingWaves share (clockReading activation clearFirstLesson residueToken answer
        (renamed (scaledNames multiplier) weights)) ↔
      multiplier * frequency ∈ leadingWaves share
        (clockReading activation clearFirstLesson residueToken answer weights) :=
  mem_leadingWaves_moved multiplier (clockReading_moved activation multiplier
    (clearFirstLesson_moved multiplier) (fun _ => (scaledNames_token _ _).symm)
      (answer_moved multiplier multiplier) weights) share frequency

/-- The leading waves of the clock of `clear-second` move with the names. -/
theorem mem_clearSecondClock_scaled (activation : ℝ → ℝ) (share : ℝ) (multiplier : (ZMod 97)ˣ)
    (weights : Weights (divisionShape shape)) (frequency : ZMod 97) :
    frequency ∈ leadingWaves share (clockReading activation clearSecondLesson residueToken answer
        (renamed (scaledNames multiplier) weights)) ↔
      multiplier * frequency ∈ leadingWaves share
        (clockReading activation clearSecondLesson residueToken answer weights) :=
  mem_leadingWaves_moved multiplier (clockReading_moved activation multiplier
    (clearSecondLesson_moved multiplier) (fun _ => (scaledNames_token _ _).symm)
      (answer_moved multiplier 1) weights) share frequency

variable {rule : Weights (divisionShape shape) → Set (ZMod 97)}

/-- **With the quotient in the place of `a` all waves are as likely**, with the program's one table,
after every update, for every recipe and every rule that moves with the names. -/
theorem chance_wave_clearFirst (moves : ∀ multiplier weights frequency,
      frequency ∈ rule (renamed (scaledNames multiplier) weights) ↔
        multiplier * frequency ∈ rule weights)
    (recipe : Recipe position) (step : ℕ) {first second : ZMod 97} (first_ne : first ≠ 0)
    (second_ne : second ≠ 0) :
    trainedChance recipe clearFirstLesson step (fun weights => first ∈ rule weights) =
      trainedChance recipe clearFirstLesson step fun weights => second ∈ rule weights :=
  chance_wave_eq_of_kept (fun multiplier => pairOf_moved multiplier multiplier)
    clearFirstLesson_moved moves recipe step first_ne second_ne

/-- **With the quotient in the place of `b` all waves are as likely**, in the same sense. -/
theorem chance_wave_clearSecond (moves : ∀ multiplier weights frequency,
      frequency ∈ rule (renamed (scaledNames multiplier) weights) ↔
        multiplier * frequency ∈ rule weights)
    (recipe : Recipe position) (step : ℕ) {first second : ZMod 97} (first_ne : first ≠ 0)
    (second_ne : second ≠ 0) :
    trainedChance recipe clearSecondLesson step (fun weights => first ∈ rule weights) =
      trainedChance recipe clearSecondLesson step fun weights => second ∈ rule weights :=
  chance_wave_eq_of_kept (fun multiplier => pairOf_moved multiplier 1)
    clearSecondLesson_moved moves recipe step first_ne second_ne

/-! The witnesses: the waves `1` and `5` among the leading ones of the clock, at the recorded shape
and with the recipe of the ten seeds. -/

example (places : ℕ → Fin 2048 → ℕ) := chance_wave_clearFirst (shape := trainedShape)
  (rule := fun weights => leadingWaves (1 / 40)
    (clockReading silu clearFirstLesson residueToken answer weights))
  (mem_clearFirstClock_scaled silu (1 / 40)) (recordedRecipe places) 441047 (first := 1)
  (second := 5) (by decide) (by decide)

example (places : ℕ → Fin 2048 → ℕ) := chance_wave_clearSecond (shape := trainedShape)
  (rule := fun weights => leadingWaves (1 / 40)
    (clockReading silu clearSecondLesson residueToken answer weights))
  (mem_clearSecondClock_scaled silu (1 / 40)) (recordedRecipe places) 441047 (first := 1)
  (second := 5) (by decide) (by decide)

/-! The witness for `chance_wave_eq_of_kept`: the first example, by the general theorem. -/

example (places : ℕ → Fin 2048 → ℕ) := chance_wave_eq_of_kept
  (fun multiplier => pairOf_moved multiplier multiplier)
  (clearFirstLesson_moved (shape := trainedShape)) (rule := fun weights => leadingWaves (1 / 40)
    (clockReading silu clearFirstLesson residueToken answer weights))
  (mem_clearFirstClock_scaled silu (1 / 40)) (recordedRecipe places) 441047 (first := 1)
  (second := 5) (by decide) (by decide)

/-! The witness for `chance_right_of_kept`: with the quotient in the place of `a` a triple and the
triple with the quotient, `b` and `c` negated are answered right with the same chance. -/

example (places : ℕ → Fin 2048 → ℕ) (question : Question) :
    trainedChance (recordedRecipe places) (clearFirstLesson (shape := trainedShape)) 441047
        (fun weights => RightOn silu weights
          (clearFirstLesson (movedQuestion (-1 * -1) (-1) (-1) question))) =
      trainedChance (recordedRecipe places) (clearFirstLesson (shape := trainedShape)) 441047
        fun weights => RightOn silu weights (clearFirstLesson question) :=
  chance_right_of_kept (fun multiplier => pairOf_moved multiplier multiplier)
    clearFirstLesson_moved (recordedRecipe places) 441047 (-1) question

end Transformer.CapriMilli.Renaming
