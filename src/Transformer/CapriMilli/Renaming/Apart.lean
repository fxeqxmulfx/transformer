module

public import Transformer.CapriMilli.Renaming.Clear

/-!
# Capri-Milli v3: with rows of its own for `b` all waves of `a / b + c` are as likely

Source: `experiments/capri_milli_convergence/tracks/clock-waves.md` (commit `53e4a9965`, branch
`why-clock-waves`): "For `m ≠ 0`, `(a, b, c, q) → (m a, b, m c, m q)` maps the table on itself and
the wave `k` on `k / m` […] So the law of the whole run is the same after the map, and each of the
48 frequencies wins with one probability." This is no program of the repository. It is the recorded
one with the smallest change that we know of for which the quoted sentence is true.

The denominators get rows of their own: the table has `194` rows, `a`, `c` and the answer `q` are
the tokens `0` to `96`, and `b` is the token `97 + b` (`apartLesson`). Everything else, the network,
the halves, the hidden pairs and AdamW, stays, and the loss runs over all `194` tokens. Now the
names can multiply `a`, `c` and `q` by `m` and leave `b` alone (`apartNames`), so the task is kept
(`apartLesson_moved`), and after every update all waves `k ≠ 0` are as likely among the waves that a
rule reads (`chance_wave_apart`).

So what keeps the recorded network from this symmetry is the tie between the rows of `b` and the
others. How much the tie matters in a run is a question for an experiment. The two programs differ
in `97` rows of the table more, which are also candidates for the answer, and in nothing else.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Capri (Channel Token)
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Landscape.Neural (silu)

variable {shape : Shape} {position : Type*} [Fintype position]

/-- The network with two tokens for each residue, one as a denominator and one for all else. -/
abbrev apartShape (shape : Shape) : Shape := { shape with vocab := 194, context := 3 }

/-- The first `97` tokens are the residues as numerators, summands and answers, the last `97` the
residues as denominators. -/
def apartToken (shape : Shape) : ZMod 97 ⊕ ZMod 97 ≃ Token (apartShape shape).toShape :=
  (finSumFinEquiv : Fin 97 ⊕ Fin 97 ≃ Fin 194)

/-- The token of a residue as a numerator, a summand or an answer. -/
def plainToken (residue : ZMod 97) : Token (apartShape shape).toShape :=
  apartToken shape (.inl residue)

/-- The names that multiply the first `97` tokens and leave the denominators alone. -/
def apartNames (multiplier : (ZMod 97)ˣ) : Equiv.Perm (Token (apartShape shape).toShape) :=
  Equiv.equivCongr (apartToken shape) (apartToken shape)
    (Equiv.sumCongr (Units.mulLeft multiplier) (Equiv.refl _))

theorem apartNames_plain (multiplier : (ZMod 97)ˣ) (residue : ZMod 97) :
    apartNames multiplier (plainToken residue : Token (apartShape shape).toShape) =
      plainToken (multiplier * residue) :=
  congrArg (fun place => apartToken shape
    (Equiv.sumCongr (Units.mulLeft multiplier) (Equiv.refl _) place))
      ((apartToken shape).symm_apply_apply (.inl residue))

theorem apartNames_denominator (multiplier : (ZMod 97)ˣ) (residue : ZMod 97) :
    apartNames multiplier (apartToken shape (.inr residue)) = apartToken shape (.inr residue) :=
  congrArg (fun place => apartToken shape
    (Equiv.sumCongr (Units.mulLeft multiplier) (Equiv.refl _) place))
      ((apartToken shape).symm_apply_apply (.inr residue))

/-- The window `a, b, c` with the token of `b` among the denominators, asked `a / b + c`. -/
def apartLesson (question : Question) : Lesson (apartShape shape) 2 :=
  ⟨![plainToken question.1.1, apartToken shape (.inr (question.1.2 : ZMod 97)),
    plainToken question.2], plainToken (answer question)⟩

/-- **The names keep the task**: `(a, b, c, q)` goes to `(m a, b, m c, m q)`. -/
theorem apartLesson_moved (multiplier : (ZMod 97)ˣ) (question : Question) :
    apartLesson (shape := shape) (movedQuestion (multiplier * 1) 1 multiplier question) =
      (apartLesson question).renamed (apartNames multiplier) := by
  have tokens : (apartLesson (shape := shape)
      (movedQuestion (multiplier * 1) 1 multiplier question)).tokens =
        apartNames multiplier ∘ (apartLesson question).tokens := by
    funext place
    fin_cases place
    · exact (congrArg (fun other : (ZMod 97)ˣ => plainToken ((other : ZMod 97) * question.1.1))
        (mul_one multiplier)).trans (apartNames_plain multiplier _).symm
    · exact (congrArg (fun other : (ZMod 97)ˣ => apartToken shape (.inr (other : ZMod 97)))
        (one_mul question.1.2)).trans (apartNames_denominator multiplier _).symm
    · exact (apartNames_plain multiplier _).symm
  exact congrArg₂ Lesson.mk tokens ((congrArg plainToken
    (answer_moved multiplier 1 question)).trans (apartNames_plain multiplier _).symm)

/-- The leading waves of the first `97` rows move with the names. -/
theorem mem_apartTable_moved (share : ℝ) (multiplier : (ZMod 97)ˣ)
    (weights : Weights (apartShape shape)) (frequency : ZMod 97) :
    frequency ∈ leadingWaves share (fun residue =>
        tableRow (renamed (apartNames multiplier) weights) (plainToken residue)) ↔
      multiplier * frequency ∈ leadingWaves share fun residue =>
        tableRow weights (plainToken residue) :=
  mem_leadingWaves_moved multiplier (fun residue =>
    (congrArg (tableRow _) (apartNames_plain multiplier residue).symm).trans
      (tableRow_renamed (apartNames multiplier) weights (plainToken residue))) share frequency

/-- The leading waves of the clock move with the names. -/
theorem mem_apartClock_moved (activation : ℝ → ℝ) (share : ℝ) (multiplier : (ZMod 97)ˣ)
    (weights : Weights (apartShape shape)) (frequency : ZMod 97) :
    frequency ∈ leadingWaves share (clockReading activation apartLesson plainToken answer
        (renamed (apartNames multiplier) weights)) ↔
      multiplier * frequency ∈ leadingWaves share
        (clockReading activation apartLesson plainToken answer weights) :=
  mem_leadingWaves_moved multiplier (clockReading_moved activation multiplier
    (apartLesson_moved multiplier) (fun _ => (apartNames_plain _ _).symm)
      (answer_moved multiplier 1) weights) share frequency

/-- **With rows of its own for `b` all waves are as likely for `a / b + c`.** After every update of
the training, for every recipe and every rule that reads waves from the weights and moves with the
names, any two waves other than the constant have the same chance, over the start and the shuffles.
The recorded network has one table for `a`, `b`, `c` and `q`, and for it this is not proved. -/
theorem chance_wave_apart {rule : Weights (apartShape shape) → Set (ZMod 97)}
    (moves : ∀ multiplier weights frequency,
      frequency ∈ rule (renamed (apartNames multiplier) weights) ↔
        multiplier * frequency ∈ rule weights)
    (recipe : Recipe position) (step : ℕ) {first second : ZMod 97} (first_ne : first ≠ 0)
    (second_ne : second ≠ 0) :
    trainedChance recipe apartLesson step (fun weights => first ∈ rule weights) =
      trainedChance recipe apartLesson step fun weights => second ∈ rule weights :=
  chance_wave_eq_of_kept (fun multiplier => pairOf_moved multiplier 1) apartLesson_moved moves
    recipe step first_ne second_ne

/-! The witnesses: the waves `1` and `5` among the leading ones of the clock and of the table, with
the blocks of the recorded shape and the recipe of the ten seeds. -/

example (places : ℕ → Fin 2048 → ℕ) := chance_wave_apart (shape := trainedShape)
  (rule := fun weights => leadingWaves (1 / 40)
    (clockReading silu apartLesson plainToken answer weights))
  (mem_apartClock_moved silu (1 / 40)) (recordedRecipe places) 441047 (first := 1) (second := 5)
  (by decide) (by decide)

example (places : ℕ → Fin 2048 → ℕ) := chance_wave_apart (shape := trainedShape)
  (rule := fun weights =>
    leadingWaves (1 / 40) fun residue => tableRow weights (plainToken residue))
  (mem_apartTable_moved (1 / 40)) (recordedRecipe places) 441047 (first := 1) (second := 5)
  (by decide) (by decide)

end Transformer.CapriMilli.Renaming
