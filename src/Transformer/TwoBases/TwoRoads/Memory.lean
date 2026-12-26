module

public import Transformer.TwoBases.TwoRoads.Race

/-!
# A memory that takes away a share of what is left to learn

Source: `experiments/capri_milli_convergence/tracks/roads.md`. The network learns some triples by
rote while the score stands still. With others in their place 0 of 12 runs add by a rule, on the
same triples 12 of 12 do: "the triples known by rote help the wave off the ground". "How they help,
nothing here shows."

The memory is a third term beside the two roads. It has learnt a share of what the guess of the
standstill misses at each question, and leaves the rest to the roads (`leftScores`).

* `line_common_even`, `line_other_even`: if it leaves the same share everywhere, the steepest line
  of each road is still one, and both gains shrink by that share. The Legendre line stays `√2` times
  as steep as that of a sine.
* `mean_leftScores`: if it is a random one that leaves each question to the roads with one and the
  same chance, the pull on any fixed scores shrinks so on average.

This never helps the other road. With a weight decay it can even cost that road its growth while the
common one still grows (`EvenMemory`), and that is against the direction of the runs. So taking away
an even share of what is left to learn does not explain them.

**What this does not say.** The memory stands still here and has no weights of its own. That it
takes part in the building of either table is not in this model. For a random memory only the mean
over the draws is shown, for scores that do not depend on the draw: which line is the steepest one
for a single draw is not.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace
open Transformer.Grokking.FlatSpectrum.DivisionSum (Pair Question fact97)
open Transformer.TwoBases.Standstill (missed)

attribute [local instance] fact97

/-- What a memory leaves to the two roads, if it leaves the share `left` at each question. -/
noncomputable def leftScores (left : Question → ℝ) : Scores :=
  WithLp.toLp 2 fun place => left place.1 * missed place.1 place.2

/-- What some scores hold of it. -/
lemma inner_leftScores (left : Question → ℝ) (scores : Scores) : ⟪leftScores left, scores⟫_ℝ =
    ∑ question, left question *
      ∑ candidate, missed question candidate * scores (question, candidate) := by
  rw [PiLp.inner_apply, Fintype.sum_prod_type]
  refine sum_congr rfl fun question _ => ?_
  rw [mul_sum]
  refine sum_congr rfl fun candidate _ => ?_
  change scores (question, candidate) * (left question * missed question candidate) = _
  ring

lemma leftScores_const (share : ℝ) : leftScores (fun _ => share) = share • missedScores := rfl

variable {Weight Score : Type*} [NormedAddCommGroup Weight] [InnerProductSpace ℝ Weight]
  [NormedAddCommGroup Score] [InnerProductSpace ℝ Score] {units : Weight → Score} {rest : Score}
  {gain : ℝ} {mode : Weight}

/-- A steepest line for something to learn is one for a share of it. -/
lemma IsLine.share (line : IsLine units rest gain mode) {share : ℝ} (nonneg : 0 ≤ share) :
    IsLine units (share • rest) (share * gain) mode where
  smooth := line.smooth
  products := line.products
  short := line.short
  weak weight := by
    rw [real_inner_smul_left, mul_assoc]
    exact mul_le_mul_of_nonneg_left (line.weak weight) nonneg
  long := line.long
  holds := by rw [real_inner_smul_left, line.holds]
  one := line.one

variable {k l : Type*} [Fintype k] [Fintype l]

section Lines

variable [DecidableEq k] [DecidableEq l] {share : ℝ}

/-- **Beside an even memory the Legendre symbol is still a steepest line of the common road**, and
its gain is the share that is left of `√9312`. -/
theorem line_common_even (nonneg : 0 ≤ share) (here : k) :
    IsLine (commonScores (k := k)) (leftScores fun _ => share) (share * √9312)
      (legendreWeights here) := by
  rw [leftScores_const]
  exact (line_common here).share nonneg

/-- **Beside an even memory each sine is still a steepest line of the other road**, and its gain is
the same share of `√4656`. -/
theorem line_other_even {wave : ZMod 97} (wave_ne : wave ≠ 0) (nonneg : 0 ≤ share) (here : l) :
    IsLine (otherScores (l := l)) (leftScores fun _ => share) (share * √4656)
      (sineWeights wave here) := by
  rw [leftScores_const]
  exact (line_other wave_ne here).share nonneg

/-- Beside a memory of half of everything the common road is still the steeper one. -/
example : ∃ common other : ℝ, 0 < other ∧ other < common ∧
    IsLine (commonScores (k := Fin 2)) (leftScores fun _ => 1 / 2) common (legendreWeights 0) ∧
      IsLine (otherScores (l := Fin 2)) (leftScores fun _ => 1 / 2) other (sineWeights 4 0) :=
  ⟨1 / 2 * √9312, 1 / 2 * √4656, by positivity,
    mul_lt_mul_of_pos_left (Real.sqrt_lt_sqrt (by norm_num) (by norm_num)) (by norm_num),
    line_common_even (by norm_num) 0, line_other_even (by decide) (by norm_num) 0⟩

end Lines

/-- **A random memory that leaves each question with the same chance does the same on average**, for
the pull on any scores. The memories are drawn with the weights `chance`. -/
theorem mean_leftScores {draw : Type*} [Fintype draw] (chance : draw → ℝ)
    (left : draw → Question → ℝ) {share : ℝ}
    (even : ∀ question, ∑ which, chance which * left which question = share) (scores : Scores) :
    ∑ which, chance which * ⟪leftScores (left which), scores⟫_ℝ =
      share * ⟪missedScores, scores⟫_ℝ := by
  simp only [inner_leftScores, inner_missedScores, mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun question _ => ?_
  rw [sum_comm]
  refine sum_congr rfl fun candidate _ => ?_
  rw [← even question, sum_mul]
  exact sum_congr rfl fun which _ => by ring

/-- One of two memories by the toss of a coin, that of the questions with `c = 0` and that of all
others: half of the pull is left on average. -/
example (here : Fin 2) : ∑ which : Bool, 1 / 2 * ⟪leftScores (fun question =>
      if (question.2 = 0) = (which = true) then (0 : ℝ) else 1), commonScores
        (legendreWeights here)⟫_ℝ = 1 / 2 * √9312 := by
  rw [mean_leftScores (fun _ => 1 / 2) (share := 1 / 2) _ (fun question => ?_),
    inner_missedScores_legendreWeights]
  rw [Fintype.sum_bool]
  by_cases zero : question.2 = 0 <;> simp [zero]

end Transformer.TwoBases.TwoRoads
