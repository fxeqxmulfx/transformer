module

public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchMilliZero
public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchPartners
public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchThreeStates

/-!
# Capri-Milli v3: a checkpoint at which all seen triples have one gradient has learned nothing

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference` and `train_division`.

Let the gradient of the loss of a single triple `a, b, c` in all numbers of the network be the same
for all seen triples, of which there are at least `103015`; the program sees `451632`. Then on every
seen triple all 97 classes have the logit `0`, and the mean loss is `log 97`, that of a uniform
guess (`logits_eq_zero_of_common_slopes`, `meanLoss_eq_log_of_common_slopes`). This holds for every
shape, every number of passes and every activation bound.

The triple has two seen partners whose answers `r₁`, `r₂` none of the three reads
(`exists_partners`). At the rows of `r₁` and `r₂` the gradients of the three are those of a readout
alone (`questionSlopes_table`), and they agree, so the last state of all three is `0`
(`states_eq_zero_of_common_slopes`).

A run on batches of independently drawn windows can converge only to such a checkpoint:
`MinibatchMilliRun`.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Transformer.CapriMilli.V3
open Transformer.Capri (rowEps)
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer)
open Transformer.Landscape.Neural (crossEntropy)

variable {shape : Shape}

/-- A question without a residue among its tokens does not read its row. -/
lemma questionTokens_ne {question : Question} {residue : ZMod 97} (unread : ¬Reads question residue)
    (position : Fin 3) : questionTokens (shape := shape) question position ≠
      CapriMilli.V3.residueToken residue := by
  simp only [Reads, not_or] at unread
  fin_cases position
  · exact fun equal => unread.1 (CapriMilli.V3.residueToken_injective equal)
  · exact fun equal => unread.2.1 (CapriMilli.V3.residueToken_injective equal)
  · exact fun equal => unread.2.2 (CapriMilli.V3.residueToken_injective equal)

/-- **A checkpoint at which all seen triples have one gradient has learned nothing**: the logits of
every seen triple are zero, if at least `103015` triples are seen. -/
theorem logits_eq_zero_of_common_slopes {activationBound : ℝ} {seen : Finset Question}
    (many : 103015 ≤ seen.card) {weights : Weights (divisionShape shape)}
    (common : ∀ first ∈ seen, ∀ second ∈ seen, questionSlopes activationBound first weights =
      questionSlopes activationBound second weights) {question : Question}
    (member : question ∈ seen) :
    questionLogits activationBound weights question = 0 := by
  obtain ⟨first, first_seen, second, second_seen, different, first_other, second_other, unread⟩ :=
    exists_partners many question
  have seen_all : ∀ sample, ![first, second, question] sample ∈ seen := fun sample => by
    fin_cases sample <;> assumption
  have zero := states_eq_zero_of_common_slopes rowEps_pos
    (fun token channel => weights (.table token channel))
    (one := CapriMilli.V3.residueToken (answer first))
    (two := CapriMilli.V3.residueToken (answer second))
    (third := CapriMilli.V3.residueToken (answer question))
    (CapriMilli.V3.residueToken_injective.ne different)
    (CapriMilli.V3.residueToken_injective.ne first_other)
    (CapriMilli.V3.residueToken_injective.ne second_other)
    (fun sample => questionLogits activationBound weights (![first, second, question] sample))
    (fun sample => CapriMilli.V3.hidden activationBound weights
      (questionTokens (![first, second, question] sample)) 2) (fun name either one two entry => by
      have answers : ∀ sample, ![CapriMilli.V3.residueToken (answer first),
          CapriMilli.V3.residueToken (answer second), CapriMilli.V3.residueToken (answer question)]
          sample = CapriMilli.V3.residueToken (shape := shape)
            (answer (![first, second, question] sample)) := fun sample => by
        fin_cases sample <;> rfl
      have unread_name : ∀ sample position,
          questionTokens (![first, second, question] sample) position ≠ name := fun sample => by
        rcases either with rfl | rfl
        · exact questionTokens_ne (unread sample).1
        · exact questionTokens_ne (unread sample).2
      rw [answers, answers, ← questionSlopes_table activationBound _ weights (unread_name one),
        ← questionSlopes_table activationBound _ weights (unread_name two),
        common _ (seen_all one) _ (seen_all two)])
  funext name
  exact Finset.sum_eq_zero fun channel _ => by
    rw [show CapriMilli.V3.hidden activationBound weights (questionTokens question) 2 channel = 0
      from zero 2 channel, zero_mul]

/-- **Such a checkpoint has the training loss `log 97`**, that of a uniform guess. -/
theorem meanLoss_eq_log_of_common_slopes {activationBound : ℝ} {seen : Finset Question}
    (many : 103015 ≤ seen.card) {weights : Weights (divisionShape shape)}
    (common : ∀ first ∈ seen, ∀ second ∈ seen, questionSlopes activationBound first weights =
      questionSlopes activationBound second weights) :
    meanLoss activationBound seen (WithLp.toLp 2 weights) = Real.log 97 := by
  have count : (seen.card : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (by omega)
  have each : ∀ question ∈ seen, questionLoss activationBound weights question = Real.log 97 :=
    fun question member => by
      simp [questionLoss, logits_eq_zero_of_common_slopes many common member, crossEntropy]
  rw [meanLoss_eq, Finset.sum_congr rfl each, Finset.sum_const, nsmul_eq_mul,
    mul_div_cancel_left₀ _ count]

/-! The witness: the zero checkpoint at the trained shape, critical for every triple
(`questionSlopes_zero`). The set of all triples is large enough. -/

example (question : Question) := logits_eq_zero_of_common_slopes (shape := trainedShape)
  (activationBound := 6) (seen := (Finset.univ : Finset Question))
  (by rw [Finset.card_univ, Grokking.FlatSpectrum.DivisionSum.card_question]; norm_num)
    (weights := 0)
  (fun _ _ _ _ => by rw [questionSlopes_zero, questionSlopes_zero]) (question := question)
  (by simp only [Finset.mem_univ])

example := meanLoss_eq_log_of_common_slopes (shape := trainedShape) (activationBound := 6)
  (seen := Finset.univ)
  (by rw [Finset.card_univ, Grokking.FlatSpectrum.DivisionSum.card_question]; norm_num)
    (weights := 0)
  fun _ _ _ _ => by rw [questionSlopes_zero, questionSlopes_zero]

end Transformer.Grokking.Protocol.AdamConvergence
