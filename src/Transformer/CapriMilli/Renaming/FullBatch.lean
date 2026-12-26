module

public import Transformer.CapriMilli.Renaming.Multiplied

/-!
# Capri-Milli v3: the full batch on a random half

Source: `experiments/capri_milli_mixed/src/data.rs`, `Divide::new` and `Divide::hiding`;
`experiments/capri_milli_v3/capri_milli_v3.cu`, `check_hidden_pairs`: "keeps every triple once and
the halves' sizes, and trains on no triple of a hidden pair". No run of the program sees the full
batch; the theorems of `V3` on the full batch have it, and here it is a recipe like the others.

The seen half has no triple twice (`nodup_seenHalf`) and none of a hidden pair
(`not_isHidden_of_mem_seenHalf`). With a window for each of its `451632` places, the loss of every
update is the mean loss over the set of the seen triples (`batchLoss_fullBatch`), and the run is
AdamW on the field `programFieldWith` of this random set (`trainedPath_fullBatch`). So all theorems
of this folder on a `Recipe` hold for it, `chance_multiplied` among them.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Grokking.Protocol (Hyper)
open Grokking.Protocol.AdamConvergence (coordinateDecay scheduledAdamRun)
open Landscape.Neural (crossEntropy meanCrossEntropy silu)

variable {shape : Shape} {item : Type*}

/-- The recipe that shows all seen triples at every update. -/
def fullBatch (activation : ℝ → ℝ) (rates : ℕ → ℝ) (hyper : Hyper) (count : ℕ) :
    Recipe (Fin 451632) :=
  ⟨activation, rates, hyper, count, fun _ place => place⟩

/-- The rearrangement leaves items out and keeps the order of the rest. -/
theorem keptHalf_sublist (chosen : item → Bool) (items : List item) :
    (keptHalf chosen items).Sublist items := by
  have parts := (List.filter_sublist (p := fun one => !chosen one)
    (l := items.take (items.length / 2))).append ((List.drop_sublist
      (((items.drop (items.length / 2)).filter fun one => !chosen one).length -
        ((items.take (items.length / 2)).filter chosen).length) _).trans
          (List.filter_sublist (p := fun one => !chosen one)
            (l := items.drop (items.length / 2))))
  rwa [List.take_append_drop] at parts

/-- **No triple is seen twice.** -/
theorem nodup_seenHalf (count : ℕ) (draw : Shuffle × PairShuffle) :
    (seenHalf count draw).Nodup :=
  (List.nodup_ofFn.2 draw.1.injective).sublist (keptHalf_sublist _ _)

/-- **No triple of a hidden pair is seen.** -/
theorem not_isHidden_of_mem_seenHalf {count : ℕ} {draw : Shuffle × PairShuffle}
    {question : Question} (seen : question ∈ seenHalf count draw) :
    isHidden count draw.2 question = false := by
  simp only [seenHalf, keptHalf, List.mem_append] at seen
  rcases seen with first | second
  · simpa using (List.mem_filter.1 first).2
  · simpa using (List.mem_filter.1 (List.mem_of_mem_drop second)).2

theorem sum_getD (items : List item) {size : ℕ} (length : items.length = size) (other : item)
    (value : item → ℝ) :
    ∑ place : Fin size, value (items.getD place other) = (items.map value).sum := by
  subst length
  rw [← Fin.sum_univ_fun_getElem]
  exact Finset.sum_congr rfl fun place _ => congrArg value (List.getD_eq_getElem _ _ place.isLt)

/-- The mean loss over a list without repetitions is that over its set. -/
theorem mean_getD [DecidableEq item] {category : Type*} [Fintype category] {items : List item}
    (nodup : items.Nodup) {size : ℕ} (length : items.length = size) (other : item)
    (logits : item → category → ℝ) (target : item → category) :
    meanCrossEntropy Finset.univ (fun place : Fin size => logits (items.getD place other))
        (fun place => target (items.getD place other)) =
      meanCrossEntropy items.toFinset logits target := by
  unfold meanCrossEntropy
  rw [sum_getD items length other fun one => crossEntropy (logits one) (target one),
    Finset.card_univ, Fintype.card_fin, List.toFinset_card_of_nodup nodup, length,
    List.sum_toFinset _ nodup]

/-- **The loss of the full batch is the mean loss over the set of the seen triples.** -/
theorem batchLoss_fullBatch {count : ℕ} (few : count ≤ 4704) (activation : ℝ → ℝ)
    (draw : Shuffle × PairShuffle) (step : ℕ) :
    batchLoss activation (trainingBatches (questionLesson (shape := shape) answer) count
        (fun _ (place : Fin 451632) => place) draw step) =
      meanLossWith activation (seenHalf count draw).toFinset :=
  funext fun parameters => mean_getD (nodup_seenHalf count draw) (length_seenHalf few draw)
    (draw.1 0) (questionLogitsWith activation (WithLp.ofLp parameters))
      fun question => residueToken (answer question)

/-- **The training on the full batch is AdamW on the field of the seen triples**, the field that the
theorems of `V3` on the full batch have. -/
theorem trainedPath_fullBatch {count : ℕ} (few : count ≤ 4704) (activation : ℝ → ℝ)
    (rates : ℕ → ℝ) (hyper : Hyper) (draw : Shuffle × PairShuffle)
    (start : Weights (divisionShape shape)) (step : ℕ) :
    trainedPath (fullBatch activation rates hyper count) (questionLesson answer) draw start step =
      (scheduledAdamRun rates (coordinateDecay hyper.decay decays) hyper.beta1 hyper.beta2
        hyper.eps (fun _ => programFieldWith activation (seenHalf count draw).toFinset) start
          step).params := by
  have fields (update : ℕ) : batchField activation (trainingBatches
      (questionLesson (shape := shape) answer) count (fun _ (place : Fin 451632) => place) draw
        update) = programFieldWith activation (seenHalf count draw).toFinset := by
    unfold batchField programFieldWith
    rw [batchLoss_fullBatch few]
  change (scheduledAdamRun rates _ _ _ _ (fun update => batchField activation (trainingBatches
    (questionLesson (shape := shape) answer) count (fun _ (place : Fin 451632) => place) draw
      update)) start step).params = _
  rw [funext fields]
  rfl

/-! The witnesses: `500` hidden pairs, the recorded shape and constants. -/

example (draw : Shuffle × PairShuffle) (start : Weights trainedShape) (step : ℕ) :=
  trainedPath_fullBatch (shape := trainedShape) (count := 500) (by norm_num) silu
    (fun _ => 1 / 100) (trainedHyper (1 / 100)) draw start step

example (multiplier : (ZMod 97)ˣ) (step : ℕ) := chance_right_multiplied (shape := trainedShape)
  multiplier (fullBatch silu (fun _ => 1 / 100) (trainedHyper (1 / 100)) 0) step

example (draw : Shuffle × PairShuffle) (question : Question)
    (seen : question ∈ (seenHalf 500 draw).toFinset) :=
  not_isHidden_of_mem_seenHalf (List.mem_toFinset.1 seen)

example := mean_getD (items := [(2 : ℕ), 3, 5]) (by decide) (size := 3) rfl 0
  (fun number (category : Fin 2) => (number * category.val : ℝ)) fun number => Fin.ofNat 2 number

example := sum_getD [2, 3, 5] (size := 3) rfl 0 fun number : ℕ => (number : ℝ)

example (draw : Shuffle × PairShuffle) := batchLoss_fullBatch (shape := trainedShape) (count := 500)
  (by norm_num) silu draw 1

end Transformer.CapriMilli.Renaming
