module

public import Transformer.CapriMilli.Wide.GrowthNetwork
public import Transformer.CapriMilli.Wide.TrainingStage

/-!
# A much wider Capri-Milli: all stages one after another

Target T9, the induction over the blocks, in the network of
`experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, with one pass.

`EnoughStages` is what target T9c gives for a table of the start: whatever writes the blocks add to
the row that a question has after the first attention, if every write is within `1 / (4 blocks)` of
the best, the right class ends with the strictly largest product. It reads only the table and the
attention of the first block, which no stage changes. It holds for a table whose rows are separated
by some gap, if there are enough blocks (`enoughStages_of_separated`).

`exists_rate_stagesAnswer`: if the network is ready for the first stage and has this property, then
the training of all blocks in their order ends with a network that answers all `903264` questions
right (`StagesAnswer`). The induction carries that the network is ready for the next stage and that
each trained block has a nearly best write. After the last stage these writes are the steps of the
row `stageRow`, and its products with the rows of the table are the logits of the network
(`questionLogits_eq`).
-/

@[expose] public section

open Filter MeasureTheory Topology
open Transformer.Capri (Channel Inner Layer Row Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer card_question)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw isProbabilityMeasure_initialLaw
  undecayedStart)
open Transformer.Landscape.Neural (crossEntropy meanSquare tiedReadout)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- **Nearly best writes are enough for this table and this first attention**: for every question,
if each block adds a write to its row whose loss is within `1 / (4 blocks)` of the best write of
mean square at most `1`, then after all blocks the right class has the strictly largest score. -/
def EnoughStages (weights : Weights (divisionShape shape)) : Prop :=
  ∀ question, ∀ base writes : ℕ → Row (divisionShape shape).toShape ℝ,
    base 0 = attendedRow weights ⟨0, shape.layers.pos⟩ question →
    (∀ stage, base (stage + 1) = addScaled (divisionShape shape) (base stage) (writes stage)) →
    (∀ stage < (shape.layers : ℕ), ∀ write : Row (divisionShape shape).toShape ℝ,
      meanSquare write ≤ 1 →
      crossEntropy (scoresAfter (writeScale (divisionShape shape)) (tableRow weights) (base stage)
          (writes stage)) (residueToken (answer question)) ≤
        crossEntropy (scoresAfter (writeScale (divisionShape shape)) (tableRow weights) (base stage)
          write) (residueToken (answer question)) + 1 / (4 * (shape.layers : ℕ))) →
    ∀ other ≠ residueToken (answer question),
      tiedReadout (tableRow weights) (base shape.layers) other <
        tiedReadout (tableRow weights) (base shape.layers) (residueToken (answer question))

/-- **A separated table and enough blocks.** The number of blocks is `blockBound` of the gap. -/
theorem enoughStages_of_separated (one_pass : shape.passes = 1)
    {weights : Weights (divisionShape shape)} {gap : ℝ} (gap_pos : 0 < gap)
    (separated : Separated gap (tableRow weights))
    (many : blockBound shape.width 97 gap ≤ shape.layers) : EnoughStages weights := by
  have scale : writeScale (divisionShape shape) = 1 / √(2 * (shape.layers : ℕ)) :=
    writeScale_eq_of_passes one_pass
  intro question base writes start adds near other different
  obtain ⟨direction, direction_le, separates⟩ := separated (residueToken (answer question))
  refine score_lt_of_crossEntropy_lt_log_two (direction_stages_suffice (base := base)
    (writes := writes) (blocks := shape.layers) Fintype.card_pos gap_pos ?_
    (fun token => (meanSquare_rmsNorm_lt rowEps_pos _).le)
    direction_le separates ?_ (fun stage channel => by rw [adds, ← scale]; rfl)
    (by rw [← scale]; exact near)) different
  · rw [card_channel, Fintype.card_fin]
    exact many
  · rw [start]
    exact meanSquare_afterAttention_le _ _ _ _

/-- **The training of all blocks, from a start that is ready.** One pass, more channels than the
`97` classes. Below a rate that depends on the shape and the bound of the activation only: for
weights that are ready for the first stage and for which nearly best writes are enough, and for all
laws of the starts of `Down` without a singular part, the training of all blocks in their order ends
with a network that answers every question right. -/
theorem exists_rate_stagesAnswer (one_pass : shape.passes = 1) (room : 97 < shape.width)
    {activationBound : ℝ} (bound_pos : 0 < activationBound) :
    ∃ rateBound > (0 : ℝ),
      ∀ downLaw : Layer (divisionShape shape).toShape → Measure (DownMatrix shape),
      (∀ block, downLaw block ≪ volume) → ∀ weights : Weights (divisionShape shape),
      StageReady activationBound weights 0 → EnoughStages weights →
      StagesAnswer activationBound rateBound downLaw (List.finRange shape.layers) weights := by
  obtain ⟨rateBound, rateBound_pos, one_stage⟩ := exists_rate_stage one_pass room bound_pos
  refine ⟨rateBound, rateBound_pos, fun downLaw continuous => ?_⟩
  have layers_pos : (0 : ℝ) < (shape.layers : ℕ) := by exact_mod_cast shape.layers.pos
  have last (weights : Weights (divisionShape shape))
      (ready : StageReady activationBound weights shape.layers) (enough : EnoughStages weights)
      (nearly : ∀ block, NearlyBest activationBound (1 / (4 * (shape.layers : ℕ))) weights block)
      (question : Question) : LargestLogit activationBound weights question := by
    intro other different
    rw [questionLogits_eq one_pass ready.silent]
    refine enough question (fun stage => stageRow activationBound weights stage question)
      (fun stage => if inside : stage < shape.layers then
        written rowEps (unitsOn activationBound weights ⟨stage, inside⟩
          (stageRow activationBound weights stage)) (downOf weights ⟨stage, inside⟩) question
        else 0) rfl (fun stage => ?_) (fun stage inside write write_le => ?_) other different
    · by_cases inside : stage < shape.layers
      · simp only [dite_eq_left inside, stageRow_succ inside]
        rfl
      · simp only [dite_eq_right inside, stageRow]
        funext channel
        simp [addScaled]
    · simp only [dite_eq_left inside]
      exact nearly ⟨stage, inside⟩ question write write_le
  have all (count : ℕ) : ∀ (stage : ℕ) (weights : Weights (divisionShape shape)),
      stage + count = shape.layers → StageReady activationBound weights stage →
      EnoughStages weights → (∀ block : Layer (divisionShape shape).toShape, block.val < stage →
        NearlyBest activationBound (1 / (4 * (shape.layers : ℕ))) weights block) →
      StagesAnswer activationBound rateBound downLaw
        ((List.finRange shape.layers).drop stage) weights := by
    induction count with
    | zero =>
      rintro stage weights rfl ready enough nearly
      rw [List.drop_of_length_le (by simp)]
      exact last weights ready enough fun block => nearly block block.isLt
    | succ count inductive_step =>
      intro stage weights total ready enough nearly
      have inside : stage < shape.layers := by omega
      rw [List.drop_eq_getElem_cons (by simpa using inside), List.getElem_finRange]
      obtain ⟨decayBound, decayBound_pos, reaches⟩ :=
        one_stage weights ⟨stage, inside⟩ ready (1 / (4 * (shape.layers : ℕ))) (by positivity)
      refine ⟨decayBound, decayBound_pos, fun decay decay_pos decay_lt rate rate_pos rate_lt =>
        (continuous _).ae_le ((reaches decay decay_pos decay_lt rate rate_pos rate_lt).mono
          fun start found => ⟨found.1, found.2.mono fun stop after => ?_⟩)⟩
      refine inductive_step (stage + 1) _ (by omega) after.1 enough fun block before => ?_
      rcases Nat.lt_succ_iff_lt_or_eq.1 before with earlier | same
      · exact (nearly block earlier).withDown_later earlier _
      · obtain rfl : block = ⟨stage, inside⟩ := Fin.ext same
        exact after.2
  exact fun weights ready enough => all shape.layers 0 weights (Nat.zero_add _) ready enough
    fun _ before => absurd before (Nat.not_lt_zero _)

/-! The witnesses: the shape of the recorded runs with one unit for each question and with as many
blocks as the gap of its table asks for. Almost every start is ready for the first stage, and the
tables with this gap have probability at least `1 / 2`, so some start has both properties. -/

private abbrev manyBlocks (blocks : ℕ+) : Shape := ⟨⟨97, 4, 16, blocks, 3, some 903264⟩, 1⟩

private theorem exists_ready_separated : ∃ gap > 0, ∃ blocks : ℕ+,
    ∃ weights : Weights (divisionShape (manyBlocks blocks)),
      blockBound (manyBlocks blocks).width 97 gap ≤ (manyBlocks blocks).layers ∧
        StageReady 6 weights 0 ∧ Separated gap (tableRow weights) := by
  obtain ⟨gap, gap_pos, small⟩ := exists_gap_initialLaw (manyBlocks 1) (by decide)
    (tableVariance := 1) (fun _ _ => one_pos) (failure := 1 / 2) (by norm_num)
  set blocks : ℕ+ := (blockBound 128 97 gap).succPNat
  set law := initialLaw decays 1 (undecayedStart (divisionShape (manyBlocks blocks)))
  have := isProbabilityMeasure_initialLaw decays 1
    (undecayedStart (divisionShape (manyBlocks blocks)))
  have ready : law {start | ¬ StageReady 6 (silenced start) 0} = 0 :=
    ae_stageReady_silenced (shape := manyBlocks blocks) card_question.le
      (activationBound := 6) (by norm_num) (variance := 1) fun _ _ => one_pos
  have separated : law {start | ¬ Separated gap (tableRow start)} ≤ 1 / 2 :=
    small blocks 1 (undecayedStart (divisionShape (manyBlocks blocks))) fun _ _ => rfl
  by_contra! none
  have whole : law Set.univ ≤ 1 / 2 + 0 := by
    refine (measure_mono fun start _ => ?_).trans
      ((measure_union_le _ _).trans (add_le_add separated ready.le))
    by_cases first : StageReady 6 (silenced start) 0
    · exact .inl (none gap gap_pos blocks (silenced start) (Nat.le_succ _) first)
    · exact .inr first
  rw [measure_univ] at whole
  norm_num at whole

example : ∃ blocks : ℕ+, ∃ weights : Weights (divisionShape (manyBlocks blocks)),
    EnoughStages weights :=
  let ⟨_, gap_pos, blocks, weights, many, _, separated⟩ := exists_ready_separated
  ⟨blocks, weights, enoughStages_of_separated rfl gap_pos separated many⟩

example : ∃ blocks : ℕ+, ∃ weights : Weights (divisionShape (manyBlocks blocks)),
    ∃ rateBound > 0, StagesAnswer 6 rateBound (fun _ => volume) (List.finRange blocks) weights :=
  let ⟨_, gap_pos, blocks, weights, many, ready, separated⟩ := exists_ready_separated
  let ⟨rateBound, rateBound_pos, answers⟩ := exists_rate_stagesAnswer (shape := manyBlocks blocks)
    rfl (show 97 < 128 by decide) (activationBound := 6) (by norm_num)
  ⟨blocks, weights, rateBound, rateBound_pos, answers _ (fun _ => .rfl) weights ready
    (enoughStages_of_separated rfl gap_pos separated many)⟩

end Transformer.CapriMilli.Wide
