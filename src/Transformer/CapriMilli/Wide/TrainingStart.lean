module

public import Transformer.CapriMilli.Wide.GrowthStart
public import Transformer.CapriMilli.Wide.TrainingAnswers

/-!
# A much wider Capri-Milli: the training from a random start

Target T9, the step from the law of the start to the training, for the network of
`experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, with one pass and one unit for
each question. All numbers are drawn as in `initial` of
`experiments/capri_milli_v2/capri_milli_v2.cu`: independent centered Gaussians for the table and the
matrices, offsets `0`, gains `1`. Then `silenced` sets `Out` of the blocks after the first and all
`Down` to zero by hand.

Almost every such start is ready for the first stage (`ae_stageReady_silenced`). So the training can
fail only for the starts at which nearly best writes are not enough, `¬ EnoughStages`, up to
probability zero (`exists_rate_not_stagesAnswer_le`). With a fixed number of channels above `97` and
any positive variances, enough blocks make this probability as small as one likes
(`exists_blocks_enoughStages`). It is a statement about the table only, so the number of blocks does
not depend on the number of units, and it is not computed. With `128` channels and the variance
`1 / 128` of the program, `27` blocks give the probability `1 / 900` (`twenty_seven_enoughStages`).
-/

@[expose] public section

open Filter MeasureTheory Topology
open Transformer.Capri (Channel Layer Row Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question card_question)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw undecayedStart)
open Transformer.Landscape.Neural (rmsNorm)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- **The training fails only where nearly best writes are not enough.** One pass, more channels
than the `97` classes, one unit for each question. For every law of the start with positive
variances, the starts from which the training of all blocks does not lead to right answers have at
most the probability of the starts for which nearly best writes are not enough. -/
theorem exists_rate_not_stagesAnswer_le (one_pass : shape.passes = 1) (room : 97 < shape.width)
    (units : 903264 ≤ shape.projectedWidth) {activationBound : ℝ}
    (bound_pos : 0 < activationBound) :
    ∃ rateBound > (0 : ℝ),
      ∀ downLaw : Layer (divisionShape shape).toShape → Measure (DownMatrix shape),
      (∀ block, downLaw block ≪ volume) → ∀ variance : Coordinate (divisionShape shape) → NNReal,
      (∀ coordinate, decays coordinate → 0 < variance coordinate) →
      initialLaw decays variance (undecayedStart (divisionShape shape)) {start |
          ¬ StagesAnswer activationBound rateBound downLaw (List.finRange shape.layers)
            (silenced start)} ≤
        initialLaw decays variance (undecayedStart (divisionShape shape)) {start |
          ¬ EnoughStages (silenced start)} := by
  obtain ⟨rateBound, rateBound_pos, answers⟩ := exists_rate_stagesAnswer one_pass room bound_pos
  refine ⟨rateBound, rateBound_pos, fun downLaw continuous variance variance_pos =>
    measure_mono_ae ?_⟩
  filter_upwards [ae_stageReady_silenced (card_question.trans_le units) bound_pos variance_pos]
    with start ready wrong enough
  exact wrong (answers downLaw continuous _ ready enough)

/-- **Enough blocks for a fixed number of channels.** Fix the numbers of heads and bands, with at
least `97` channels, and the variance of the table. For every probability `failure > 0` there is a
number of blocks from which on, for every network with one pass and any number of units, nearly best
writes are enough for all starts outside a set of at most that probability. -/
theorem exists_blocks_enoughStages (heads bands : ℕ+) (room : 97 ≤ (heads * (2 * bands) : ℕ))
    {tableVariance : NNReal} (variance_pos : 0 < tableVariance) {failure : ENNReal}
    (failure_ne : failure ≠ 0) : ∃ least : ℕ, ∀ shape : Shape, shape.heads = heads →
      shape.bands = bands → shape.passes = 1 → least ≤ shape.layers →
      ∀ (variance : Coordinate (divisionShape shape) → NNReal)
        (fixed : Coordinate (divisionShape shape) → ℝ),
      (∀ token channel, variance (.table token channel) = tableVariance) →
      initialLaw decays variance fixed {start | ¬ EnoughStages (silenced start)} ≤ failure := by
  obtain ⟨gap, gap_pos, small⟩ := exists_gap_tableLaw (vocabulary := 97)
    (channel := Fin heads × Fin 2 × Fin bands) (variance := fun _ _ => tableVariance)
    (fun _ _ => variance_pos) (by simpa using room) rowEps_pos failure_ne
  refine ⟨blockBound (heads * (2 * bands)) 97 gap, ?_⟩
  rintro shape rfl rfl one_pass many variance fixed same
  have law := initialLaw_map_table variance fixed
  simp only [same] at law
  have read := Measure.le_map_apply (μ := initialLaw decays variance fixed)
    measurable_table.aemeasurable
    {raw | ¬ Separated gap fun token => rmsNorm rowEps (raw token)}
  rw [law] at read
  refine (measure_mono ?_).trans (read.trans small)
  intro start wrong separated
  exact wrong (enoughStages_of_separated one_pass gap_pos separated many)

/-- **`27` blocks are enough for `128` channels** and the variance `1 / 128` of the table, up to the
probability `1 / 900`. -/
theorem twenty_seven_enoughStages (width : shape.width = 128) (one_pass : shape.passes = 1)
    (many : 27 ≤ (shape.layers : ℕ)) {variance : Coordinate (divisionShape shape) → NNReal}
    (table : ∀ token channel, variance (.table token channel) = 1 / 128)
    (fixed : Coordinate (divisionShape shape) → ℝ) :
    initialLaw decays variance fixed {start | ¬ EnoughStages (silenced start)} ≤ 1 / 900 := by
  refine (measure_mono ?_).trans
    (twenty_seven_blocks_answer_right width one_pass many table fixed)
  intro start wrong right
  refine wrong fun question base writes first adds near => ?_
  exact right (questionTokens question 2) _ (attentionWrite (silenced start) ⟨0, shape.layers.pos⟩ 2
    fun key => tableRow (silenced start) (questionTokens question key)) base writes
      (meanSquare_rmsNorm_lt rowEps_pos _).le first adds near

/-! The witnesses: the recorded shape with one unit for each question in place of `128`, and the
variances `1`. -/

example := exists_rate_not_stagesAnswer_le (shape := ⟨⟨97, 4, 16, 4, 3, some 903264⟩, 1⟩) rfl
  (by decide) (by decide) (activationBound := 6) (by norm_num)

example := exists_blocks_enoughStages 4 16 (by decide) one_pos (failure := 1 / 100) (by norm_num)

example := twenty_seven_enoughStages (shape := wideShape) rfl rfl le_rfl
  (variance := fun _ => 1 / 128) (fun _ _ => rfl) 0

end Transformer.CapriMilli.Wide
