module

public import Transformer.CapriMilli.V3.ExistsNearby
public import Transformer.CapriMilli.Wide.GrowthSeparated
public import Transformer.CapriMilli.Wide.GrowthTable

/-!
# A much wider Capri-Milli: one gap for all but a small part of the tables

Almost every table has linearly independent rows (`GrowthTable.lean`), so its normalized rows are
separated by some gap (`GrowthSeparated.lean`), which depends on the table. The tables separated by
more than `1 / (n + 1)` are open sets that grow with `n` to a set of probability one. So for every
probability `failure > 0` one gap serves all tables outside a set of at most that probability
(`exists_gap_tableLaw`). The law of the table does not depend on the number of blocks, and neither
does the gap (`exists_gap_initialLaw`).

The network is that of `experiments/capri_milli_v3/capri_milli_v3.cu` on the division task, with the
initialization of `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`. Its table has `97` rows
and needs at least `97` channels here; the recorded runs have `128`. The gap is not computed in this
file.
-/

@[expose] public section

open MeasureTheory
open Transformer.Capri (Channel Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Landscape.Neural (meanSquare rmsNorm)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw initialLaw_pos_of_mem_nhds
  undecayedStart)

namespace Transformer.CapriMilli.Wide

/-- **One gap for all but a small part of the tables.** For every probability `failure > 0` some
`gap > 0` separates the normalized rows of all tables outside a set of at most that probability. -/
theorem exists_gap_tableLaw {vocabulary : ℕ} {channel : Type*} [Fintype channel]
    {variance : Fin vocabulary → channel → NNReal}
    (variance_pos : ∀ token index, 0 < variance token index)
    (room : vocabulary ≤ Fintype.card channel) {eps : ℝ} (eps_pos : 0 < eps) {failure : ENNReal}
    (failure_ne : failure ≠ 0) : ∃ gap > 0,
      tableLaw variance {raw | ¬ Separated gap fun token => rmsNorm eps (raw token)} ≤ failure := by
  set good : ℕ → Set (Fin vocabulary → channel → ℝ) := fun count =>
    {raw | ∀ target, ∃ direction : channel → ℝ, meanSquare direction ≤ 1 ∧ ∀ answer ≠ target,
      1 / ((count : ℝ) + 1) < ∑ index, direction index *
        (rmsNorm eps (raw target) index - rmsNorm eps (raw answer) index)}
  have good_open (count : ℕ) : IsOpen (good count) := isOpen_strictlySeparated eps_pos _
  have good_mono : Monotone good := fun fewer more le raw member target =>
    let ⟨direction, direction_le, separates⟩ := member target
    ⟨direction, direction_le, fun answer other =>
      (one_div_le_one_div_of_le (by positivity) (by gcongr)).trans_lt (separates answer other)⟩
  have covers : tableLaw variance (⋃ count, good count) = 1 := by
    refine (mem_ae_iff_prob_eq_one (.iUnion fun count => (good_open count).measurableSet)).1 ?_
    filter_upwards [ae_linearIndependent_tableLaw variance_pos room] with raw independent
    obtain ⟨gap, gap_pos, separated⟩ :=
      exists_separated (linearIndependent_rmsNorm eps_pos independent)
    obtain ⟨count, small⟩ := exists_nat_one_div_lt gap_pos
    exact Set.mem_iUnion.2 ⟨count, fun target =>
      let ⟨direction, direction_le, separates⟩ := separated target
      ⟨direction, direction_le, fun answer other => small.trans_le (separates answer other)⟩⟩
  rw [good_mono.measure_iUnion] at covers
  have below : 1 - failure < ⨆ count, tableLaw variance (good count) := by
    rw [covers]
    exact ENNReal.sub_lt_self ENNReal.one_ne_top one_ne_zero failure_ne
  obtain ⟨count, large⟩ := lt_iSup_iff.1 below
  have outside : {raw | ¬ Separated (1 / ((count : ℝ) + 1)) fun token => rmsNorm eps (raw token)} ⊆
      (good count)ᶜ := fun raw apart member => apart fun target =>
    let ⟨direction, direction_le, separates⟩ := member target
    ⟨direction, direction_le, fun answer other => (separates answer other).le⟩
  refine ⟨1 / ((count : ℝ) + 1), by positivity, (measure_mono outside).trans ?_⟩
  rw [prob_compl_eq_one_sub (good_open count).measurableSet]
  exact tsub_le_iff_left.2 (tsub_le_iff_right.1 large.le)

variable {shape : Shape}

/-- **For almost every start the normalized rows of the table are separated by some gap**, if there
are at least as many channels as the `97` classes. -/
theorem ae_exists_separated (room : 97 ≤ shape.width)
    {variance : Coordinate (divisionShape shape) → NNReal}
    (variance_pos : ∀ coordinate, decays coordinate → 0 < variance coordinate)
    (fixed : Coordinate (divisionShape shape) → ℝ) :
    ∀ᵐ weights ∂initialLaw decays variance fixed, ∃ gap > 0, Separated gap (tableRow weights) := by
  have rows : ∀ᵐ raw ∂(initialLaw decays variance fixed).map (fun weights token channel =>
      weights (.table token channel)), LinearIndependent ℝ raw := by
    rw [initialLaw_map_table]
    exact ae_linearIndependent_tableLaw (vocabulary := 97)
      (fun token channel => variance_pos (.table token channel) rfl)
        (by rw [card_channel]; exact room)
  filter_upwards [ae_of_ae_map measurable_table.aemeasurable rows] with weights independent
  exact exists_separated (linearIndependent_rmsNorm rowEps_pos independent)

/-- **The gap does not depend on the number of blocks.** Fix the shape up to its number of blocks,
with at least as many channels as the `97` classes, and the variances of the table. For every
probability `failure > 0` there is one `gap > 0` such that at every number of blocks the rows of the
table are separated by `gap` for all starts outside a set of at most that probability. -/
theorem exists_gap_initialLaw (shape : Shape) (room : 97 ≤ shape.width)
    {tableVariance : Token (divisionShape shape).toShape → Channel (divisionShape shape).toShape →
      NNReal} (variance_pos : ∀ token channel, 0 < tableVariance token channel) {failure : ENNReal}
    (failure_ne : failure ≠ 0) : ∃ gap > 0, ∀ (blocks : ℕ+)
      (variance : Coordinate (divisionShape { shape with layers := blocks }) → NNReal)
      (fixed : Coordinate (divisionShape { shape with layers := blocks }) → ℝ),
      (∀ token channel, variance (.table token channel) = tableVariance token channel) →
      initialLaw decays variance fixed {weights | ¬ Separated gap (tableRow weights)} ≤
        failure := by
  obtain ⟨gap, gap_pos, small⟩ := exists_gap_tableLaw (vocabulary := 97) variance_pos
    (by rw [card_channel]; exact room) rowEps_pos failure_ne
  refine ⟨gap, gap_pos, fun blocks variance fixed same => ?_⟩
  have law := initialLaw_map_table variance fixed
  rw [show (fun token channel => variance (.table token channel)) = tableVariance from
    funext fun token => funext fun channel => same token channel] at law
  have read := Measure.le_map_apply (μ := initialLaw decays variance fixed)
    measurable_table.aemeasurable
    {raw | ¬ Separated gap fun token => rmsNorm rowEps (raw token)}
  rw [law] at read
  exact read.trans small

/-! The witnesses: the recorded shape with `128` channels, and variances `1`. -/

example := exists_gap_tableLaw (vocabulary := 2) (channel := Fin 2) (variance := fun _ _ => 1)
  (fun _ _ => one_pos) le_rfl one_pos (failure := 1 / 100) (by norm_num)

example := ae_exists_separated (shape := trainedShape) (by rw [width_trainedShape]; norm_num)
  (variance := 1) (fun _ _ => one_pos) 0

example := exists_gap_initialLaw trainedShape (by rw [width_trainedShape]; norm_num)
  (tableVariance := 1) (fun _ _ => one_pos) (failure := 1 / 100) (by norm_num)

end Transformer.CapriMilli.Wide
