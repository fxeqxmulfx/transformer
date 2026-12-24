module

public import Transformer.CapriMilli.Wide.JointBlocksLow
public import Transformer.CapriMilli.Wide.TrainingWidths

/-!
# A much wider Capri-Milli, all weights trained together: how many blocks give a low loss

`LowAfterStages threshold` (`JointBlocksLow.lean`) holds from some number of blocks on, for all
starts but a part as small as one likes:

* `exists_blocks_low`, for fixed numbers of heads and bands and any variance of the table;
* `exists_blocks_low_everyWidth`, one number of blocks for all widths from `97` on, with the
  variance `1 / width` of the program. A wide table is balanced (`lowAfterStages_of_balanced`), and
  the narrow shapes are finitely many (`exists_blocks_everyWidth`).

Sources: `experiments/capri_milli_v3/capri_milli_v3.cu` for the network with one pass, and
`initial` of `experiments/capri_milli_v2/capri_milli_v2.cu`, which v3 shares, for the table. `Out`
is zero in every block after the first, by hand. The number of blocks is not computed.
-/

@[expose] public section

open MeasureTheory
open Transformer.Capri (Channel Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (answer)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw)
open Transformer.Landscape.Neural (rmsNorm)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- For fixed numbers of heads and bands enough blocks do, for all starts but a small part. -/
theorem exists_blocks_low (heads bands : ℕ+) (room : 97 ≤ (heads * (2 * bands) : ℕ))
    {tableVariance : NNReal} (variance_pos : 0 < tableVariance) {failure : ENNReal}
    (failure_ne : failure ≠ 0) {threshold : ℝ} (threshold_pos : 0 < threshold) :
    ∃ least : ℕ, ∀ shape : Shape, shape.heads = heads →
      shape.bands = bands → shape.passes = 1 → least ≤ shape.layers →
      ∀ (variance : Coordinate (divisionShape shape) → NNReal)
        (fixed : Coordinate (divisionShape shape) → ℝ),
      (∀ token channel, variance (.table token channel) = tableVariance) →
      initialLaw decays variance fixed {start | ¬ LowAfterStages threshold (silenced start)} ≤
        failure := by
  obtain ⟨gap, gap_pos, small⟩ := exists_gap_tableLaw (vocabulary := 97)
    (channel := Fin heads × Fin 2 × Fin bands) (variance := fun _ _ => tableVariance)
    (fun _ _ => variance_pos) (by simpa using room) rowEps_pos failure_ne
  set most : ℝ := 4 * (heads * (2 * bands) : ℕ) + Real.log (2 * (97 : ℕ) / threshold) with most_eq
  refine ⟨⌈2 * (most / gap) ^ 2⌉₊, ?_⟩
  rintro shape rfl rfl one_pass many variance fixed same
  have law := initialLaw_map_table variance fixed
  simp only [same] at law
  have read := Measure.le_map_apply (μ := initialLaw decays variance fixed)
    measurable_table.aemeasurable
    {raw | ¬ Separated gap fun token => rmsNorm rowEps (raw token)}
  rw [law] at read
  refine (measure_mono ?_).trans (read.trans small)
  intro start wrong separated
  have large : 2 * (most / gap) ^ 2 ≤ (shape.layers : ℕ) := Nat.ceil_le.1 many
  refine wrong (lowAfterStages_of_separated one_pass threshold_pos gap_pos.le separated
    (fun question token => start_deficit_le Fintype.card_pos ?_ (meanSquare_rmsNorm_lt rowEps_pos
      _).le (meanSquare_rmsNorm_lt rowEps_pos _).le) ?_)
  · exact meanSquare_afterAttention_le _ _ _ _
  · rw [card_channel]
    change most ≤ _
    exact (div_le_iff₀ gap_pos).1 (Real.le_sqrt_of_sq_le (by linarith))

/-- The number of blocks that `lowAfterStages_of_balanced` asks for. It does not depend on the
width. -/
noncomputable def lowBlocks (threshold : ℝ) : ℕ :=
  ⌈2 * (4 / 3 * (16 + |Real.log (2 * (97 : ℕ) / threshold)|)) ^ 2⌉₊

/-- **On a balanced table one number of blocks does at every width** from `97` on. -/
theorem lowAfterStages_of_balanced (one_pass : shape.passes = 1) (room : 97 ≤ shape.width)
    {threshold : ℝ} (threshold_pos : 0 < threshold) (many : lowBlocks threshold ≤ shape.layers)
    {weights : Weights (divisionShape shape)}
    (balanced : Balanced (1 / 4 * (1 / (shape.width : ℝ))) (4 * (1 / (shape.width : ℝ))) (1 / 256)
      fun (token : Token (divisionShape shape).toShape)
        (channel : Channel (divisionShape shape).toShape) => weights (.table token channel)) :
    LowAfterStages threshold weights := by
  have width_pos : (0 : ℝ) < shape.width := by
    exact_mod_cast (show 0 < 97 by decide).trans_le room
  have count : Fintype.card (Channel (divisionShape shape).toShape) = shape.width := card_channel _
  have separated := balanced.separated Fintype.card_pos rowEps_pos (by positivity)
  have unit := one_le_keptSize_mul room
  rw [count] at separated
  set size := keptSize rowEps (1 / shape.width) * shape.width with size_eq
  set extra := Real.log (2 * (97 : ℕ) / threshold) with extra_eq
  have scale : writeScale (divisionShape shape) = 1 / √(2 * (shape.layers : ℕ)) :=
    writeScale_eq_of_passes one_pass
  have layers_one : (1 : ℝ) ≤ (shape.layers : ℕ) := by exact_mod_cast shape.layers.pos
  have large : 2 * (4 / 3 * (16 + |extra|)) ^ 2 ≤ (shape.layers : ℕ) := Nat.ceil_le.1 many
  have steps : 4 / 3 * (16 + |extra|) ≤ √((shape.layers : ℕ) / 2) :=
    Real.le_sqrt_of_sq_le (by linarith)
  refine lowAfterStages_of_separated one_pass threshold_pos (by positivity) separated
    (deficit := 16 * size) (fun question token => ?_) ?_
  · have := balanced.start_behind_le Fintype.card_pos rowEps_pos (by positivity)
      (scale := writeScale (divisionShape shape)) (writeScale_pos _).le (by
        rw [scale]
        exact (div_le_one (by positivity)).2 (Real.one_le_sqrt.2 (by linarith)))
      (token := questionTokens question 2)
      (first := attentionWrite weights ⟨0, shape.layers.pos⟩ 2
        fun key => tableRow weights (questionTokens question key))
      (meanSquare_rmsNorm_lt rowEps_pos _).le (fun _ => rfl) token (residueToken (answer question))
    rwa [count] at this
  · have := mul_le_mul_of_nonneg_right steps (by positivity : 0 ≤ 3 / 4 * size)
    nlinarith [abs_nonneg extra, le_abs_self extra]

/-- **One number of blocks for all widths.** From this number on, for every network with one pass,
at least `97` channels and any number of units, whose table starts with the variance `1 / width`,
nearly best writes bring the loss of every question below `threshold`, for all starts outside a set
of at most the probability `failure`. -/
theorem exists_blocks_low_everyWidth {failure : ENNReal} (failure_ne : failure ≠ 0) {threshold : ℝ}
    (threshold_pos : 0 < threshold) :
    ∃ least : ℕ, ∀ shape : Shape, 97 ≤ shape.width → shape.passes = 1 → least ≤ shape.layers →
      ∀ (variance : Coordinate (divisionShape shape) → NNReal)
        (fixed : Coordinate (divisionShape shape) → ℝ),
      (∀ token channel, variance (.table token channel) = 1 / shape.width) →
      initialLaw decays variance fixed {start | ¬ LowAfterStages threshold (silenced start)} ≤
        failure :=
  exists_blocks_everyWidth (property := fun _ => LowAfterStages threshold) failure_ne
    (lowBlocks threshold) (fun _ one_pass room many _ =>
      lowAfterStages_of_balanced one_pass room threshold_pos many) fun heads bands room =>
        exists_blocks_low heads bands room (by
          have : (0 : NNReal) < ((heads * (2 * bands) : ℕ) : NNReal) := by
            exact_mod_cast (show 0 < 97 by decide).trans_le room
          positivity) failure_ne threshold_pos

/-! The witnesses, with the threshold `1 / 1000000`. -/

example : ∃ bands blocks : ℕ+, ∃ weights : Weights (divisionShape (oneHead bands blocks)),
    LowAfterStages (1 / 1000000) weights :=
  let ⟨bands, room, weights, balanced⟩ :=
    exists_balanced_weights (lowBlocks (1 / 1000000)).succPNat
  ⟨bands, _, weights,
    lowAfterStages_of_balanced rfl room (by norm_num) (Nat.le_succ _) balanced⟩

example := exists_blocks_low 4 16 (by decide) one_pos (failure := 1 / 100) (by norm_num)
  (threshold := 1 / 1000000) (by norm_num)

example := exists_blocks_low_everyWidth (failure := 1 / 100) (by norm_num)
  (threshold := 1 / 1000000) (by norm_num)

end Transformer.CapriMilli.Wide
