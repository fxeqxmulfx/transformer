module

public import Mathlib.Data.PNat.Interval
public import Transformer.CapriMilli.Wide.GrowthWidthBlocks
public import Transformer.CapriMilli.Wide.TrainingStart

/-!
# A much wider Capri-Milli: one number of blocks for all widths

`exists_blocks_enoughStages` (`TrainingStart.lean`) has a number of blocks for each number of
channels. For the table of the program, `initial` of
`experiments/capri_milli_v2/capri_milli_v2.cu`, whose numbers have the variance `1 / width`, one
number of blocks serves all widths from `97` on (`exists_blocks_enoughStages_everyWidth`):

* a wide table is balanced except with a probability that tends to `0` as the width grows
  (`GrowthLong.lean`), and on a balanced table `1800` blocks are enough at every width
  (`enoughStages_of_balanced`);
* below the width where that probability is small enough there are finitely many pairs of numbers of
  heads and bands, and each has its number of blocks. The largest of these and `1800` is the number.

The argument works for any property of the start that all balanced tables have
(`exists_blocks_everyWidth`).

The number is not computed. The network has one pass, as in `GrowthNetwork.lean`, and `Out` is zero
in every block after the first.
-/

@[expose] public section

open MeasureTheory
open Transformer.Capri (Channel Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw)
open Transformer.Landscape.Neural (rmsNorm)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- **On a balanced table `1800` blocks are enough at every width** from `97` on. -/
theorem enoughStages_of_balanced (one_pass : shape.passes = 1) (room : 97 ≤ shape.width)
    (many : 1800 ≤ (shape.layers : ℕ)) {weights : Weights (divisionShape shape)}
    (balanced : Balanced (1 / 4 * (1 / (shape.width : ℝ))) (4 * (1 / (shape.width : ℝ))) (1 / 256)
      fun (token : Token (divisionShape shape).toShape)
        (channel : Channel (divisionShape shape).toShape) => weights (.table token channel)) :
    EnoughStages weights := by
  have scale : writeScale (divisionShape shape) = 1 / √(2 * (shape.layers : ℕ)) :=
    writeScale_eq_of_passes one_pass
  have width_pos : (0 : ℝ) < shape.width := by
    exact_mod_cast (show 0 < 97 by decide).trans_le room
  have count : Fintype.card (Channel (divisionShape shape).toShape) = shape.width := card_channel _
  intro question base writes start adds near other different
  exact score_lt_of_crossEntropy_lt_log_two (balanced.stages_loss_lt (base := base)
    (writes := writes) (token := questionTokens question 2) (blocks := shape.layers)
    (first := attentionWrite weights ⟨0, shape.layers.pos⟩ 2
      fun key => tableRow weights (questionTokens question key))
    Fintype.card_pos rowEps_pos (by positivity)
    (by rw [count, Fintype.card_fin]; exact log_classes_le room) many
    (meanSquare_rmsNorm_lt rowEps_pos _).le
    (fun channel => by rw [start, ← scale]; rfl) (fun stage channel => by rw [adds, ← scale]; rfl)
    (by rw [← scale]; exact near)) different

/-- **From a balanced table to every width.** Let `property` hold for every balanced table of at
least `97` channels once there are `count` blocks. For the numbers of heads and bands one at a time,
let it hold from some number of blocks on, except with a probability of at most `failure`. Then one
number of blocks does for all widths, except with a probability of at most `failure`: the narrow
shapes are finitely many, and a wide table is balanced. -/
theorem exists_blocks_everyWidth {property : ∀ shape : Shape, Weights (divisionShape shape) → Prop}
    {failure : ENNReal} (failure_ne : failure ≠ 0) (count : ℕ)
    (wide_holds : ∀ shape : Shape, shape.passes = 1 → 97 ≤ shape.width → count ≤ shape.layers →
      ∀ weights : Weights (divisionShape shape), Balanced (1 / 4 * (1 / (shape.width : ℝ)))
        (4 * (1 / (shape.width : ℝ))) (1 / 256) (fun (token : Token (divisionShape shape).toShape)
          (channel : Channel (divisionShape shape).toShape) => weights (.table token channel)) →
        property shape weights)
    (each : ∀ heads bands : ℕ+, 97 ≤ (heads * (2 * bands) : ℕ) → ∃ least : ℕ, ∀ shape : Shape,
      shape.heads = heads → shape.bands = bands → shape.passes = 1 → least ≤ shape.layers →
      ∀ (variance : Coordinate (divisionShape shape) → NNReal)
        (fixed : Coordinate (divisionShape shape) → ℝ),
      (∀ token channel, variance (.table token channel) =
        1 / ((heads * (2 * bands) : ℕ) : NNReal)) →
      initialLaw decays variance fixed {start | ¬ property shape (silenced start)} ≤ failure) :
    ∃ least : ℕ, ∀ shape : Shape, 97 ≤ shape.width → shape.passes = 1 → least ≤ shape.layers →
      ∀ (variance : Coordinate (divisionShape shape) → NNReal)
        (fixed : Coordinate (divisionShape shape) → ℝ),
      (∀ token channel, variance (.table token channel) = 1 / shape.width) →
      initialLaw decays variance fixed {start | ¬ property shape (silenced start)} ≤ failure := by
  obtain ⟨wide, balanced⟩ := exists_channels_balanced 97 failure_ne
  choose! least enough using each
  set narrow : Finset (ℕ+ × ℕ+) :=
    Finset.Icc 1 wide.succPNat ×ˢ Finset.Icc 1 wide.succPNat
  refine ⟨max count (narrow.sup fun pair => least pair.1 pair.2), fun shape room one_pass many
    variance fixed table => ?_⟩
  by_cases large : wide ≤ shape.width
  · have law := initialLaw_map_table variance fixed
    simp only [table] at law
    have read := Measure.le_map_apply (μ := initialLaw decays variance fixed)
      measurable_table.aemeasurable {raw | ¬ Balanced (1 / 4 * (1 / (shape.width : ℝ)))
        (4 * (1 / (shape.width : ℝ))) (1 / 256) raw}
    have width_pos : (0 : NNReal) < shape.width := by
      exact_mod_cast (show 0 < 97 by decide).trans_le room
    have bound := tableLaw_not_balanced_le (token := Token (divisionShape shape).toShape)
      (channel := Channel (divisionShape shape).toShape) (variance := 1 / shape.width)
      (by positivity)
    rw [law] at read
    push_cast at bound
    rw [card_channel, Fintype.card_fin] at bound
    refine (measure_mono ?_).trans (read.trans (bound.trans (balanced shape.width large)))
    intro start wrong right
    exact wrong (wide_holds shape one_pass room ((le_max_left _ _).trans many) _ right)
  · have width_eq : (shape.heads * (2 * shape.bands) : ℕ) = shape.width := rfl
    have member : (shape.heads, shape.bands) ∈ narrow := by
      have heads_le : (shape.heads : ℕ) ≤ shape.width :=
        Nat.le_mul_of_pos_right _ (Nat.mul_pos two_pos shape.bands.pos)
      have bands_le : (shape.bands : ℕ) ≤ shape.width :=
        (Nat.le_mul_of_pos_left _ two_pos).trans (Nat.le_mul_of_pos_left _ shape.heads.pos)
      simp only [narrow, Finset.mem_product, Finset.mem_Icc, one_le, true_and]
      exact ⟨PNat.coe_le_coe _ _ |>.1 (by rw [Nat.succPNat_coe]; omega),
        PNat.coe_le_coe _ _ |>.1 (by rw [Nat.succPNat_coe]; omega)⟩
    exact enough shape.heads shape.bands room shape rfl rfl one_pass
      ((Finset.le_sup (f := fun pair : ℕ+ × ℕ+ => least pair.1 pair.2) member).trans
        ((le_max_right _ _).trans many)) variance fixed table

/-- **One number of blocks for all widths.** For every probability `failure > 0` there is a number
of blocks from which on, for every network with one pass, at least `97` channels and any number of
units, whose table starts with the variance `1 / width`, nearly best writes are enough for all
starts outside a set of at most that probability. -/
theorem exists_blocks_enoughStages_everyWidth {failure : ENNReal} (failure_ne : failure ≠ 0) :
    ∃ least : ℕ, ∀ shape : Shape, 97 ≤ shape.width → shape.passes = 1 → least ≤ shape.layers →
      ∀ (variance : Coordinate (divisionShape shape) → NNReal)
        (fixed : Coordinate (divisionShape shape) → ℝ),
      (∀ token channel, variance (.table token channel) = 1 / shape.width) →
      initialLaw decays variance fixed {start | ¬ EnoughStages (silenced start)} ≤ failure :=
  exists_blocks_everyWidth (property := fun _ => EnoughStages) failure_ne 1800
    (fun _ one_pass room many _ => enoughStages_of_balanced one_pass room many) fun heads bands
      room => exists_blocks_enoughStages heads bands room (by
        have : (0 : NNReal) < ((heads * (2 * bands) : ℕ) : NNReal) := by
          exact_mod_cast (show 0 < 97 by decide).trans_le room
        positivity) failure_ne

/-- One head with as many bands as it takes, for the witnesses of balanced tables. -/
abbrev oneHead (bands blocks : ℕ+) : Shape := ⟨⟨97, 1, bands, blocks, 3, none⟩, 1⟩

/-- Balanced tables exist: almost all wide tables are balanced. -/
theorem exists_balanced_weights (blocks : ℕ+) : ∃ bands : ℕ+, 97 ≤ (oneHead bands blocks).width ∧
    ∃ weights : Weights (divisionShape (oneHead bands blocks)),
      Balanced (1 / 4 * (1 / ((oneHead bands blocks).width : ℝ)))
        (4 * (1 / ((oneHead bands blocks).width : ℝ))) (1 / 256)
        fun (token : Token (divisionShape (oneHead bands blocks)).toShape)
          (channel : Channel (divisionShape (oneHead bands blocks)).toShape) =>
            weights (.table token channel) := by
  obtain ⟨wide, balanced⟩ := exists_channels_balanced 97 (failure := 1 / 2) (by norm_num)
  set shape := oneHead (wide + 97).succPNat blocks with shape_eq
  have width_eq : shape.width = 1 * (2 * (wide + 97 + 1)) := rfl
  have width_pos : (0 : NNReal) < shape.width := by exact_mod_cast (show 0 < shape.width by omega)
  have bound := tableLaw_not_balanced_le (token := Token (divisionShape shape).toShape)
    (channel := Channel (divisionShape shape).toShape) (variance := 1 / shape.width) (by positivity)
  rw [card_channel, Fintype.card_fin] at bound
  have half := bound.trans (balanced shape.width (by omega))
  refine ⟨_, show 97 ≤ shape.width by omega, ?_⟩
  by_contra! none
  have empty
      (raw : Token (divisionShape shape).toShape → Channel (divisionShape shape).toShape → ℝ) :
      ¬ Balanced (1 / 4 * ((1 / shape.width : NNReal) : ℝ)) (4 * ((1 / shape.width : NNReal) : ℝ))
        (1 / 256) raw := fun right => none (fun coordinate => match coordinate with
      | .table token channel => raw token channel
      | _ => 0) (by push_cast at right; exact right)
  simp only [empty, not_false_eq_true, Set.ofPred_true, measure_univ] at half
  norm_num at half

/-! The witnesses: a balanced table, and the probability `1 / 100`. -/

example : ∃ bands : ℕ+, ∃ weights : Weights (divisionShape (oneHead bands 1800)),
    EnoughStages weights :=
  let ⟨bands, room, weights, balanced⟩ := exists_balanced_weights 1800
  ⟨bands, weights, enoughStages_of_balanced rfl room le_rfl balanced⟩

example := exists_blocks_enoughStages_everyWidth (failure := 1 / 100) (by norm_num)

end Transformer.CapriMilli.Wide
