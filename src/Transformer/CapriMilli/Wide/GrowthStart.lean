module

public import Transformer.CapriMilli.Wide.GrowthBlocks
public import Transformer.CapriMilli.Wide.GrowthNetwork

/-!
# A much wider Capri-Milli: 27 stages for the table of the program

`twenty_seven_blocks_answer_right`: take the table and the scale of the writes of
`experiments/capri_milli_v3/capri_milli_v3.cu` on `q = (a / b + c) mod 97` with `128` channels, one
pass and at least `27` blocks, and let the table start as in `initial` of
`experiments/capri_milli_v2/capri_milli_v2.cu`: independent Gaussians of variance `1 / 128`. The
table keeps its start. A stream starts from the row of any token and one scaled write, as after the
first attention, and then gets one write for each block. Outside a set of starts of probability at
most `1 / 900`, if each of these writes is within `1 / (4 blocks)` of the best, the right class ends
with the strictly largest score.

**The network of the program has another stream.** A block of it adds two writes, of attention and
of the feed-forward layer (`V3.visit`), and the program draws the matrix `Out` of the attention at
random in every block. The stream here has no attention write after the first block. It is the
stream of the network only if `Out` is zero in every block after the first. The training of target
T9 chooses this by hand and keeps it (`Defs.lean`). With other matrices `Out` nothing is shown here.
By hand: on a table as in the theorem, a further write of mean square `1` can raise the lead of a
wrong class by more than a stage is shown to lower it.
That the last row here gives the logits of the network with such `Out` is not proved in this file
either; it belongs to the files of T9a (`FeaturesNetwork.lean`). The statement holds for any number
of feed-forward units and any law of the numbers outside the table, but both matter for whether the
network can make such writes.

That gradient descent makes each stage nearly the best is target T9b and not a part of this file.
Nearly best stages exist from every start (`exists_nearly_best_stages`). The recorded runs have `4`
blocks and train all numbers at once; nothing here is about them.
-/

@[expose] public section

open MeasureTheory
open Transformer.Capri (Channel Row Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Landscape.Neural (crossEntropy meanSquare rmsNorm)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw undecayedStart)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- **The table of the program is spread** outside a set of starts of probability at most `1 / 900`:
every row has a mean square above `1 / 512`, a quarter of its mean, and no two different rows have a
cosine above `1 / 2`. -/
theorem initialLaw_not_spread_le (width : shape.width = 128)
    {variance : Coordinate (divisionShape shape) → NNReal}
    (table : ∀ token channel, variance (.table token channel) = 1 / 128)
    (fixed : Coordinate (divisionShape shape) → ℝ) :
    initialLaw decays variance fixed {weights | ¬ Spread (1 / 512) (1 / 4)
      fun (token : Token (divisionShape shape).toShape) channel => weights (.table token channel)} ≤
      1 / 900 := by
  have law := initialLaw_map_table variance fixed
  simp only [table] at law
  have read := Measure.le_map_apply (μ := initialLaw decays variance fixed)
    measurable_table.aemeasurable {raw | ¬ Spread (1 / 512) (1 / 4) raw}
  rw [law] at read
  have bound := tableLaw_not_spread_le (token := Token (divisionShape shape).toShape)
    (channel := Channel (divisionShape shape).toShape) (variance := 1 / 128) (by positivity)
    (strength := 16 / 25) (share := 1 / 4) (shortStrength := 3 / 2) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (1 / 4)
  rw [show ((1 / 4 : ℝ) * ((1 / 128 : NNReal) : ℝ)) = 1 / 512 by push_cast; norm_num, card_channel,
    show (divisionShape shape).width = 128 from width, Fintype.card_fin] at bound
  exact (read.trans bound).trans not_spread_probability_le

/-- **With `128` channels `27` blocks that add one write each are enough**, outside a set of starts
of probability at most `1 / 900`. For the other starts, for every `token` that the stream starts
from, every right class `target`, every `first` write of mean square at most `1` and every sequence
of stages, one for each block, whose writes are within `1 / (4 blocks)` of the best write of mean
square at most `1`, the score of `target` after all stages is strictly the largest. The network has
one pass, and its table starts with the variance `1 / 128`.

There is no attention write after `first`, so this is about the network only if the matrix `Out` is
zero in every block after the first (see the head of this file). The statement reads nothing but the
table off the start, so the other numbers may have any variances, also `0`: the last example below
has zero `Out` after the first block and zero `Down`. -/
theorem twenty_seven_blocks_answer_right (width : shape.width = 128) (one_pass : shape.passes = 1)
    (many : 27 ≤ (shape.layers : ℕ)) {variance : Coordinate (divisionShape shape) → NNReal}
    (table : ∀ token channel, variance (.table token channel) = 1 / 128)
    (fixed : Coordinate (divisionShape shape) → ℝ) :
    initialLaw decays variance fixed {weights | ¬ ∀ token target
      (first : Row (divisionShape shape).toShape ℝ)
      (base writes : ℕ → Row (divisionShape shape).toShape ℝ), meanSquare first ≤ 1 →
      base 0 = addScaled (divisionShape shape) (tableRow weights token) first →
      (∀ stage, base (stage + 1) = addScaled (divisionShape shape) (base stage) (writes stage)) →
      (∀ stage < (shape.layers : ℕ), ∀ write : Row (divisionShape shape).toShape ℝ,
        meanSquare write ≤ 1 →
        crossEntropy (scoresAfter (writeScale shape) (tableRow weights) (base stage)
          (writes stage)) target ≤
        crossEntropy (scoresAfter (writeScale shape) (tableRow weights) (base stage) write) target +
          1 / (4 * (shape.layers : ℕ))) →
      ∀ answer ≠ target,
        ∑ channel, base shape.layers channel * tableRow weights answer channel <
          ∑ channel, base shape.layers channel * tableRow weights target channel} ≤ 1 / 900 := by
  have scale : writeScale (divisionShape shape) = 1 / √(2 * (shape.layers : ℕ)) :=
    writeScale_eq_of_passes one_pass
  refine (measure_mono ?_).trans (initialLaw_not_spread_le width table fixed)
  intro weights wrong spread
  refine wrong fun token target first base writes first_le start adds near answer other => ?_
  have count : Fintype.card (Channel (divisionShape shape).toShape) = 128 :=
    (card_channel _).trans width
  obtain ⟨gap_nonneg, enough⟩ := enough_of_twenty_seven_le many
  have loss := spread.stages_loss_lt (base := base) (writes := writes) (target := target)
    (token := token) (blocks := shape.layers) Fintype.card_pos rowEps_pos (by norm_num)
    (by norm_num) gap_nonneg (by rw [count, Fintype.card_fin]; exact enough) first_le
    (fun channel => by rw [start, ← scale]; rfl) (fun stage channel => by rw [adds, ← scale]; rfl)
    (by rw [← scale]; exact near)
  exact score_lt_of_crossEntropy_lt_log_two loss other

/-! The witnesses: the recorded shape with `27` blocks in place of `4` and as many units as there
are questions, and the variances `1 / 128`. -/

/-- The recorded shape with `27` blocks and `903264` units. -/
abbrev wideShape : Shape := ⟨⟨97, 4, 16, 27, 3, some 903264⟩, 1⟩

example := initialLaw_not_spread_le (shape := wideShape) rfl (variance := fun _ => 1 / 128)
  (fun _ _ => rfl) 0

example := twenty_seven_blocks_answer_right (shape := wideShape) rfl rfl le_rfl
  (variance := fun _ => 1 / 128) (fun _ _ => rfl) 0

/-- The start of target T9: `Out` is zero in every block after the first, and `Down` is zero. -/
example := twenty_seven_blocks_answer_right (shape := wideShape) rfl rfl le_rfl
  (variance := fun coordinate => match coordinate with
    | .out block _ _ => if block.val = 0 then 1 / 128 else 0
    | .down _ _ _ => 0
    | _ => 1 / 128) (fun _ _ => rfl) (undecayedStart (divisionShape wideShape))

end Transformer.CapriMilli.Wide
