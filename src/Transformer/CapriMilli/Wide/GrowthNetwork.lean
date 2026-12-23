module

public import Transformer.CapriMilli.Wide.GrowthRows
public import Transformer.CapriMilli.Wide.GrowthSuffice

/-!
# A much wider Capri-Milli: one number of blocks for all but a small part of the starts

The statements about any rows of a table, applied to the table and the scale of the writes of
`experiments/capri_milli_v3/capri_milli_v3.cu` on `q = (a / b + c) mod 97`, with one pass and with
at least as many channels as the `97` classes.

`exists_blocks_answer_right`: for every probability `failure > 0` there is a number of blocks from
which on, for all starts outside a set of at most that probability, every sequence of nearly best
writes ends with the strictly largest score at the right class, whatever the question is and
whatever stream of mean square at most `4` it starts from. The stream after the first attention is
such a start (`meanSquare_afterAttention_le`), and the scale of the writes is `writeScale`
(`writeScale_eq_of_passes`).

The stream gets one write for each block. A block of the network adds two, of attention and of the
feed-forward layer (`V3.visit`). So this is the stream of the network only if the matrix `Out` is
zero in every block after the first. The training of target T9 chooses this by hand (`Defs.lean`);
the program draws `Out` at random in every block. That the last row then gives the logits of the
network is not proved in this file; it belongs to the files of T9a (`FeaturesNetwork.lean`). That
training by gradient descent makes every stage nearly the best is target T9b and not a part of this
file.
-/

@[expose] public section

open MeasureTheory
open Transformer.Capri (Channel Row Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Landscape.Neural (crossEntropy meanSquare rmsNorm)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw)

namespace Transformer.CapriMilli.Wide

/-- For one pass the scale of a write is `1 / √(2 blocks)`. -/
theorem writeScale_eq_of_passes {shape : Shape} (one_pass : shape.passes = 1) :
    writeScale shape = 1 / √(2 * (shape.layers : ℕ)) := by
  rw [writeScale, one_pass, PNat.one_coe, Nat.cast_one, mul_one]

/-- **The stream before the first feed-forward write has mean square at most `4`**: it is a
normalized row of the table and one normalized write of attention, scaled by at most `1`. -/
theorem meanSquare_afterAttention_le {shape : Shape} (weights : Weights shape)
    (block : Capri.Layer shape.toShape) {length : ℕ} (tokens : Fin length → Token shape.toShape)
    (position : Fin length) : meanSquare (afterAttention weights block
      (fun place => tableRow weights (tokens place)) position) ≤ 4 := by
  have scale_sq : writeScale shape ^ 2 ≤ 1 := by
    have layers : (1 : ℝ) ≤ (shape.layers : ℕ) := by exact_mod_cast shape.layers.pos
    have passes : (1 : ℝ) ≤ (shape.passes : ℕ) := by exact_mod_cast shape.passes.pos
    have total := writeScale_sq shape
    nlinarith [mul_le_mul layers passes zero_le_one (zero_le_one.trans layers),
      sq_nonneg (writeScale shape)]
  set row := tableRow weights (tokens position)
  set write := attentionWrite weights block position fun key =>
    tableRow weights (tokens (key.castLE position.isLt))
  have row_le : meanSquare row ≤ 1 := (meanSquare_rmsNorm_lt rowEps_pos _).le
  have write_le : meanSquare write ≤ 1 := (meanSquare_rmsNorm_lt rowEps_pos _).le
  have count_pos : (0 : ℝ) < Fintype.card (Channel shape.toShape) := by
    exact_mod_cast Fintype.card_pos
  have squares : meanSquare (afterAttention weights block
      (fun place => tableRow weights (tokens place)) position) ≤
      2 * meanSquare row + 2 * writeScale shape ^ 2 * meanSquare write := by
    simp only [meanSquare, mul_div_assoc', ← add_div]
    refine div_le_div_of_nonneg_right ?_ count_pos.le
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun channel _ => ?_
    change (row channel + writeScale shape * write channel) ^ 2 ≤ _
    nlinarith [sq_nonneg (row channel - writeScale shape * write channel)]
  have := mul_le_mul scale_sq write_le (Landscape.Neural.meanSquare_nonneg _) zero_le_one
  linarith

/-- **One number of blocks is enough for all but a small part of the starts.** Fix the shape up to
its number of blocks, with at least as many channels as the `97` classes, and the variances of the
table. For every probability `failure > 0` there is a number `least`, which depends on `failure`,
such that at every number of blocks from `least` on some tolerance has this property. Outside a set
of starts of at most that probability, for every class `target` and every stream `base` that starts
with mean square at most `4`: if every stage adds a write of scale `1 / √(2 blocks)` whose loss is
within the tolerance of the best write of mean square at most `1`, then after all stages, one for
each block, the score of `target` is strictly the largest.

The stages have no attention write between them, so this is about the network only if the matrix
`Out` is zero in every block after the first (see the head of this file). -/
theorem exists_blocks_answer_right (shape : Shape) (room : 97 ≤ shape.width)
    {tableVariance : Token (divisionShape shape).toShape → Channel (divisionShape shape).toShape →
      NNReal} (variance_pos : ∀ token channel, 0 < tableVariance token channel) {failure : ENNReal}
    (failure_ne : failure ≠ 0) : ∃ least : ℕ, ∀ blocks : ℕ+, least ≤ blocks → ∃ tolerance > 0,
      ∀ (variance : Coordinate (divisionShape { shape with layers := blocks }) → NNReal)
        (fixed : Coordinate (divisionShape { shape with layers := blocks }) → ℝ),
      (∀ token channel, variance (.table token channel) = tableVariance token channel) →
      initialLaw decays variance fixed {weights | ¬ ∀ target
        (base writes : ℕ → Row (divisionShape shape).toShape ℝ), meanSquare (base 0) ≤ 4 →
        (∀ stage channel, base (stage + 1) channel =
          base stage channel + 1 / √(2 * (blocks : ℕ)) * writes stage channel) →
        (∀ stage < (blocks : ℕ), ∀ write : Row (divisionShape shape).toShape ℝ,
          meanSquare write ≤ 1 →
          crossEntropy (scoresAfter (1 / √(2 * (blocks : ℕ))) (tableRow weights) (base stage)
            (writes stage)) target ≤
          crossEntropy (scoresAfter (1 / √(2 * (blocks : ℕ))) (tableRow weights) (base stage)
            write) target + tolerance) →
        ∀ answer ≠ target,
          ∑ channel, base blocks channel * tableRow weights answer channel <
            ∑ channel, base blocks channel * tableRow weights target channel} ≤ failure := by
  obtain ⟨gap, gap_pos, separated⟩ := exists_gap_initialLaw shape room variance_pos failure_ne
  refine ⟨blockBound shape.width 97 gap, fun blocks many => ⟨1 / (4 * (blocks : ℕ)), ?_,
    fun variance fixed same => (measure_mono ?_).trans (separated blocks variance fixed same)⟩⟩
  · have : (0 : ℝ) < (blocks : ℕ) := by exact_mod_cast blocks.pos
    positivity
  · intro weights wrong apart
    refine wrong fun target base writes base_le adds near answer other => ?_
    obtain ⟨direction, direction_le, separates⟩ := apart target
    refine score_lt_of_crossEntropy_lt_log_two (direction_stages_suffice Fintype.card_pos gap_pos ?_
      (fun token => (meanSquare_rmsNorm_lt rowEps_pos _).le) direction_le separates base_le adds
        near) other
    rw [card_channel, Fintype.card_fin]
    exact many

/-! The witnesses: the recorded shape, which has one pass and `128` channels, and variances `1`. -/

example := writeScale_eq_of_passes (shape := trainedShape) rfl

example := exists_blocks_answer_right trainedShape (by rw [width_trainedShape]; norm_num)
  (tableVariance := 1) (fun _ _ => one_pos) (failure := 1 / 100) (by norm_num)

end Transformer.CapriMilli.Wide
