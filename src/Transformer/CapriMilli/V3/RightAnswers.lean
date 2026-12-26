module

public import Transformer.CapriMilli.V3.RightClock
public import Transformer.CapriMilli.V3.RightRoom
public import Transformer.CapriMilli.V3.RightTable
public import Transformer.Grokking.Protocol.AdamConvergence.RateNetwork

/-!
# When the training of Capri-Milli v3 ends at right answers on `(a / b + c) mod 97`

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference` and `train_division`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, `finish_backward` and `initial`, which v3
shares; the README of v3, the second task; `experiments/capri_milli_conditions/README.md` for the
measurement. The theorems are not in these files. The network is the program's in real arithmetic,
the update is its AdamW on all seen triples at once, and *right* means a strictly largest logit at
`a / b + c` for each of the `903264` triples, seen or not.

**The conditions.**

1. *A walled region of right weights* (`exists_starts_endsRight_or_escapesRight`; any shape, set of
   seen triples and constants). If a compact region of right weights in the open box of the decay
   has a wall of the energy, and some initial point (offsets `0`, gains `1`) lies inside it below
   the wall, then with positive probability of the start, for every small rate, the answers are
   right after every update and at the limit. The wall may have holes where an offset or a gain is
   at least `bound`; then the other outcome is that one of them reaches `bound`.
2. *What makes weights right* (`subset_rightWeights`): each triple has a seen triple in its cell
   `(a / b, c)` whose margins exceed the spread, or the clock of the scores beats what it leaves. In
   the first example below the region of 1 is described in this way.
3. *Training on the whole table* (`exists_starts_endsRight_or_escapesRight_of_energy_lt`). Weights
   of the box with `meanLoss + ε Σ h < log 2 / 903264` are right. So it is enough that some initial
   point lies below this number and, to exclude an escape, that no point of the box with an offset
   or a gain at `bound` does. The second example is this at the recorded constants.
4. *Existence.* `exists_trained_starts_endsRight_or_escapesRight` below: at the trained shape 3
   applies for every small decay and every `ε` small enough for it, and the escape is not excluded.
   It rests on the hand-written weights of `exists_trained_weights_margin`, right by any margin
   below `32`, and `exists_trained_weights_loss`. When fewer triples are seen,
   `exists_trained_starts_endsRightOrEscapes` speaks of the seen ones only.

**What is not known for the trained shape and the recorded constants**, decay `0.01`, `ε = 10⁻⁸` and
rates `0.003` and `0.01`. No region with a complete wall is known, for these constants or others,
and there is hardly room for one: the wall is above the initial point by at most what turning the
last band of LeRoPE less, from angles below `1 / 2500`, adds to the mean loss (`RightRoom`). On
three recorded networks that was at most `2.1 · 10⁻¹⁰`. So the hypotheses of both examples below,
whose walls are complete, should not be expected to hold. In the second they contradict each other
for `bound = log(1 + 2 π m)`, `m = 1, 2, …`, for `bound = k log(10000) / 16`, `k = 2, …, 15`, and
in an interval around each (`OffsetFaces`); for the other bounds, and in the first example, no
contradiction is known. No initial point is known below `log 2 / 903264` at this decay and `ε`; the
recorded networks with SiLU are above it by their penalty alone (`ActivationTraining`). No `bound`
of the offsets and gains is known; there they reach `13` and `100`. No rate bound is computed.

**This is not a proof that a run from a random start succeeds with high probability.** The
probability is positive and has no lower bound here, and the starts already answer everything right:
1, 3 and 4 say when right answers are kept to the end, not how a run finds them. For starts that may
answer wrongly there is `exists_starts_run_to_good`, which asks that all stationary points of the
region below its wall answer right; no such region of the network is known. The recorded runs that
ended at 16.1%, 1.7% and 14.3% of the held-out half (rate `0.01`, seeds 0-2) do not contradict the
theorems: their rate, start, minibatches or region is outside the hypotheses, and it is open which.

**What the measurement found**, on 229 weight files of 13 runs, in FP32 and not a proof. The files
are a sample; only of the last tenth of the five runs that were followed they are all that was
kept, one in 1000 updates. In no file does the spread condition hold for every held-out triple; from
update `435000` of the long run on it fails for one of `403632`, and hidden pairs have no seen
triple at all. The clock condition holds in six files, of one run of one seed: after `436000`,
`437000`, `439000`, `440000`, `441000` and all `441047` updates. It fails at `438000` in between, so
it is not kept once reached. All answers of that run are right at `411000` and in every file from
`433000` on, before the clock. Some shorter runs that end with every answer right satisfy neither
condition. The six failed runs are far from both.

**The real learning rate.** By `ae_milli_trained`, for almost every state, a full-batch run that
goes on from it at the constant rate `0.003` can converge only to weights where the second
derivative of the training loss is at most `19 / 150000` along each offset and each gain, and at
most `1.6 · 10⁻⁴` along each entry `|x| ≤ 10` of the table and the matrices. This is necessary for a
limit and says nothing about answers. By `rateBound_mul_le`, a bound on the rate that keeps runs
near a separate minimum of curvature `1` is at most `3.8 · 10⁻⁷`, some `8000` times less than
`0.003`. This suggests, and no theorem says it of the network, that where the loss has such
curvatures the bounds of the rate in 1, 3 and 4 are far below the recorded rates. The curvature at
the recorded weights was not measured. The program also draws `2048` triples for an update, and had
the bound `6.07676355567` of the activation where the examples have `6`. The run here has the warmup
`(t - 1) / 1000` of openai/grok and no cooldown; for the program's own warmup and cooldown 4 is
`exists_trained_starts_program_right` (`RightProgram`). The network is that of `capri_milli_v3`; the
ten seeds of `experiments/capri_milli_convergence/task.md` have SiLU, and nothing here is for them.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.FlatSpectrum.DivisionSum (Question)
open Grokking.Protocol.AdamConvergence

/-- **(4) At the trained shape training on the whole table ends at right answers with positive
probability, or lets an offset or a gain escape.** For every positive bound of the activation, every
`bound > 1` and every nondegenerate Gaussian initialization of the table and the matrices, with the
offsets `0` and the gains `1`: for every decay below some number and every `ε` below some number for
that decay, one open set of starts of positive probability and one bound of the rate for all of them
are such that from each of these starts, for each rate below the bound, the full-batch AdamW ends at
right answers, or an offset or a gain reaches `bound` after right answers up to then.

The starts already answer everything right. The probability and the three bounds are not
computed. -/
theorem exists_trained_starts_endsRight_or_escapesRight {activationBound beta1 beta2 bound : ℝ}
    (activation_pos : 0 < activationBound) (bound_gt : 1 < bound)
    {variance : Coordinate trainedShape → NNReal}
    (variance_pos : ∀ i, decays i → 0 < variance i) (warmup : ℕ) (beta1_nonneg : 0 ≤ beta1)
    (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound → ∃ epsBound > 0,
      ∀ eps, 0 < eps → eps < epsBound → ∃ starts : Set (Weights trainedShape), IsOpen starts ∧
        0 < initialLaw decays variance (undecayedStart trainedShape) starts ∧
        ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ start ∈ starts,
          let path := fullBatchPath (shape := trainedShape) activationBound Finset.univ
            ⟨rate, warmup, beta1, beta2, eps, decay⟩ start
          EndsRight (shape := trainedShape) activationBound path ∨
            EscapesRight (shape := trainedShape) activationBound bound path := by
  obtain ⟨weights, offsets, gains, decayBound, decayBound_pos, low⟩ :=
    exists_trained_low_energy activation_pos
  refine ⟨decayBound, decayBound_pos, fun decay decay_pos decay_lt => ?_⟩
  obtain ⟨inside, epsBound, epsBound_pos, low⟩ := low decay decay_pos decay_lt
  refine ⟨epsBound, epsBound_pos, fun eps eps_pos eps_lt => ?_⟩
  obtain ⟨starts, starts_open, -, positive, rateBound, rateBound_pos, runs⟩ :=
    exists_starts_endsRight_or_escapesRight_of_energy_lt (shape := trainedShape)
      (activationBound := activationBound) warmup beta1_nonneg beta1_lt beta2_nonneg beta2_lt
      eps_pos decay_pos bound_gt variance_pos (fun i _ => inside i) offsets gains
      (low eps eps_pos eps_lt)
  exact ⟨starts, starts_open, positive, rateBound, rateBound_pos, fun rate rate_pos rate_lt start
    member => (runs rate rate_pos rate_lt start member).imp_right And.left⟩

/-! The witness of the theorem, at the recorded `β₁`, `β₂` and warmup. -/

example := exists_trained_starts_endsRight_or_escapesRight (activationBound := 6) (by norm_num)
  (bound := 2) (by norm_num) (variance := 1) (fun _ _ => one_pos) 1000 (beta1 := 9 / 10)
  (beta2 := 49 / 50) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

/-! The conditions 1 to 3 at the recorded shape and constants: 4 blocks, width 128, one pass, the
bound `6` of the activation, `β₁ = 0.9`, `β₂ = 0.98`, `ε = 10⁻⁸` and decay `0.01`, whose box is
`|x| < 100`. They are examples with hypotheses and not theorems, because no weights are known that
satisfy them. In the first the region is described by the spread or the clock, its wall is complete,
and the seen triples are any. -/

example (seen : Finset Question) {region : Set (EuclideanSpace ℝ (Coordinate trainedShape))}
    (compact : IsCompact region) (inside : ∀ point ∈ region, ∀ i, decays i → |point i| < 100)
    (conditions : ∀ point ∈ region,
      SeenSpread (shape := trainedShape) 6 seen (WithLp.ofLp point) ∨
        ClockBeatsRest (shape := trainedShape) 6 (WithLp.ofLp point))
    {level barrier : ℝ} (gap : level < barrier)
    (wall : ∀ point ∈ frontier region, barrier ≤
      energy (meanLoss (shape := trainedShape) 6 seen) decays (1 / 10 ^ 8) (1 / 100) point)
    {variance : Coordinate trainedShape → NNReal} (variance_pos : ∀ i, decays i → 0 < variance i)
    {witness : EuclideanSpace ℝ (Coordinate trainedShape)}
    (interior_mem : witness ∈ interior region)
    (below : energy (meanLoss (shape := trainedShape) 6 seen) decays (1 / 10 ^ 8) (1 / 100)
      witness < level) (offsets : ∀ band, witness (.offset band) = 0)
    (gains : ∀ block head, witness (.gain block head) = 1) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      0 < initialLaw decays variance (undecayedStart trainedShape) {start |
        EndsRight (shape := trainedShape) 6
          (fullBatchPath (shape := trainedShape) 6 seen (trainedHyper rate) start)} := by
  obtain ⟨starts, -, -, positive, rateBound, rateBound_pos, runs⟩ :=
    exists_starts_endsRight_or_escapesRight (shape := trainedShape) (activationBound := 6)
      (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (decay := 1 / 100) (bound := 0) seen
      1000 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      compact
      (fun point member i decayed => by linarith [inside point member i decayed])
      (subset_rightWeights (shape := trainedShape) conditions) gap
      (fun point member => .inl (wall point member)) variance_pos interior_mem below offsets gains
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => positive.trans_le
    (MeasureTheory.measure_mono fun start member => ?_)⟩
  exact (runs rate rate_pos rate_lt start member).resolve_right
    fun ⟨_, point, on_frontier, low, _⟩ => (wall point on_frontier).not_gt low

/-! In the second all triples are seen. -/

example {variance : Coordinate trainedShape → NNReal}
    (variance_pos : ∀ i, decays i → 0 < variance i)
    {witness : EuclideanSpace ℝ (Coordinate trainedShape)}
    (inside : ∀ i, decays i → |witness i| < 100) (offsets : ∀ band, witness (.offset band) = 0)
    (gains : ∀ block head, witness (.gain block head) = 1)
    (low : energy (meanLoss (shape := trainedShape) 6 Finset.univ) decays (1 / 10 ^ 8) (1 / 100)
      witness < Real.log 2 / 903264) {bound : ℝ} (bound_gt : 1 < bound)
    (faces : ∀ point : EuclideanSpace ℝ (Coordinate trainedShape),
      (∀ i, decays i → |point i| < 100) → (∀ i, ¬ decays i → |point i| ≤ bound) →
        (∃ i, ¬ decays i ∧ |point i| = bound) → Real.log 2 / 903264 ≤
          energy (meanLoss (shape := trainedShape) 6 Finset.univ) decays (1 / 10 ^ 8) (1 / 100)
            point) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      0 < initialLaw decays variance (undecayedStart trainedShape) {start |
        EndsRight (shape := trainedShape) 6
          (fullBatchPath (shape := trainedShape) 6 Finset.univ (trainedHyper rate) start)} := by
  obtain ⟨starts, -, -, positive, rateBound, rateBound_pos, runs⟩ :=
    exists_starts_endsRight_or_escapesRight_of_energy_lt (shape := trainedShape)
      (activationBound := 6) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8)
      (decay := 1 / 100) 1000 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) bound_gt
      variance_pos (fun i decayed => by linarith [inside i decayed]) offsets gains low
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => positive.trans_le
    (MeasureTheory.measure_mono fun start member => ?_)⟩
  exact (runs rate rate_pos rate_lt start member).resolve_right
    fun ⟨_, point, point_inside, free_le, reached, below⟩ => (faces point
      (fun i decayed => by linarith [point_inside i decayed]) free_le reached).not_gt below

end Transformer.CapriMilli.V3
