module

public import Transformer.CapriMilli.V3.ExistsStarts
public import Transformer.CapriMilli.V3.RightRegion

/-!
# Capri-Milli v3 trained on the whole table: below one energy every answer is right

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` and `initial`, which v3 shares;
`review/flat_spectrum.md`, items WD13 and WD17, for the energy; Field Notes, *Capri-Micro divides
with Dirichlet clocks*, § *Does the answer stay right?*, for the threshold `log 2 / N`.

When the loss is the mean over all `N = 903264` triples `(a, b, c)`, `b ≠ 0`, one wrong answer costs
at least `log 2 / N`. So the weights of the decay box with an energy `meanLoss + ε Σ h` below
`log 2 / N` answer everything right (`mem_rightWeights_of_energy_lt`). The weights below a slightly
lower level, with the offsets and the gains at most `bound`, are a compact region whose frontier is
at that level or where an offset or a gain is `bound`. So the condition of `RightRegion` becomes one
number: some initial point, with the offsets `0` and the gains `1`, has an energy below `log 2 / N`
(`exists_starts_endsRight_or_escapesRight_of_energy_lt`). Then the run ends at right answers or an
offset or a gain reaches `bound`. To exclude the second, the energy must be at least `log 2 / N`
wherever one of them is `bound` in absolute value and the others are at most `bound`. Then every
initial point is below `log 2 / N` by at most what the offset `-bound` of any one band adds to its
mean loss (`barrier_sub_energy_le_offset_bound` in `RightRoom`). On three trained networks, which
are not initial points, this was hardly anything; no theorem bounds it.

**What is known.** `exists_trained_low_energy`: at the trained shape such weights exist for every
small decay and every `ε` small enough for that decay. They are the hand-written weights of
`ExistsTrained`, whose size is not bounded, so nothing places the recorded decay `0.01` and
`ε = 10⁻⁸` below the bounds. The energy of given weights is a computation over all triples. That
the energy is high where an offset or a gain is `bound` is not known for any `bound`, and for some
it is false once such an initial point exists (`OffsetFaces`): the initial point has a copy with the
same energy and an offset of `bound`. For `bound = k log(10000) / 16`, `k = 2, …, 15`, at the
trained shape the copy exchanges two bands `k` apart in the queries and keys of every block and head
(`eventually_not_faces_exchange`). For `bound = log(1 + 2 π m)`, `m = 1, 2, …`, it lets the first
band turn by `m` full turns more at each position (`eventually_not_faces_turns`). Both hold for an
interval around each of these bounds too. So the condition is false for arbitrarily large bounds
(`exists_not_faces`).

The run is that of openai/grok, whose update `t` has the rate `(t - 1) / warmup` of the peak while
it warms up; `RightSchedule` has the theorem for every schedule of small rates. The recorded runs
saw half of the triples and never the whole table.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Grokking.FlatSpectrum.DivisionSum (Question card_question)
open Grokking.FlatSpectrum.Training (adamPenalty)
open Grokking.Protocol.AdamConvergence

variable {shape : Shape} {activationBound beta1 beta2 eps decay bound : ℝ}

/-- The threshold `log 2 / N` for all `903264` triples. -/
theorem log_two_div_card_univ :
    Real.log 2 / (Finset.univ : Finset Question).card = Real.log 2 / 903264 := by
  rw [Finset.card_univ, card_question]
  norm_num

/-- **Below the energy `log 2 / 903264` of the whole table every answer is right**, for weights
whose table and matrices are in the open box of the decay, at every shape. -/
theorem mem_rightWeights_of_energy_lt (eps_nonneg : 0 ≤ eps) (decay_pos : 0 < decay)
    {point : EuclideanSpace ℝ (Coordinate (divisionShape shape))}
    (inside : ∀ i, decays i → decay * |point i| < 1)
    (low : energy (meanLoss activationBound Finset.univ) decays eps decay point <
      Real.log 2 / 903264) : point ∈ rightWeights shape activationBound := fun question =>
  (answersRight_iff _ _ question).2 (largestLogit_of_meanLoss_lt (seen := Finset.univ)
    (((loss_le_energy eps_nonneg decay_pos inside).trans_lt low).trans_eq
      log_two_div_card_univ.symm) question (by simp))

/-- **(3) Training on the whole table from an energy below `log 2 / 903264`.** Let some weights with
the offsets `0` and the gains `1`, and with the table and the matrices in the open box of the decay,
have an energy below `log 2 / 903264`, where the loss is the mean over all `903264` triples. Then an
open set of starts of positive probability, and one bound of the rate for all of them, are such that
from each of these starts and for each rate below the bound the full-batch AdamW ends at right
answers, or an offset or a gain reaches `bound` after right answers up to then.

What is needed about the offsets and the gains: the second case occurs only if the energy is also
below `log 2 / 903264` at some point of the box where an offset or a gain is `bound` in absolute
value and the others are at most `bound`. -/
theorem exists_starts_endsRight_or_escapesRight_of_energy_lt (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay) (bound_gt : 1 < bound)
    {variance : Coordinate (divisionShape shape) → NNReal}
    (variance_pos : ∀ i, decays i → 0 < variance i)
    {witness : EuclideanSpace ℝ (Coordinate (divisionShape shape))}
    (inside : ∀ i, decays i → decay * |witness i| < 1)
    (offsets : ∀ band, witness (.offset band) = 0)
    (gains : ∀ block head, witness (.gain block head) = 1)
    (low : energy (meanLoss activationBound Finset.univ) decays eps decay witness <
      Real.log 2 / 903264) :
    ∃ starts : Set (Weights (divisionShape shape)), IsOpen starts ∧ WithLp.ofLp witness ∈ starts ∧
      0 < initialLaw decays variance (undecayedStart (divisionShape shape)) starts ∧
      ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ start ∈ starts,
        let path := fullBatchPath activationBound Finset.univ
          ⟨rate, warmup, beta1, beta2, eps, decay⟩ start
        EndsRight activationBound path ∨ EscapesRight activationBound bound path ∧
          ∃ point : EuclideanSpace ℝ (Coordinate (divisionShape shape)),
            (∀ i, decays i → decay * |point i| < 1) ∧ (∀ i, ¬ decays i → |point i| ≤ bound) ∧
            (∃ i, ¬ decays i ∧ |point i| = bound) ∧
            energy (meanLoss activationBound Finset.univ) decays eps decay point <
              Real.log 2 / 903264 := by
  obtain ⟨barrier, above, barrier_lt⟩ := exists_between low
  obtain ⟨level, level_gt, level_lt⟩ := exists_between above
  have continuous : Continuous (meanLoss (shape := shape) activationBound Finset.univ) :=
    continuous_iff_continuousAt.2 fun point => (analyticAt_meanLoss activationBound _
      point).continuousAt
  have floor_le (point : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :
      0 ≤ meanLoss activationBound Finset.univ point :=
    Landscape.Neural.meanCrossEntropy_nonneg _ _ _
  have free_lt (i : Coordinate (divisionShape shape)) (free : ¬ decays i) :
      |witness i| < bound := by
    cases i <;> first
      | exact absurd rfl free
      | rw [offsets, abs_zero]; exact one_pos.trans bound_gt
      | rw [gains, abs_one]; exact bound_gt
  have compact := isCompact_levelRegion continuous eps_pos decay_pos floor_le decays bound barrier
  obtain ⟨starts, starts_open, member, positive, rateBound, rateBound_pos, runs⟩ :=
    exists_starts_endsRight_or_escapesRight (activationBound := activationBound) Finset.univ warmup
      beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos compact (fun _ holds => holds.1)
      (fun _ holds => mem_rightWeights_of_energy_lt eps_pos.le decay_pos holds.1
        (holds.2.2.trans_lt barrier_lt)) level_lt
      (fun _ => mem_frontier_levelRegion continuous eps_pos decay_pos floor_le) variance_pos
      (mem_interior_levelRegion continuous decay_pos inside free_lt above) level_gt
      offsets gains
  refine ⟨starts, starts_open, member, positive, rateBound, rateBound_pos,
    fun rate rate_pos rate_lt start start_mem => ?_⟩
  refine (runs rate rate_pos rate_lt start start_mem).imp_right (And.imp_right ?_)
  rintro ⟨point, on_frontier, below, coordinate, free, reached⟩
  obtain ⟨point_inside, free_le, -⟩ := compact.isClosed.frontier_subset on_frontier
  exact ⟨point, point_inside, free_le,
    ⟨coordinate, free, (free_le coordinate free).antisymm reached⟩, below.trans barrier_lt⟩

/-- One entry has at most the size of the sum of all. -/
theorem abs_le_sum_abs {index : Type*} [Fintype index] (entries : index → ℝ) (coordinate : index) :
    |entries coordinate| ≤ ∑ other, |entries other| :=
  Finset.single_le_sum (f := fun other => |entries other|) (fun _ _ => abs_nonneg _)
    (Finset.mem_univ coordinate)

/-- **Weights below the threshold exist at the trained shape**: one checkpoint with the offsets `0`
and the gains `1` is in the open box of every small decay, and its energy on the whole table is
below `log 2 / 903264` for every `ε` small enough for that decay. It is written by hand, not
trained. -/
theorem exists_trained_low_energy (activation_pos : 0 < activationBound) :
    ∃ weights : Weights trainedShape, (∀ band, weights (.offset band) = 0) ∧
      (∀ block head, weights (.gain block head) = 1) ∧ ∃ decayBound > 0, ∀ decay, 0 < decay →
        decay < decayBound → (∀ i, decay * |weights i| < 1) ∧ ∃ epsBound > 0, ∀ eps, 0 < eps →
          eps < epsBound → energy (meanLoss (shape := trainedShape) activationBound Finset.univ)
            decays eps decay (WithLp.toLp 2 weights) < Real.log 2 / 903264 := by
  obtain ⟨loss, loss_gt, loss_lt⟩ := exists_between trained_loss_lt
  obtain ⟨weights, offsets, gains, small⟩ := exists_trained_weights_loss activation_pos loss_gt
  have mean := meanLoss_lt_of_questionLoss_lt (shape := trainedShape)
    (parameters := WithLp.toLp 2 weights) small (seen := Finset.univ) ⟨((0, 1), 0), by simp⟩
  refine ⟨weights, offsets, gains, 1 / (∑ other, |weights other| + 1), by positivity,
    fun decay decay_pos decay_lt => ?_⟩
  rw [lt_div_iff₀ (by positivity)] at decay_lt
  refine ⟨fun i => lt_of_le_of_lt (mul_le_mul_of_nonneg_left (abs_le_sum_abs weights i)
    decay_pos.le) (by linarith), ?_⟩
  set penalty := ∑ i, if decays i then adamPenalty decay (weights i) else 0
  refine ⟨(Real.log 2 / 903264 - loss) / (|penalty| + 1),
    div_pos (sub_pos.2 loss_lt) (by positivity), fun eps eps_pos eps_lt => ?_⟩
  rw [lt_div_iff₀ (by positivity)] at eps_lt
  have weighted : eps * penalty ≤ eps * (|penalty| + 1) := mul_le_mul_of_nonneg_left
    ((le_abs_self _).trans (le_add_of_nonneg_right zero_le_one)) eps_pos.le
  change meanLoss (shape := trainedShape) activationBound Finset.univ (WithLp.toLp 2 weights) +
    eps * penalty < _
  linarith

/-! The witnesses, at the trained shape with the bound `6` of the activation, the recorded `β₁`,
`β₂` and warmup, and the variance `1`: the weights of `exists_trained_low_energy`. -/

example := exists_trained_low_energy (activationBound := 6) (by norm_num)

example : ∃ point : EuclideanSpace ℝ (Coordinate trainedShape), ∃ decay > 0, ∃ eps > 0,
    point ∈ rightWeights trainedShape 6 ∧ ∃ starts : Set (Weights trainedShape),
      IsOpen starts ∧ 0 < initialLaw decays 1 (undecayedStart trainedShape) starts ∧
        ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ start ∈ starts,
          let path := fullBatchPath (shape := trainedShape) 6 Finset.univ
            ⟨rate, 1000, 9 / 10, 49 / 50, eps, decay⟩ start
          EndsRight (shape := trainedShape) 6 path ∨
            EscapesRight (shape := trainedShape) 6 2 path := by
  obtain ⟨weights, offsets, gains, decayBound, decayBound_pos, low⟩ :=
    exists_trained_low_energy (activationBound := 6) (by norm_num)
  obtain ⟨decay, decay_pos, decay_lt⟩ := exists_between decayBound_pos
  obtain ⟨inside, epsBound, epsBound_pos, low⟩ := low decay decay_pos decay_lt
  obtain ⟨eps, eps_pos, eps_lt⟩ := exists_between epsBound_pos
  obtain ⟨starts, starts_open, -, positive, rateBound, rateBound_pos, runs⟩ :=
    exists_starts_endsRight_or_escapesRight_of_energy_lt (shape := trainedShape)
      (activationBound := 6) (beta1 := 9 / 10) (beta2 := 49 / 50) (bound := 2) 1000 (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) eps_pos decay_pos (by norm_num) (variance := 1)
      (fun _ _ => one_pos) (fun i _ => inside i) offsets gains (low eps eps_pos eps_lt)
  exact ⟨_, decay, decay_pos, eps, eps_pos, mem_rightWeights_of_energy_lt (shape := trainedShape)
    eps_pos.le decay_pos (fun i _ => inside i) (low eps eps_pos eps_lt), starts, starts_open,
    positive, rateBound, rateBound_pos, fun rate rate_pos rate_lt start member =>
      (runs rate rate_pos rate_lt start member).imp_right And.left⟩

end Transformer.CapriMilli.V3
