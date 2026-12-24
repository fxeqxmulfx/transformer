module

public import Transformer.CapriMilli.Wide.Features
public import Transformer.CapriMilli.Wide.JointPaceQuiet
public import Transformer.CapriMilli.Wide.JointPaceReach
public import Transformer.CapriMilli.Wide.JointPaceTableLaw

/-!
# A much wider Capri-Milli, all weights trained together: prepared starts

`Prepared` collects what the proof needs of a start of the network with one block: a small table
with nearly orthogonal rows, small matrices `Out` and values, features of the questions with a gap,
and squares that add up to at most `size`. The set of prepared starts is closed
(`isClosed_prepared`).

A prepared start lets every question reach a small loss with one write (`Prepared.reaches`). How
likely such starts are is the subject of `JointPaceStart.lean`.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3`; `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, for the law of the
start. The variances are chosen here; the program has the variance `1 / 128` for all matrices.
-/

@[expose] public section

open Filter MeasureTheory Topology
open Transformer.Capri (Channel Inner Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw isProbabilityMeasure_initialLaw
  undecayedStart)
open Transformer.Landscape.Neural (dense meanSquare)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- What the proof needs of a start. -/
structure Prepared (activationBound gap size : ℝ) (weights : Weights (divisionShape shape)) :
    Prop where
  /-- The rows of the table are small, of nearly equal length and nearly orthogonal. -/
  table : SmallTable fun (token : Token (divisionShape shape).toShape) channel =>
    weights (.table token channel)
  /-- The attention writes little. -/
  quiet : valueSquares weights (lastBlock _) * outSquares weights (lastBlock _) ≤ rowEps / 400
  /-- The features of the last block tell the questions apart. -/
  apart : HasGap gap (lastFeatures activationBound weights)
  /-- The table and the matrices are bounded. -/
  bounded : ∑ coordinate, (if decays coordinate then weights coordinate ^ 2 else 0) ≤ size

theorem isClosed_smallTable {token channel : Type*} [Fintype channel] :
    IsClosed {raw : token → channel → ℝ | SmallTable raw} := by
  have split : {raw : token → channel → ℝ | SmallTable raw} =
      {raw | ∀ row, rowEps / 27 ≤ meanSquare (raw row)} ∩
        ({raw | ∀ row, meanSquare (raw row) ≤ rowEps / 21} ∩
          {raw | ∀ row other, row ≠ other → (raw row ⬝ᵥ raw other) ^ 2 ≤
            1 / 100 * ((raw row ⬝ᵥ raw row) * (raw other ⬝ᵥ raw other))}) :=
    Set.ext fun raw => ⟨fun small => ⟨small.low, small.high, small.apart⟩,
      fun ⟨low, high, apart⟩ => ⟨low, high, apart⟩⟩
  rw [split]
  simp only [meanSquare, dotProduct, Set.ofPred_forall]
  exact (isClosed_iInter fun _ => isClosed_le (by fun_prop) (by fun_prop)).inter
    ((isClosed_iInter fun _ => isClosed_le (by fun_prop) (by fun_prop)).inter
      (isClosed_iInter fun _ => isClosed_iInter fun _ => isClosed_iInter fun _ =>
        isClosed_le (by fun_prop) (by fun_prop)))

/-- Features that depend continuously on a parameter have a given gap on a closed set. -/
theorem isClosed_hasGap_of_continuous {parameter question unit : Type*} [TopologicalSpace parameter]
    [Fintype question] [Fintype unit] {features : parameter → question → unit → ℝ}
    (continuous : ∀ item input, Continuous fun point => features point item input) (gap : ℝ) :
    IsClosed {point | HasGap gap (features point)} := by
  have moves (item : question) : Continuous fun point =>
      (WithLp.toLp 2 (features point item) : EuclideanSpace ℝ unit) :=
    (PiLp.continuous_toLp 2 _).comp (continuous_pi fun input => continuous item input)
  simp only [HasGap, Set.ofPred_forall]
  exact isClosed_iInter fun item => isClosed_iInter fun coefficients => isClosed_iInter fun _ =>
    isClosed_le continuous_const (by fun_prop)

/-- The features of a network with one block are continuous in all weights. -/
theorem continuous_lastFeatures (one_block : shape.layers = 1) (activationBound : ℝ)
    (question : Question) (unit : Inner (divisionShape shape).toShape) :
    Continuous fun weights : Weights (divisionShape shape) =>
      lastFeatures activationBound weights question unit := by
  refine continuous_iff_continuousAt.2 fun point =>
    AnalyticAt.continuousAt (𝕜 := ℝ) ?_
  simp only [lastFeatures, lastStream_of_one_block one_block]
  exact analyticAt_boundedSilu activationBound (Landscape.Neural.analyticAt_dense
    (fun input output => (ContinuousLinearMap.proj (R := ℝ)
      (φ := fun _ : Coordinate (divisionShape shape) => ℝ) (.up _ input output)).analyticAt point)
    (fun channel => analyticAt_attendedRow _ question channel point) unit)

theorem isClosed_hasGap (one_block : shape.layers = 1) (activationBound gap : ℝ) :
    IsClosed {weights : Weights (divisionShape shape) |
      HasGap gap (lastFeatures activationBound weights)} :=
  isClosed_hasGap_of_continuous (continuous_lastFeatures one_block activationBound) gap

/-- **The prepared starts are a closed set.** -/
theorem isClosed_prepared (one_block : shape.layers = 1) (activationBound gap size : ℝ) :
    IsClosed {weights : Weights (divisionShape shape) |
      Prepared activationBound gap size weights} := by
  have split : {weights : Weights (divisionShape shape) |
      Prepared activationBound gap size weights} =
      (fun weights token channel => weights (.table token channel)) ⁻¹' {raw | SmallTable raw} ∩
        ({weights | valueSquares weights (lastBlock _) * outSquares weights (lastBlock _) ≤
          rowEps / 400} ∩ ({weights | HasGap gap (lastFeatures activationBound weights)} ∩
            {weights | ∑ coordinate, (if decays coordinate then weights coordinate ^ 2 else 0) ≤
              size})) :=
    Set.ext fun weights => ⟨fun start => ⟨start.table, start.quiet, start.apart, start.bounded⟩,
      fun ⟨table, quiet, apart, bounded⟩ => ⟨table, quiet, apart, bounded⟩⟩
  rw [split]
  refine (isClosed_smallTable.preimage (by fun_prop)).inter ((isClosed_le ?_
    continuous_const).inter ((isClosed_hasGap one_block activationBound gap).inter
      (isClosed_le (continuous_finsetSum _ fun coordinate _ => ?_) continuous_const)))
  · unfold valueSquares outSquares
    fun_prop
  · split_ifs <;> fun_prop

/-- A prepared start lets every question reach a small loss with one write. -/
theorem Prepared.reaches (one_block : shape.layers = 1) (one_pass : shape.passes = 1)
    {activationBound gap size : ℝ} {weights : Weights (divisionShape shape)}
    (start : Prepared activationBound gap size weights) :
    Reaches activationBound (96 * Real.exp (-((divisionShape shape).width / 32)))
      (WithLp.toLp 2 weights) := by
  refine reaches_of_small one_block one_pass activationBound start.table fun question =>
    (meanSquare_attentionWrite_le weights _ 2 fun key => tableRow_dotProduct_self_le _ _).trans ?_
  rw [div_le_iff₀ rowEps_pos]
  exact start.quiet.trans_eq (by ring)

/-- The squares of the weights but the last matrix of a prepared start are bounded. -/
theorem Prepared.othersAtMost {activationBound gap size : ℝ}
    {weights : Weights (divisionShape shape)} (start : Prepared activationBound gap size weights) :
    OthersAtMost size (WithLp.toLp 2 weights) := by
  refine (Finset.sum_le_sum fun coordinate _ => ?_).trans start.bounded
  by_cases inside : coordinate ∈ Set.range (lastEntry (divisionShape shape))
  · obtain ⟨entry, rfl⟩ := inside
    rw [embedLast_lastEntry]
    split_ifs
    · exact (zero_pow two_ne_zero).trans_le (sq_nonneg _)
    · exact le_rfl
  · rw [embedLast_apply_of_notMem _ _ inside]

/-! `JointPaceWitness.lean` applies these theorems to a random start. -/

end Transformer.CapriMilli.Wide
