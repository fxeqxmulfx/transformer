module

public import Transformer.CapriMilli.Wide.JointPaceCost
public import Transformer.CapriMilli.Wide.StageNetwork

/-!
# A much wider Capri-Milli, all weights trained together: the limit run ends with a small loss

The run in which only the last matrix `Down` moves (`JointPaceStage.lean`), from almost every start
of this matrix. If the other weights leave a gap in the features and let every question reach a loss
of at most `reachable` with some last write, then from some step on the loss of all weights is below
`reachable + tolerance` (`exists_rate_lastPace_lt`). The bound of the rate is that of the stages
(`StageRate.lean`): it depends on the shape and on the bound of the activation only. The bound of
the decay depends on the gap, on the size of the other weights and on the tolerance.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3`; the training is chosen here.
-/

@[expose] public section

open Filter MeasureTheory Topology
open Transformer.Capri (Channel Inner Row Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer)
open Transformer.Landscape.Neural (crossEntropy meanSquare)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- Every question reaches a loss of at most `reachable` with some last write of mean square at most
`1`. -/
def Reaches (activationBound reachable : ℝ)
    (parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))) : Prop :=
  ∀ question, ∃ write : Row (divisionShape shape).toShape ℝ, meanSquare write ≤ 1 ∧
    crossEntropy (scoresAfter (writeScale (divisionShape shape)) (tableRow (WithLp.ofLp parameters))
      (lastStream activationBound (WithLp.ofLp parameters) question) write)
      (residueToken (answer question)) ≤ reachable

/-- The squares of the table and of all matrices but the last add up to at most `size`. -/
def OthersAtMost (size : ℝ) (parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :
    Prop :=
  ∑ coordinate, (if decays coordinate then embedLast parameters 0 coordinate ^ 2 else 0) ≤ size

/-- **The limit run ends with a small loss of all weights**, from almost every start of the last
matrix. -/
theorem exists_rate_lastPace_lt (one_pass : shape.passes = 1)
    (room : 97 < (divisionShape shape).width) {activationBound : ℝ}
    (bound_pos : 0 < activationBound) :
    ∃ rateBound > 0, ∀ gap > 0, ∀ size : ℝ, ∀ tolerance > 0, ∃ decayBound > 0,
      ∀ decay, 0 < decay → decay < decayBound → ∀ rate, 0 < rate → rate < rateBound →
      ∀ (parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))) (reachable : ℝ),
      HasGap gap (lastFeatures activationBound (WithLp.ofLp parameters)) →
      Reaches activationBound reachable parameters → OthersAtMost size parameters →
      ∀ᵐ down : EuclideanSpace ℝ
        (Inner (divisionShape shape).toShape × Channel (divisionShape shape).toShape),
        ∀ᶠ step in atTop, jointLoss (shape := shape) activationBound decay
          ((pacedStep (jointLoss (shape := shape) activationBound decay) rate
            (lastPace _))^[step] (embedLast parameters down)) < reachable + tolerance := by
  obtain ⟨rateBound, rateBound_pos, converges⟩ := exists_rate_tendsto (question := Question)
    (unit := Inner (divisionShape shape).toShape) (channel := Channel (divisionShape shape).toShape)
    (category := Token (divisionShape shape).toShape) rowEps_pos (writeScale (divisionShape shape))
    activationBound √(Fintype.card (Channel (divisionShape shape).toShape)) 1
  refine ⟨rateBound, rateBound_pos, fun gap gap_pos size tolerance tolerance_pos => ?_⟩
  obtain ⟨decayBound, decayBound_pos, cheap⟩ := exists_decay_jointRestCost_lt (divisionShape shape)
    activationBound gap size tolerance_pos
  refine ⟨min decayBound 1, lt_min decayBound_pos one_pos, fun decay decay_pos decay_lt rate
    rate_pos rate_lt parameters reachable has reach others => ?_⟩
  filter_upwards [converges (lastFeatures activationBound (WithLp.ofLp parameters))
    (tableRow (WithLp.ofLp parameters)) (fun _ _ => (abs_boundedSilu_lt bound_pos _).le)
    (abs_tableRow_le _) (lastStream activationBound (WithLp.ofLp parameters))
    (fun question => residueToken (answer question)) decay decay_pos
    (decay_lt.le.trans (min_le_right _ _)) rate rate_pos rate_lt] with down found
  obtain ⟨limit, critical, regular, tends⟩ := found
  have low := (jointLoss_embedLast_le_of_rest one_pass room bound_pos decay_pos gap_pos has reach
    others critical regular).trans_lt (add_lt_add_right
      (cheap decay decay_pos (decay_lt.trans_le (min_le_left _ _))) reachable)
  have embeds : Continuous (embedLast parameters) := by
    refine (PiLp.continuous_toLp 2 _).comp (continuous_pi fun coordinate => ?_)
    by_cases inside : coordinate ∈ Set.range (lastEntry (divisionShape shape))
    · obtain ⟨entry, rfl⟩ := inside
      exact (PiLp.continuous_apply 2 (fun _ => ℝ) entry).congr fun down =>
        (embedLast_lastEntry parameters down entry).symm
    · exact continuous_const.congr fun down =>
        (embedLast_apply_of_notMem parameters down inside).symm
  have smooth := (contDiff_jointLoss (shape := shape) activationBound decay
    (order := 0)).continuous.comp embeds
  filter_upwards [((smooth.tendsto limit).comp tends).eventually_lt_const low] with step near
  rw [iterate_pacedStep_lastPace one_pass]
  exact near

/-! The witness, at the trained shape. The conditions on the other weights hold for almost all
starts of a wide network with a small table: `JointAnswers.lean`. -/

example := exists_rate_lastPace_lt (shape := trainedShape) rfl
  (by rw [divisionShape_trainedShape, width_trainedShape]; norm_num) (activationBound := 6)
  (by norm_num)

end Transformer.CapriMilli.Wide
