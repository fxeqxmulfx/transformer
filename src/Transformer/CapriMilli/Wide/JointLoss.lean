module

public import Transformer.CapriMilli.Wide.JointLast
public import Transformer.CapriMilli.Wide.JointRest
public import Transformer.CapriMilli.V3.AnalyticLoss
public import Transformer.CapriMilli.V3.Cap

/-!
# A much wider Capri-Milli, all weights trained together: the loss of all weights

`jointLoss` is the function that gradient descent with weight decay lowers when all numbers of the
network train together on the full table: the mean cross-entropy over all `903264` questions plus
`decay / 2` times the squared length of the table and the matrices. The offsets of LeRoPE and the
gains of SSMax are not decayed, as in the program (`decays`).

As a function of the last matrix `Down` alone, the others held fixed, it is the loss of a stage,
`stageLoss`, and a constant (`jointLoss_embedLast`). So where the loss of all weights rests, that of
the stage rests (`restsAt_stageLoss`). Nothing is said here about the other weights: the table, the
attention and all other matrices are where the joint training has put them.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`, in the real arithmetic of
`CapriMilli.V3`. The program uses AdamW and drawn batches; plain gradient descent with decay on the
full table is chosen here.
-/

@[expose] public section

open Transformer.Capri (Channel Inner Layer Row Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer)
open Transformer.Landscape.Neural (crossEntropy meanCrossEntropy)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- **The loss of all weights** on the full table, with weight decay on the table and the
matrices. -/
noncomputable def jointLoss (activationBound decay : ℝ)
    (parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))) : ℝ :=
  meanLoss activationBound Finset.univ parameters +
    decay / 2 * ∑ coordinate, if decays coordinate then parameters coordinate ^ 2 else 0

/-- The loss of all weights is analytic at every checkpoint. -/
theorem analyticAt_jointLoss (activationBound decay : ℝ)
    (point : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :
    AnalyticAt ℝ (jointLoss (shape := shape) activationBound decay) point := by
  refine (analyticAt_meanLoss activationBound Finset.univ point).fun_add
    (analyticAt_const.fun_mul (Finset.analyticAt_fun_sum _ fun coordinate _ => ?_))
  split_ifs
  · exact (Landscape.Neural.analyticAt_parameter coordinate point).fun_pow 2
  · exact analyticAt_const

theorem contDiff_jointLoss (activationBound decay : ℝ) {order : WithTop ℕ∞} :
    ContDiff ℝ order (jointLoss (shape := shape) activationBound decay) :=
  AnalyticOnNhd.contDiff fun point _ => analyticAt_jointLoss activationBound decay point

/-- The parameters with another matrix `Down` in the last block. -/
noncomputable def embedLast (parameters : EuclideanSpace ℝ (Coordinate shape))
    (down : EuclideanSpace ℝ (Inner shape.toShape × Channel shape.toShape)) :
    EuclideanSpace ℝ (Coordinate shape) :=
  WithLp.toLp 2 (withLast (WithLp.ofLp parameters) down)

theorem embedLast_lastDown (parameters : EuclideanSpace ℝ (Coordinate shape)) :
    embedLast parameters (lastDown (WithLp.ofLp parameters)) = parameters := by
  rw [embedLast, withLast_lastDown]

/-- The entry of a matrix as a coordinate of the last block. -/
def lastEntry (shape : Shape) (entry : Inner shape.toShape × Channel shape.toShape) :
    Coordinate shape :=
  .down (lastBlock shape) entry.1 entry.2

theorem lastEntry_injective (shape : Shape) : Function.Injective (lastEntry shape) := by
  rintro ⟨input, output⟩ ⟨other_input, other_output⟩ same
  simpa [lastEntry] using same

/-- Outside the last matrix nothing changes. -/
theorem embedLast_apply_of_notMem (parameters : EuclideanSpace ℝ (Coordinate shape))
    (down : EuclideanSpace ℝ (Inner shape.toShape × Channel shape.toShape))
    {coordinate : Coordinate shape} (outside : coordinate ∉ Set.range (lastEntry shape)) :
    embedLast parameters down coordinate = parameters coordinate := by
  cases coordinate with
  | down block input output =>
    refine ite_eq_right fun last => outside ⟨(input, output), ?_⟩
    rw [lastEntry, last]
  | _ => rfl

theorem embedLast_lastEntry (parameters : EuclideanSpace ℝ (Coordinate shape))
    (down : EuclideanSpace ℝ (Inner shape.toShape × Channel shape.toShape))
    (entry : Inner shape.toShape × Channel shape.toShape) :
    embedLast parameters down (lastEntry shape entry) = down entry :=
  ite_eq_left rfl

/-- The distance of the parameters is that of the last matrices. -/
theorem norm_embedLast_sub (parameters : EuclideanSpace ℝ (Coordinate shape))
    (down : EuclideanSpace ℝ (Inner shape.toShape × Channel shape.toShape)) :
    ‖embedLast parameters down - parameters‖ =
      ‖down - lastDown (WithLp.ofLp parameters)‖ := by
  rw [EuclideanSpace.norm_eq, EuclideanSpace.norm_eq]
  congr 1
  refine (Fintype.sum_of_injective (lastEntry shape) (lastEntry_injective shape) _ _
    (fun coordinate outside => ?_) fun entry => ?_).symm
  · rw [PiLp.sub_apply, embedLast_apply_of_notMem parameters down outside, sub_self, norm_zero,
      zero_pow two_ne_zero]
  · rw [PiLp.sub_apply, PiLp.sub_apply, embedLast_lastEntry]
    rfl

/-- **In the last matrix alone the loss of all weights is the loss of a stage** and a constant. -/
theorem jointLoss_embedLast (one_pass : shape.passes = 1) (activationBound decay : ℝ)
    (parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape)))
    (down : EuclideanSpace ℝ
      (Inner (divisionShape shape).toShape × Channel (divisionShape shape).toShape)) :
    jointLoss activationBound decay (embedLast parameters down) =
      stageLoss rowEps (writeScale (divisionShape shape)) decay
        (lastFeatures activationBound (WithLp.ofLp parameters))
        (lastStream activationBound (WithLp.ofLp parameters)) (tableRow (WithLp.ofLp parameters))
        (fun question => residueToken (answer question)) down +
      decay / 2 * ∑ coordinate, (if decays coordinate then
        embedLast parameters 0 coordinate ^ 2 else 0) := by
  have table : meanLoss activationBound Finset.univ (embedLast parameters down) =
      meanCrossEntropy Finset.univ (fun question => scoresAfter (writeScale (divisionShape shape))
        (tableRow (WithLp.ofLp parameters)) (lastStream activationBound (WithLp.ofLp parameters)
          question) (written rowEps (lastFeatures activationBound (WithLp.ofLp parameters)) down
            question)) fun question => residueToken (answer question) := by
    unfold meanLoss
    congr 1
    funext question
    exact questionLogits_withLast one_pass activationBound _ down question
  have square : ∑ coordinate, (if decays coordinate then
      embedLast parameters down coordinate ^ 2 else 0) =
      ‖down‖ ^ 2 + ∑ coordinate, (if decays coordinate then
        embedLast parameters 0 coordinate ^ 2 else 0) := by
    rw [EuclideanSpace.real_norm_sq_eq, ← sub_eq_iff_eq_add, ← Finset.sum_sub_distrib]
    refine (Fintype.sum_of_injective (lastEntry _) (lastEntry_injective _) _ _
      (fun coordinate outside => ?_) fun entry => ?_).symm
    · rw [embedLast_apply_of_notMem parameters down outside,
        embedLast_apply_of_notMem parameters 0 outside, sub_self]
    · rw [embedLast_lastEntry, embedLast_lastEntry]
      simp [lastEntry, decays]
  rw [jointLoss, table, square, stageLoss]
  ring

/-- **Where the loss of all weights rests, the loss of the last stage rests**, with the features,
the stream and the table of that point. -/
theorem restsAt_stageLoss (one_pass : shape.passes = 1) {activationBound decay : ℝ}
    {parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))}
    (rests : RestsAt (jointLoss (shape := shape) activationBound decay) parameters) :
    RestsAt (stageLoss rowEps (writeScale (divisionShape shape)) decay
        (lastFeatures activationBound (WithLp.ofLp parameters))
        (lastStream activationBound (WithLp.ofLp parameters)) (tableRow (WithLp.ofLp parameters))
        fun question => residueToken (answer question)) (lastDown (WithLp.ofLp parameters)) :=
  (rests.of_embed (embedLast parameters) (embedLast_lastDown parameters)
    (norm_embedLast_sub parameters)).of_add_const _
      (jointLoss_embedLast one_pass activationBound decay parameters)

/-! The witnesses, at the recorded shape. `restsAt_stageLoss` is applied to zero weights in
`JointTrap.lean`. -/

example := embedLast_apply_of_notMem (shape := trainedShape) 0 0 (coordinate := .table 0 (0, 0, 0))
  fun ⟨_, same⟩ => by cases same

example := jointLoss_embedLast (shape := trainedShape) rfl 6 (1 / 100) 0 0

end Transformer.CapriMilli.Wide
