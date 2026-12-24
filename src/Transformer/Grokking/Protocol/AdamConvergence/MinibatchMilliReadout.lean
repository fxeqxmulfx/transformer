module

public import Mathlib.Analysis.Calculus.Deriv.Pi
public import Transformer.CapriMilli.V3.AnalyticDamping
public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchReadout

/-!
# Capri-Milli v3: the gradient of one question at a row that it does not read

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference` and `train_division`. The
table is tied: its normalized rows are the first states of the tokens and the readout of the
classes. A window `a, b, c` looks up three rows. Changing any other row changes no state of the
network (`hidden_update_table`), only the logit of its class. So the gradient of the loss of one
question (`questionSlopes`) at the row of a class that is not one of its tokens is the formula of
`MinibatchReadout` for the state at the position of `c` (`questionSlopes_table`), for every shape,
every number of passes, every activation bound and every checkpoint.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Transformer.CapriMilli.V3
open Transformer.Capri (Channel Row Token rowEps)
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer)
open Transformer.Grokking.Geometry (probability)
open Transformer.Landscape.Neural (crossEntropy rmsNorm tiedReadout)

/-- The coordinate of the gradient is the derivative along the coordinate. -/
theorem hasDerivAt_update_lossField {ι : Type*} [Fintype ι] [DecidableEq ι]
    {loss : EuclideanSpace ℝ ι → ℝ} {point : ι → ℝ}
    (smooth : DifferentiableAt ℝ loss (WithLp.toLp 2 point)) (coordinate : ι) :
    HasDerivAt (fun value => loss (WithLp.toLp 2 (Function.update point coordinate value)))
      (lossField loss point coordinate) (point coordinate) := by
  have line : HasDerivAt (fun value => WithLp.toLp 2 (Function.update point coordinate value))
      (WithLp.toLp 2 (Pi.single coordinate (1 : ℝ)) : EuclideanSpace ℝ ι) (point coordinate) :=
    (PiLp.continuousLinearEquiv 2 ℝ fun _ : ι => ℝ).symm.hasFDerivAt.comp_hasDerivAt _
      (hasDerivAt_update point coordinate (point coordinate))
  have outer : HasFDerivAt loss (InnerProductSpace.toDual ℝ _ (gradient loss (WithLp.toLp 2 point)))
      (WithLp.toLp 2 (Function.update point coordinate (point coordinate))) := by
    rw [Function.update_eq_self]
    exact smooth.hasGradientAt.hasFDerivAt
  refine (outer.comp_hasDerivAt _ line).congr_deriv ?_
  rw [InnerProductSpace.toDual_apply_apply, PiLp.inner_apply]
  simp [lossField, Pi.single_apply]

variable {shape : Shape}

/-- **No state reads the row of a token that is not in the window.** -/
theorem hidden_update_table (activationBound : ℝ) (weights : Weights shape)
    {token : Token shape.toShape} (entry : Channel shape.toShape) (value : ℝ) {length : ℕ}
    {tokens : Fin length → Token shape.toShape} (unread : ∀ position, tokens position ≠ token) :
    hidden activationBound (Function.update weights (.table token entry) value) tokens =
      hidden activationBound weights tokens := by
  have same_mixed : ∀ block position visible,
      mixedValues (Function.update weights (.table token entry) value) block position visible =
        mixedValues weights block position visible := fun block position visible => by
    funext place
    obtain ⟨head, channel⟩ := place
    simp only [mixedValues, attentionWeight, CapriMilli.V3.score, turnedHead, turnAngle,
      projected, ne_eq, reduceCtorEq, not_false_eq_true, Function.update_of_ne]
  have same_visit : ∀ block, visit (length := length) activationBound
      (Function.update weights (.table token entry) value) block =
        visit activationBound weights block := fun block => by
    funext rows position channel
    simp only [visit, afterAttention, attentionWrite, same_mixed, feedForwardWrite, ne_eq,
      reduceCtorEq, not_false_eq_true, Function.update_of_ne]
  have same_pass : pass (length := length) activationBound
      (Function.update weights (.table token entry) value) = pass activationBound weights := by
    funext rows
    simp only [pass, same_visit]
  have same_rows : (fun position => tableRow (Function.update weights (.table token entry) value)
      (tokens position)) = fun position => tableRow weights (tokens position) := by
    funext position
    refine congrArg (rmsNorm rowEps) (funext fun channel =>
      Function.update_of_ne (fun equal => ?_) _ _)
    exact unread position (Coordinate.table.inj equal).1
  rw [CapriMilli.V3.hidden, same_pass, same_rows, CapriMilli.V3.hidden]

/-- The gradient of the loss of one question in the numbers of the network. -/
noncomputable def questionSlopes (activationBound : ℝ) (question : Question) :
    Weights (divisionShape shape) → Weights (divisionShape shape) :=
  lossField fun point => questionLoss activationBound (WithLp.ofLp point) question

/-- **The gradient of a question at the row of a class that is not one of its tokens.** -/
theorem questionSlopes_table (activationBound : ℝ) (question : Question)
    (weights : Weights (divisionShape shape)) {token : Token (divisionShape shape).toShape}
    (unread : ∀ position, questionTokens question position ≠ token)
    (entry : Channel (divisionShape shape).toShape) :
    questionSlopes activationBound question weights (.table token entry) =
      (probability (questionLogits activationBound weights question) token -
        if token = CapriMilli.V3.residueToken (answer question) then 1 else 0) *
          readoutSlope rowEps
            (CapriMilli.V3.hidden activationBound weights (questionTokens question) 2)
            (fun channel => weights (.table token channel)) entry := by
  have actual := hasDerivAt_update_lossField (loss := fun point =>
    questionLoss activationBound (WithLp.ofLp point) question) (point := weights)
    (analyticAt_questionLoss activationBound question _).differentiableAt (.table token entry)
  have formula := hasDerivAt_readoutLoss rowEps_pos
    (fun other channel => weights (.table other channel))
    (CapriMilli.V3.hidden activationBound weights (questionTokens question) 2)
    (CapriMilli.V3.residueToken (answer question)) token entry
  refine actual.unique (formula.congr_of_eventuallyEq (Filter.Eventually.of_forall fun value => ?_))
  refine congrArg (crossEntropy · _) (funext fun name => ?_)
  rw [questionLogits, CapriMilli.V3.logits, hidden_update_table activationBound weights entry value
    unread]
  refine congrArg (tiedReadout · _ name) (funext fun other => ?_)
  refine congrArg (rmsNorm rowEps) (funext fun channel => ?_)
  change Function.update weights (.table token entry) value (.table other channel) = _
  rcases eq_or_ne other token with rfl | different
  · rw [ite_eq_left rfl]
    rcases eq_or_ne channel entry with rfl | different
    · rw [Function.update_self, Function.update_self]
    · rw [Function.update_of_ne different, Function.update_of_ne fun equal =>
        different (Coordinate.table.inj equal).2]
  · rw [ite_eq_right different, Function.update_of_ne fun equal =>
      different (Coordinate.table.inj equal).1]

/-! The witnesses, at the trained shape: the question `0 / 1 + 1 = 1` does not read the row `5`. -/

example (weights : Weights trainedShape) := hasDerivAt_update_lossField (loss := fun point =>
  questionLoss (shape := trainedShape) 6 (WithLp.ofLp point) ((0, 1), 1)) (point := weights)
  (analyticAt_questionLoss 6 _ _).differentiableAt (.gain 0 0)

example (weights : Weights trainedShape) := questionSlopes_table (shape := trainedShape) 6
  ((0, 1), 1) weights (token := (5 : Fin 97))
  (fun position => by fin_cases position <;> exact Fin.ne_of_val_ne (by decide)) (0, 0, 0)

example (weights : Weights trainedShape) := hidden_update_table 6 weights (token := (5 : Fin 97))
  (0, 0, 0) 7 (tokens := ![(0 : Fin 97), 1, 1])
  fun position => by fin_cases position <;> exact Fin.ne_of_val_ne (by decide)

end Transformer.Grokking.Protocol.AdamConvergence
