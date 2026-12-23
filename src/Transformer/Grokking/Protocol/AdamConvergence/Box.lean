module

public import Transformer.Grokking.Protocol.AdamConvergence.Interface
public import Transformer.Landscape.SaddleAvoidance.GradientDescent

/-!
# The closed box and the Lyapunov function of AdamW on it

Source: `review/flat_spectrum.md`, items WD13 and WD17. A closed box `|x i| ≤ radius` with
`decay · radius < 1` lies in the open box where every limit of AdamW lies
(`closedBox_subset_decayBox`). It is compact and convex (`isCompact_closedBox`,
`convex_closedBox`), and on it the Lyapunov function `loss + ε Σ h` and its gradient are
continuous for an analytic loss (`continuousOn_penalizedLoss`, `continuousOn_penalizedGradient`).
The gradient of an analytic loss is Lipschitz there (`exists_lipschitzOnWith_gradient`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Transformer.Grokking.FlatSpectrum.Training
open scoped NNReal

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ} {eps decay radius : ℝ}

omit [Fintype ι] in
lemma closedBox_subset_decayBox (decay_nonneg : 0 ≤ decay) (radius_lt : decay * radius < 1) :
    closedBox ι radius ⊆ decayBox ι decay := fun _ member coordinate =>
  (mul_le_mul_of_nonneg_left (member coordinate) decay_nonneg).trans_lt radius_lt

omit [Fintype ι] in
/-- The closed box is the image of a product of intervals. -/
lemma closedBox_eq_image (ι : Type*) (radius : ℝ) : closedBox ι radius =
    WithLp.toLp 2 '' Set.univ.pi fun _ : ι => Set.Icc (-radius) radius := by
  ext point
  constructor
  · exact fun member => ⟨WithLp.ofLp point, fun coordinate _ => abs_le.1 (member coordinate), rfl⟩
  · rintro ⟨values, member, rfl⟩ coordinate
    exact abs_le.2 (member coordinate trivial)

theorem isCompact_closedBox (ι : Type*) [Fintype ι] (radius : ℝ) :
    IsCompact (closedBox ι radius) := by
  rw [closedBox_eq_image]
  exact (isCompact_univ_pi fun _ => isCompact_Icc).image (PiLp.continuous_toLp 2 _)

omit [Fintype ι] in
theorem convex_closedBox (ι : Type*) (radius : ℝ) : Convex ℝ (closedBox ι radius) := by
  intro first first_member second second_member left right left_nonneg right_nonneg total coordinate
  have first_le := first_member coordinate
  have second_le := second_member coordinate
  rw [PiLp.add_apply, PiLp.smul_apply, PiLp.smul_apply, smul_eq_mul, smul_eq_mul]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul, abs_of_nonneg left_nonneg, abs_of_nonneg right_nonneg]
  calc left * |first coordinate| + right * |second coordinate|
      ≤ left * radius + right * radius := by gcongr
    _ = radius := by rw [← add_mul, total, one_mul]

/-- The gradient of an analytic loss is continuously differentiable. -/
theorem contDiff_gradient_of_analytic (analytic : ∀ point, AnalyticAt ℝ loss point) :
    ContDiff ℝ 1 (gradient loss) :=
  Landscape.SaddleAvoidance.contDiff_gradient
    (contDiff_iff_contDiffAt.2 fun point => (analytic point).contDiffAt)

/-- **The gradient of an analytic loss is Lipschitz on the closed box.** -/
theorem exists_lipschitzOnWith_gradient (analytic : ∀ point, AnalyticAt ℝ loss point)
    (radius : ℝ) : ∃ smoothness : ℝ≥0,
      LipschitzOnWith smoothness (gradient loss) (closedBox ι radius) :=
  (contDiff_gradient_of_analytic analytic).contDiffOn.exists_lipschitzOnWith one_ne_zero
    (convex_closedBox ι radius) (isCompact_closedBox ι radius)

/-- **The Lyapunov function is continuous on the closed box.** -/
theorem continuousOn_penalizedLoss (analytic : ∀ point, AnalyticAt ℝ loss point)
    (decay_pos : 0 < decay) (radius_lt : decay * radius < 1) :
    ContinuousOn (penalizedLoss loss eps decay) (closedBox ι radius) := fun point member =>
  (hasGradientAt_penalizedLoss decay_pos (analytic point).differentiableAt
    (closedBox_subset_decayBox decay_pos.le radius_lt member)).continuousAt.continuousWithinAt

/-- **The gradient of the Lyapunov function is continuous on the closed box.** -/
theorem continuousOn_penalizedGradient (analytic : ∀ point, AnalyticAt ℝ loss point)
    (decay_pos : 0 < decay) (radius_lt : decay * radius < 1) :
    ContinuousOn (penalizedGradient loss eps decay) (closedBox ι radius) := by
  refine (PiLp.continuous_toLp 2 _).comp_continuousOn (continuousOn_pi.2 fun coordinate => ?_)
  have value : Continuous fun point : EuclideanSpace ℝ ι => point coordinate :=
    (EuclideanSpace.proj coordinate : EuclideanSpace ℝ ι →L[ℝ] ℝ).continuous
  have field : Continuous fun point => gradient loss point coordinate :=
    (EuclideanSpace.proj coordinate : EuclideanSpace ℝ ι →L[ℝ] ℝ).continuous.comp
      (contDiff_gradient_of_analytic analytic).continuous
  refine field.continuousOn.add (continuousOn_const.mul ((continuousOn_const.mul
    value.continuousOn).div (continuousOn_const.sub (continuousOn_const.mul
      value.abs.continuousOn)) fun point member => ?_))
  have := closedBox_subset_decayBox decay_pos.le radius_lt member coordinate
  linarith

/-! The witnesses: the loss `0` on two coordinates, decay `1` and the box of radius `1/2`. -/

example := closedBox_subset_decayBox (ι := Fin 2) (decay := 1) (radius := 1 / 2) zero_le_one
  (by norm_num)

example := contDiff_gradient_of_analytic (loss := (0 : EuclideanSpace ℝ (Fin 2) → ℝ))
  fun _ => analyticAt_const

example := exists_lipschitzOnWith_gradient (loss := (0 : EuclideanSpace ℝ (Fin 2) → ℝ))
  (fun _ => analyticAt_const) (1 / 2)

example := continuousOn_penalizedLoss (loss := (0 : EuclideanSpace ℝ (Fin 2) → ℝ)) (eps := 1)
  (decay := 1) (radius := 1 / 2) (fun _ => analyticAt_const) one_pos (by norm_num)

example := continuousOn_penalizedGradient (loss := (0 : EuclideanSpace ℝ (Fin 2) → ℝ)) (eps := 1)
  (decay := 1) (radius := 1 / 2) (fun _ => analyticAt_const) one_pos (by norm_num)

end Transformer.Grokking.Protocol.AdamConvergence
