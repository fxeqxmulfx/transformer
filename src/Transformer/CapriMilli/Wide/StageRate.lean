module

public import Transformer.CapriMilli.Wide.StageSlope
public import Transformer.Landscape.SaddleAvoidance.LocalInequality
public import Transformer.Landscape.SaddleAvoidance.Minimizers

/-!
# A stage of the much wider Capri-Milli: one rate for all stages

Target T9b, the convergence of the training. The gradient of the loss of a stage is Lipschitz on the
whole space of matrices, and one constant serves every stage with the features and the class rows
below given bounds (`exists_gradient_slope`). The constant depends on these two bounds, the scale,
`eps` and the numbers of questions, units, channels and classes, and it is not computed. The rows of
the stream and the targets do not enter it.

With a Lipschitz gradient, an analytic loss and bounded runs, the theorems of
`Landscape.SaddleAvoidance` (after Lee, Simchowitz, Jordan and Recht, arXiv:1602.04915, and the
inequality of Łojasiewicz) give the convergence of gradient descent from almost every start to a
critical point that is no strict saddle (`ae_exists_tendsto_of_isCompact`). The runs are bounded
because the loss falls along them and the weight decay makes its sublevel sets compact.
`exists_rate_tendsto` is this for the stages.

So the rate can be chosen before the start of a training in stages is drawn: later stages have other
rows of the stream and other features, but the same bounds.
-/

@[expose] public section

open Filter MeasureTheory Set Topology
open scoped NNReal
open Transformer.Landscape.SaddleAvoidance (IsStrictSaddle ae_exists_tendsto_not_isStrictSaddle
  antitone_iterate exists_frequently_norm_add_sub_lt exists_isLojasiewiczAt_of_analyticOnNhd
  gradientStep)

namespace Transformer.CapriMilli.Wide

variable {question unit channel category parameter : Type*} [Fintype question] [Fintype unit]
  [Fintype channel] [Fintype category] {eps : ℝ}

/-- **Gradient descent from almost every start converges** to a critical point that is no strict
saddle, for an analytic loss with a Lipschitz gradient and compact sublevel sets. -/
theorem ae_exists_tendsto_of_isCompact {place : Type*} [NormedAddCommGroup place]
    [InnerProductSpace ℝ place] [FiniteDimensional ℝ place] [MeasurableSpace place]
    [BorelSpace place] (measure : Measure place) [measure.IsAddHaarMeasure] {loss : place → ℝ}
    (analytic : AnalyticOnNhd ℝ loss univ) {slope : ℝ≥0}
    (lipschitz : LipschitzWith slope (gradient loss))
    (compact : ∀ level, IsCompact {point | loss point ≤ level}) {rate : ℝ} (rate_pos : 0 < rate)
    (small : rate * slope < 1) :
    ∀ᵐ start ∂measure, ∃ limit, gradient loss limit = 0 ∧ ¬IsStrictSaddle loss limit ∧
      Tendsto (fun step => (gradientStep loss rate)^[step] start) atTop (𝓝 limit) := by
  have found := ae_exists_tendsto_not_isStrictSaddle measure Measure.AbsolutelyContinuous.rfl
    analytic.contDiff lipschitz rate_pos small (Λ := {0}) (by simp)
    (fun point _ => exists_isLojasiewiczAt_of_analyticOnNhd analytic point)
    (Eventually.of_forall fun start => by
      obtain ⟨point, -, near⟩ := exists_frequently_norm_add_sub_lt (Λ := {0})
        (compact (loss start)) (u := fun step => (gradientStep loss rate)^[step] start) fun step =>
          ⟨0, mem_singleton 0, by
            rw [add_zero]
            exact antitone_iterate (differentiableOn_univ.1 analytic.differentiableOn) lipschitz
              rate_pos.le small.le start (Nat.zero_le step)⟩
      exact ⟨point, near⟩)
  filter_upwards [found] with start ⟨limit, tends, rests, regular⟩
  exact ⟨limit, rests, regular, tends⟩

/-- **One Lipschitz constant for all stages.** The gradient of the loss of a stage is Lipschitz on
the whole space, with one constant `slope + |decay|` for a family of stages with the features and
the class rows below given bounds. -/
theorem exists_gradient_slope {features : parameter → question → unit → ℝ} {featureBound : ℝ}
    {rows : parameter → category → channel → ℝ} {rowBound : ℝ} (eps_pos : 0 < eps)
    (feature_le : ∀ member item input, |features member item input| ≤ featureBound)
    (row_le : ∀ member answer index, |rows member answer index| ≤ rowBound) (scale : ℝ)
    (base : parameter → question → channel → ℝ) (target : parameter → question → category) :
    ∃ slope ≥ 0, ∀ member decay, ∀ first second : EuclideanSpace ℝ (unit × channel),
      ‖gradient (stageLoss eps scale decay (features member) (base member) (rows member)
          (target member)) first - gradient (stageLoss eps scale decay (features member)
            (base member) (rows member) (target member)) second‖ ≤
        (slope + |decay|) * ‖first - second‖ := by
  choose size _ slope slope_nonneg moves using fun entry : unit × channel =>
    steady_gradient eps_pos feature_le row_le scale base target entry.1 entry.2
  refine ⟨∑ entry, slope entry, Finset.sum_nonneg fun entry _ => slope_nonneg entry,
    fun member decay first second => ?_⟩
  set loss := stageLoss (unit := unit) eps scale decay (features member) (base member) (rows member)
    (target member) with loss_eq
  have rest : ‖gradient loss first - gradient loss second - decay • (first - second)‖ ≤
      ∑ entry, slope entry * ‖first - second‖ := by
    rw [EuclideanSpace.norm_eq, Real.sqrt_le_left (Finset.sum_nonneg fun entry _ =>
      mul_nonneg (slope_nonneg entry) (norm_nonneg _))]
    refine (Finset.sum_sq_le_sq_sum_of_nonneg fun _ _ => norm_nonneg _).trans ?_
    gcongr with entry
    refine le_trans (le_of_eq ?_) (moves entry member first second).2
    rw [Real.norm_eq_abs]
    simp only [PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul, loss_eq,
      gradient_stageLoss_apply eps_pos]
    ring_nf
  rw [← Finset.sum_mul] at rest
  calc _ = ‖(gradient loss first - gradient loss second - decay • (first - second)) +
        decay • (first - second)‖ := by rw [sub_add_cancel]
    _ ≤ (∑ entry, slope entry) * ‖first - second‖ + |decay| * ‖first - second‖ :=
        (norm_add_le _ _).trans (add_le_add rest (by rw [norm_smul, Real.norm_eq_abs]))
    _ = _ := by ring

/-- **Gradient descent from almost every start converges, at one rate for all stages.** Below a
rate that depends on the bounds of the features, of the class rows and of the weight decay, on the
scale, on `eps` and on the shape, the limit is a critical point of the loss of the stage and no
strict saddle. The rows of the stream, the targets and the size of the start do not change the
rate. -/
theorem exists_rate_tendsto (eps_pos : 0 < eps) (scale featureBound rowBound decayLimit : ℝ) :
    ∃ rateBound > (0 : ℝ), ∀ (features : question → unit → ℝ) (rows : category → channel → ℝ),
      (∀ item input, |features item input| ≤ featureBound) →
      (∀ answer index, |rows answer index| ≤ rowBound) →
      ∀ (base : question → channel → ℝ) (target : question → category) (decay : ℝ), 0 < decay →
        decay ≤ decayLimit → ∀ rate, 0 < rate → rate < rateBound →
        ∀ᵐ start : EuclideanSpace ℝ (unit × channel), ∃ limit,
          gradient (stageLoss eps scale decay features base rows target) limit = 0 ∧
          ¬IsStrictSaddle (stageLoss eps scale decay features base rows target) limit ∧
          Tendsto (fun step => (gradientStep (stageLoss eps scale decay features base rows target)
            rate)^[step] start) atTop (𝓝 limit) := by
  let Stage := {data : (question → unit → ℝ) × (category → channel → ℝ) × (question → channel → ℝ) ×
    (question → category) // (∀ item input, |data.1 item input| ≤ featureBound) ∧
      ∀ answer index, |data.2.1 answer index| ≤ rowBound}
  obtain ⟨slope, slope_nonneg, moves⟩ := exists_gradient_slope (parameter := Stage) (unit := unit)
    (features := fun stage => stage.1.1) (rows := fun stage => stage.1.2.1) eps_pos
    (fun stage => stage.2.1) (fun stage => stage.2.2) scale (fun stage => stage.1.2.2.1)
    fun stage => stage.1.2.2.2
  refine ⟨1 / (slope + |decayLimit| + 1), by positivity, fun features rows feature_le row_le base
    target decay decay_pos decay_le rate rate_pos rate_lt => ?_⟩
  refine ae_exists_tendsto_of_isCompact volume
    (analyticOnNhd_stageLoss features scale decay base rows target eps_pos)
    (slope := (slope + |decay|).toNNReal) (LipschitzWith.of_dist_le' fun first second => ?_)
    (isCompact_stageLoss_le (unit := unit) features scale base rows target eps_pos decay_pos)
    rate_pos ?_
  · rw [dist_eq_norm, dist_eq_norm]
    exact moves ⟨(features, rows, base, target), feature_le, row_le⟩ decay first second
  · rw [Real.coe_toNNReal _ (by positivity)]
    rw [lt_div_iff₀ (by positivity)] at rate_lt
    have : |decay| ≤ |decayLimit| := by
      rw [abs_of_pos decay_pos]
      exact decay_le.trans (le_abs_self _)
    nlinarith

/-! The witnesses: two questions with the features `(1, 0)` and `(0, 1)`, three channels, two
classes with the rows `(1, 0, 0)` and `(0, 1, 0)`, the `eps` of the recorded program and its weight
decay. The first is for half the square of the norm on the line, the last discharges the conditions
inside the statement too. -/

example := ae_exists_tendsto_of_isCompact (volume : Measure ℝ)
  (loss := fun point : ℝ => (1 / 2 : ℝ) * ‖point‖ ^ 2)
  (fun _ _ => analyticAt_const.mul (contDiff_norm_sq ℝ).contDiffAt.analyticAt) (slope := 1)
  (by rw [Landscape.SaddleAvoidance.gradient_half_mul_norm_sq]; exact LipschitzWith.id)
  (fun level => (isCompact_closedBall (0 : ℝ) √(2 * level)).of_isClosed_subset
    (isClosed_le (by fun_prop) continuous_const) fun point below => by
      have low : (1 / 2 : ℝ) * ‖point‖ ^ 2 ≤ level := below
      rw [mem_closedBall_zero_iff]
      exact Real.le_sqrt_of_sq_le (by linarith))
  (rate := 1 / 2) (by norm_num) (by norm_num)

example := exists_gradient_slope (eps := 1e-5) (by norm_num)
  (fun _ : Unit => witness_feature_le) (fun _ => witness_row_le) 1
  (fun _ => 0) fun _ => id

example : ∃ rate > (0 : ℝ), ∀ᵐ start : EuclideanSpace ℝ (Fin 2 × Fin 3), ∃ limit, Tendsto
    (fun step => (gradientStep (stageLoss 1e-5 1 0.01 (fun item input : Fin 2 =>
      (if item = input then 1 else 0 : ℝ)) 0 ![![1, 0, 0], ![0, 1, 0]] id) rate)^[step] start)
        atTop (𝓝 limit) := by
  obtain ⟨rateBound, rateBound_pos, converges⟩ := exists_rate_tendsto (question := Fin 2)
    (unit := Fin 2) (channel := Fin 3) (category := Fin 2) (eps := 1e-5) (by norm_num) 1 1 1 1
  refine ⟨rateBound / 2, half_pos rateBound_pos, ?_⟩
  filter_upwards [converges _ _ witness_feature_le witness_row_le 0 id 0.01 (by norm_num)
    (by norm_num) _ (half_pos rateBound_pos) (half_lt_self rateBound_pos)] with start found
  exact found.imp fun _ => And.right ∘ And.right

end Transformer.CapriMilli.Wide
