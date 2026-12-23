module

public import Transformer.CapriMilli.Wide.JointGuard

/-!
# A much wider Capri-Milli, all weights trained together: rest or escape

Gradient descent on an analytic loss that is not negative and that bounds a multiple of the square
of every decayed weight, with the other weights free (`ae_tendsto_or_escapes`). For every level and
every bound there is a rate bound such that for every smaller rate, from almost every start with a
loss at most the level, either some undecayed weight passes `bound` in size at some step, or the
run converges to a critical point of the loss that is not a strict saddle.

"Almost every" is in the sense of volume on the space of all the weights, so for any law of the
start that has a density. The program starts the offsets and the gains at fixed numbers, and for one
such choice the theorem says nothing: it holds for almost every choice of them.

Source: the scheme of arXiv:1602.04915 and arXiv:1710.07406 with the Łojasiewicz inequality, as in
`Landscape.SaddleAvoidance`; the guard of `JointGuard.lean` replaces the compact level sets.
-/

@[expose] public section

open Filter Topology Set MeasureTheory
open Transformer.Landscape.SaddleAvoidance

namespace Transformer.CapriMilli.Wide

variable {index : Type*} [Fintype index] {loss : EuclideanSpace ℝ index → ℝ}
  {decayed : index → Bool} {bound : ℝ}

/-- While the undecayed weights are at most `bound`, gradient descent on the loss and on the guarded
loss take the same steps. -/
theorem iterate_guarded_eq {rate : ℝ} {start : EuclideanSpace ℝ index}
    (inside : ∀ step coordinate, ¬ decayed coordinate →
      |(gradientStep loss rate)^[step] start coordinate| ≤ bound) (step : ℕ) :
    (gradientStep (guarded loss decayed bound) rate)^[step] start =
      (gradientStep loss rate)^[step] start := by
  induction step with
  | zero => rfl
  | succ step induct =>
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply', induct, gradientStep,
      gradientStep, (guarded_eventuallyEq (inside step)).gradient_eq]

/-- **A run converges to a point of rest or lets an undecayed weight escape**, from almost every
start and for every small rate. -/
theorem ae_tendsto_or_escapes (analytic : ∀ point, AnalyticAt ℝ loss point)
    (nonneg : ∀ point, 0 ≤ loss point) {pull : ℝ} (pull_pos : 0 < pull)
    (pulls : ∀ point coordinate, decayed coordinate → pull * point coordinate ^ 2 ≤ loss point)
    (level bound : ℝ) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      ∀ᵐ start : EuclideanSpace ℝ index, loss start ≤ level →
        (∃ step coordinate, ¬ decayed coordinate ∧
          bound < |(gradientStep loss rate)^[step] start coordinate|) ∨
        ∃ limit, Tendsto (fun step => (gradientStep loss rate)^[step] start) atTop (𝓝 limit) ∧
          gradient loss limit = 0 ∧ ¬ IsStrictSaddle loss limit := by
  have smooth : ContDiff ℝ 2 loss := AnalyticOnNhd.contDiff fun point _ => analytic point
  have guarded_smooth := contDiff_guarded smooth decayed bound
  have compact := isCompact_guarded_le smooth nonneg pull_pos pulls bound level
  obtain ⟨first, first_pos, avoids⟩ :=
    exists_pos_measure_sublevel_tendsto_strictSaddle_eq_zero volume guarded_smooth compact
  obtain ⟨cut, cut_smooth, ⟨lipschitz, cut_lipschitz⟩, region, region_open, covers, agrees⟩ :=
    exists_lipschitzWith_gradient_eqOn guarded_smooth compact
  refine ⟨min first (1 / ((lipschitz : ℝ) + 1)), lt_min first_pos (by positivity),
    fun rate rate_pos rate_lt => ?_⟩
  obtain ⟨stays, null⟩ := avoids rate rate_pos (rate_lt.trans_le (min_le_left _ _))
  have small : rate * lipschitz < 1 := by
    have below := rate_lt.trans_le (min_le_right _ _)
    rw [lt_div_iff₀ (by positivity)] at below
    nlinarith
  filter_upwards [measure_eq_zero_iff_ae_notMem.1 null] with start regular low
  refine or_iff_not_imp_left.2 fun free => ?_
  push Not at free
  have inside := fun step coordinate decays => free step coordinate decays
  have same := iterate_guarded_eq inside
  have member : start ∈ {point | guarded loss decayed bound point ≤ level} := by
    exact (guarded_eventuallyEq (point := start) (inside 0)).self_of_nhds.trans_le low
  have cut_run (step : ℕ) : (gradientStep cut rate)^[step] start =
      (gradientStep loss rate)^[step] start :=
    (iterate_gradientStep_eq_of_eqOn region_open covers agrees stays member step).trans (same step)
  obtain ⟨limit, limit_member, cluster⟩ := compact.exists_mapClusterPt (f := atTop)
    (u := fun step => (gradientStep loss rate)^[step] start)
    (tendsto_principal.2 (Eventually.of_forall fun step => by
      have here := stays.iterate step member
      rwa [same step] at here))
  have limit_inside (coordinate : index) (decays : ¬ decayed coordinate) :
      |limit coordinate| ≤ bound := by
    have closed : IsClosed {point : EuclideanSpace ℝ index | |point coordinate| ≤ bound} :=
      isClosed_le (PiLp.continuous_apply 2 (fun _ : index => ℝ) coordinate).abs continuous_const
    by_contra outside
    obtain ⟨step, far⟩ := (mapClusterPt_iff_frequently.1 cluster _
      (closed.isOpen_compl.mem_nhds outside)).exists
    exact far (inside step coordinate decays)
  have cut_germ : cut =ᶠ[𝓝 limit] loss :=
    (eventuallyEq_of_mem (region_open.mem_nhds (covers limit_member)) agrees).trans
      (guarded_eventuallyEq limit_inside)
  obtain ⟨exponent, exponent_nonneg, exponent_lt, inequality⟩ :=
    exists_isLojasiewiczAt_of_analyticAt (analytic limit)
  have converges : Tendsto (fun step => (gradientStep loss rate)^[step] start) atTop
      (𝓝 limit) := by
    simp only [← cut_run] at cluster ⊢
    exact tendsto_of_isLojasiewiczAt (cut_smooth.differentiable (by norm_num)) cut_lipschitz
      rate_pos small exponent_nonneg exponent_lt (inequality.congr_of_eventuallyEq cut_germ.symm)
        cluster
  refine ⟨limit, converges, gradient_eq_zero_of_tendsto (contDiff_gradient smooth).continuous
    rate_pos.ne' converges, fun saddle => regular ⟨member, limit, ?_, ?_⟩⟩
  · exact saddle.congr_of_eventuallyEq (guarded_eventuallyEq limit_inside)
  · simpa only [same] using converges

/-! The witnesses: one weight, undecayed, and the loss `x²` with the rate `1 / 4`, or one decayed
weight. -/

private theorem analyticAt_square (point : EuclideanSpace ℝ (Fin 1)) :
    AnalyticAt ℝ (fun other : EuclideanSpace ℝ (Fin 1) => other 0 ^ 2) point :=
  ((PiLp.proj (𝕜 := ℝ) 2 (fun _ : Fin 1 => ℝ) 0).analyticAt point).fun_pow 2

example := iterate_guarded_eq (loss := fun _ : EuclideanSpace ℝ (Fin 1) => 0)
  (decayed := fun _ => true) (bound := 1) (rate := 1) (start := 0) (by simp) 3

example := ae_tendsto_or_escapes (decayed := fun _ : Fin 1 => true) analyticAt_square
  (fun point => sq_nonneg _) one_pos (fun point coordinate _ => by
    rw [one_mul, Subsingleton.elim coordinate 0]) 1 1

end Transformer.CapriMilli.Wide
