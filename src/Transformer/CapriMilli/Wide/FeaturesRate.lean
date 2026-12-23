module

public import Transformer.CapriMilli.Wide.FeaturesFar
public import Transformer.CapriMilli.Wide.FeaturesStage

/-!
# The training of a stage keeps null sets null, for every rate but one

Part of target T9a, for the blocks after the first. A step of gradient descent on the loss of a
stage (`stageLoss`) pulls null sets of matrices back to null sets whenever `rate · decay ≠ 1`
(`quasiMeasurePreserving_stageStep`), so for every rate below `1 / decay`. The bound depends neither
on the features nor on the rows. That matters in a training in stages, where the features of a stage
are known only after the stages before it.

By `FeaturesFar.lean` it is enough that far away the loss without decay is a smooth function of the
direction and the inverse distance. The write of the matrix `point / small` is
`v / √(ε small² + mean square of v)` with `v` the product of the features with `point`
(`stretchedWrite`). At `small = 0` this is smooth in both as long as `v` is not zero, and some
direction makes `v` nonzero for each question whose features are not zero
(`exists_visible_direction`). A question with zero features has the write `0` everywhere.
-/

@[expose] public section

namespace Transformer.CapriMilli.Wide

open Filter MeasureTheory
open Transformer.Landscape.Neural (analyticAt_dense analyticAt_meanCrossEntropy
  analyticAt_meanSquare analyticAt_parameter analyticAt_sqrt_pos dense meanCrossEntropy meanSquare
  rmsNorm)
open Transformer.Landscape.SaddleAvoidance (gradientStep)

variable {question unit channel category : Type*} [Fintype question] [Fintype unit]
  [Fintype channel] [Fintype category] {eps scale : ℝ} {features : question → unit → ℝ}

/-- The write of the matrix `point / small`, as a function that makes sense at `small = 0`. -/
noncomputable def stretchedWrite (eps small : ℝ) (features : question → unit → ℝ)
    (point : EuclideanSpace ℝ (unit × channel)) (item : question) : channel → ℝ :=
  fun index => dense (fun input output => point (input, output)) (features item) index /
    √(eps * small ^ 2 + meanSquare (dense (fun input output => point (input, output))
      (features item)))

omit [Fintype question] in
/-- The stretched write is the write of the stage. -/
theorem written_eq_stretchedWrite {small : ℝ} (small_pos : 0 < small)
    (point : EuclideanSpace ℝ (unit × channel)) (item : question) :
    written eps features point item = stretchedWrite eps small features (small • point) item := by
  have scaled (index : channel) : dense (fun input output => (small • point) (input, output))
      (features item) index =
        small * dense (fun input output => point (input, output)) (features item) index := by
    simp only [dense, PiLp.smul_apply, smul_eq_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun input _ => by ring
  have square : meanSquare (dense (fun input output => (small • point) (input, output))
      (features item)) =
        small ^ 2 * meanSquare (dense (fun input output => point (input, output))
          (features item)) := by
    simp only [meanSquare, scaled, mul_pow, ← Finset.mul_sum, mul_div_assoc]
  funext index
  rw [stretchedWrite, scaled, square, written, rmsNorm,
    show eps * small ^ 2 + small ^ 2 * meanSquare (dense (fun input output => point (input, output))
      (features item)) = small ^ 2 * (eps + meanSquare (dense
        (fun input output => point (input, output)) (features item))) by ring,
    Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq small_pos.le, mul_div_mul_left _ _ small_pos.ne']

/-- Some direction gives every question with nonzero features a nonzero product. -/
theorem exists_visible_direction [Nonempty channel] (features : question → unit → ℝ) :
    ∃ direction : EuclideanSpace ℝ (unit × channel), ∀ item, features item ≠ 0 →
      0 < meanSquare (dense (fun input output => direction (input, output)) (features item)) := by
  obtain ⟨index⟩ := ‹Nonempty channel›
  have each (item : question) (visible : features item ≠ 0) :
      ∀ᵐ direction : EuclideanSpace ℝ (unit × channel),
        dense (fun input output => direction (input, output)) (features item) index ≠ 0 := by
    refine euclidean_ae_ne_zero (fun point => analyticAt_dense (v := fun _ => features item)
      (fun input output => analyticAt_parameter (input, output) point)
      (fun _ => analyticAt_const) index)
      (witness := WithLp.toLp 2 fun entry => features item entry.1) fun zero =>
        visible (funext fun input => ?_)
    simpa using (Finset.sum_eq_zero_iff_of_nonneg fun _ _ => mul_self_nonneg _).1 zero input
      (Finset.mem_univ _)
  obtain ⟨direction, apart⟩ := (ae_all_iff.2 fun item => ae_all_iff.2 (each item)).exists
  refine ⟨direction, fun item visible => div_pos (Finset.sum_pos' (fun _ _ => sq_nonneg _)
    ⟨index, Finset.mem_univ _, sq_pos_of_ne_zero (apart item visible)⟩) ?_⟩
  exact_mod_cast Fintype.card_pos_iff.2 ⟨index⟩

omit [Fintype question] in
/-- **The stretched write is smooth at the infinite distance**, in a direction that the question
sees. -/
theorem analyticAt_stretchedWrite {direction : EuclideanSpace ℝ (unit × channel)} {item : question}
    (visible : features item ≠ 0 → 0 < meanSquare
      (dense (fun input output => direction (input, output)) (features item))) (index : channel) :
    AnalyticAt ℝ (fun pair : ℝ × EuclideanSpace ℝ (unit × channel) =>
      stretchedWrite eps pair.1 features pair.2 item index) (0, direction) := by
  by_cases zero : features item = 0
  · have silent (pair : ℝ × EuclideanSpace ℝ (unit × channel)) :
        stretchedWrite eps pair.1 features pair.2 item index = 0 := by
      simp [stretchedWrite, zero, dense]
    simp only [silent]
    exact analyticAt_const
  have entries (input : unit) (output : channel) : AnalyticAt ℝ
      (fun pair : ℝ × EuclideanSpace ℝ (unit × channel) => pair.2 (input, output)) (0, direction) :=
    AnalyticAt.comp (g := fun point : EuclideanSpace ℝ (unit × channel) => point (input, output))
      (f := Prod.snd) (x := ((0 : ℝ), direction)) (analyticAt_parameter (input, output) direction)
      analyticAt_snd
  have products (output : channel) := analyticAt_dense (v := fun _ => features item) entries
    (fun _ => analyticAt_const) output
  have radicand := (analyticAt_const (v := eps)).fun_mul ((analyticAt_fst (𝕜 := ℝ)
    (p := ((0 : ℝ), direction))).fun_pow 2) |>.fun_add (analyticAt_meanSquare products)
  have positive : 0 < eps * ((0 : ℝ), direction).1 ^ 2 + meanSquare
      (dense (fun input output => direction (input, output)) (features item)) := by
    simpa using visible zero
  exact (products index).fun_div (analyticAt_sqrt_pos radicand positive)
    (Real.sqrt_pos.2 positive).ne'

/-- **The training of a stage keeps null sets null** for every rate but `1 / decay`, whatever the
features, the rows and the targets are. -/
theorem quasiMeasurePreserving_stageStep [Nonempty channel] (eps_pos : 0 < eps) (scale : ℝ)
    (features : question → unit → ℝ) (base : question → channel → ℝ)
    (rows : category → channel → ℝ) (target : question → category) {rate decay : ℝ}
    (regular : rate * decay ≠ 1) : QuasiMeasurePreserving
      (gradientStep (stageLoss (unit := unit) eps scale decay features base rows target) rate)
        volume volume := by
  obtain ⟨direction, visible⟩ := exists_visible_direction (channel := channel) features
  refine quasiMeasurePreserving_decayedStep (loss := fun down => meanCrossEntropy Finset.univ
    (fun item => scoresAfter scale rows (base item) (written eps features down item)) target)
    (fun point => ?_) (profile := fun small point => meanCrossEntropy Finset.univ
      (fun item => scoresAfter scale rows (base item)
        (stretchedWrite eps small features point item)) target)
    (fun small small_pos point => ?_) (direction := direction) ?_ regular
  · exact analyticAt_meanCrossEntropy _ (fun item _ answer =>
      Finset.analyticAt_fun_sum _ fun index _ =>
        (analyticAt_rowAfterStage eps_pos base item index point).fun_mul analyticAt_const) target
  · simp only [written_eq_stretchedWrite small_pos]
  · exact (analyticAt_meanCrossEntropy _ (fun item _ answer =>
      Finset.analyticAt_fun_sum _ fun index _ => (analyticAt_const.fun_add (analyticAt_const.fun_mul
        (analyticAt_stretchedWrite (visible item) index))).fun_mul analyticAt_const)
          target).contDiffAt

/-! The witnesses: two questions, one of them with zero features. -/

example := written_eq_stretchedWrite (channel := Fin 2) (eps := 1)
  (features := ![![1, 0], ![0, 0]]) (small := 1) one_pos (WithLp.toLp 2 1) 0

example := exists_visible_direction (channel := Fin 2) ![![1, 0], ![0, 0]]

example (item : Fin 2) := analyticAt_stretchedWrite (eps := 1)
  ((exists_visible_direction (channel := Fin 2) ![![1, 0], ![0, 0]]).choose_spec item) 0

example := quasiMeasurePreserving_stageStep (channel := Fin 2) (eps := 1) one_pos 1
  ![![1, 0], ![0, 0]] (fun _ _ => 5) (fun (_ : Fin 1) _ => 1) (fun _ => 0) (rate := 1 / 1000)
  (decay := 1 / 100) (by norm_num)

end Transformer.CapriMilli.Wide
