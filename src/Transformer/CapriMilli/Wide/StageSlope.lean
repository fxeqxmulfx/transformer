module

public import Transformer.CapriMilli.Wide.StageRoot

/-!
# A stage of the much wider Capri-Milli: every number of the gradient has a bounded slope

Target T9b, for the rate of the training. `gradient_stageLoss_apply` writes out the numbers of the
gradient of the loss of a stage. Without the weight decay each is a sum of products of features, the
inverse root of RMSNorm, the write and the slope of the cross-entropy. For a family of stages with
the features below `featureBound` and the class rows below `rowBound`, all of these are steady as
functions of the matrix `down`:

* the slope of the cross-entropy (`steady_costSlope`). The row of the stream adds a constant to each
  score, and the softmax does not ask for bounded scores, so the row needs no bound;
* each number of the gradient (`steady_gradient`).
-/

@[expose] public section

open Transformer.Landscape.Neural (dense rmsNorm)

namespace Transformer.CapriMilli.Wide

variable {question unit channel category parameter : Type*} [Fintype question] [Fintype unit]
  [Fintype channel] [Fintype category] {eps : ℝ}

/-- **The numbers of the gradient of the loss of a stage.** -/
theorem gradient_stageLoss_apply (eps_pos : 0 < eps) (features : question → unit → ℝ)
    (scale decay : ℝ) (base : question → channel → ℝ) (rows : category → channel → ℝ)
    (target : question → category) (down : EuclideanSpace ℝ (unit × channel)) (input : unit)
    (output : channel) :
    gradient (stageLoss eps scale decay features base rows target) down (input, output) =
      (∑ item, features item input * normalizedChange eps (product features down item)
        (costSlope scale rows (base item) (target item) (written eps features down item)) output) /
          Fintype.card question + decay * down (input, output) := by
  classical
  have paired := inner_gradient_stageLoss features down (EuclideanSpace.single (input, output) 1)
    scale decay base rows target eps_pos
  have moved (item : question) : product features (EuclideanSpace.single (input, output) 1) item =
      features item input • Pi.single output 1 := by
    funext index
    by_cases same : index = output
    · subst same
      simp [product, dense]
    · simp [product, dense, same]
  have symmetric (item : question) (slope : channel → ℝ) : slope ⬝ᵥ normalizedChange eps
      (product features down item) (features item input • Pi.single output 1) =
        features item input * normalizedChange eps (product features down item) slope output := by
    simp only [normalizedChange, dotProduct_sub, dotProduct_smul, dotProduct_single_one,
      Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    rw [dotProduct_comm slope]
    ring
  simp only [moved, symmetric, EuclideanSpace.inner_single_right, one_mul, conj_trivial] at paired
  exact paired

/-- The change of the write, through the inverse root and the write itself. -/
theorem normalizedChange_apply (vector direction : channel → ℝ) (output : channel) :
    normalizedChange eps vector direction output = (rootSize eps vector)⁻¹ * (direction output +
      -(Fintype.card channel : ℝ)⁻¹ * ((∑ index, rmsNorm eps vector index * direction index) *
        rmsNorm eps vector output)) := by
  have paired : ∑ index, rmsNorm eps vector index * direction index =
      (rootSize eps vector)⁻¹ * (vector ⬝ᵥ direction) := by
    rw [rmsNorm_eq_smul, ← smul_eq_mul, ← smul_dotProduct]
    rfl
  rw [paired, rmsNorm_eq_smul]
  simp only [normalizedChange, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  ring

variable {features : parameter → question → unit → ℝ} {featureBound : ℝ}
  {rows : parameter → category → channel → ℝ} {rowBound : ℝ}

omit [Fintype question] in
/-- **The slope of the cross-entropy is steady** in the matrix, whatever the rows of the stream. -/
theorem steady_costSlope (eps_pos : 0 < eps) (feature_le : ∀ member item input,
      |features member item input| ≤ featureBound)
    (row_le : ∀ member answer index, |rows member answer index| ≤ rowBound) (scale : ℝ)
    (base : parameter → question → channel → ℝ) (target : parameter → question → category)
    (item : question) (index : channel) :
    Steady fun member (down : EuclideanSpace ℝ (unit × channel)) =>
      costSlope scale (rows member) (base member item) (target member item)
        (written eps (features member) down item) index := by
  choose size _ slope slope_nonneg moves using
    fun other : channel => steady_written eps_pos feature_le item other
  have softmax (answer : category) := steady_probability
    (scores := fun member (down : EuclideanSpace ℝ (unit × channel)) =>
      scoresAfter scale (rows member) (base member item) (written eps (features member) down item))
    (slope := ∑ other, |scale| * slope other * |rowBound|)
    (Finset.sum_nonneg fun other _ => by have := slope_nonneg other; positivity)
    (fun member first second answer => by
      simp only [scoresAfter, ← Finset.sum_sub_distrib, Finset.sum_mul]
      refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun other _ => ?_)
      have near := (moves other member first second).2
      have nonneg := slope_nonneg other
      calc _ = |scale| * |written eps (features member) first item other -
            written eps (features member) second item other| * |rows member answer other| := by
            rw [← abs_mul, ← abs_mul]
            ring_nf
        _ ≤ |scale| * (slope other * ‖first - second‖) * |rowBound| :=
            mul_le_mul (mul_le_mul_of_nonneg_left near (abs_nonneg _))
              ((row_le member answer other).trans (le_abs_self _)) (abs_nonneg _) (by positivity)
        _ = _ := by ring) answer
  have rows_steady (answer : category) := steady_const
    (place := EuclideanSpace ℝ (unit × channel)) fun member => row_le member answer index
  have targets := steady_const (place := EuclideanSpace ℝ (unit × channel))
    fun member => row_le member (target member item) index
  have numbers (number : ℝ) := steady_const (parameter := parameter)
    (place := EuclideanSpace ℝ (unit × channel)) (value := fun _ => number) fun _ => le_rfl
  convert (numbers scale).mul ((Steady.sum Finset.univ fun answer =>
    (softmax answer).mul (rows_steady answer)).add ((numbers (-1)).mul targets)) using 3
  simp [costSlope, Finset.sum_apply, sub_eq_add_neg]

/-- **Every number of the gradient without the weight decay is steady.** -/
theorem steady_gradient (eps_pos : 0 < eps) (feature_le : ∀ member item input,
      |features member item input| ≤ featureBound)
    (row_le : ∀ member answer index, |rows member answer index| ≤ rowBound) (scale : ℝ)
    (base : parameter → question → channel → ℝ) (target : parameter → question → category)
    (input : unit) (output : channel) :
    Steady fun member (down : EuclideanSpace ℝ (unit × channel)) =>
      (∑ item, features member item input * normalizedChange eps
        (product (features member) down item) (costSlope scale (rows member) (base member item)
          (target member item) (written eps (features member) down item)) output) /
            Fintype.card question := by
  have numbers (number : ℝ) := steady_const (parameter := parameter)
    (place := EuclideanSpace ℝ (unit × channel)) (value := fun _ => number) fun _ => le_rfl
  have slopes := steady_costSlope (unit := unit) eps_pos feature_le row_le scale base target
  have writes := steady_written (channel := channel) eps_pos feature_le
  simp only [div_eq_mul_inv, normalizedChange_apply]
  exact (Steady.sum Finset.univ fun item => (steady_const fun member =>
    feature_le member item input).mul ((steady_inv_rootSize eps_pos feature_le item).mul
      ((slopes item output).add ((numbers _).mul ((Steady.sum Finset.univ fun index =>
        (writes item index).mul (slopes item index)).mul (writes item output)))))).mul (numbers _)

/-! The witnesses: two questions with the features `(1, 0)` and `(0, 1)` for every parameter, three
channels, two classes with the rows `(1, 0, 0)` and `(0, 1, 0)`, the `eps` of the recorded program
and a scale of the write of `1`. -/

section

variable (item input : Fin 2) (output : Fin 3) (down : EuclideanSpace ℝ (Fin 2 × Fin 3))

/-- The class rows of the witnesses are at most `1`. -/
theorem witness_row_le (answer : Fin 2) (index : Fin 3) :
    |(![![1, 0, 0], ![0, 1, 0]] : Fin 2 → Fin 3 → ℝ) answer index| ≤ 1 := by
  fin_cases answer <;> fin_cases index <;> simp

example := gradient_stageLoss_apply (eps := 1e-5) (by norm_num) ![![1, 0], ![0, 1]] 1 0.01 0
  ![![1, 0, 0], ![0, 1, 0]] (id : Fin 2 → Fin 2) down input output

example := steady_costSlope (eps := 1e-5) (by norm_num) (fun _ : Unit => witness_feature_le)
  (fun _ => witness_row_le) 1 0
  (fun _ => id) item output

example := steady_gradient (eps := 1e-5) (by norm_num) (fun _ : Unit => witness_feature_le)
  (fun _ => witness_row_le) 1 0
  (fun _ => id) input output

end

end Transformer.CapriMilli.Wide
