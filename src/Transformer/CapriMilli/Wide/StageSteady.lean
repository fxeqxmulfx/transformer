module

public import Transformer.CapriMilli.Wide.StageLoss

/-!
# A stage of the much wider Capri-Milli: bounded functions with a bounded slope

Target T9b, a tool for the rate of the training. The gradient of the loss of a stage is a sum of
products of a few functions of the matrix: the inverse root of RMSNorm, the write and the softmax of
the scores. Each is bounded and Lipschitz. The constants must serve all rows of the stream, all
targets and all features and class rows below fixed bounds at once, because in a training in stages
these are known only after the stages before. So the statement is made for a family of functions
with a parameter: `Steady family` says that one bound and one Lipschitz constant serve every member.

Sums and products of steady families are steady (`Steady.add`, `Steady.mul`, `Steady.sum`), and so
is the softmax of scores that move at a bounded rate, whatever their size (`steady_probability`).
The product of bounded features with the matrix is not bounded, but it moves at a bounded rate
(`abs_product_sub_le`). `StageRoot` treats the root and the write, `StageSlope` the gradient.
-/

@[expose] public section

open Transformer.Landscape.Neural (crossEntropy crossEntropy_nonneg dense)
open Transformer.Grokking.Geometry (crossEntropy_eq_neg_log_probability probability probability_pos
  probability_le_one)
open Transformer.Grokking.FlatSpectrum.Training (crossEntropy_first_order)

namespace Transformer.CapriMilli.Wide

variable {parameter place : Type*} [SeminormedAddCommGroup place]

/-- One bound and one Lipschitz constant serve every member of the family. -/
def Steady (family : parameter → place → ℝ) : Prop :=
  ∃ size ≥ 0, ∃ slope ≥ 0, ∀ member first second, |family member first| ≤ size ∧
    |family member first - family member second| ≤ slope * ‖first - second‖

/-- Functions that do not depend on the place, with a common bound, are steady. -/
theorem steady_const {value : parameter → ℝ} {bound : ℝ}
    (bounded : ∀ member, |value member| ≤ bound) :
    Steady fun member (_ : place) => value member :=
  ⟨|bound|, abs_nonneg _, 0, le_rfl, fun member _ _ =>
    ⟨(bounded member).trans (le_abs_self _), by simp⟩⟩

variable {left right : parameter → place → ℝ}

theorem Steady.add (steady_left : Steady left) (steady_right : Steady right) :
    Steady fun member point => left member point + right member point := by
  obtain ⟨size, size_nonneg, slope, slope_nonneg, first_part⟩ := steady_left
  obtain ⟨size', size_nonneg', slope', slope_nonneg', second_part⟩ := steady_right
  refine ⟨size + size', by positivity, slope + slope', by positivity, fun member first second =>
    ⟨(abs_add_le _ _).trans (add_le_add (first_part member first second).1
      (second_part member first second).1), ?_⟩⟩
  rw [add_sub_add_comm, add_mul]
  exact (abs_add_le _ _).trans (add_le_add (first_part member first second).2
    (second_part member first second).2)

theorem Steady.mul (steady_left : Steady left) (steady_right : Steady right) :
    Steady fun member point => left member point * right member point := by
  obtain ⟨size, size_nonneg, slope, slope_nonneg, first_part⟩ := steady_left
  obtain ⟨size', size_nonneg', slope', slope_nonneg', second_part⟩ := steady_right
  refine ⟨size * size', by positivity, size * slope' + slope * size', by positivity,
    fun member first second => ⟨?_, ?_⟩⟩
  · rw [abs_mul]
    exact mul_le_mul (first_part member first second).1 (second_part member first second).1
      (abs_nonneg _) size_nonneg
  · have split : left member first * right member first - left member second * right member second =
        left member first * (right member first - right member second) +
          (left member first - left member second) * right member second := by ring
    rw [split]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul]
    calc _ ≤ size * (slope' * ‖first - second‖) + slope * ‖first - second‖ * size' :=
          add_le_add (mul_le_mul (first_part member first second).1
            (second_part member first second).2 (abs_nonneg _) size_nonneg)
              (mul_le_mul (first_part member first second).2 (second_part member second first).1
                (abs_nonneg _) (by positivity))
      _ = _ := by ring

theorem Steady.sum {index : Type*} {families : index → parameter → place → ℝ}
    (terms : Finset index) (steady : ∀ term, Steady (families term)) :
    Steady fun member point => ∑ term ∈ terms, families term member point := by
  classical
  induction terms using Finset.induction_on with
  | empty =>
    simp only [Finset.sum_empty]
    exact steady_const (value := fun _ => 0) (bound := 0) (by simp)
  | insert term terms fresh previous =>
    simpa only [Finset.sum_insert fresh] using (steady term).add previous

/-- **A softmax is steady** as soon as its scores move at a bounded rate. The scores themselves need
not be bounded. -/
theorem steady_probability {category : Type*} [Fintype category]
    {scores : parameter → place → category → ℝ} {slope : ℝ} (slope_nonneg : 0 ≤ slope)
    (moves : ∀ member first second answer,
      |scores member first answer - scores member second answer| ≤ slope * ‖first - second‖)
    (answer : category) : Steady fun member point => probability (scores member point) answer := by
  have one_sided (member : parameter) (first second : place) :
      crossEntropy (scores member first) answer - crossEntropy (scores member second) answer ≤
        2 * (slope * ‖first - second‖) := by
    have first_order := crossEntropy_first_order (scores member first) (scores member second) answer
    have mean : -(slope * ‖first - second‖) ≤ ∑ other, probability (scores member first) other *
        (scores member second other - scores member first other) := by
      calc _ = ∑ other, probability (scores member first) other * -(slope * ‖first - second‖) := by
            rw [← Finset.sum_mul, Grokking.Geometry.sum_probability _ answer, one_mul]
        _ ≤ _ := Finset.sum_le_sum fun other _ => mul_le_mul_of_nonneg_left
            (by linarith [(abs_le.1 (moves member first second other)).2])
            (probability_pos _ _).le
    linarith [(abs_le.1 (moves member first second answer)).1]
  have value (member : parameter) (point : place) : probability (scores member point) answer =
      Real.exp (-crossEntropy (scores member point) answer) := by
    rw [crossEntropy_eq_neg_log_probability, neg_neg, Real.exp_log (probability_pos _ _)]
  refine ⟨1, zero_le_one, 2 * slope, by positivity, fun member first second => ⟨?_, ?_⟩⟩
  · rw [abs_of_pos (probability_pos _ _)]
    exact probability_le_one _ _
  · beta_reduce
    rw [value, value, mul_assoc]
    have contracts {smaller larger : ℝ} (smaller_nonneg : 0 ≤ smaller) (below : smaller ≤ larger) :
        |Real.exp (-smaller) - Real.exp (-larger)| ≤ larger - smaller := by
      rw [abs_of_nonneg (sub_nonneg.2 (Real.exp_le_exp.2 (neg_le_neg below)))]
      have small := Real.exp_le_one_iff.2 (neg_nonpos.2 smaller_nonneg)
      have tangent := Real.add_one_le_exp (smaller - larger)
      have factor : Real.exp (-larger) = Real.exp (-smaller) * Real.exp (smaller - larger) := by
        rw [← Real.exp_add]
        ring_nf
      rw [factor]
      nlinarith [Real.exp_pos (-smaller)]
    rcases le_total (crossEntropy (scores member first) answer)
      (crossEntropy (scores member second) answer) with below | below
    · refine (contracts (crossEntropy_nonneg _ _) below).trans ?_
      rw [norm_sub_rev]
      exact one_sided member second first
    · rw [abs_sub_comm]
      exact (contracts (crossEntropy_nonneg _ _) below).trans (one_sided member first second)

/-- The product of bounded features with the matrix moves at a bounded rate. -/
theorem abs_product_sub_le {question unit channel : Type*} [Fintype unit] [Fintype channel]
    {features : parameter → question → unit → ℝ} {featureBound : ℝ}
    (feature_le : ∀ member item input, |features member item input| ≤ featureBound)
    (member : parameter)
    (first second : EuclideanSpace ℝ (unit × channel)) (item : question) (index : channel) :
    |product (features member) first item index - product (features member) second item index| ≤
      Fintype.card unit * |featureBound| * ‖first - second‖ := by
  simp only [product, dense, ← Finset.sum_sub_distrib, ← mul_sub]
  calc _ ≤ ∑ _input : unit, |featureBound| * ‖first - second‖ := by
        refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun input _ => ?_)
        rw [abs_mul]
        exact mul_le_mul ((feature_le member item input).trans (le_abs_self _))
          (PiLp.norm_apply_le (first - second) (input, index)) (abs_nonneg _) (abs_nonneg _)
    _ = _ := by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_assoc]

/-! The witnesses: the constant `1`, and two classes with the scores `point` and `0`, which are not
bounded, on the line; two questions with the features `(1, 0)` and `(0, 1)`, three channels. -/

section

example := steady_const (place := ℝ) (value := fun _ : Unit => 1) (bound := 1) (by simp)

example : Steady fun (_ : Unit) (_ : ℝ) => (1 : ℝ) + 1 * 1 :=
  have steady := steady_const (place := ℝ) (value := fun _ : Unit => 1) (bound := 1) (by simp)
  steady.add (steady.mul steady)

example := Steady.sum (families := fun (_ : Fin 2) (_ : Unit) (_ : ℝ) => (1 : ℝ)) Finset.univ
  fun _ => steady_const (bound := 1) (by simp)

example := steady_probability (scores := fun (_ : Unit) (point : ℝ) => ![point, 0]) zero_le_one
  (by simp [Fin.forall_fin_two]) 0

/-- The features of the witnesses are at most `1`. -/
theorem witness_feature_le (item input : Fin 2) :
    |(if item = input then 1 else 0 : ℝ)| ≤ 1 := by
  split_ifs <;> simp

example (first second : EuclideanSpace ℝ (Fin 2 × Fin 3)) (item : Fin 2) (index : Fin 3) :=
  abs_product_sub_le (fun _ : Unit => witness_feature_le) () first second item index

end

end Transformer.CapriMilli.Wide
