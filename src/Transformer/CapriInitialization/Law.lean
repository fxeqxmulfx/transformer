module

public import Transformer.Capri.Training

/-!
# The Capri-Initialization weight law

Source: “Can we drop the √2 from Capri-Norm’s embeddings?”, in
`experiments/rotate90_analytic/blog/src/embedding-scale.ts`, especially
“The table isn’t the exception”. Each entry of the table and Up has
variance `1 / D`, with `D` the residual width. Down has variance `1 / H`,
with `H` the inner width and hence Down's fan-in. Attention, SSMax and
LeRoPE use the corresponding coordinates of Capri's initialization law.
-/

@[expose] public section

namespace Transformer.CapriInitialization

open Capri (Shape Coordinate Weights)
open MeasureTheory ProbabilityTheory
open scoped NNReal

variable {s : Shape}

/-- The independent marginal for one coordinate of the Capri-Milli checkpoint. -/
noncomputable def coordinateLaw (i : Coordinate s) : Measure ℝ :=
  match i with
  | .embedding .. | .ffnUp .. => gaussianReal 0 (1 / (s.width : ℝ≥0))
  | .ffnDown .. => gaussianReal 0 (1 / (s.projectedWidth : ℝ≥0))
  | i => Capri.coordinateLaw i

instance (i : Coordinate s) : IsProbabilityMeasure (coordinateLaw i) := by
  cases i <;> unfold coordinateLaw <;> infer_instance

/-- Draw a full weight function usable by `CapriMilli.forward`. -/
noncomputable def initializationLaw (s : Shape) : Measure (Weights s) :=
  Measure.pi (coordinateLaw (s := s))

/-- The product draw has the prescribed fan-in and attention marginals. -/
theorem initialization_marginal (i : Coordinate s) :
    (initializationLaw s).map (Function.eval i) = coordinateLaw i := by
  rw [initializationLaw, Measure.pi_map_eval]
  simp

/-- The attention fan-in extension used by the Capri-Milli division ablation.
Every Q, K, V and output entry has variance `1 / D`. Each head has width
`D / heads`, but the QKV projections and the joined-head output projection
each read `D` components. SSMax scales and LeRoPE offsets keep their original
point masses at one and zero. -/
noncomputable def attentionFanInCoordinateLaw (i : Coordinate s) : Measure ℝ :=
  match i with
  | .matrix .. => gaussianReal 0 (1 / (s.width : ℝ≥0))
  | i => coordinateLaw i

instance (i : Coordinate s) : IsProbabilityMeasure (attentionFanInCoordinateLaw i) := by
  cases i <;> unfold attentionFanInCoordinateLaw <;> infer_instance

/-- Independent fan-in draws for all four attention projections and the
embedding and FFN draws of Capri-Initialization. -/
noncomputable def attentionFanInLaw (s : Shape) : Measure (Weights s) :=
  Measure.pi (attentionFanInCoordinateLaw (s := s))

/-- The Capri-Milli division ablation's product draw has the prescribed
fan-in marginals and deterministic logit scales and frequency offsets. -/
theorem attentionFanIn_marginal (i : Coordinate s) :
    (attentionFanInLaw s).map (Function.eval i) = attentionFanInCoordinateLaw i := by
  rw [attentionFanInLaw, Measure.pi_map_eval]
  simp

/-- Part 2's division initializer gives each table or weight-matrix entry
variance one divided by its input width. The optional Inkling bias coordinates
are inactive in the division experiment. SSMax scales and frequency offsets
are deterministic. See the Capri README, “Attention normalization on division
modulo 97”. -/
theorem attentionFanIn_variance (i : Coordinate s) :
    variance id ((attentionFanInLaw s).map (Function.eval i)) =
      match i with
      | .embedding .. | .matrix .. | .ffnUp .. => 1 / (s.width : ℝ)
      | .ffnDown .. => 1 / (s.projectedWidth : ℝ)
      | .relativeProjection .. | .distance .. => 1 / 2500
      | .scoreScale .. | .relativeScale .. | .frequency .. => 0 := by
  rw [attentionFanIn_marginal]
  cases i <;> simp [attentionFanInCoordinateLaw, coordinateLaw, Capri.coordinateLaw,
    variance_id_gaussianReal, variance_dirac]

/-- Apply a common scale only to the three groups read through Capri-Norm. -/
def normScale (c : ℝ) : Coordinate s → ℝ
  | .embedding .. | .ffnUp .. | .ffnDown .. => c
  | _ => 1

def scaleWeights (c : ℝ) (w : Weights s) : Weights s :=
  fun i => normScale c i * w i

theorem normScale_pos {c : ℝ} (hc : 0 < c) (i : Coordinate s) : 0 < normScale c i := by
  cases i <;> simp [normScale, hc]

private theorem map_gaussian_sqrtTwo (v : ℝ≥0) :
    (gaussianReal 0 v).map (fun x => Real.sqrt 2 * x) = gaussianReal 0 (2 * v) := by
  have scaleSq : NNReal.mk (Real.sqrt 2 ^ 2) (sq_nonneg _) = 2 := by
    ext
    exact Real.sq_sqrt (by norm_num)
  rw [gaussianReal_map_const_mul, mul_zero, scaleSq]

private theorem map_coordinateLaw (i : Coordinate s) :
    (coordinateLaw i).map (fun x => normScale (Real.sqrt 2) i * x) = Capri.coordinateLaw i := by
  cases i <;> simp only [coordinateLaw, normScale, one_mul]
  all_goals first
    | exact Measure.map_id
    | rw [map_gaussian_sqrtTwo, Capri.coordinateLaw, ← mul_div_assoc, mul_one]

/-- The Field Notes coupling holds for the entire checkpoint. Multiplying the
table, Up and Down of the fan-in draw by `√2` gives Capri's He law. -/
theorem initialization_map_sqrtTwo (s : Shape) :
    (initializationLaw s).map (scaleWeights (Real.sqrt 2)) = Capri.initializationLaw s := by
  have (i : Coordinate s) : SigmaFinite
      ((coordinateLaw i).map (fun x => normScale (Real.sqrt 2) i * x)) := by
    rw [map_coordinateLaw]
    infer_instance
  unfold initializationLaw scaleWeights Capri.initializationLaw
  rw [Measure.pi_map_pi (fun i => (measurable_const_mul (normScale (Real.sqrt 2) i)).aemeasurable)]
  simp only [map_coordinateLaw]

private def tiny : Shape := ⟨11, 2, 4, 3, 4, some 32⟩

example : (initializationLaw tiny).map (Function.eval (.embedding 0 (0, 0, 0))) =
    gaussianReal 0 (1 / 16) :=
  initialization_marginal _

example : (initializationLaw tiny).map (Function.eval (.ffnUp 0 (0, 0, 0) ⟨0, by decide⟩)) =
    gaussianReal 0 (1 / 16) :=
  initialization_marginal _

example : (initializationLaw tiny).map (Function.eval (.ffnDown 0 ⟨0, by decide⟩ (0, 0, 0))) =
    gaussianReal 0 (1 / 32) :=
  initialization_marginal _

example : (initializationLaw tiny).map (Function.eval (.matrix 0 3 (0, 0, 0) (0, 0, 0))) =
    gaussianReal 0 (1 / 2500) :=
  initialization_marginal _

example : (initializationLaw tiny).map (Function.eval (.scoreScale 0 0)) = Measure.dirac 1 :=
  initialization_marginal _

example : (initializationLaw tiny).map (Function.eval (.frequency 0)) = Measure.dirac 0 :=
  initialization_marginal _

example (matrix : Fin 4) :
    (attentionFanInLaw tiny).map (Function.eval (.matrix 0 matrix (0, 0, 0) (0, 0, 0))) =
      gaussianReal 0 (1 / 16) :=
  attentionFanIn_marginal _

example (matrix : Fin 4) :
    variance id ((attentionFanInLaw tiny).map (Function.eval (.matrix 0 matrix (0, 0, 0) (0, 0, 0)))) =
      1 / 16 :=
  attentionFanIn_variance _

example : (attentionFanInLaw tiny).map (Function.eval (.scoreScale 0 0)) = Measure.dirac 1 :=
  attentionFanIn_marginal _

example : (attentionFanInLaw tiny).map (Function.eval (.frequency 0)) = Measure.dirac 0 :=
  attentionFanIn_marginal _

example : 0 < normScale 2 (.embedding (s := tiny) 0 (0, 0, 0)) :=
  normScale_pos two_pos _

end Transformer.CapriInitialization
