module

public import Transformer.CapriMilli.Wide.JointPaceSchedule

/-!
# A much wider Capri-Milli, all weights trained together: one part of the weights moves

A part of the weights is given by an injective map `entry` of its numbers into all weights.
`embedPart entry parameters part` puts other numbers in this part and leaves the rest. If all
weights outside of the part have the pace `0` and those inside the pace `1` (`partPace`), a run of
gradient descent on the loss of all weights is gradient descent on the part alone, on any function
that differs from the loss there by a constant (`pacedRun_part`).

`JointBlocksStep.lean` takes the matrix `Down` of one block. This limit is a tool of the proof: in
the training of `JointBlocksAnswers.lean` all weights move.

This is calculus, chosen here; it knows nothing of the network.
-/

@[expose] public section

open Transformer.Landscape.SaddleAvoidance (gradientStep)

namespace Transformer.CapriMilli.Wide

variable {index place : Type*} [Fintype index] [Fintype place] {entry : place → index}

/-- The weights with other numbers in one part. -/
noncomputable def embedPart (entry : place → index) (parameters : EuclideanSpace ℝ index)
    (part : EuclideanSpace ℝ place) : EuclideanSpace ℝ index :=
  WithLp.toLp 2 (Function.extend entry part parameters)

/-- The pace `1` inside of the part and `0` outside. -/
noncomputable def partPace (entry : place → index) : index → ℝ :=
  Function.extend entry (fun _ => 1) fun _ => 0

omit [Fintype index] [Fintype place] in
theorem embedPart_entry (different : Function.Injective entry)
    (parameters : EuclideanSpace ℝ index) (part : EuclideanSpace ℝ place) (position : place) :
    embedPart entry parameters part (entry position) = part position :=
  different.extend_apply _ _ _

omit [Fintype index] [Fintype place] in
theorem embedPart_of_notMem (parameters : EuclideanSpace ℝ index) (part : EuclideanSpace ℝ place)
    {coordinate : index} (outside : coordinate ∉ Set.range entry) :
    embedPart entry parameters part coordinate = parameters coordinate :=
  Function.extend_apply' _ _ _ outside

omit [Fintype index] [Fintype place] in
theorem partPace_entry (different : Function.Injective entry) (position : place) :
    partPace entry (entry position) = 1 := different.extend_apply _ _ _

omit [Fintype index] [Fintype place] in
theorem partPace_of_notMem {coordinate : index} (outside : coordinate ∉ Set.range entry) :
    partPace entry coordinate = 0 := Function.extend_apply' _ _ _ outside

omit [Fintype index] [Fintype place] in
/-- A step of one number of the part is a step of the same number of all weights. -/
theorem embedPart_add_single [DecidableEq index] [DecidableEq place]
    (different : Function.Injective entry) (parameters : EuclideanSpace ℝ index)
    (part : EuclideanSpace ℝ place) (position : place) (time : ℝ) :
    embedPart entry parameters (part + time • EuclideanSpace.single position 1) =
      embedPart entry parameters part + time • EuclideanSpace.single (entry position) 1 := by
  ext coordinate
  by_cases inside : coordinate ∈ Set.range entry
  · obtain ⟨other, rfl⟩ := inside
    rw [PiLp.add_apply, embedPart_entry different, embedPart_entry different]
    simp [PiLp.single_apply, different.eq_iff]
  · have apart : coordinate ≠ entry position := fun same => inside ⟨position, same.symm⟩
    rw [PiLp.add_apply, embedPart_of_notMem _ _ inside, embedPart_of_notMem _ _ inside]
    simp [apart]

variable {loss : EuclideanSpace ℝ index → ℝ} {stage : EuclideanSpace ℝ place → ℝ}
  {parameters : EuclideanSpace ℝ index} {constant : ℝ}

/-- **In the part the gradient of the loss is that of the function on the part.** -/
theorem gradient_entry (different : Function.Injective entry) (smooth : Differentiable ℝ loss)
    (part_smooth : Differentiable ℝ stage)
    (same : ∀ part, loss (embedPart entry parameters part) = stage part + constant)
    (part : EuclideanSpace ℝ place) (position : place) :
    gradient loss (embedPart entry parameters part) (entry position) =
      gradient stage part position := by
  classical
  have whole := hasLineDerivAt_gradient_apply (smooth (embedPart entry parameters part))
    (entry position)
  have own := hasLineDerivAt_gradient_apply (part_smooth part) position
  refine HasDerivAt.unique (f := fun time : ℝ => loss (embedPart entry parameters part +
    time • EuclideanSpace.single (entry position) 1)) whole ?_
  simp only [← embedPart_add_single different, same]
  exact own.add_const _

/-- One step in which only the part moves. -/
theorem pacedStep_part (different : Function.Injective entry) (smooth : Differentiable ℝ loss)
    (part_smooth : Differentiable ℝ stage)
    (same : ∀ part, loss (embedPart entry parameters part) = stage part + constant) (rate : ℝ)
    (part : EuclideanSpace ℝ place) :
    pacedStep loss rate (partPace entry) (embedPart entry parameters part) =
      embedPart entry parameters (gradientStep stage rate part) := by
  ext coordinate
  by_cases inside : coordinate ∈ Set.range entry
  · obtain ⟨position, rfl⟩ := inside
    rw [embedPart_entry different]
    simp only [pacedStep, gradientStep, partPace_entry different, embedPart_entry different,
      mul_one, gradient_entry different smooth part_smooth same, PiLp.sub_apply, PiLp.smul_apply,
      smul_eq_mul]
  · rw [embedPart_of_notMem _ _ inside]
    simp only [pacedStep, partPace_of_notMem inside, mul_zero, zero_mul, sub_zero,
      embedPart_of_notMem _ _ inside]

/-- **If only the part moves, the run is gradient descent on the part.** -/
theorem pacedRun_part (different : Function.Injective entry) (smooth : Differentiable ℝ loss)
    (part_smooth : Differentiable ℝ stage)
    (same : ∀ part, loss (embedPart entry parameters part) = stage part + constant) (rate : ℝ)
    (part : EuclideanSpace ℝ place) (step : ℕ) :
    pacedRun loss rate (fun _ => partPace entry) (embedPart entry parameters part) step =
      embedPart entry parameters ((gradientStep stage rate)^[step] part) := by
  induction step with
  | zero => rfl
  | succ step previous =>
    rw [Function.iterate_succ_apply', pacedRun, previous,
      pacedStep_part different smooth part_smooth same]

/-! The witnesses: two weights of which the first is the part, and the loss `x₀² + x₁²`. -/

private theorem first_injective : Function.Injective fun _ : Fin 1 => (0 : Fin 2) :=
  fun _ _ _ => Subsingleton.elim _ _

example := embedPart_add_single first_injective 0 0 0 2

private theorem witness_same (part : EuclideanSpace ℝ (Fin 1)) :
    ‖embedPart (fun _ : Fin 1 => (0 : Fin 2)) (WithLp.toLp 2 1) part‖ ^ 2 =
      ‖part‖ ^ 2 + 1 := by
  rw [EuclideanSpace.real_norm_sq_eq, EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_two,
    Fin.sum_univ_one, embedPart_entry first_injective _ _ (0 : Fin 1),
    embedPart_of_notMem _ _ (coordinate := (1 : Fin 2)) (by simp)]
  norm_num

example := pacedRun_part first_injective
  (loss := fun point : EuclideanSpace ℝ (Fin 2) => ‖point‖ ^ 2)
  ((contDiff_norm_sq ℝ (n := 1)).differentiable one_ne_zero)
  ((contDiff_norm_sq ℝ (n := 1)).differentiable one_ne_zero) witness_same (1 / 4) 0 3

end Transformer.CapriMilli.Wide
