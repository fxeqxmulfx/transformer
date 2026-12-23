module

public import Transformer.CapriMilli.Wide.JointOuter

/-!
# A much wider Capri-Milli, all weights trained together: three equations at rest

The last matrix `down` rests for the loss of its stage. `dual item` pairs to `1` with the features
of the question `item` and to `0` with those of the others. Write `write` for the normalized write
of a question, `slope` for the slope of its loss there, `root` for its divisor, `N` for the number
of questions and `C` for that of channels. Then:

* `slope · v - (slope · write) (write · v) / C = - N decay root (through down dual · v)` for every
  `v`, the first-order equation of one question (`rest_first_order`);
* the mean of `eps / root² (slope · write)` over the questions is `-decay ‖down‖²`, the first-order
  equation along `down` itself (`rest_radial`).

The second-order test is in `JointSecond.lean`.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3.Defs`.
-/

@[expose] public section

open Transformer.Landscape.Neural (crossEntropy dense meanCrossEntropy rmsNorm)

namespace Transformer.CapriMilli.Wide

variable {question unit channel category : Type*} [Fintype question] [Fintype unit]
  [Fintype channel] [Fintype category] {eps scale decay : ℝ} {features : question → unit → ℝ}
  {base : question → channel → ℝ} {rows : category → channel → ℝ} {target : question → category}
  {down : EuclideanSpace ℝ (unit × channel)}

/-- A row of coefficients that reads off the features of one question. -/
def ReadsOff (features : question → unit → ℝ) (item : question) (dual : unit → ℝ) : Prop :=
  dual ⬝ᵥ features item = 1 ∧ ∀ other ≠ item, dual ⬝ᵥ features other = 0

variable {item : question} {dual : unit → ℝ}

omit [Fintype question] [Fintype channel] in
theorem ReadsOff.through_outer_other (reads : ReadsOff features item dual) (vector : channel → ℝ)
    {other : question} (different : other ≠ item) :
    through (outer dual vector) (features other) = 0 := by
  rw [through_outer, reads.2 other different, zero_smul]

omit [Fintype question] [Fintype channel] in
theorem ReadsOff.through_outer_self (reads : ReadsOff features item dual) (vector : channel → ℝ) :
    through (outer dual vector) (features item) = vector := by
  rw [through_outer, reads.1, one_smul]

omit [Fintype question] in
/-- The write is its product with `Down`, divided by the root. -/
theorem written_eq (eps_pos : 0 < eps) (down : EuclideanSpace ℝ (unit × channel))
    (item : question) : through down (features item) =
      writeRoot eps (through down (features item)) • written eps features down item := by
  change _ = _ • rmsNorm eps (through down (features item))
  rw [rmsNorm_eq_root_smul, smul_smul, mul_inv_cancel₀ (writeRoot_pos eps_pos _).ne', one_smul]

omit [Fintype question] in
theorem dotProduct_through (eps_pos : 0 < eps) (down : EuclideanSpace ℝ (unit × channel))
    (item : question) (vector : channel → ℝ) :
    vector ⬝ᵥ through down (features item) = writeRoot eps (through down (features item)) *
      (vector ⬝ᵥ written eps features down item) := by
  nth_rw 1 [written_eq eps_pos down item]
  rw [dotProduct_smul, smul_eq_mul]

omit [Fintype question] in
/-- The squared length of a write is `C (1 - eps / root²)`. -/
theorem written_dotProduct_self [Nonempty channel] (eps_pos : 0 < eps)
    (down : EuclideanSpace ℝ (unit × channel)) (item : question) :
    written eps features down item ⬝ᵥ written eps features down item = Fintype.card channel *
      (1 - eps / writeRoot eps (through down (features item)) ^ 2) := by
  have root_pos := writeRoot_pos eps_pos (through down (features item))
  have square := writeRoot_sq eps_pos (through down (features item))
  have channels : (0 : ℝ) < Fintype.card channel := by exact_mod_cast Fintype.card_pos
  change rmsNorm eps (through down (features item)) ⬝ᵥ rmsNorm eps (through down (features item)) =
    _
  have size : through down (features item) ⬝ᵥ through down (features item) =
      Fintype.card channel * (writeRoot eps (through down (features item)) ^ 2 - eps) := by
    rw [square]
    field_simp
    ring
  rw [rmsNorm_eq_root_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, size]
  field_simp

/-- **The first-order equation of one question.** -/
theorem rest_first_order [Nonempty question] (eps_pos : 0 < eps)
    (rests : RestsAt (stageLoss eps scale decay features base rows target) down)
    (reads : ReadsOff features item dual) (vector : channel → ℝ) :
    let slope := stageSlope eps scale features base rows target down item
    let write := written eps features down item
    slope ⬝ᵥ vector - (slope ⬝ᵥ write) * (write ⬝ᵥ vector) / Fintype.card channel =
      -(Fintype.card question * decay * writeRoot eps (through down (features item)) *
        (through down dual ⬝ᵥ vector)) := by
  intro slope write
  have questions : (0 : ℝ) < Fintype.card question := by exact_mod_cast Fintype.card_pos
  have root_pos := writeRoot_pos eps_pos (through down (features item))
  have equation := rests.deriv_eq_zero (hasDerivAt_stageLoss_line eps_pos down (outer dual vector))
  rw [Finset.sum_eq_single item (fun other _ different => by
    rw [reads.through_outer_other vector different, dotProduct_zero, dotProduct_zero, mul_zero,
      zero_div, sub_zero, mul_zero]) (fun absent => absurd (Finset.mem_univ _) absent),
    reads.through_outer_self, inner_outer] at equation
  change (writeRoot eps _)⁻¹ * (slope ⬝ᵥ vector - (slope ⬝ᵥ write) * (write ⬝ᵥ vector) / _) / _ +
    _ = 0 at equation
  field_simp at equation ⊢
  linarith

/-- **The first-order equation along the matrix itself.** -/
theorem rest_radial [Nonempty question] [Nonempty channel] (eps_pos : 0 < eps)
    (rests : RestsAt (stageLoss eps scale decay features base rows target) down) :
    ∑ item, eps / writeRoot eps (through down (features item)) ^ 2 *
        (stageSlope eps scale features base rows target down item ⬝ᵥ
          written eps features down item) =
      -(Fintype.card question * (decay * ‖down‖ ^ 2)) := by
  have questions : (0 : ℝ) < Fintype.card question := by exact_mod_cast Fintype.card_pos
  have channels : (0 : ℝ) < Fintype.card channel := by exact_mod_cast Fintype.card_pos
  have equation := rests.deriv_eq_zero (hasDerivAt_stageLoss_line eps_pos down down)
  rw [real_inner_self_eq_norm_sq] at equation
  have term (item : question) : (writeRoot eps (through down (features item)))⁻¹ *
      (stageSlope eps scale features base rows target down item ⬝ᵥ through down (features item) -
        (stageSlope eps scale features base rows target down item ⬝ᵥ
          written eps features down item) * (written eps features down item ⬝ᵥ
            through down (features item)) / Fintype.card channel) =
      eps / writeRoot eps (through down (features item)) ^ 2 *
        (stageSlope eps scale features base rows target down item ⬝ᵥ
          written eps features down item) := by
    have root_pos := writeRoot_pos eps_pos (through down (features item))
    rw [dotProduct_through eps_pos, dotProduct_through eps_pos, written_dotProduct_self eps_pos]
    field_simp
    ring
  rw [Finset.sum_congr rfl fun item _ => term item] at equation
  field_simp at equation ⊢
  linarith

/-- With one row of the table for all classes the loss of the stage is its decay and a constant, so
it rests at the zero matrix. This is the witness of the theorems about points of rest. -/
theorem restsAt_zero_of_alike (features : question → unit → ℝ) (base : question → channel → ℝ)
    (row : channel → ℝ) (target : question → category) (eps scale : ℝ) (decay_nonneg : 0 ≤ decay) :
    RestsAt (stageLoss eps scale decay features base (fun _ => row) target)
      (0 : EuclideanSpace ℝ (unit × channel)) := by
  intro slack slack_pos
  have flat (scores : category → ℝ) (value : ℝ) (alike : ∀ answer, scores answer = value)
      (right : category) : crossEntropy scores right = Real.log (Fintype.card category) := by
    have classes : (0 : ℝ) < Fintype.card category := by
      exact_mod_cast Fintype.card_pos_iff.2 ⟨right⟩
    simp only [crossEntropy, alike, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    rw [Real.log_mul classes.ne' (Real.exp_pos _).ne', Real.log_exp]
    ring
  have each (write : question → channel → ℝ) (item : question) : crossEntropy
      (scoresAfter scale (fun _ : category => row) (base item) (write item)) (target item) =
        Real.log (Fintype.card category) :=
    flat _ (∑ index, (base item index + scale * write item index) * row index) (fun _ => rfl) _
  refine Filter.Eventually.of_forall fun other => ?_
  simp only [stageLoss, meanCrossEntropy, each, norm_zero]
  nlinarith [mul_nonneg slack_pos.le (sq_nonneg ‖other - 0‖),
    mul_nonneg decay_nonneg (sq_nonneg ‖other‖)]

/-! The witnesses: two questions whose features are the unit rows of two units, two classes with the
same row `(1, 1, 1)`, and the zero matrix. -/

theorem readsOff_one (item : Fin 2) :
    ReadsOff (fun item unit : Fin 2 => if item = unit then (1 : ℝ) else 0) item
      fun unit => if item = unit then 1 else 0 :=
  ⟨by simp [dotProduct], fun other different => by simp [dotProduct, different.symm]⟩

example := (readsOff_one 0).through_outer_other (fun _ : Fin 3 => 1) (other := 1) (by decide)

example := (readsOff_one 0).through_outer_self fun _ : Fin 3 => 1

example := rest_first_order (eps := 1) (scale := 1) (decay := 1) one_pos
  (restsAt_zero_of_alike _ 0 (fun _ : Fin 3 => 1) (id : Fin 2 → Fin 2) 1 1 zero_le_one)
    (readsOff_one 0) 1

example := rest_radial (eps := 1) (scale := 1) (decay := 1) one_pos
  (restsAt_zero_of_alike (fun item unit : Fin 2 => if item = unit then (1 : ℝ) else 0) 0
    (fun _ : Fin 3 => 1) (id : Fin 2 → Fin 2) 1 1 zero_le_one)

example := written_dotProduct_self (eps := 1) (features := fun _ _ : Fin 2 => 1) one_pos
  (0 : EuclideanSpace ℝ (Fin 2 × Fin 3)) 0

example := written_eq (eps := 1) (features := fun _ _ : Fin 2 => 1) one_pos
  (0 : EuclideanSpace ℝ (Fin 2 × Fin 3)) 0

example := dotProduct_through (eps := 1) (features := fun _ _ : Fin 2 => 1) one_pos
  (0 : EuclideanSpace ℝ (Fin 2 × Fin 3)) 0 1

end Transformer.CapriMilli.Wide
