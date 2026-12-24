module

public import Transformer.CapriMilli.Wide.JointSecond

/-!
# A much wider Capri-Milli, all weights trained together: the size of the last matrix at rest

At a point of rest the weight decay `decay ‖down‖²` of the last matrix is paid by the questions
whose writes still grow with the matrix. Each question pays little: `eps / root²` of its slope along
the write, which is small when `root` is large, and by its own first-order equation it is small when
`root` is not large. Together (`rest_decay_le`), with `N` questions, `C` channels, and rows `dual`
that read off the features of each question with `dual · dual ≤ reach²`,

`decay ‖down‖² ≤ N C reach √(2 scale eps decay)`,

which tends to `0` with the decay. The write of a question itself does not become small: only the
divisor `root` tells how far the matrix has grown.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3.Defs`.
-/

@[expose] public section

namespace Transformer.CapriMilli.Wide

variable {question unit channel category : Type*} [Fintype question] [Fintype unit]
  [Fintype channel] [Fintype category] {eps scale decay : ℝ} {features : question → unit → ℝ}
  {base : question → channel → ℝ} {rows : category → channel → ℝ} {target : question → category}
  {down : EuclideanSpace ℝ (unit × channel)} {item : question} {dual : unit → ℝ} {reach : ℝ}

/-- The Cauchy-Schwarz inequality for `dotProduct`. -/
theorem dotProduct_sq_le {index : Type*} [Fintype index] (left right : index → ℝ) :
    (left ⬝ᵥ right) ^ 2 ≤ (left ⬝ᵥ left) * (right ⬝ᵥ right) := by
  simpa only [dotProduct, ← sq] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ left right

theorem dotProduct_self_nonneg' {index : Type*} [Fintype index] (vector : index → ℝ) :
    0 ≤ vector ⬝ᵥ vector :=
  Finset.sum_nonneg fun _ _ => mul_self_nonneg _

omit [Fintype question] in
/-- The squared length of a write is at most the number of channels. -/
theorem written_dotProduct_self_le [Nonempty channel] (eps_pos : 0 < eps)
    (down : EuclideanSpace ℝ (unit × channel)) (item : question) :
    written eps features down item ⬝ᵥ written eps features down item ≤ Fintype.card channel := by
  rw [written_dotProduct_self eps_pos]
  have part : 0 ≤ eps / writeRoot eps (through down (features item)) ^ 2 := by positivity
  exact mul_le_of_le_one_right (Nat.cast_nonneg _) (by linarith)

omit [Fintype question] in
/-- The squared length of a product with the matrix is at most `C root²`. -/
theorem through_dotProduct_self_le_root [Nonempty channel] (eps_pos : 0 < eps)
    (down : EuclideanSpace ℝ (unit × channel)) (item : question) :
    through down (features item) ⬝ᵥ through down (features item) ≤
      Fintype.card channel * writeRoot eps (through down (features item)) ^ 2 := by
  have channels : (0 : ℝ) < Fintype.card channel := by exact_mod_cast Fintype.card_pos
  rw [writeRoot_sq eps_pos, mul_add, mul_div_cancel₀ _ channels.ne']
  nlinarith

/-- What one question pays for the decay, `eps / root²` times its slope along the write. -/
noncomputable def payment (eps scale : ℝ) (features : question → unit → ℝ)
    (base : question → channel → ℝ) (rows : category → channel → ℝ) (target : question → category)
    (down : EuclideanSpace ℝ (unit × channel)) (item : question) : ℝ :=
  eps / writeRoot eps (through down (features item)) ^ 2 *
    (stageSlope eps scale features base rows target down item ⬝ᵥ written eps features down item)

/-- The first-order equation of a question, along its own product with the matrix. -/
theorem payment_eq [Nonempty question] [Nonempty channel] (eps_pos : 0 < eps)
    (rests : RestsAt (stageLoss eps scale decay features base rows target) down)
    (reads : ReadsOff features item dual) :
    payment eps scale features base rows target down item =
      -(Fintype.card question * decay * (through down dual ⬝ᵥ through down (features item))) := by
  have root_pos := writeRoot_pos eps_pos (through down (features item))
  have channels : (0 : ℝ) < Fintype.card channel := by exact_mod_cast Fintype.card_pos
  have equation := rest_first_order eps_pos rests reads (written eps features down item)
  simp only at equation
  rw [written_dotProduct_self eps_pos] at equation
  rw [dotProduct_through eps_pos, payment]
  field_simp at equation ⊢
  linarith

/-- **The cube of a payment** is at most a small multiple of the decay of the matrix. -/
theorem abs_payment_cube_le [Nonempty question] [Nonempty channel] (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) (scale_nonneg : 0 ≤ scale)
    (rows_le : ∀ answer, rows answer ⬝ᵥ rows answer ≤ Fintype.card channel)
    (rests : RestsAt (stageLoss eps scale decay features base rows target) down)
    (reads : ReadsOff features item dual) (dual_le : dual ⬝ᵥ dual ≤ reach ^ 2) :
    |payment eps scale features base rows target down item| ^ 3 ≤
      (Fintype.card question * Fintype.card channel * reach) ^ 2 * (2 * scale * eps * decay) *
        (decay * ‖down‖ ^ 2) := by
  have root_pos := writeRoot_pos eps_pos (through down (features item))
  have bounded := abs_writeSlope_dotProduct_le (base item) (target item) scale_nonneg rows_le
    (written eps features down item)
      (written_dotProduct_self_le (features := features) eps_pos down item)
  have large : |payment eps scale features base rows target down item| ≤
      eps / writeRoot eps (through down (features item)) ^ 2 *
        (2 * scale * Fintype.card channel) := by
    rw [payment, abs_mul, abs_of_pos (by positivity)]
    exact mul_le_mul_of_nonneg_left bounded (by positivity)
  have square : payment eps scale features base rows target down item ^ 2 ≤
      (Fintype.card question * decay) ^ 2 * ((‖down‖ ^ 2 * reach ^ 2) *
        (Fintype.card channel * writeRoot eps (through down (features item)) ^ 2)) := by
    rw [payment_eq eps_pos rests reads, neg_sq, mul_pow]
    refine mul_le_mul_of_nonneg_left ((dotProduct_sq_le _ _).trans ?_) (sq_nonneg _)
    exact mul_le_mul ((through_dotProduct_self_le down dual).trans
      (mul_le_mul_of_nonneg_left dual_le (sq_nonneg _)))
        (through_dotProduct_self_le_root eps_pos down item) (dotProduct_self_nonneg' _)
          (by positivity)
  rw [pow_succ, sq_abs]
  refine (mul_le_mul square large (abs_nonneg _) (by positivity)).trans_eq ?_
  field_simp

/-- **The decay of the last matrix at rest** is of the order of the root of the decay. -/
theorem rest_decay_le [Nonempty question] [Nonempty channel] (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) (scale_nonneg : 0 ≤ scale) (reach_nonneg : 0 ≤ reach)
    (rows_le : ∀ answer, rows answer ⬝ᵥ rows answer ≤ Fintype.card channel)
    (rests : RestsAt (stageLoss eps scale decay features base rows target) down)
    {duals : question → unit → ℝ} (reads : ∀ item, ReadsOff features item (duals item))
    (duals_le : ∀ item, duals item ⬝ᵥ duals item ≤ reach ^ 2) :
    decay * ‖down‖ ^ 2 ≤
      Fintype.card question * Fintype.card channel * reach * √(2 * scale * eps * decay) := by
  have questions : (0 : ℝ) < Fintype.card question := by exact_mod_cast Fintype.card_pos
  obtain ⟨most, largest⟩ := Finite.exists_max fun item =>
    |payment eps scale features base rows target down item|
  have cube := abs_payment_cube_le eps_pos decay_pos scale_nonneg rows_le rests (reads most)
    (duals_le most)
  have total : Fintype.card question * (decay * ‖down‖ ^ 2) ≤
      Fintype.card question * |payment eps scale features base rows target down most| := by
    rw [← neg_neg (_ * (decay * _)), ← rest_radial eps_pos rests, ← Finset.sum_neg_distrib]
    refine (Finset.sum_le_card_nsmul Finset.univ _
      |payment eps scale features base rows target down most| fun item _ =>
        (neg_le_abs _).trans (largest item)).trans_eq ?_
    rw [nsmul_eq_mul, Finset.card_univ]
  have below := le_of_mul_le_mul_left total questions
  refine below.trans ?_
  have paid : 0 ≤ |payment eps scale features base rows target down most| := abs_nonneg _
  generalize |payment eps scale features base rows target down most| = paid_most at cube below paid
  refine le_of_sq_le_sq ?_ (by positivity)
  rw [mul_pow, Real.sq_sqrt (by positivity)]
  rcases paid.eq_or_lt with zero | positive
  · rw [← zero, zero_pow two_ne_zero]
    positivity
  · refine le_of_mul_le_mul_right ?_ positive
    refine (pow_succ paid_most 2).symm.trans_le (cube.trans ?_)
    exact mul_le_mul_of_nonneg_left below (by positivity)

/-! The witnesses: two questions with the unit rows of two units, two classes with the same row
`(1, 1, 1)`, and the zero matrix. -/

example := written_dotProduct_self_le (eps := 1) (features := fun _ _ : Fin 2 => 1) one_pos
  (0 : EuclideanSpace ℝ (Fin 2 × Fin 3)) 0

example := through_dotProduct_self_le_root (eps := 1) (features := fun _ _ : Fin 2 => 1) one_pos
  (0 : EuclideanSpace ℝ (Fin 2 × Fin 3)) 0

example := payment_eq (eps := 1) (scale := 1) (decay := 1) one_pos
  (restsAt_zero_of_alike _ 0 (fun _ : Fin 3 => 1) (id : Fin 2 → Fin 2) 1 1 zero_le_one)
    (readsOff_one 0)

example := abs_payment_cube_le (eps := 1) (scale := 1) (decay := 1) (reach := 1) one_pos one_pos
  zero_le_one (fun _ => by simp [dotProduct])
    (restsAt_zero_of_alike _ 0 (fun _ : Fin 3 => 1) (id : Fin 2 → Fin 2) 1 1 zero_le_one)
      (readsOff_one 0) (by simp [dotProduct])

example := rest_decay_le (eps := 1) (scale := 1) (decay := 1) (reach := 1) one_pos one_pos
  zero_le_one zero_le_one (fun _ => by simp [dotProduct])
    (restsAt_zero_of_alike _ 0 (fun _ : Fin 3 => 1) (id : Fin 2 → Fin 2) 1 1 zero_le_one)
      readsOff_one fun _ => by simp [dotProduct]

end Transformer.CapriMilli.Wide
