module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersCost
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersProduct

/-!
# The second-order form of AdamW along a frame of the kernel, with rows that are rescaled

Source: `review/flat_spectrum.md`, items WD10, WD17 and WD20, for the directions `(a zᴴ, b zᴴ)`. The
statements are not there.

Let `V z = 0` for a unit vector `z`, and let `G` be the gradient of the squared loss at the product
`X = U Vᴴ`. Along `(a zᴴ, b zᴴ)` the loss gains `2 Re ⟨G b, a⟩` in the second order, and loses the
square of the first-order change `(U z) bᴴ`, which is zero for weight decay and is not for AdamW.
Here the direction also rescales the rows of `U`: the row `i` of the first factor is
`a i zᴴ + scale i · (U z) i · U i`. This adds `scale i · (U z) i · X i` to the first-order change, so
where the row `X i` of the product is near a multiple of `bᴴ` the change nearly cancels
(`turn_nonneg`). Over the two turns `z` and `i z` the product of the rescaling with `b zᴴ` adds up
to zero, because it is a multiple of `(U z) i ²`.

`frame_nonneg` sums the form over a frame of the kernel.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k]

/-- The weights of a row of the first factor in the second-order form. -/
noncomputable def firstWeight (eps decay margin : ℝ) (G : Matrix m n ℂ) (V : Matrix n k ℂ) (row : m)
    (j : k) (part : Bool) : ℝ :=
  coordinateWeight eps decay margin (reIm ((G * V) row j) part)

/-- The weights of a row of the second factor in the second-order form. -/
noncomputable def secondWeight (eps decay margin : ℝ) (G : Matrix m n ℂ) (U : Matrix m k ℂ)
    (column : n) (j : k) (part : Bool) : ℝ :=
  coordinateWeight eps decay margin (reIm ((Gᴴ * U) column j) part)

/-- The second-order form with its margin is the form of the loss and the costs of the rows. -/
lemma penalizedCurvature_add_margin (Ω : Set (m × n)) (K : Matrix m n ℂ) (eps decay margin : ℝ)
    (U A : Matrix m k ℂ) (V B : Matrix n k ℂ) :
    penalizedCurvature (pairField fun X => mask Ω (X - K)) eps decay (pairCoords U V)
        (pairCoords A B) + margin * ∑ q, pairCoords A B q ^ 2 =
      2 * pairing (mask Ω (U * Vᴴ - K)) (A * Bᴴ) + frobeniusSq (mask Ω (A * Vᴴ + U * Bᴴ)) +
        (∑ i, rowCost (firstWeight eps decay margin (mask Ω (U * Vᴴ - K)) V i) (A i) +
          ∑ c, rowCost (secondWeight eps decay margin (mask Ω (U * Vᴴ - K)) U c) (B c)) := by
  rw [penalizedCurvature, sum_fderiv_pairField_mask_mul, add_assoc, Finset.mul_sum, Finset.mul_sum,
    ← Finset.sum_add_distrib, pairField_pairCoords]
  congr 1
  rw [Fintype.sum_prod_type, Fintype.sum_sum_type, Fintype.sum_prod_type, Fintype.sum_prod_type]
  congr 1 <;> refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ =>
    Finset.sum_congr rfl fun part _ => ?_ <;>
      simp only [firstWeight, secondWeight, coordinateWeight, pairCoords, Sum.elim_inl,
        Sum.elim_inr] <;> ring

variable {Ω : Set (m × n)} {K : Matrix m n ℂ} {eps decay margin : ℝ} {U : Matrix m k ℂ}
  {V : Matrix n k ℂ}

/-- **The second-order form along `(a zᴴ, b zᴴ)` with rescaled rows of `U`** is nonnegative up to
the margin, which stands in the weights. The row `i` of the first factor moves along
`a i zᴴ + scale i · (U z) i · U i`. -/
theorem turn_nonneg (curved : ∀ direction, -margin * ∑ q, direction q ^ 2 ≤ penalizedCurvature
      (pairField fun X => mask Ω (X - K)) eps decay (pairCoords U V) direction)
    {z : k → ℂ} (kernel : V *ᵥ z = 0) (unit : ∑ j, ‖z j‖ ^ 2 = 1) (a scale : m → ℂ) (b : n → ℂ) :
    0 ≤ ∑ i, (2 * (star (∑ c, mask Ω (U * Vᴴ - K) i c * b c) *
          (a i + scale i * (∑ j, U i j * z j) ^ 2)).re +
        ‖∑ j, U i j * z j‖ ^ 2 *
          ∑ c, ‖mask Ω (of fun i c => scale i * (U * Vᴴ) i c + star (b c)) i c‖ ^ 2 +
        rowCost (firstWeight eps decay margin (mask Ω (U * Vᴴ - K)) V i)
          (fun j => a i * star (z j) + scale i * (∑ j, U i j * z j) * U i j)) +
      ∑ c, rowCost (secondWeight eps decay margin (mask Ω (U * Vᴴ - K)) U c)
        (fun j => b c * star (z j)) := by
  obtain ⟨sent, sent_eq⟩ : ∃ sent : m → ℂ, ∀ i, sent i = ∑ j, U i j * z j := ⟨_, fun _ => rfl⟩
  simp only [← sent_eq]
  set G := mask Ω (U * Vᴴ - K) with G_def
  set A : Matrix m k ℂ := of fun i j => a i * star (z j) + scale i * sent i * U i j with A_def
  set B : Matrix n k ℂ := of fun c j => b c * star (z j) with B_def
  have length : ∑ j, star (z j) * z j = 1 := by
    simp only [Complex.star_def, Complex.conj_mul']
    exact_mod_cast unit
  have blind (c : n) : ∑ j, star (z j) * star (V c j) = 0 := by
    have entry := congrArg star (congrFun kernel c)
    simpa [Matrix.mulVec, dotProduct, star_sum, mul_comm] using entry
  have first : A * Vᴴ + U * Bᴴ =
      of fun i c => sent i * (scale i * (U * Vᴴ) i c + star (b c)) := by
    ext i c
    have left : (A * Vᴴ) i c = scale i * sent i * (U * Vᴴ) i c := by
      simp only [A_def, Matrix.mul_apply, of_apply, conjTranspose_apply, add_mul, mul_assoc,
        Finset.sum_add_distrib, ← Finset.mul_sum, blind, mul_zero, zero_add]
    have right : (U * Bᴴ) i c = sent i * star (b c) := by
      rw [sent_eq, Finset.sum_mul, Matrix.mul_apply]
      refine Finset.sum_congr rfl fun j _ => ?_
      simp only [B_def, of_apply, conjTranspose_apply, star_mul', star_star]
      ring
    rw [Matrix.add_apply, left, right, of_apply]
    ring
  have second : 2 * pairing G (A * Bᴴ) =
      ∑ i, 2 * (star (∑ c, G i c * b c) * (a i + scale i * sent i ^ 2)).re := by
    rw [pairing, trace_conjTranspose_mul, Complex.re_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    have entry (c : n) : (A * Bᴴ) i c = (a i + scale i * sent i ^ 2) * star (b c) := by
      have split (j : k) : A i j * Bᴴ j c = a i * star (b c) * (star (z j) * z j) +
          scale i * sent i * star (b c) * (U i j * z j) := by
        simp only [A_def, B_def, of_apply, conjTranspose_apply, star_mul', star_star]
        ring
      rw [Matrix.mul_apply, Finset.sum_congr rfl fun j _ => split j, Finset.sum_add_distrib,
        ← Finset.mul_sum, ← Finset.mul_sum, length, ← sent_eq]
      ring
    simp only [entry]
    rw [star_sum, Finset.sum_mul]
    congr 2
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [star_mul']
    ring
  have changed : frobeniusSq (mask Ω (A * Vᴴ + U * Bᴴ)) = ∑ i, ‖sent i‖ ^ 2 *
      ∑ c, ‖mask Ω (of fun i c => scale i * (U * Vᴴ) i c + star (b c)) i c‖ ^ 2 := by
    rw [first, frobeniusSq]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun c _ => ?_
    simp only [mask, of_apply]
    split_ifs
    · rw [norm_mul, mul_pow]
    · simp
  have form := penalizedCurvature_add_margin Ω K eps decay margin U A V B
  rw [changed, second, ← add_assoc, ← Finset.sum_add_distrib,
    ← Finset.sum_add_distrib] at form
  refine (?_ : (0 : ℝ) ≤ _).trans_eq form
  linarith [curved (pairCoords A B)]

end Transformer.Grokking.Protocol.AdamConvergence
