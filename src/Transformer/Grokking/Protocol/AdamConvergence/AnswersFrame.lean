module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersKernel

/-!
# Orthonormal vectors that one factor sends to zero

Source: `review/flat_spectrum.md`, items WD10 and WD20, for the directions `(a zᴴ, b zᴴ)` with
`V z = 0`. The statements are not there.

The kernel of a factor `V` of the width `k` has `k - rank V` orthonormal vectors `z`
(`exists_isKernelFrame_of_rank`), so at least `k - n` for `n` rows (`exists_isKernelFrame`). A row
`u` of the other factor need not be orthogonal to them, but every row of `G V` is. For such a row
`g` the squares of the products `u · z` have a sum of at most the squared distance of `u` from the
line of `g` (`IsKernelFrame.sum_norm_sq_mul_le`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training

variable {n k : Type*} [Fintype k]

/-- Orthonormal vectors of width `k` that `V` sends to zero. Of the orthonormality only the unit
length and Bessel's inequality are kept. -/
structure IsKernelFrame {index : Type*} [Fintype index] (V : Matrix n k ℂ)
    (frame : index → k → ℂ) : Prop where
  /-- `V` sends every vector of the frame to zero. -/
  kernel : ∀ i, V *ᵥ frame i = 0
  /-- Every vector of the frame has the length `1`. -/
  unit : ∀ i, ∑ j, ‖frame i j‖ ^ 2 = 1
  /-- The products of a row with the vectors are together at most as long as the row. -/
  bessel : ∀ row : k → ℂ, ∑ i, ‖∑ j, row j * frame i j‖ ^ 2 ≤ ∑ j, ‖row j‖ ^ 2

/-- **A factor whose rank is `count` below its width has a frame of `count` vectors**, however wide
it is. -/
theorem exists_isKernelFrame_of_rank {count : ℕ} (V : Matrix n k ℂ)
    (room : V.rank + count ≤ Fintype.card k) :
    ∃ frame : Fin count → k → ℂ, IsKernelFrame V frame := by
  classical
  let through : EuclideanSpace ℂ k →ₗ[ℂ] (n → ℂ) :=
    V.mulVecLin ∘ₗ (WithLp.linearEquiv 2 ℂ (k → ℂ)).toLinearMap
  have dimension := LinearMap.finrank_range_add_finrank_ker through
  have image : Module.finrank ℂ (LinearMap.range through) = V.rank := by
    rw [LinearEquiv.range_comp, finrank_range_mulVecLin]
  rw [finrank_euclideanSpace, image] at dimension
  have enough : count ≤ Module.finrank ℂ (LinearMap.ker through) := by omega
  let basis := stdOrthonormalBasis ℂ (LinearMap.ker through)
  have orthonormal : Orthonormal ℂ fun index : Fin count =>
      (basis (Fin.castLE enough index) : EuclideanSpace ℂ k) :=
    (basis.orthonormal.comp_linearIsometry (LinearMap.ker through).subtypeₗᵢ).comp _
      (Fin.castLE_injective enough)
  refine ⟨fun index => WithLp.ofLp (basis (Fin.castLE enough index) : EuclideanSpace ℂ k),
    fun index => (basis (Fin.castLE enough index)).2, fun index => ?_, fun row => ?_⟩
  · have unit := orthonormal.1 index
    rwa [EuclideanSpace.norm_eq, Real.sqrt_eq_one] at unit
  · have bounded := orthonormal.sum_inner_products_le (s := Finset.univ)
      (WithLp.toLp 2 fun j => star (row j))
    rw [EuclideanSpace.norm_sq_eq] at bounded
    simp only [norm_star] at bounded
    refine le_trans (le_of_eq (Finset.sum_congr rfl fun index _ => ?_)) bounded
    rw [EuclideanSpace.inner_eq_star_dotProduct, ← norm_star]
    congr 2
    simp [dotProduct, star_sum]

/-- A factor with `count` more columns than rows has a frame of `count` vectors. -/
theorem exists_isKernelFrame [Fintype n] {count : ℕ} (wide : Fintype.card n + count ≤ Fintype.card k)
    (V : Matrix n k ℂ) : ∃ frame : Fin count → k → ℂ, IsKernelFrame V frame :=
  exists_isKernelFrame_of_rank V ((add_le_add_left V.rank_le_card_height count).trans wide)

namespace IsKernelFrame

variable {index : Type*} [Fintype index] {V : Matrix n k ℂ} {frame : index → k → ℂ}

/-- Over a frame the squares of one coordinate have a sum of at most `1`. -/
lemma sum_norm_sq_le_one (isFrame : IsKernelFrame V frame) (j : k) : ∑ i, ‖frame i j‖ ^ 2 ≤ 1 := by
  classical
  simpa [Pi.single_apply, apply_ite] using isFrame.bessel (Pi.single j 1)

/-- **What a row sends to the kernel** is at most its distance from the line of any row `slope` that
the frame does not see: with `low`, `middle` and `high` the squares of the row, its product with
`slope` and the squares of `slope`, `escape · high ≤ low · high - middle²`. -/
theorem sum_norm_sq_mul_le (isFrame : IsKernelFrame V frame) (row slope : k → ℂ)
    (unseen : ∀ i, ∑ j, slope j * frame i j = 0) :
    (∑ i, ‖∑ j, row j * frame i j‖ ^ 2) * ∑ j, ‖slope j‖ ^ 2 ≤
      (∑ j, ‖row j‖ ^ 2) * ∑ j, ‖slope j‖ ^ 2 -
        (∑ j, ((slope j).re * (row j).re + (slope j).im * (row j).im)) ^ 2 := by
  set high := ∑ j, ‖slope j‖ ^ 2
  set middle := ∑ j, ((slope j).re * (row j).re + (slope j).im * (row j).im)
  have high_nonneg : 0 ≤ high := by positivity
  have moved (share : ℝ) : ∑ i, ‖∑ j, row j * frame i j‖ ^ 2 ≤
      ∑ j, ‖row j‖ ^ 2 - 2 * share * middle + share ^ 2 * high := by
    have bounded := isFrame.bessel fun j => row j - share * slope j
    have same (i : index) : ∑ j, (row j - share * slope j) * frame i j = ∑ j, row j * frame i j := by
      simp only [sub_mul, mul_assoc, Finset.sum_sub_distrib, ← Finset.mul_sum, unseen, mul_zero,
        sub_zero]
    simp only [same] at bounded
    refine bounded.trans_eq ?_
    simp only [high, middle, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [Complex.sq_norm, Complex.normSq_apply, Complex.sub_re, Complex.sub_im,
      Complex.re_ofReal_mul, Complex.im_ofReal_mul]
    ring
  rcases high_nonneg.eq_or_lt with zero | positive
  · have flat : middle = 0 := by
      refine Finset.sum_eq_zero fun j _ => ?_
      have entry := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg ‖slope j‖).1 zero.symm j
        (Finset.mem_univ j)
      have : slope j = 0 := by simpa using entry
      simp [this]
    rw [← zero, flat]
    simp
  · have best := mul_le_mul_of_nonneg_right (moved (middle / high)) high_nonneg
    refine best.trans_eq ?_
    field_simp
    ring

end IsKernelFrame

/-- A square factor of the rank `1` or less. -/
example := exists_isKernelFrame_of_rank (k := Fin 3) (count := 2)
  (vecMulVec ![1, Complex.I, 2] ![1, 1, 0])
  ((add_le_add_left (rank_vecMulVec_le _ _) 2).trans (by simp))

example := exists_isKernelFrame (n := Fin 1) (k := Fin 3) (count := 2) (by simp) !![1, 1, 0]

example := IsKernelFrame.sum_norm_sq_le_one (V := !![(1 : ℂ), 0]) (index := Fin 1)
  (frame := fun _ => ![0, 1])
  ⟨fun _ => by ext; simp [Matrix.mulVec, dotProduct], by simp, fun row => by simp⟩ 1

/-- The kernel of `(1, 0)`, the row `(1 / 2, 1)` and the slope `(-1, 0)`. -/
example := IsKernelFrame.sum_norm_sq_mul_le (V := !![(1 : ℂ), 0]) (index := Fin 1)
  (frame := fun _ => ![0, 1])
  ⟨fun _ => by ext; simp [Matrix.mulVec, dotProduct], by simp, fun row => by simp⟩
  ![1 / 2, 1] ![-1, 0] (by simp)

end Transformer.Grokking.Protocol.AdamConvergence
