module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersCost

/-!
# Real vectors that a real factor sends to zero

Source: `review/flat_spectrum.md`, items WD10 and WD20, for the directions `(a zᴴ, b zᴴ)` with a
vector `z` that one factor sends to zero; `AnswersFrame` for complex factors. The statements are not
there.

A real factor `code` of the rank `rank` and the width `width` sends `width - rank` orthonormal real
vectors to zero (`exists_real_frame_of_rank`). They are written as complex vectors with real entries,
so that the frames of `AnswersFrame` and all that is known of them serve here as well: their products
with a complex row are bounded by its length, because this holds for its real and its imaginary part.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Matrix
open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol.AdamConvergence

variable {pair width : Type*} [Fintype width]

/-- A real factor as a complex one. -/
def asComplex (code : Matrix pair width ℝ) : Matrix pair width ℂ := code.map Complex.ofReal

omit [Fintype width] in
@[simp] lemma asComplex_apply (code : Matrix pair width ℝ) (row : pair) (place : width) :
    asComplex code row place = code row place := rfl

/-- The product of a complex row with a real vector, by its real and imaginary parts. -/
lemma norm_sq_sum_mul_ofReal (row : width → ℂ) (vector : width → ℝ) :
    ‖∑ place, row place * vector place‖ ^ 2 =
      (∑ place, (row place).re * vector place) ^ 2 + (∑ place, (row place).im * vector place) ^ 2 := by
  rw [Complex.sq_norm, Complex.normSq_apply, Complex.re_sum, Complex.im_sum]
  simp only [Complex.re_mul_ofReal, Complex.im_mul_ofReal]
  ring

/-- **A real factor whose rank is `count` below its width sends `count` orthonormal real vectors to
zero.** -/
theorem exists_real_frame_of_rank {count : ℕ} (code : Matrix pair width ℝ)
    (room : code.rank + count ≤ Fintype.card width) :
    ∃ vectors : Fin count → width → ℝ,
      IsKernelFrame (asComplex code) fun index place => (vectors index place : ℂ) := by
  classical
  let through : EuclideanSpace ℝ width →ₗ[ℝ] (pair → ℝ) :=
    code.mulVecLin ∘ₗ (WithLp.linearEquiv 2 ℝ (width → ℝ)).toLinearMap
  have dimension := LinearMap.finrank_range_add_finrank_ker through
  have image : Module.finrank ℝ (LinearMap.range through) = code.rank := by
    rw [LinearEquiv.range_comp, finrank_range_mulVecLin]
  rw [finrank_euclideanSpace, image] at dimension
  have enough : count ≤ Module.finrank ℝ (LinearMap.ker through) := by omega
  let basis := stdOrthonormalBasis ℝ (LinearMap.ker through)
  have orthonormal : Orthonormal ℝ fun index : Fin count =>
      (basis (Fin.castLE enough index) : EuclideanSpace ℝ width) :=
    (basis.orthonormal.comp_linearIsometry (LinearMap.ker through).subtypeₗᵢ).comp _
      (Fin.castLE_injective enough)
  have bounded (row : width → ℝ) : ∑ index : Fin count, (∑ place, row place *
      (basis (Fin.castLE enough index) : EuclideanSpace ℝ width) place) ^ 2 ≤
        ∑ place, row place ^ 2 := by
    have bessel := orthonormal.sum_inner_products_le (s := Finset.univ) (WithLp.toLp 2 row)
    simpa [EuclideanSpace.norm_sq_eq, PiLp.inner_apply] using bessel
  refine ⟨fun index => WithLp.ofLp (basis (Fin.castLE enough index) : EuclideanSpace ℝ width),
    fun index => ?_, fun index => ?_, fun row => ?_⟩
  · funext row
    have kernel := congrFun (basis (Fin.castLE enough index)).2 row
    change ∑ place, code row place * (basis (Fin.castLE enough index) :
      EuclideanSpace ℝ width) place = 0 at kernel
    simp only [mulVec, dotProduct, Pi.zero_apply, asComplex_apply]
    exact_mod_cast kernel
  · have length := orthonormal.1 index
    rw [EuclideanSpace.norm_eq, Real.sqrt_eq_one] at length
    simpa using length
  · simp only [norm_sq_sum_mul_ofReal, Finset.sum_add_distrib]
    refine (add_le_add (bounded fun place => (row place).re)
      (bounded fun place => (row place).im)).trans_eq ?_
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun place _ => ?_
    rw [Complex.sq_norm, Complex.normSq_apply]
    ring

/-- A real factor of the rank `1` or less and the width `3`. -/
example := exists_real_frame_of_rank (width := Fin 3) (count := 2) (vecMulVec ![1, 2] ![1, 1, 0])
  ((add_le_add_left (rank_vecMulVec_le _ _) 2).trans (by simp))

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
