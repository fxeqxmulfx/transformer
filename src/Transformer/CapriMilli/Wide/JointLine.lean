module

public import Transformer.CapriMilli.Wide.JointSlope
public import Transformer.Grokking.FlatSpectrum.Training.JointGradient

/-!
# A much wider Capri-Milli, all weights trained together: the last write along a line

The write of the last block for one question is `rmsNorm eps vector`. When the matrix `Down` moves
along a line, `vector` moves along a line. With `C` channels and
`root = √(eps + meanSquare vector)` (`writeRoot`):

* the loss of the question has the derivative
  `(slope · v - (slope · write) (write · v) / C) / root` along `v`
  (`hasDerivAt_crossEntropy_line`);
* along a direction `v` that is orthogonal to `vector` and that every class scores alike, the
  write only becomes shorter, by the factor `1 / √(1 + time² (v · v) / (C root²))`
  (`crossEntropy_line_of_neutral`), and in the variable `u = time² (v · v) / (C root²)` the loss has
  the derivative `-(slope · write) / 2` at `0` (`hasDerivAt_crossEntropy_shrink`).

The last two are the second-order test of the landscape: a write that points against its slope is
improved to second order by any such direction, which exists as soon as there are more channels than
classes.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3.Defs`.
-/

@[expose] public section

open Transformer.Landscape.Neural (crossEntropy meanSquare meanSquare_nonneg rmsNorm
  rmsNorm_radicand_pos)

namespace Transformer.CapriMilli.Wide

variable {channel category : Type*} [Fintype channel] [Fintype category]

/-- The divisor of RMSNorm at a vector. -/
noncomputable def writeRoot (eps : ℝ) (vector : channel → ℝ) : ℝ := √(eps + meanSquare vector)

variable {eps : ℝ}

theorem writeRoot_pos (eps_pos : 0 < eps) (vector : channel → ℝ) : 0 < writeRoot eps vector :=
  Real.sqrt_pos.2 (rmsNorm_radicand_pos eps_pos vector)

theorem writeRoot_sq (eps_pos : 0 < eps) (vector : channel → ℝ) :
    writeRoot eps vector ^ 2 = eps + (vector ⬝ᵥ vector) / Fintype.card channel := by
  rw [writeRoot, Real.sq_sqrt (rmsNorm_radicand_pos eps_pos vector).le]
  simp only [meanSquare, dotProduct, sq]

theorem rmsNorm_eq_root_smul (eps : ℝ) (vector : channel → ℝ) :
    rmsNorm eps vector = (writeRoot eps vector)⁻¹ • vector := by
  funext index
  rw [rmsNorm, Pi.smul_apply, smul_eq_mul, writeRoot, div_eq_inv_mul]

/-- RMSNorm along a line. -/
theorem hasDerivAt_rmsNorm_line (eps_pos : 0 < eps) (vector direction : channel → ℝ)
    (index : channel) :
    HasDerivAt (fun time : ℝ => rmsNorm eps (vector + time • direction) index)
      ((writeRoot eps vector)⁻¹ * (direction index -
        rmsNorm eps vector index * (rmsNorm eps vector ⬝ᵥ direction) / Fintype.card channel)) 0 := by
  have root_pos := writeRoot_pos eps_pos vector
  have coordinate (index : channel) :
      HasDerivAt (fun time : ℝ => (vector + time • direction) index) (direction index) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (direction index)).const_add (vector index)
  have square : HasDerivAt (fun time : ℝ => eps + meanSquare (vector + time • direction))
      (2 * (vector ⬝ᵥ direction) / Fintype.card channel) 0 := by
    refine (((HasDerivAt.fun_sum fun index (_ : index ∈ Finset.univ) =>
      (coordinate index).fun_pow 2).div_const _).const_add eps).congr_deriv ?_
    simp [dotProduct, Finset.mul_sum, mul_assoc]
  refine ((coordinate index).fun_div (square.sqrt (by
    simpa using (rmsNorm_radicand_pos eps_pos vector).ne')) (by
      simpa using (Real.sqrt_pos.2 (rmsNorm_radicand_pos eps_pos vector)).ne')).congr_deriv ?_
  have pairing : rmsNorm eps vector ⬝ᵥ direction =
      (vector ⬝ᵥ direction) / writeRoot eps vector := by
    simp only [dotProduct, rmsNorm, Finset.sum_div, writeRoot]
    exact Finset.sum_congr rfl fun index _ => by ring
  rw [pairing, rmsNorm]
  simp only [zero_smul, add_zero, ← writeRoot.eq_def]
  field_simp
variable {scale : ℝ} {rows : category → channel → ℝ} (base : channel → ℝ) (target : category)

/-- **The loss of a question along a line of its product with `Down`.** -/
theorem hasDerivAt_crossEntropy_line (eps_pos : 0 < eps) (vector direction : channel → ℝ) :
    let write := rmsNorm eps vector
    let slope := writeSlope scale rows base write target
    HasDerivAt (fun time : ℝ => crossEntropy (scoresAfter scale rows base
        (rmsNorm eps (vector + time • direction))) target)
      ((writeRoot eps vector)⁻¹ * (slope ⬝ᵥ direction -
        (slope ⬝ᵥ write) * (write ⬝ᵥ direction) / Fintype.card channel)) 0 := by
  intro write slope
  set moved : channel → ℝ := fun index => (writeRoot eps vector)⁻¹ * (direction index -
    write index * (write ⬝ᵥ direction) / Fintype.card channel) with moved_eq
  have score (answer : category) : HasDerivAt (fun time : ℝ => scoresAfter scale rows base
      (rmsNorm eps (vector + time • direction)) answer) (scale * (rows answer ⬝ᵥ moved)) 0 := by
    refine (HasDerivAt.fun_sum fun index (_ : index ∈ Finset.univ) =>
      (((hasDerivAt_rmsNorm_line eps_pos vector direction index).const_mul scale).const_add
        (base index)).mul_const (rows answer index)).congr_deriv ?_
    change _ = scale * ∑ index, rows answer index * moved index
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun index _ => by
      simp only [moved_eq, write]
      ring
  refine (Grokking.FlatSpectrum.Training.hasDerivAt_crossEntropy_of score target).congr_deriv ?_
  have start : scoresAfter scale rows base (rmsNorm eps (vector + (0 : ℝ) • direction)) =
      scoresAfter scale rows base write := by rw [zero_smul, add_zero]
  have total : slope ⬝ᵥ moved = (writeRoot eps vector)⁻¹ * (slope ⬝ᵥ direction -
      (slope ⬝ᵥ write) * (write ⬝ᵥ direction) / Fintype.card channel) := by
    have shape : moved = (writeRoot eps vector)⁻¹ • (direction -
        ((write ⬝ᵥ direction) / Fintype.card channel) • write) := by
      funext index
      simp only [moved_eq, Pi.smul_apply, Pi.sub_apply, smul_eq_mul]
      ring
    rw [shape, dotProduct_smul, dotProduct_sub, dotProduct_smul, smul_eq_mul, smul_eq_mul]
    ring
  rw [start, ← total, writeSlope_dotProduct, mul_sub, Finset.mul_sum]
  exact congrArg (· - _) (Finset.sum_congr rfl fun answer _ => by ring)

/-- **A neutral direction only shortens the write.** The direction is orthogonal to the product with
`Down`, and every class scores it alike. -/
theorem crossEntropy_line_of_neutral (eps_pos : 0 < eps) {vector direction : channel → ℝ}
    (orthogonal : vector ⬝ᵥ direction = 0)
    (neutral : ∀ answer, rows answer ⬝ᵥ direction = rows target ⬝ᵥ direction) (time : ℝ) :
    crossEntropy (scoresAfter scale rows base (rmsNorm eps (vector + time • direction))) target =
      crossEntropy (scoresAfter scale rows base ((√(1 + time ^ 2 * ((direction ⬝ᵥ direction) /
        (Fintype.card channel * writeRoot eps vector ^ 2))))⁻¹ • rmsNorm eps vector)) target := by
  have root_pos := writeRoot_pos eps_pos vector
  set ratio := (direction ⬝ᵥ direction) / (Fintype.card channel * writeRoot eps vector ^ 2)
    with ratio_eq
  have root : writeRoot eps (vector + time • direction) =
      writeRoot eps vector * √(1 + time ^ 2 * ratio) := by
    rw [← Real.sqrt_sq (writeRoot_pos eps_pos (vector + time • direction)).le,
      writeRoot_sq eps_pos, ← Real.sqrt_sq root_pos.le, ← Real.sqrt_mul (sq_nonneg _)]
    have square := writeRoot_sq eps_pos vector
    congr 1
    simp only [dotProduct_add, add_dotProduct, smul_dotProduct, dotProduct_smul, smul_eq_mul,
      orthogonal, dotProduct_comm direction vector, mul_zero, add_zero, zero_add]
    rw [mul_add, mul_one, ratio_eq]
    nth_rw 1 [square]
    field_simp
    ring
  have write : rmsNorm eps (vector + time • direction) =
      (√(1 + time ^ 2 * ratio))⁻¹ • rmsNorm eps vector +
        ((writeRoot eps (vector + time • direction))⁻¹ * time) • direction := by
    rw [rmsNorm_eq_root_smul, rmsNorm_eq_root_smul, smul_smul, smul_add, smul_smul, root, mul_inv,
      mul_comm (√_)⁻¹]
  rw [write]
  exact crossEntropy_add_neutral base target _ fun answer => by
    rw [dotProduct_smul, dotProduct_smul, neutral]

/-- **What shortening the write does to the loss**, to first order in the square of the step. -/
theorem hasDerivAt_crossEntropy_shrink (ratio : ℝ) (write : channel → ℝ) :
    HasDerivAt (fun square : ℝ => crossEntropy (scoresAfter scale rows base
        ((√(1 + square * ratio))⁻¹ • write)) target)
      (-(ratio / 2 * (writeSlope scale rows base write target ⬝ᵥ write))) 0 := by
  have inner : HasDerivAt (fun square : ℝ => 1 + square * ratio) ratio 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const ratio).const_add 1
  have factor : HasDerivAt (fun square : ℝ => (√(1 + square * ratio))⁻¹) (-(ratio / 2)) 0 := by
    refine ((inner.sqrt (by simp)).fun_inv (by simp)).congr_deriv ?_
    simp
  have score (answer : category) : HasDerivAt (fun square : ℝ => scoresAfter scale rows base
      ((√(1 + square * ratio))⁻¹ • write) answer)
      (scale * (-(ratio / 2) * (rows answer ⬝ᵥ write))) 0 := by
    simp only [scoresAfter_eq, dotProduct_smul, smul_eq_mul]
    exact ((factor.mul_const _).const_mul scale).const_add _
  refine (Grokking.FlatSpectrum.Training.hasDerivAt_crossEntropy_of score target).congr_deriv ?_
  have start : ((√(1 + (0 : ℝ) * ratio))⁻¹ • write) = write := by simp
  rw [start, writeSlope_dotProduct]
  have pull : ∑ answer, Grokking.Geometry.probability (scoresAfter scale rows base write) answer *
      (scale * (-(ratio / 2) * (rows answer ⬝ᵥ write))) = scale * -(ratio / 2) *
        ∑ answer, Grokking.Geometry.probability (scoresAfter scale rows base write) answer *
          (rows answer ⬝ᵥ write) := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun answer _ => by ring
  rw [pull]
  ring

/-! The witnesses: two channels, two classes with the rows `(1, 0)` and `(-1, 0)`, and the direction
`(0, 1)`, which is orthogonal to the product `(2, 0)` and which both classes score alike. -/

example := writeRoot_pos (eps := 1) one_pos ![2, 0]

example := writeRoot_sq (eps := 1) one_pos ![2, 0]

example := hasDerivAt_rmsNorm_line (eps := 1) one_pos ![2, 0] ![0, 1] 0

example := hasDerivAt_crossEntropy_line (eps := 1) (scale := 1) (rows := ![![1, 0], ![-1, 0]]) 0 0
  one_pos ![2, 0] ![0, 1]

example := crossEntropy_line_of_neutral (eps := 1) (scale := 1) (rows := ![![1, 0], ![-1, 0]]) 0 0
  one_pos (vector := ![2, 0]) (direction := ![0, 1]) (by simp)
  fun answer => by fin_cases answer <;> simp

end Transformer.CapriMilli.Wide
