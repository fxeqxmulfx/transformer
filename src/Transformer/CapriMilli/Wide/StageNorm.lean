module

public import Transformer.Landscape.Neural.Basic
public import Mathlib.Data.Matrix.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.Sqrt

/-!
# A stage of the much wider Capri-Milli: the derivative of the normalized write

Target T9b. A stage writes `rmsNorm eps vector`, the product `vector` of the features with the
trained matrix divided by `rootSize eps vector = √(eps + meanSquare vector)`. Along `direction` the
write changes at the rate

`normalizedChange eps vector direction = direction / root - ⟨vector, direction⟩ / (C root³) vector`

(`hasDerivAt_rmsNorm`), with `C` channels. A direction orthogonal to `vector` is divided by the
root, and `vector` itself by `root³ / eps`. Two identities are used at the resting points of the
training, for every vector `slope`, there the gradient of the cross-entropy in the write:

* `slope` pairs with any direction through its pairing with the change of the write and its
  pairing with the write itself (`dotProduct_eq_normalizedChange`);
* its pairing with the change along `vector` is `eps / root²` of its pairing with the write
  (`dotProduct_normalizedChange_self`).

The Karush-Kuhn-Tucker condition that follows is in `StageBall`.
-/

@[expose] public section

open Transformer.Landscape.Neural (meanSquare meanSquare_nonneg rmsNorm rmsNorm_radicand_pos)

namespace Transformer.CapriMilli.Wide

variable {channel : Type*} [Fintype channel]

/-- The divisor of RMSNorm, the root of `eps` plus the mean square. -/
noncomputable def rootSize (eps : ℝ) (vector : channel → ℝ) : ℝ := √(eps + meanSquare vector)

/-- The rate at which `rmsNorm eps` changes at `vector` along `direction`. -/
noncomputable def normalizedChange (eps : ℝ) (vector direction : channel → ℝ) : channel → ℝ :=
  (rootSize eps vector)⁻¹ • direction -
    (vector ⬝ᵥ direction / (Fintype.card channel * rootSize eps vector ^ 3)) • vector

variable {eps : ℝ} (vector direction slope : channel → ℝ)

theorem rootSize_pos (eps_pos : 0 < eps) : 0 < rootSize eps vector :=
  Real.sqrt_pos.2 (rmsNorm_radicand_pos eps_pos vector)

theorem sq_rootSize (eps_pos : 0 < eps) : rootSize eps vector ^ 2 = eps + meanSquare vector :=
  Real.sq_sqrt (rmsNorm_radicand_pos eps_pos vector).le

theorem meanSquare_eq_dotProduct :
    meanSquare vector = vector ⬝ᵥ vector / Fintype.card channel := by
  simp only [meanSquare, dotProduct, sq]

theorem rmsNorm_eq_smul (eps : ℝ) : rmsNorm eps vector = (rootSize eps vector)⁻¹ • vector := by
  funext index
  rw [rmsNorm, Pi.smul_apply, smul_eq_mul, rootSize, div_eq_inv_mul]

/-- **The derivative of RMSNorm along a line**, at every point, the zero vector included. -/
theorem hasDerivAt_rmsNorm (eps_pos : 0 < eps) (index : channel) :
    HasDerivAt (fun time : ℝ => rmsNorm eps (vector + time • direction) index)
      (normalizedChange eps vector direction index) 0 := by
  have root_pos := rootSize_pos vector eps_pos
  have coordinate (index : channel) :
      HasDerivAt (fun time : ℝ => (vector + time • direction) index) (direction index) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (direction index)).const_add (vector index)
  have square : HasDerivAt (fun time : ℝ => eps + meanSquare (vector + time • direction))
      (2 * (vector ⬝ᵥ direction) / Fintype.card channel) 0 := by
    refine (((HasDerivAt.fun_sum fun index (_ : index ∈ Finset.univ) =>
      (coordinate index).fun_pow 2).div_const _).const_add eps).congr_deriv ?_
    simp [dotProduct, Finset.mul_sum, mul_assoc]
  have root := square.sqrt (by simpa using (rmsNorm_radicand_pos eps_pos vector).ne')
  have quotient := (coordinate index).fun_div root
    (by simpa using (Real.sqrt_pos.2 (rmsNorm_radicand_pos eps_pos vector)).ne')
  refine quotient.congr_deriv ?_
  simp only [zero_smul, add_zero, ← rootSize.eq_def, normalizedChange, Pi.sub_apply,
    Pi.smul_apply, smul_eq_mul]
  field_simp

/-- Along a line the divisor of RMSNorm is continuous. -/
theorem continuous_rootSize_line (vector direction : channel → ℝ) :
    Continuous fun time : ℝ => rootSize eps (vector + time • direction) := by
  unfold rootSize meanSquare
  fun_prop

/-- Along a line the write is continuous. -/
theorem continuous_rmsNorm_line (eps_pos : 0 < eps) (vector direction : channel → ℝ) :
    Continuous fun time : ℝ => rmsNorm eps (vector + time • direction) := by
  simp only [rmsNorm_eq_smul]
  exact ((continuous_rootSize_line vector direction).inv₀ fun time =>
    (rootSize_pos _ eps_pos).ne').smul (by fun_prop)

/-- A direction of length `1` orthogonal to the vector changes the write along the vector only,
for a slope that does not see the direction. -/
theorem dotProduct_normalizedChange_line {vector direction : channel → ℝ}
    (length : direction ⬝ᵥ direction = 1) (orthogonal : vector ⬝ᵥ direction = 0)
    {slope : channel → ℝ} (unseen : slope ⬝ᵥ direction = 0) (time : ℝ) :
    slope ⬝ᵥ normalizedChange eps (vector + time • direction) direction =
      time * -(slope ⬝ᵥ vector /
        (Fintype.card channel * rootSize eps (vector + time • direction) ^ 3)) := by
  simp only [normalizedChange, dotProduct_sub, dotProduct_smul, dotProduct_add, add_dotProduct,
    smul_dotProduct, unseen, length, orthogonal, smul_eq_mul, mul_zero, mul_one, zero_add, add_zero,
    zero_sub]
  ring

variable [Nonempty channel]

/-- The write has mean square `1 - eps / root²`. -/
theorem dotProduct_rmsNorm_self (eps_pos : 0 < eps) :
    rmsNorm eps vector ⬝ᵥ rmsNorm eps vector =
      Fintype.card channel * (1 - eps / rootSize eps vector ^ 2) := by
  have root_pos := rootSize_pos vector eps_pos
  have square := sq_rootSize vector eps_pos
  have channels : (0 : ℝ) < Fintype.card channel := by exact_mod_cast Fintype.card_pos
  rw [meanSquare_eq_dotProduct] at square
  have pairing : vector ⬝ᵥ vector =
      Fintype.card channel * (rootSize eps vector ^ 2 - eps) := by
    rw [square]
    field_simp
    ring
  rw [rmsNorm_eq_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, pairing]
  field_simp

/-- Any pairing with `slope`, split into the change of the write and the write itself. -/
theorem dotProduct_eq_normalizedChange (eps_pos : 0 < eps) :
    slope ⬝ᵥ direction =
      rootSize eps vector * (slope ⬝ᵥ normalizedChange eps vector direction) +
        slope ⬝ᵥ rmsNorm eps vector * (rmsNorm eps vector ⬝ᵥ direction) / Fintype.card channel := by
  have root_pos := rootSize_pos vector eps_pos
  have channels : (0 : ℝ) < Fintype.card channel := by exact_mod_cast Fintype.card_pos
  simp only [normalizedChange, rmsNorm_eq_smul, dotProduct_sub, dotProduct_smul, smul_dotProduct,
    smul_eq_mul]
  field_simp
  ring

/-- Along the vector itself the write changes `root² / eps` times slower. -/
theorem dotProduct_normalizedChange_self (eps_pos : 0 < eps) :
    slope ⬝ᵥ normalizedChange eps vector vector =
      eps / rootSize eps vector ^ 2 * (slope ⬝ᵥ rmsNorm eps vector) := by
  have root_pos := rootSize_pos vector eps_pos
  have square := sq_rootSize vector eps_pos
  have channels : (0 : ℝ) < Fintype.card channel := by exact_mod_cast Fintype.card_pos
  rw [meanSquare_eq_dotProduct] at square
  have pairing : vector ⬝ᵥ vector =
      Fintype.card channel * (rootSize eps vector ^ 2 - eps) := by
    rw [square]
    field_simp
    ring
  simp only [normalizedChange, rmsNorm_eq_smul, dotProduct_sub, dotProduct_smul, smul_eq_mul,
    pairing]
  field_simp
  ring

/-- The squared length of the vector is at most `C root²`. -/
theorem dotProduct_self_le (eps_pos : 0 < eps) :
    vector ⬝ᵥ vector ≤ Fintype.card channel * rootSize eps vector ^ 2 := by
  have channels : (0 : ℝ) < Fintype.card channel := by exact_mod_cast Fintype.card_pos
  have square := sq_rootSize vector eps_pos
  rw [meanSquare_eq_dotProduct] at square
  rw [square, mul_add, mul_div_cancel₀ _ channels.ne']
  nlinarith

/-! The witnesses: the vector `(1, -1)`, two directions, and the `eps` of the recorded program. -/

section

variable (index : Fin 2)

example := rootSize_pos ![1, -1] (eps := 1e-5) (by norm_num)

example := sq_rootSize ![1, -1] (eps := 1e-5) (by norm_num)

example := hasDerivAt_rmsNorm ![1, -1] ![0, 1] (eps := 1e-5) (by norm_num) index

example := dotProduct_rmsNorm_self ![1, -1] (eps := 1e-5) (by norm_num)

example := dotProduct_eq_normalizedChange ![1, -1] ![0, 1] ![1, 0] (eps := 1e-5) (by norm_num)

example := dotProduct_normalizedChange_self ![1, -1] ![1, 0] (eps := 1e-5) (by norm_num)

example := dotProduct_self_le ![1, -1] (eps := 1e-5) (by norm_num)

example := continuous_rmsNorm_line (eps := 1e-5) (by norm_num) ![1, -1] ![0, 1]

example (time : ℝ) := dotProduct_normalizedChange_line (eps := 1e-5) (vector := ![1, 0, 0])
  (direction := ![0, 1, 0]) (slope := ![1, 0, 1]) (by simp) (by simp) (by simp) time

end

end Transformer.CapriMilli.Wide
