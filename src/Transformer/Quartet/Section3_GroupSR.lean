module

public import Transformer.Quartet.Section3_SRCeilScale
public import Transformer.Quartet.Section3_EdenGemm

/-!
# An unbiased NVFP4 backward product with one uniform draw per group

Quartet II (arXiv:2601.22813v2), §3.3, Corollary 3.1 claims that MS-EDEN
recovers every input in expectation. Algorithm 1 chooses an FP4 vector by
nearest rounding and randomizes its group scale. At a fixed rotation all
possible outputs for that group lie on one line. Section3_EdenGemm computes
a dot product for which the resulting error survives averaging over rotations.

Here the group scale is the deterministic E4M3 ceiling from Section3_SRCeilScale.
A single uniform draw per group selects the upper or lower FP4 neighbor of
each of its sixteen entries, using the entry's own rounding probability.
Each coordinate has the same marginal distribution as in element-wise SR.
For the backward product of §4 the operands share the rotation and use
independent group draws. All products and the tensor scale use real arithmetic.
-/

@[expose] public section

open MeasureTheory

namespace Transformer.Quartet

variable {k : ℕ}

/-- Modification of §3.3, Algorithm 1 on an already rotated tensor.
Every FP4 entry in group `i` compares its threshold with the same draw `u i`. -/
noncomputable def qGroupSR (y : Fin (2 ^ k) → Fin 16 → ℝ) (u : Fin (2 ^ k) → ℝ)
    (i : Fin (2 ^ k)) (j : Fin 16) : ℝ :=
  qSRScaledAt (ceilGroupScale y) (ceilTensorScale y) y i j (u i)

/-- Each rotated entry of the modified Algorithm 1 is integrable over the group draws. -/
theorem integrable_qGroupSR (y : Fin (2 ^ k) → Fin 16 → ℝ) (i : Fin (2 ^ k)) (j : Fin 16) :
    Integrable (fun u => qGroupSR y u i j) (volume.restrict (edenCoinCube k)) :=
  integrable_pi_eval (integrable_qSRScaledAt _ _ y i j) i

/-- Each entry in the modified Algorithm 1 has the correct conditional mean,
including in zero groups and groups requiring an E4M3 subnormal scale. -/
theorem integral_qGroupSR (y : Fin (2 ^ k) → Fin 16 → ℝ) (i : Fin (2 ^ k)) (j : Fin 16) :
    ∫ u in edenCoinCube k, qGroupSR y u i j = y i j := by
  unfold qGroupSR edenCoinCube
  rw [integral_pi_eval]
  exact integral_qSRScaledAt _ _ y (ceilTensorScale_pos y)
    (fun a => (ceilGroupScale_spec y a).2.1) (ceilGroupScale_nonclipping y) i j

/-- The single-coordinate squared rounding error has the same expectation
as in §3.1 with the same upward scales and independent per-entry draws. -/
theorem integral_sq_error_qGroupSR (y : Fin (2 ^ k) → Fin 16 → ℝ)
    (i : Fin (2 ^ k)) (j : Fin 16) :
    (∫ u in edenCoinCube k, (qGroupSR y u i j - y i j) ^ 2) =
      ∫ v in srCoinCube k, (qSRScaledAt (ceilGroupScale y) (ceilTensorScale y)
        y i j (v (i, j)) - y i j) ^ 2 := by
  let loss := fun t => (qSRScaledAt (ceilGroupScale y) (ceilTensorScale y) y i j t - y i j) ^ 2
  exact (integral_pi_eval loss i).trans (integral_srCoinCube_eval loss (i, j)).symm

/-- The vector conclusion of §3.3, Corollary 3.1 holds for the modified
quantizer at every fixed sign seed, before any averaging over rotations. -/
theorem integral_rhtInv_qGroupSR (ε : Fin (2 ^ k) → Fin 16 → Bool)
    (x : Fin (2 ^ k) → Fin 16 → ℝ) (i : Fin (2 ^ k)) (j : Fin 16) :
    ∫ u in edenCoinCube k, rhtInv k ε (qGroupSR (rht k ε x) u) i j = x i j := by
  rw [integral_rhtInv_of_integrable ε _ (integrable_qGroupSR _)]
  simp_rw [integral_qGroupSR]
  exact rhtInv_rht ε x i j

/-- One backward GEMM entry (§4), conditional on both inputs and their common
RHT seed. The two integrals draw the operands' group coins independently. -/
theorem integral_dot_qGroupSR (ε : Fin (2 ^ k) → Fin 16 → Bool)
    (x z : Fin (2 ^ k) → Fin 16 → ℝ) :
    (∫ u in edenCoinCube k, ∫ v in edenCoinCube k,
      ∑ i, ∑ j, qGroupSR (rht k ε x) u i j * qGroupSR (rht k ε z) v i j) =
      ∑ i, ∑ j, x i j * z i j := by
  rw [integral_dot_independent _ _ (integrable_qGroupSR _) (integrable_qGroupSR _)]
  simp_rw [integral_qGroupSR]
  exact sum_rht_mul_rht ε x z

/-- At the paper's rotation size, the §3.3 witness from Section3_EdenGemm
recovers its original product of `1/10` for every common rotation seed. -/
example (ε : Fin (2 ^ 3) → Fin 16 → Bool) :
    (∫ u in edenCoinCube 3, ∫ v in edenCoinCube 3,
      ∑ i, ∑ j, qGroupSR (rht 3 ε (edenPair 3)) u i j *
        qGroupSR (rht 3 ε (edenUnitOne 3)) v i j) = 1 / 10 := by
  rw [integral_dot_qGroupSR, edenPair_dot_unitOne]

end Transformer.Quartet
