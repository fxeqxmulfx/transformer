module

public import Transformer.MosaicNVFP4.Section3_Quantization
public import Transformer.Quartet.Section3_SRCeilScale

/-!
# Expected backward products of Mosaic NVFP4 and a covering-scale repair

Agrusa et al., arXiv:2610.24343v1, §§3–4.3, Table 1. The Dgrad contraction
takes an MS-EDEN gradient and a Four Over Six requantized weight. We test
the exact-unbiasedness reading of “unbiased gradients” on one 128-entry
tile. Training-loss improvements are empirical. The explicit expectation
is over initially uniform scale coins and RHT signs, not an assumption that
a pattern fixed across training steps is resampled on each step.
-/

@[expose] public section

namespace Transformer.MosaicNVFP4

open Quartet MeasureTheory

/-- One Mosaic backward dot, §4.1. In Dgrad the operand is the transposed,
dequantized forward weight. In Wgrad it is the transposed activation. Both
use Four Over Six after rotation. The other operand is G or Gᵀ respectively. -/
noncomputable def backwardDot (g operand : Tile) (ε : Fin (2^3) → Fin 16 → Bool)
    (u : Fin (2^3) → ℝ) : ℝ :=
  ∑ i, ∑ j, msEden 3 (3200/527) g ε u i j * fourSix (rht 3 ε operand) i j

/-- Exact conditional mean on g=e₀+e₁/10 and W=e₁, with all 128 RHT signs
fixed arbitrarily. The binary forward weight is unchanged in any packing
and the backward weight has constant rotated magnitude. Only G uses MS-EDEN
here, as required by Table 1. The clipping factor is Quartet II Algorithm 1's
6·(16/17)/0.93. -/
theorem integral_backward_pair (ε : Fin (2^3) → Fin 16 → Bool) :
    (∫ u in edenCoinCube 3, backwardDot (edenPair 3) (fourSix (edenUnitOne 3)) ε u) = 101/510 := by
  simp only [backwardDot, fourSix_binary _ unit_binary, rotated_unit_exact]
  rw [integral_finsetSum _ (fun i _ => integrable_finsetSum _ (fun j _ =>
    (integrable_msEden_coins (3200/527) (edenPair 3) ε i j).mul_const _))]
  simp_rw [integral_finsetSum _ (fun j _ => (integrable_msEden_coins _ _ _ _ j).mul_const _)]
  simp only [integral_mul_const, integral_msEden_edenPair_rotated (by norm_num :
    6 * (16/17 : ℝ) ≤ 3200/527) (by norm_num : (3200/527 : ℝ) ≤ 6 * (16/17)/0.93)]
  rw [sum_rht_mul_rht]
  exact edenMeanTarget_dot_unitOne 3

/-- Table 1 Mosaic: even averaging over uniform signs and scale coins leaves
bias 5/51 on this dot in either GEMM layout. Take G and Wᵀ as the two
operands for Dgrad, or Gᵀ and Xᵀ for Wgrad. The target (including any
forward quantization of the binary operand)
is 1/10. A universal finite-dimensional unbiasedness guarantee is false. -/
theorem mosaic_backward_bias :
    mean 3 (backwardDot (edenPair 3) (fourSix (edenUnitOne 3))) -
      (∑ i, ∑ j, edenPair 3 i j * fourSix (edenUnitOne 3) i j) = 5/51 := by
  have h : mean 3 (backwardDot (edenPair 3) (fourSix (edenUnitOne 3))) = 101/510 :=
    mean_eq_of_forall integral_backward_pair
  rw [h, fourSix_binary _ unit_binary, edenPair_dot_unitOne]
  norm_num

/-- Capri NVFP4 (WIP) keeps Table 1's forward path. For either
backward operand use a covering E4M3 scale and E2M1 stochastic rounding
on each lane. The tensor scale is max/(6·448) on a nonzero tensor. -/
noncomputable def repairedOperand {k : ℕ} (y : Fin (2^k) → Fin 16 → ℝ)
    (u : (Fin (2^k) × Fin 16) → ℝ) (i : Fin (2^k)) (j : Fin 16) : ℝ :=
  qSRScaledAt (ceilGroupScale y) (ceilTensorScale y) y i j (u (i,j))

/-- One summand of an arbitrary backward matrix entry. Each tensor may
have its own shape and its scale uses its whole maximum. Groups may be
zero-padded to a power of two. The two coordinates can occupy different
positions in their respective tensors. Apply linearity over the contraction.
This covers the tensor-wide scaling used by both Capri modes. -/
theorem repaired_entry_product_mean {a b : ℕ}
    (x : Fin (2^a) → Fin 16 → ℝ) (y : Fin (2^b) → Fin 16 → ℝ)
    (i : Fin (2^a)) (j : Fin 16) (p : Fin (2^b)) (q : Fin 16) :
    (∫ u in srCoinCube a, ∫ v in srCoinCube b,
      repairedOperand x u i j * repairedOperand y v p q) = x i j * y p q := by
  simp only [repairedOperand, integral_const_mul, integral_mul_const, integral_qSRCeilScale]

/-- Capri NVFP4 (WIP), identity mode: independent stochastic rounding with
covering scales preserves the backward dot in expectation without rotating
either operand. This is the no-RHT alternative to Table 1 of §4.1. -/
theorem repaired_dot_mean_identity (x y : Tile) :
    (∫ u in srCoinCube 3, ∫ v in srCoinCube 3,
      ∑ i, ∑ j, repairedOperand x u i j * repairedOperand y v i j) =
      ∑ i, ∑ j, x i j * y i j := by
  have hi (z : Tile) (i j) : Integrable (fun u => repairedOperand z u i j)
      (volume.restrict (srCoinCube 3)) := integrable_qSRScaledAt_cube _ _ _ i j
  have hm (z : Tile) (i j) : (∫ u in srCoinCube 3, repairedOperand z u i j) = z i j :=
    integral_qSRCeilScale z i j
  have inner u : (∫ v in srCoinCube 3,
      ∑ i, ∑ j, repairedOperand x u i j * repairedOperand y v i j) =
      ∑ i, ∑ j, repairedOperand x u i j * y i j := by
    rw [integral_finsetSum _ (fun i _ => integrable_finsetSum _ (fun j _ => (hi _ i j).const_mul _))]
    apply Finset.sum_congr rfl
    intro i _
    rw [integral_finsetSum _ (fun j _ => (hi _ i j).const_mul _)]
    simp only [integral_const_mul, hm]
  simp_rw [inner]
  rw [integral_finsetSum _ (fun i _ => integrable_finsetSum _ (fun j _ => (hi _ i j).mul_const _))]
  simp_rw [integral_finsetSum _ (fun j _ => (hi _ _ j).mul_const _)]
  simp only [integral_mul_const, hm]

/-- Capri NVFP4 (WIP), shared RHT mode: the repaired backward product has the exact inner product
of the two supplied operands as its conditional mean, for all tensors and
every fixed shared RHT. The two cubes are independent, including conditional
on the current operands. No input-distribution or nonclipping hypothesis is
needed. This is a local GEMM guarantee for exact scale arithmetic. -/
theorem repaired_dot_mean (x y : Tile) (ε : Fin (2^3) → Fin 16 → Bool) :
    (∫ u in srCoinCube 3, ∫ v in srCoinCube 3,
      ∑ i, ∑ j, repairedOperand (rht 3 ε x) u i j * repairedOperand (rht 3 ε y) v i j) =
      ∑ i, ∑ j, x i j * y i j := by
  rw [repaired_dot_mean_identity]
  exact sum_rht_mul_rht _ _ _

end Transformer.MosaicNVFP4
