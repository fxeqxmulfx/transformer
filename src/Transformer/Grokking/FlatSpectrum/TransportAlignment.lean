module

public import Transformer.Grokking.FlatSpectrum.WeightedMinimum
public import Transformer.Grokking.FlatSpectrum.ContractionDual

/-!
# Signed stability of the rank-one transport bound

Source: `review/flat_spectrum.md`, *Weighted rank-one references on the two division splits*,
using Theorem G, item 1. The weighted pairing with the normalized
entries bounds the nuclear norm of an arbitrary completion. Its signed
error on perturbed observations gives a completion bound.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Matrix Finset

variable {m n : Type*} [Fintype m] [Fintype n]

/-- The transport-weighted real alignment of entries with a rank-one reference. -/
noncomputable def transportAlignment (a : m → ℂ) (b : n → ℂ) (T : m → n → ℝ)
    (X : Matrix m n ℂ) : ℝ :=
  ∑ i, ∑ j, T i j * ((a i)⁻¹ * X i j * (b j)⁻¹).re

private theorem scaled_sq_norm_le (a z : ℂ) : ‖a‖ ^ 2 * ‖a⁻¹ * z‖ ^ 2 ≤ ‖z‖ ^ 2 := by
  by_cases h : a = 0
  · simp [h]
  · rw [norm_mul, norm_inv, mul_pow, inv_pow, ← mul_assoc,
      mul_inv_cancel₀ (pow_ne_zero 2 (norm_ne_zero_iff.mpr h)), one_mul]

/-- Any table has nuclear norm at least its signed transport alignment. -/
theorem transportAlignment_le_nuclearNorm [DecidableEq n]
    {a : m → ℂ} {b : n → ℂ} {Ω : Set (m × n)} {T : m → n → ℝ}
    (hT : IsTransportPlan Ω (fun i => ‖a i‖ ^ 2) (fun j => ‖b j‖ ^ 2) T)
    (X : Matrix m n ℂ) : transportAlignment a b T X ≤ nuclearNorm X := by
  obtain ⟨r, U, V, hUV, hcost⟩ := (nuclearNorm_isLeast X).1
  have h := sum_sum_mul_norm_sq_sub T
    (of fun i k => (a i)⁻¹ * U i k) (of fun j k => (star (b j))⁻¹ * V j k)
  simp only [of_apply, rowDiv_mul_apply, hT.2.2.1, hT.2.2.2, ← hUV] at h
  have hpos : 0 ≤ ∑ i, ∑ j, T i j * ∑ k, ‖(a i)⁻¹ * U i k - (star (b j))⁻¹ * V j k‖ ^ 2 :=
    sum_nonneg fun i _ => sum_nonneg fun j _ =>
      mul_nonneg (hT.1 i j) (sum_nonneg fun _ _ => sq_nonneg _)
  have hu : (∑ i, ‖a i‖ ^ 2 * ∑ k, ‖(a i)⁻¹ * U i k‖ ^ 2) ≤ frobeniusSq U := by
    apply sum_le_sum
    intro i _
    rw [mul_sum]
    exact sum_le_sum fun k _ => scaled_sq_norm_le (a i) (U i k)
  have hv : (∑ j, ‖b j‖ ^ 2 * ∑ k, ‖(star (b j))⁻¹ * V j k‖ ^ 2) ≤ frobeniusSq V := by
    apply sum_le_sum
    intro j _
    rw [mul_sum]
    exact sum_le_sum fun k _ => by simpa only [norm_star] using scaled_sq_norm_le (star (b j)) (V j k)
  unfold transportAlignment
  linarith only [h, hpos, hu, hv, hcost]

/-- The rank-one reference saturates its transport alignment. -/
theorem transportAlignment_vecMulVec [DecidableEq n]
    {a : m → ℂ} {b : n → ℂ} {Ω : Set (m × n)} {T : m → n → ℝ}
    (hT : IsTransportPlan Ω (fun i => ‖a i‖ ^ 2) (fun j => ‖b j‖ ^ 2) T) :
    transportAlignment a b T (vecMulVec a b) = nuclearNorm (vecMulVec a b) := by
  rw [nuclearNorm_vecMulVec_of_transport hT]
  unfold transportAlignment
  have he (i : m) (j : n) : T i j * ((a i)⁻¹ * vecMulVec a b i j * (b j)⁻¹).re = T i j := by
    by_cases ha : a i = 0
    · rw [hT.eq_zero_of_row (by simp [ha]) j, zero_mul]
    by_cases hb : b j = 0
    · rw [hT.eq_zero_of_col (by simp [hb]) i, zero_mul]
    have hnorm : (a i)⁻¹ * vecMulVec a b i j * (b j)⁻¹ = 1 := by
      rw [vecMulVec_apply]
      field_simp
    rw [hnorm, Complex.one_re, mul_one]
  simp only [he, hT.2.2.1]

/-- A transport plan bounds the excess over any completion by the
nuclear residual and its signed error on the observed entries. -/
theorem nuclearGap_le_of_transportAlignment [DecidableEq n]
    {a : m → ℂ} {b : n → ℂ} {Ω : Set (m × n)} {T : m → n → ℝ}
    (hT : IsTransportPlan Ω (fun i => ‖a i‖ ^ 2) (fun j => ‖b j‖ ^ 2) T)
    (X Y : Matrix m n ℂ) (hY : ∀ cell ∈ Ω, Y cell.1 cell.2 = X cell.1 cell.2) :
    nuclearNorm X ≤ nuclearNorm Y + (nuclearNorm (X - vecMulVec a b) +
      (nuclearNorm (vecMulVec a b) - transportAlignment a b T X)) := by
  have he : transportAlignment a b T X = transportAlignment a b T Y := by
    unfold transportAlignment
    apply sum_congr rfl
    intro i _
    apply sum_congr rfl
    intro j _
    by_cases hij : (i, j) ∈ Ω
    · have hc := hY (i, j) hij
      rw [hc]
    · rw [hT.2.1 i j hij, zero_mul, zero_mul]
  have hloY := transportAlignment_le_nuclearNorm hT Y
  have hhi := nuclearNorm_add_le (vecMulVec a b) (X - vecMulVec a b)
  rw [add_sub_cancel] at hhi
  linarith only [he, hloY, hhi]

example :=
  transportAlignment_le_nuclearNorm
    (isTransportPlan_perm (ι := Fin 2) (Ω := Set.univ) (σ := 1) (fun _ => Set.mem_univ _) (w := fun _ => ‖(1 : ℂ)‖ ^ 2)
      fun _ => sq_nonneg _)
    (1 : Matrix (Fin 2) (Fin 2) ℂ)

end Transformer.Grokking.FlatSpectrum
