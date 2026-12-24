module

public import Transformer.Landscape.SaddleAvoidance.Cone
public import Transformer.Landscape.SaddleAvoidance.Spectral

/-!
# A splitting with a gap that does not depend on the point

Source: arXiv:1710.07406 (Lee, Panageas, Piliouras, Simchowitz, Jordan, Recht, *First-order
methods almost always avoid strict saddle points*), §4, whose stable manifold theorem is replaced
here, as in `Landscape.SaddleAvoidance.Cone`, by a cone estimate. The expanding splitting of
`Landscape.SaddleAvoidance.exists_expandingSplitting` separates the eigenvalues of modulus above
one from the others, and its gap depends on the map. The errors of an update of AdamW
are proportional to the rate, so the gap must be at least a fixed multiple of the rate, for all
saddle points together.

Let `M` be symmetric on a space of dimension `d` with `⟨M u, u⟩ > height |u|²` for some `u`. Of the
`d + 1` intervals `(height j/(d + 1), height (j + 1)/(d + 1)]` one holds no eigenvalue
(`exists_eigenvalue_gap`). Splitting the eigenvectors at that interval separates `1 + rate M` by the
factor `1 + rate · height / (d + 1)`, up to a common scale (`exists_gap_splitting`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Finset Transformer.Landscape.SaddleAvoidance

local notation "⟪" x ", " y "⟫" => inner ℝ x y

/-- **An interval without eigenvalues**: of `count + 1` consecutive intervals of the length
`height / (count + 1)` above `0`, one holds none of `count` given numbers. -/
theorem exists_eigenvalue_gap {count : ℕ} (value : Fin count → ℝ) {height : ℝ}
    (positive : 0 < height) :
    ∃ floor : ℝ, 0 ≤ floor ∧ floor + height / (count + 1) ≤ height ∧
      ∀ index, value index ≤ floor ∨ floor + height / (count + 1) < value index := by
  by_contra! crowded
  have width_pos : 0 < height / (count + 1 : ℝ) := by positivity
  have total : height / (count + 1 : ℝ) * (count + 1) = height := by field_simp
  have inside (interval : Fin (count + 1)) : ∃ index,
      height / (count + 1) * interval < value index ∧
        value index ≤ height / (count + 1) * interval + height / (count + 1) := by
    refine crowded (height / (count + 1) * interval) (by positivity) ?_
    have : (interval : ℝ) + 1 ≤ count + 1 := by exact_mod_cast interval.isLt
    nlinarith
  choose holder lower upper using inside
  have injective : Function.Injective holder := fun first second same => by
    have lower1 := lower first
    have upper1 := upper first
    have lower2 := lower second
    have upper2 := upper second
    rw [same] at lower1 upper1
    have order1 : (first : ℝ) < second + 1 := by
      by_contra! order
      nlinarith
    have order2 : (second : ℝ) < first + 1 := by
      by_contra! order
      nlinarith
    refine Fin.ext ?_
    have : (first : ℕ) < second + 1 := by exact_mod_cast order1
    have : (second : ℕ) < first + 1 := by exact_mod_cast order2
    omega
  have := Fintype.card_le_of_injective holder injective
  simp at this

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]

/-- **A splitting with a gap proportional to the rate** (arXiv:1710.07406, §4): if `M` is symmetric
and `⟨M u, u⟩ > height |u|²` for some `u`, then for every rate with `rate |M v| ≤ |v|` the map
`1 + rate M`, divided by `1 + rate · floor`, has an expanding splitting with the constant
`(1 + rate (floor + height / (d + 1))) / (1 + rate · floor)`. The splitting map and `floor` do not
depend on the rate. -/
theorem exists_gap_splitting {M : E →ₗ[ℝ] E} (symmetric : M.IsSymmetric) {height : ℝ}
    (positive : 0 < height) {u : E} (rises : height * ‖u‖ ^ 2 < ⟪M u, u⟫) :
    ∃ (P : E →ₗ[ℝ] E) (e : E) (floor : ℝ), 0 ≤ floor ∧ P e = e ∧ e ≠ 0 ∧
      ∀ rate, 0 < rate → (∀ v, rate * ‖M v‖ ≤ ‖v‖) →
        IsExpandingSplitting ((1 + rate * floor)⁻¹ • (LinearMap.id + rate • M)) P
          ((1 + rate * (floor + height / (Module.finrank ℝ E + 1))) / (1 + rate * floor)) := by
  set b := symmetric.eigenvectorBasis rfl with hb
  set lam := symmetric.eigenvalues rfl with hlam
  obtain ⟨floor, floor_nonneg, ceiling_le, gap⟩ := exists_eigenvalue_gap lam positive
  have coordinate (w : E) (i) : ⟪b i, M w⟫ = lam i * ⟪b i, w⟫ := by
    rw [← symmetric (b i) w, hb, symmetric.apply_eigenvectorBasis, real_inner_smul_left]
    simp [hlam]
  have parseval := norm_sq_eq_sum_inner_sq b
  set U := univ.filter (fun i => floor + height / (Module.finrank ℝ E + 1) < lam i) with hU
  have low {i} (outside : i ∉ U) : lam i ≤ floor :=
    (gap i).resolve_right fun above => outside (mem_filter.2 ⟨mem_univ i, above⟩)
  let P : E →ₗ[ℝ] E :=
    { toFun := fun w => ∑ i ∈ U, ⟪b i, w⟫ • b i
      map_add' := fun w w' => by simp only [inner_add_right, add_smul, sum_add_distrib]
      map_smul' := fun a w => by
        simp only [real_inner_smul_right, mul_smul, smul_sum, RingHom.id_apply] }
  have kept (w j) : ⟪b j, P w⟫ = if j ∈ U then ⟪b j, w⟫ else 0 := by
    simp only [P, LinearMap.coe_mk, AddHom.coe_mk, inner_sum, real_inner_smul_right,
      orthonormal_iff_ite.1 b.orthonormal j, mul_ite, mul_one, mul_zero, sum_ite_eq]
  have dropped (w j) : ⟪b j, w - P w⟫ = if j ∈ U then 0 else ⟪b j, w⟫ := by
    rw [inner_sub_right, kept]
    split_ifs <;> ring
  obtain ⟨j, inU⟩ : ∃ j, j ∈ U := by
    by_contra! none
    have quadratic : ⟪M u, u⟫ = ∑ i, lam i * ⟪b i, u⟫ ^ 2 := by
      rw [← b.sum_inner_mul_inner]
      refine sum_congr rfl fun i _ => ?_
      rw [real_inner_comm, coordinate]
      ring
    have small : ∑ i, lam i * ⟪b i, u⟫ ^ 2 ≤ ∑ i, height * ⟪b i, u⟫ ^ 2 := by
      refine sum_le_sum fun i _ => mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
      have : 0 ≤ height / (Module.finrank ℝ E + 1 : ℝ) := by positivity
      linarith [low (none i)]
    rw [← mul_sum, ← parseval, ← quadratic] at small
    linarith
  refine ⟨P, b j, floor, floor_nonneg, ?_, b.orthonormal.ne_zero j, fun rate rate_pos short => ?_⟩
  · refine eq_of_forall_inner_basis_eq b fun i => ?_
    rw [kept, orthonormal_iff_ite.1 b.orthonormal i j]
    split_ifs with h1 h2 <;> simp_all
  have scale_pos : 0 < 1 + rate * floor := by positivity
  have action (w : E) (i) :
      ⟪b i, ((1 + rate * floor)⁻¹ • (LinearMap.id + rate • M) : E →ₗ[ℝ] E) w⟫ =
        (1 + rate * floor)⁻¹ * (1 + rate * lam i) * ⟪b i, w⟫ := by
    simp only [LinearMap.smul_apply, LinearMap.add_apply, LinearMap.id_coe, id_eq,
      real_inner_smul_right, inner_add_right, coordinate]
    ring
  have least (i) : -1 ≤ rate * lam i := by
    have bounded := short (b i)
    have image : M (b i) = lam i • b i := by
      rw [hb, symmetric.apply_eigenvectorBasis]
      simp [hlam]
    rw [image, norm_smul, b.orthonormal.1 i, mul_one, Real.norm_eq_abs] at bounded
    nlinarith [neg_abs_le (lam i)]
  have square_le {a a' : ℝ} (nonneg : 0 ≤ a') (squares : a ^ 2 ≤ a' ^ 2) : a ≤ a' :=
    abs_le_of_sq_le_sq' squares nonneg |>.2
  refine ⟨fun v => ?_, fun v => ?_, fun v => ?_, fun v => ?_, fun v => ?_⟩
  · refine eq_of_forall_inner_basis_eq b fun i => ?_
    simp only [kept, action]
    split_ifs <;> ring
  · refine square_le (norm_nonneg _) ?_
    rw [parseval (P v), parseval v]
    refine sum_le_sum fun i _ => ?_
    rw [kept]
    split_ifs
    · exact le_rfl
    · simpa using sq_nonneg _
  · refine square_le (norm_nonneg _) ?_
    rw [parseval (v - P v), parseval v]
    refine sum_le_sum fun i _ => ?_
    rw [dropped]
    split_ifs
    · simpa using sq_nonneg _
    · exact le_rfl
  · refine square_le (norm_nonneg _) ?_
    rw [mul_pow, parseval (P v), parseval, mul_sum]
    refine sum_le_sum fun i _ => ?_
    rw [action, kept]
    split_ifs with member
    · rw [mul_pow]
      refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
      have above := (mem_filter.1 member).2
      refine pow_le_pow_left₀ (by positivity) ?_ 2
      rw [div_eq_inv_mul]
      exact mul_le_mul_of_nonneg_left (by nlinarith) (inv_pos.2 scale_pos).le
    · simp
  · refine square_le (norm_nonneg _) ?_
    rw [parseval, parseval (v - P v)]
    refine sum_le_sum fun i _ => ?_
    rw [action, dropped]
    split_ifs with member
    · simp
    · rw [mul_pow]
      refine mul_le_of_le_one_left (sq_nonneg _) (pow_le_one₀ ?_ ?_)
      · exact mul_nonneg (inv_pos.2 scale_pos).le (by linarith [least i])
      · rw [inv_mul_le_iff₀ scale_pos, mul_one]
        nlinarith [low member]

/-- One of the three thirds of `(0, 1]` holds neither `1/2` nor `2`. -/
example := exists_eigenvalue_gap ![(1 / 2 : ℝ), 2] one_pos

/-- Twice the identity of the line rises above the height `1`. -/
example := exists_gap_splitting (E := EuclideanSpace ℝ (Fin 1)) (M := (2 : ℝ) • LinearMap.id)
  (fun first second => by simp [real_inner_smul_left, real_inner_smul_right]) one_pos
  (u := EuclideanSpace.single 0 1) (by simp [real_inner_smul_left])

end Transformer.Grokking.Protocol.AdamConvergence
