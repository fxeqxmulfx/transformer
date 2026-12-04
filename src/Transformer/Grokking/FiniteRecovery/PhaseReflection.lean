module

public import Mathlib.Analysis.Convex.Basic
public import Mathlib.LinearAlgebra.Complex.Module
public import Mathlib.Tactic.Module

/-!
# Comparing translates of a reflection-symmetric phase polygon

Source: `review/flat_spectrum.md`, *The closest phase on zero-answer rows*.
Reflection in the line bisecting two phases preserves their regular
polygon. At a point closer to the second phase, the second translate
can absorb any positive displacement borne by the first.
-/

@[expose] public section

namespace Transformer.Grokking.FiniteRecovery

open Set Complex
open scoped ComplexConjugate

/-- Reflection in the bisector of unit phases `u` and `v`, including
the case where they are antipodal. -/
noncomputable def phaseReflection (u v : ℂ) : ℂ →ₗ[ℝ] ℂ where
  toFun z := (u * v) * conj z
  map_add' z t := by rw [map_add, mul_add]
  map_smul' a z := by
    simp only [Complex.real_smul, map_mul, Complex.conj_ofReal, RingHom.id_apply]
    ring

theorem phaseReflection_apply (u v z : ℂ) : phaseReflection u v z = (u * v) * conj z :=
  rfl

private theorem phaseReflection_left {u v : ℂ} (h : u * conj u = 1) :
    phaseReflection u v u = v := by
  rw [phaseReflection_apply, mul_right_comm, h, one_mul]

private theorem phaseReflection_right {u v : ℂ} (h : v * conj v = 1) :
    phaseReflection u v v = u := by
  rw [phaseReflection_apply, mul_assoc, h, mul_one]

private theorem exists_sub_phaseReflection_eq_smul {u v z : ℂ}
    (hu : u * conj u = 1) (hv : v * conj v = 1) (hneq : v ≠ u)
    (hle : (conj u * z).re ≤ (conj v * z).re) :
    ∃ t : ℝ, 0 ≤ t ∧ z - phaseReflection u v z = t • (v - u) := by
  let d := v - u
  have hd : d ≠ 0 := sub_ne_zero.mpr hneq
  have hnorm : 0 < normSq d := normSq_pos.mpr hd
  let a := (conj d * z).re
  have ha : 0 ≤ a := by
    change 0 ≤ (conj (v - u) * z).re
    rw [map_sub, sub_mul, sub_re]
    exact sub_nonneg.mpr hle
  let t := 2 * a / normSq d
  refine ⟨t, div_nonneg (mul_nonneg (by norm_num) ha) hnorm.le, ?_⟩
  have hflip : (u * v) * conj d = -d := by
    change phaseReflection u v (v - u) = -(v - u)
    rw [map_sub, phaseReflection_right hv, phaseReflection_left hu, neg_sub]
  have hc : conj d ≠ 0 := (map_ne_zero conj).mpr hd
  apply mul_left_cancel₀ hc
  calc
    conj d * (z - phaseReflection u v z) =
        conj d * z + d * conj z := by
      rw [phaseReflection_apply, mul_sub, ← mul_assoc, mul_comm (conj d) (u * v), hflip]
      ring
    _ = (↑(2 * a) : ℂ) := by
      change conj d * z + d * conj z = (↑(2 * (conj d * z).re) : ℂ)
      rw [← Complex.add_conj (conj d * z), map_mul, Complex.conj_conj]
    _ = conj d * (t • d) := by
      rw [Complex.real_smul, mul_left_comm, ← normSq_eq_conj_mul_self, ← ofReal_mul]
      exact congrArg Complex.ofReal (div_mul_cancel₀ (2 * a) hnorm.ne').symm

/-- In a reflection-invariant convex phase polygon, translation toward
the more aligned phase preserves membership. Source: `review/flat_spectrum.md`,
*The closest phase on zero-answer rows*. -/
theorem exists_phase_translate_of_alignment {P : Set ℂ} (hP : Convex ℝ P)
    {u v z : ℂ} (hu : u * conj u = 1) (hv : v * conj v = 1)
    (hreflect : ∀ x ∈ P, phaseReflection u v x ∈ P)
    (hle : (conj u * z).re ≤ (conj v * z).re) {a b : ℝ} (ha : 0 ≤ a)
    (hz : ∃ x ∈ P, z = a • u + b • x) :
    ∃ x ∈ P, z = a • v + b • x := by
  by_cases he : v = u
  · simpa only [he] using hz
  obtain ⟨x, hx, hzx⟩ := hz
  obtain ⟨t, ht, hzref⟩ := exists_sub_phaseReflection_eq_smul hu hv he hle
  let R := phaseReflection u v
  let weight := a / (a + t)
  have hweight : 0 ≤ weight := div_nonneg ha (add_nonneg ha ht)
  have hweight' : weight ≤ 1 := div_le_one_of_le₀ (le_add_of_nonneg_right ht) (add_nonneg ha ht)
  have hmul : weight * (a + t) = a := by
    by_cases hs : a + t = 0
    · have ha' : a = 0 := by linarith
      rw [hs, mul_zero, ha']
    · exact div_mul_cancel₀ _ hs
  have hRx : R z = a • v + b • R x := by
    rw [hzx, map_add, map_smul, map_smul, show R u = v from phaseReflection_left hu]
  have hdiff : (z - a • u) - (R z - a • v) = (a + t) • (v - u) := by
    calc
      _ = (z - R z) + a • (v - u) := by module
      _ = _ := by rw [show z - R z = t • (v - u) from hzref, add_smul, add_comm]
  let y := (1 - weight) • x + weight • R x
  have hy : y ∈ P := hP hx (hreflect x hx) (sub_nonneg.mpr hweight') hweight (sub_add_cancel 1 weight)
  have heq : z - a • v = b • y := by
    calc
      z - a • v = (z - a • u) - a • (v - u) := by module
      _ = (z - a • u) - weight • ((a + t) • (v - u)) := by rw [smul_smul, hmul]
      _ = (1 - weight) • (z - a • u) + weight • (R z - a • v) := by rw [← hdiff]; module
      _ = b • y := by
        rw [show z - a • u = b • x by rw [hzx, add_sub_cancel_left],
          show R z - a • v = b • R x by rw [hRx, add_sub_cancel_left]]
        dsimp only [y]
        module
  exact ⟨y, hy, (sub_eq_iff_eq_add.mp heq).trans (add_comm _ _)⟩

example : ∃ x ∈ Set.univ, (1 : ℂ) = (1 : ℝ) • (1 : ℂ) + (1 : ℝ) • x := by
  exact exists_phase_translate_of_alignment (P := Set.univ) convex_univ
    (u := -1) (v := 1) (z := 1) (by simp) (by simp)
    (fun _ _ => mem_univ _) (by simp) zero_le_one
    ⟨2, mem_univ _, by norm_num⟩

end Transformer.Grokking.FiniteRecovery
