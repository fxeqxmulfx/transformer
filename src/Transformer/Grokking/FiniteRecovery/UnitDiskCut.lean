module

public import Mathlib.Analysis.Convex.Basic
public import Mathlib.Analysis.Complex.Basic
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Ring

/-!
# A chord that contains the midpoint of a distant unit-disk point

Source: `review/flat_spectrum.md`, *Adjacent phase competitors*.
The segment from the correct phase to a remote phase crosses the
line through both adjacent phases before its midpoint. The disk
bounds the crossing point by the chord between those phases.
-/

@[expose] public section

namespace Transformer.Grokking.FiniteRecovery

/-- A unit disk point on the far side of the reflected chord has its
midpoint with the distinguished unit vector in the convex set containing
the chord and the point. The rotation is determined by the unit vector. -/
theorem unitDisk_midpoint_mem_cut (C : Set ℂ) (hC : Convex ℝ C)
    {u v : ℂ} (hu : ‖u‖ = 1) (hv : ‖v‖ ≤ 1)
    {c s : ℝ} (hc : c < 1) (hs : 0 < s) (hcs : c ^ 2 + s ^ 2 = 1)
    (hremote : (star u * v).re ≤ 2 * c - 1)
    (hplus : u * (⟨c, s⟩ : ℂ) ∈ C) (hminus : u * (⟨c, -s⟩ : ℂ) ∈ C)
    (hvin : v ∈ C) :
    (1 / 2 : ℝ) • (u + v) ∈ C := by
  let r := (star u * v).re
  have hr : r < 1 := by dsimp only [r]; linarith
  let δ := (1 - c) / (1 - r)
  have hδ : 0 < δ := div_pos (sub_pos.mpr hc) (sub_pos.mpr hr)
  have hδhalf : δ ≤ 1 / 2 := by
    apply (div_le_iff₀ (sub_pos.mpr hr)).2
    dsimp only [r]
    linarith
  have hδ₁ : 0 ≤ 1 - δ := by linarith
  let z := (1 - δ) • u + δ • v
  have hznorm : ‖z‖ ≤ 1 := by
    calc
      _ ≤ ‖(1 - δ) • u‖ + ‖δ • v‖ := norm_add_le _ _
      _ = (1 - δ) + δ * ‖v‖ := by
        rw [norm_smul, norm_smul, Real.norm_of_nonneg hδ₁, Real.norm_of_nonneg hδ.le, hu, mul_one]
      _ ≤ 1 := by linarith only [mul_le_mul_of_nonneg_left hv hδ.le]
  have hunit : star u * u = 1 := by
    rw [Complex.star_def, Complex.conj_mul', hu]
    norm_num
  have hrotation : star u * z = (1 - δ) • (1 : ℂ) + δ • (star u * v) := by
    calc
      _ = (1 - δ) • (star u * u) + δ • (star u * v) := by
        simp only [z, Complex.real_smul]
        ring
      _ = _ := by rw [hunit]
  have hreal : (star u * z).re = c := by
    rw [hrotation]
    simp only [Complex.add_re, Complex.real_smul, Complex.re_ofReal_mul, mul_one]
    have he : δ * (1 - r) = 1 - c := div_mul_cancel₀ _ (sub_pos.mpr hr).ne'
    change 1 - δ + δ * r = c
    linarith only [he]
  have hrotNorm : ‖star u * z‖ ≤ 1 := by simpa only [norm_mul, norm_star, hu, one_mul] using hznorm
  have him : |(star u * z).im| ≤ s := by
    have hsq := pow_le_pow_left₀ (norm_nonneg (star u * z)) hrotNorm 2
    rw [Complex.sq_norm, Complex.normSq_apply, hreal, one_pow] at hsq
    exact abs_le_of_sq_le_sq (by nlinarith only [hsq, hcs]) hs.le
  let β := (s + (star u * z).im) / (2 * s)
  obtain ⟨himlo, himhi⟩ := abs_le.mp him
  have hβ₀ : 0 ≤ β := div_nonneg (by linarith) (by positivity)
  have hβ₁ : β ≤ 1 := (div_le_iff₀ (by positivity : 0 < 2 * s)).2 (by linarith)
  have hβim : β * (2 * s) = s + (star u * z).im :=
    div_mul_cancel₀ _ (by positivity : 0 < 2 * s).ne'
  have hchord : star u * z = β • (⟨c, s⟩ : ℂ) + (1 - β) • (⟨c, -s⟩ : ℂ) := by
    apply Complex.ext
    · simp only [hreal, Complex.add_re, Complex.real_smul, Complex.re_ofReal_mul]
      ring
    · simp only [Complex.add_im, Complex.real_smul, Complex.im_ofReal_mul]
      linarith only [hβim]
  have hchord' : z = β • (u * (⟨c, s⟩ : ℂ)) + (1 - β) • (u * (⟨c, -s⟩ : ℂ)) := by
    calc
      _ = u * (star u * z) := by rw [← mul_assoc, mul_comm u (star u), hunit, one_mul]
      _ = _ := by rw [hchord]; simp only [Complex.real_smul]; ring
  have hzin : z ∈ C := by
    rw [hchord']
    exact hC hplus hminus hβ₀ (sub_nonneg.mpr hβ₁) (by ring)
  let weight := 1 / (2 * (1 - δ))
  have hweightden : 0 < 2 * (1 - δ) := by linarith
  have hweight₀ : 0 ≤ weight := div_nonneg zero_le_one hweightden.le
  have hweight₁ : weight ≤ 1 := (div_le_iff₀ hweightden).2 (by linarith)
  have hweight : weight * (1 - δ) = 1 / 2 := by
    have h := div_mul_cancel₀ (1 : ℝ) hweightden.ne'
    change weight * (2 * (1 - δ)) = 1 at h
    linarith only [h]
  have hweightv : weight * δ + (1 - weight) = 1 / 2 := by linarith only [hweight]
  have he : weight • z + (1 - weight) • v = (1 / 2 : ℝ) • (u + v) := by
    rw [show z = (1 - δ) • u + δ • v from rfl, smul_add, smul_smul, smul_smul,
      add_assoc, ← add_smul, hweight, hweightv, smul_add]
  rw [← he]
  exact hC hzin hvin hweight₀ (sub_nonneg.mpr hweight₁) (by ring)

example :
    (1 / 2 : ℝ) • ((1 : ℂ) + -1) ∈ (Set.univ : Set ℂ) :=
  unitDisk_midpoint_mem_cut Set.univ (convex_univ) (by norm_num) (by norm_num)
    (c := 0) (s := 1) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (Set.mem_univ _) (Set.mem_univ _) (Set.mem_univ _)

end Transformer.Grokking.FiniteRecovery
