module

public import Transformer.Rotate90.CapriMicro.DivisionProbeDeficit
public import Transformer.Rotate90.CapriMicro.DivisionCharacter

/-!
# The fixed separation between division phases

Source: `review/flat_spectrum.md`, *The convex hull test for the two probes*.
The prescribed character sends the nonzero answers to the 96th roots of
unity. Its phase spacing supplies one cap for every distinct nonzero
pair. The deficit test then requires only two scalar inequalities per row.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- The alignment of adjacent nonzero division codes before subtracting the phase probe. -/
noncomputable def divisionPhaseCap : ℝ := Real.cos (2 * Real.pi / 96)

theorem divisionPhaseCap_lt_one : divisionPhaseCap < 1 := by
  have h := Real.cos_lt_cos_of_nonneg_of_le_pi (x := 0) (y := 2 * Real.pi / 96)
    le_rfl (by linarith [Real.pi_pos]) (by positivity)
  simpa only [Real.cos_zero, divisionPhaseCap] using h

/-- An exponent at least `radius` steps away from both endpoints of
the cycle has real part bounded by the phase at that radius. -/
theorem divisionCharacter_re_le_of_exponent (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    {x : ZMod 97} {k radius : ℕ} (hk : (5 : ZMod 97) ^ k = x)
    (hlo : radius ≤ k) (hhi : k + radius ≤ 96) :
    (χ x).re ≤ Real.cos ((radius : ℝ) * (2 * Real.pi / 96)) := by
  let θ : ℝ := 2 * Real.pi / 96
  let t : ℝ := (k : ℝ) * θ
  have hθ : 0 ≤ θ := by dsimp only [θ]; positivity
  have hlow : (radius : ℝ) * θ ≤ t :=
    mul_le_mul_of_nonneg_right (by exact_mod_cast hlo) hθ
  have hhigh : t ≤ 2 * Real.pi - (radius : ℝ) * θ := by
    have hk' : (k : ℝ) + radius ≤ 96 := by exact_mod_cast hhi
    have h := mul_le_mul_of_nonneg_right hk' hθ
    dsimp only [θ, t] at h ⊢
    nlinarith only [h]
  have hbase : 0 ≤ (radius : ℝ) * θ := mul_nonneg (Nat.cast_nonneg _) hθ
  have hcast : (k : ℂ) * ((2 * Real.pi / 96 : ℝ) * Complex.I) = (t : ℂ) * Complex.I := by
    dsimp only [t, θ]
    push_cast
    ring
  have hre : (χ x).re = Real.cos t := by
    rw [← hk, map_pow, hfive, ← Complex.exp_natCast_mul, hcast, Complex.exp_ofReal_mul_I_re]
  rw [hre]
  change Real.cos t ≤ Real.cos ((radius : ℝ) * θ)
  by_cases ht : t ≤ Real.pi
  · exact Real.cos_le_cos_of_nonneg_of_le_pi hbase ht hlow
  · have hflip := Real.cos_le_cos_of_nonneg_of_le_pi (y := 2 * Real.pi - t) hbase (by linarith)
      (by linarith only [hhigh])
    simpa only [Real.cos_two_pi_sub] using hflip

/-- Token indices identify distinct residues modulo 97. -/
theorem divisionProbeTokenCast_injective : Function.Injective (fun a : Token => (a.val : ZMod 97)) := by
  intro a b h
  have hv := congrArg ZMod.val h
  rw [ZMod.val_natCast_of_lt a.isLt, ZMod.val_natCast_of_lt b.isLt] at hv
  exact Fin.ext hv

/-- A phase measured relative to a nonzero answer is the character of the quotient. -/
theorem divisionProbeCode_rotate_eq (χ : MulChar (ZMod 97) ℂ) (correct q : Token) (hc : correct ≠ 0) :
    star (divisionProbeCode χ correct).1 * (divisionProbeCode χ q).1 =
      χ ((q.val : ZMod 97) / (correct.val : ZMod 97)) := by
  let a : ZMod 97 := correct.val
  let b : ZMod 97 := q.val
  have ha : a ≠ 0 := fun h => hc (divisionProbeTokenCast_injective h)
  have hn : ‖χ a‖ = 1 := DirichletCharacter.unit_norm_eq_one χ (Units.mk0 a ha)
  have hmul : b = a * (b / a) := by rw [mul_comm, div_mul_cancel₀ _ ha]
  change star (χ a) * χ b = χ (b / a)
  conv_lhs => rw [hmul, map_mul, ← mul_assoc, Complex.star_def, Complex.conj_mul', hn]
  norm_num

/-- The prescribed division phase bounds every distinct nonzero alignment by the adjacent pair. -/
theorem divisionProbeCode_alignment_le_phaseCap (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (correct q : Token) (hc : correct ≠ 0) (hq : q ≠ 0) (hne : q ≠ correct) :
    (star (divisionProbeCode χ correct).1 * (divisionProbeCode χ q).1).re ≤ divisionPhaseCap := by
  let a : ZMod 97 := correct.val
  let b : ZMod 97 := q.val
  have ha : a ≠ 0 := fun h => hc (divisionProbeTokenCast_injective h)
  have hb : b ≠ 0 := fun h => hq (divisionProbeTokenCast_injective h)
  have hx₁ : b / a ≠ 1 := by
    intro hh
    exact hne (divisionProbeTokenCast_injective
      (by simpa only [one_mul] using (div_eq_iff ha).mp hh))
  rw [divisionProbeCode_rotate_eq χ correct q hc]
  obtain ⟨k, hk⟩ := division_nonzero_eq_five_pow (div_ne_zero hb ha)
  have hkpos : 1 ≤ k.val := by
    by_contra! h
    have hkz : k.val = 0 := by omega
    rw [hkz, pow_zero] at hk
    exact hx₁ hk.symm
  simpa only [Nat.cast_one, one_mul, divisionPhaseCap] using
    divisionCharacter_re_le_of_exponent χ hfive hk hkpos (by omega)

example (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) :
    (star (divisionProbeCode χ 1).1 * (divisionProbeCode χ 5).1).re = divisionPhaseCap := by
  change (star (χ 1) * χ 5).re = divisionPhaseCap
  rw [map_one, star_one, one_mul, hfive, Complex.exp_ofReal_mul_I_re, divisionPhaseCap]

/-- A rowwise deficit estimate with the prescribed 96th-root spacing
certifies the signed recovery bounds simultaneously on the held-out split. -/
theorem division_affineRecovery_of_phase_deficit (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4)
    (h : ∀ cell ∉ observed,
      let correct := division97Label cell.1 (divisionDenominator cell.2)
      let x := divisionProbePair χ w cell
      if correct = 0 then x.2 < 1 / 2
      else
        let D := x.2 - (star (divisionProbeCode χ correct).1 * x.1).re
        D < (1 - divisionPhaseCap) * x.2 / 2 ∧
          D < (1 - divisionPhaseCap) * (2 * x.2 - 1)) :
    HasDivisionAffineRecovery χ observed w := by
  rw [division_affineRecovery_iff_avoids_comparisonHulls]
  intro cell hc
  dsimp only
  intro wrong hw
  let correct := division97Label cell.1 (divisionDenominator cell.2)
  let x := divisionProbePair χ w cell
  have hr := h cell hc
  dsimp only at hr
  change (if correct = 0 then x.2 < 1 / 2 else
    let D := x.2 - (star (divisionProbeCode χ correct).1 * x.1).re
    D < (1 - divisionPhaseCap) * x.2 / 2 ∧ D < (1 - divisionPhaseCap) * (2 * x.2 - 1)) at hr
  change wrong ≠ correct at hw
  change x ∉ Grokking.FiniteRecovery.comparisonHull (divisionProbeCode χ) correct wrong
  by_cases hzero : correct = 0
  · rw [hzero] at hw ⊢
    exact division_zero_avoids_comparisonHull χ wrong hw x (by simpa only [ite_eq_left hzero] using hr)
  · refine division_nonzero_avoids_comparisonHull χ correct wrong hzero hw divisionPhaseCap_lt_one
      (fun q hq hne => divisionProbeCode_alignment_le_phaseCap χ hfive correct q hzero hq hne) x ?_
    simpa only [ite_eq_right hzero] using hr

example (w : Weights 8 16 4) :
    ∃ χ : MulChar (ZMod 97) ℂ, HasDivisionAffineRecovery χ Finset.univ w := by
  obtain ⟨χ, _, hχ⟩ := exists_divisionCharacter
  refine ⟨χ, division_affineRecovery_of_phase_deficit χ hχ Finset.univ w ?_⟩
  intro cell hc
  simp only [Finset.mem_univ, not_true_eq_false] at hc

end Transformer.Rotate90.CapriMicro
