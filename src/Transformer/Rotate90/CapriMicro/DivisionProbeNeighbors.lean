module

public import Transformer.Rotate90.CapriMicro.DivisionProbeSpacing

/-!
# The adjacent codes for the fixed division character

Source: `review/flat_spectrum.md`, *Adjacent phase competitors*.
Multiplication by 5 or its inverse gives the two adjacent phases.
Every other nonzero wrong answer is at least two steps away around
the 96-cycle, so its phase is behind the midpoint cut.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- The two step multipliers are 5 and its inverse 39 modulo 97. -/
def divisionPhaseMultiplier (forward : Bool) : ZMod 97 := if forward then 5 else 39

private theorem phaseMultiplier_backward : divisionPhaseMultiplier false = (5 : ZMod 97)⁻¹ := by
  rw [← one_div, eq_div_iff (by decide : (5 : ZMod 97) ≠ 0)]
  decide

/-- Move by one phase step in either direction. -/
def divisionPhaseNeighbor (q : Token) (forward : Bool) : Token :=
  (q.val : ZMod 97) * divisionPhaseMultiplier forward

private theorem neighbor_cast (q : Token) (forward : Bool) :
    ((divisionPhaseNeighbor q forward).val : ZMod 97) = (q.val : ZMod 97) * divisionPhaseMultiplier forward := by
  unfold divisionPhaseNeighbor
  exact ZMod.natCast_zmod_val ((q.val : ZMod 97) * divisionPhaseMultiplier forward)

/-- Both adjacent labels remain nonzero and differ from the specified label. -/
theorem divisionPhaseNeighbor_ne {q : Token} (hq : q ≠ 0) (forward : Bool) :
    divisionPhaseNeighbor q forward ≠ 0 ∧ divisionPhaseNeighbor q forward ≠ q := by
  have ha : (q.val : ZMod 97) ≠ 0 := fun h => hq (divisionProbeTokenCast_injective h)
  have hstep₀ : divisionPhaseMultiplier forward ≠ 0 := by cases forward <;> decide
  have hstep₁ : divisionPhaseMultiplier forward ≠ 1 := by cases forward <;> decide
  constructor
  · intro h
    have he : (q.val : ZMod 97) * divisionPhaseMultiplier forward = 0 := by
      rw [← neighbor_cast, h]
      rfl
    exact mul_ne_zero ha hstep₀ he
  · intro h
    have he : (q.val : ZMod 97) * divisionPhaseMultiplier forward = (q.val : ZMod 97) * 1 := by
      rw [← neighbor_cast, h, mul_one]
    exact hstep₁ (mul_left_cancel₀ ha he)

/-- The magnitude of the neighboring phase's imaginary part after rotation. -/
noncomputable def divisionPhaseSine : ℝ := Real.sin (2 * Real.pi / 96)

theorem divisionPhaseSine_pos : 0 < divisionPhaseSine :=
  Real.sin_pos_of_pos_of_lt_pi (by positivity) (by linarith [Real.pi_pos])

theorem divisionPhaseCap_sq_add_sine_sq : divisionPhaseCap ^ 2 + divisionPhaseSine ^ 2 = 1 := by
  rw [add_comm]
  exact Real.sin_sq_add_cos_sq _

/-- The two neighbors rotate the code by the positive or negative phase step. -/
theorem divisionProbeCode_neighbor_phase (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (q : Token) (forward : Bool) :
    (divisionProbeCode χ (divisionPhaseNeighbor q forward)).1 =
      (divisionProbeCode χ q).1 *
        (⟨divisionPhaseCap, if forward then divisionPhaseSine else -divisionPhaseSine⟩ : ℂ) := by
  change χ ((divisionPhaseNeighbor q forward).val : ZMod 97) = _
  rw [neighbor_cast, map_mul]
  congr 1
  cases forward
  · change χ (divisionPhaseMultiplier false) = (⟨divisionPhaseCap, -divisionPhaseSine⟩ : ℂ)
    have hχ₅ : χ 5 ≠ 0 := by rw [hfive]; exact Complex.exp_ne_zero _
    have hχinv : χ (divisionPhaseMultiplier false) = (χ 5)⁻¹ := by
      rw [← one_div, eq_div_iff hχ₅, ← map_mul]
      rw [show divisionPhaseMultiplier false * (5 : ZMod 97) = 1 by decide, map_one]
    rw [hχinv, hfive, ← Complex.exp_neg]
    have he : -((2 * Real.pi / 96 : ℝ) * Complex.I) =
        ((-(2 * Real.pi / 96) : ℝ) : ℂ) * Complex.I := by rw [Complex.ofReal_neg, neg_mul]
    rw [he]
    apply Complex.ext
    · rw [Complex.exp_ofReal_mul_I_re, Real.cos_neg]
      rfl
    · rw [Complex.exp_ofReal_mul_I_im, Real.sin_neg]
      rfl
  · change χ 5 = (⟨divisionPhaseCap, divisionPhaseSine⟩ : ℂ)
    rw [hfive]
    apply Complex.ext
    · rw [Complex.exp_ofReal_mul_I_re]
      rfl
    · rw [Complex.exp_ofReal_mul_I_im]
      rfl

/-- Every nonzero wrong token other than the two neighbors has
rotated real part at most twice the neighboring alignment minus one. -/
theorem divisionProbeCode_alignment_le_remote (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (correct q : Token) (hc : correct ≠ 0) (hq : q ≠ 0) (hne : q ≠ correct)
    (hn : ∀ forward, q ≠ divisionPhaseNeighbor correct forward) :
    (star (divisionProbeCode χ correct).1 * (divisionProbeCode χ q).1).re ≤ 2 * divisionPhaseCap - 1 := by
  let a : ZMod 97 := correct.val
  let b : ZMod 97 := q.val
  have ha : a ≠ 0 := fun h => hc (divisionProbeTokenCast_injective h)
  have hb : b ≠ 0 := fun h => hq (divisionProbeTokenCast_injective h)
  have hx₁ : b / a ≠ 1 := fun h => hne (divisionProbeTokenCast_injective
    (by simpa only [one_mul] using (div_eq_iff ha).mp h))
  have hxstep (forward : Bool) : b / a ≠ divisionPhaseMultiplier forward := by
    intro h
    apply hn forward
    apply divisionProbeTokenCast_injective
    change b = ((divisionPhaseNeighbor correct forward).val : ZMod 97)
    rw [neighbor_cast]
    exact ((div_eq_iff ha).mp h).trans (mul_comm _ _)
  obtain ⟨k, hk⟩ := division_nonzero_eq_five_pow (div_ne_zero hb ha)
  have hklo : 2 ≤ k.val := by
    by_contra! h
    have hc : k.val = 0 ∨ k.val = 1 := by omega
    rcases hc with h₀ | h₁
    · rw [h₀, pow_zero] at hk
      exact hx₁ hk.symm
    · rw [h₁, pow_one] at hk
      exact hxstep true hk.symm
  have hkhi : k.val + 2 ≤ 96 := by
    by_contra! h
    have hk' : k.val = 95 := by omega
    have hpow : (5 : ZMod 97) ^ 95 = divisionPhaseMultiplier false := by
      rw [phaseMultiplier_backward, ← one_div, eq_div_iff (by decide : (5 : ZMod 97) ≠ 0),
        ← pow_succ]
      decide
    rw [hk', hpow] at hk
    exact hxstep false hk.symm
  have hcap := divisionCharacter_re_le_of_exponent χ hfive hk hklo hkhi
  rw [divisionProbeCode_rotate_eq χ correct q hc]
  have hpos : 0 ≤ divisionPhaseCap := by
    have h := Real.cos_le_cos_of_nonneg_of_le_pi (x := 2 * Real.pi / 96) (y := Real.pi / 2)
      (by positivity) (by linarith [Real.pi_pos]) (by linarith [Real.pi_pos])
    simpa only [Real.cos_pi_div_two, divisionPhaseCap] using h
  change (χ (b / a)).re ≤ _
  simp only [Nat.cast_ofNat, Real.cos_two_mul] at hcap
  change (χ (b / a)).re ≤ 2 * divisionPhaseCap ^ 2 - 1 at hcap
  nlinarith only [hcap, mul_le_mul_of_nonneg_right divisionPhaseCap_lt_one.le hpos]

example : divisionPhaseNeighbor 1 true = (5 : Token) := by decide
example := divisionPhaseNeighbor_ne (q := 1) (by decide) false

end Transformer.Rotate90.CapriMicro
