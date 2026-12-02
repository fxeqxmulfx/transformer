module

public import Transformer.Rotate90.CapriNano.Radius

/-!
# The seeded normal entries on the grid

A pair of entries uses two words of the weight stream: one for the radius and
one for the angle, a multiple of `π / 2 ^ 23`.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Transformer.Rotate90.Reference

noncomputable section

/-- The seed of the weight stream. -/
def stream : ℕ := weightSeed 421

/-- The upper 24 bits of word `i` of the stream that starts at `st`. -/
def wordK (st i : ℕ) (k : ℕ → Bool) : Bool :=
  forceL (Nat.mod (Nat.add st (Nat.mul (Nat.succ i) 0x9E3779B97F4A7C15)) 18446744073709551616) fun z =>
  mixK z fun w => force (Nat.shiftRight w 40) k

private theorem wordK_spec {st i : ℕ} {k : ℕ → Bool} (h : wordK st i k = true) : k (streamWord st i >>> 40) = true := by
  unfold wordK at h
  rw [forceL_eq] at h
  have h := mixK_spec h
  rw [force_eq] at h
  exact h

/-- The rotation by `k π / 2 ^ 23`. -/
def angleK (p : ℕ) (us : List (List ℕ)) (k : ℕ) (c : List ℕ → Bool) : Bool :=
  force (Nat.pow 2 (Nat.add p 10)) fun G => force (Nat.pow 2 p) fun one =>
  Bool.rec (motive := fun _ => Bool) (force (Nat.add G one) fun a => rotateK p k us 23 (List.cons a (List.cons G [])) c)
    (force (Nat.sub G one) fun a => rotateK p k us 23 (List.cons a (List.cons G [])) c) (Nat.ble 8388608 k)

theorem dec_unit (p : ℕ) : dec p (p + 10) (2 ^ (p + 10) + 2 ^ p) = 1 := by
  unfold dec
  rw [Nat.cast_add, Nat.cast_pow, Nat.cast_pow, Nat.cast_ofNat, add_sub_cancel_left, div_self (by positivity)]

private theorem dec_unit_neg (p : ℕ) : dec p (p + 10) (2 ^ (p + 10) - 2 ^ p) = -1 := by
  have h : 2 ^ p ≤ 2 ^ (p + 10) := Nat.pow_le_pow_right (by norm_num) (by omega)
  unfold dec
  rw [Nat.cast_sub h, Nat.cast_pow, Nat.cast_pow, Nat.cast_ofNat, sub_sub_cancel_left, neg_div, div_self (by positivity)]

private theorem rot_base {p a : ℕ} (ha : a < 2 ^ (p + 11)) {θ : ℝ} (hc : Real.cos θ = dec p (p + 10) a) (hs : Real.sin θ = 0) :
    RotNear p 0 0 [a, 2 ^ (p + 10)] θ := by
  refine ⟨rfl, ((Digits.nil _).cons (Nat.pow_lt_pow_right (by norm_num) (by omega))).cons ha, ?_, ?_⟩
  · change |Real.cos θ - dec p (p + 10) a| ≤ _
    rw [hc, sub_self, abs_zero, Nat.cast_zero, zero_mul]
  · change |Real.sin θ - dec p (p + 10) (2 ^ (p + 10))| ≤ _
    rw [hs, dec_bias, sub_self, abs_zero, Nat.cast_zero, zero_mul]

private theorem angleK_spec {p k D : ℕ} {us : List (List ℕ)} (hD : 4 * D + 1 ≤ 2 ^ 19) (hp : 64 ≤ p) (hus : UnitsNear p D 0 us)
    (hl : us.length = 23) (hk : k < 2 ^ 24) {c : List ℕ → Bool} (h : angleK p us k c = true) :
    ∃ v, RotNear p (2 ^ 42) (2 ^ 42) v (2 * Real.pi * ((k : ℝ) / 2 ^ 24)) ∧ c v = true := by
  simp only [angleK, force_eq] at h
  have hone : 2 ^ p ≤ 2 ^ (p + 10) := Nat.pow_le_pow_right (by norm_num) (by omega)
  have hlt : 2 ^ (p + 10) + 2 ^ p < 2 ^ (p + 11) := by
    have : 2 ^ p < 2 ^ (p + 10) := Nat.pow_lt_pow_right (by norm_num) (by omega)
    rw [show p + 11 = p + 10 + 1 by ring, pow_succ 2 (p + 10)]
    omega
  have hE : 2 ^ 23 * (0 + 2 ^ 19) ≤ 2 ^ 60 := by norm_num
  have e42 : 2 ^ 23 * (0 + 2 ^ 19) = 2 ^ 42 := by norm_num
  by_cases hb : 2 ^ 23 ≤ k
  · rw [show Nat.ble 8388608 k = true from Nat.ble_eq_true_of_le hb] at h
    have hr : RotNear p 0 0 [2 ^ (p + 10) - 2 ^ p, 2 ^ (p + 10)] Real.pi :=
      rot_base ((Nat.sub_le _ _).trans_lt (Nat.pow_lt_pow_right (by norm_num) (by omega))) (by rw [Real.cos_pi, dec_unit_neg]) Real.sin_pi
    obtain ⟨v, hv, hc⟩ := rotateK_spec hD hp us hus hl.symm hE hr h
    rw [e42] at hv
    refine ⟨v, ?_, hc⟩
    have hkr : (k : ℝ) = 2 ^ 23 + (k % 2 ^ 23 : ℕ) := by
      have : k = 2 ^ 23 + k % 2 ^ 23 := by omega
      exact_mod_cast this
    rw [show 2 * Real.pi * ((k : ℝ) / 2 ^ 24) = Real.pi + ((k % 2 ^ 23 : ℕ) : ℝ) * (Real.pi / 2 ^ (0 + 23)) by rw [hkr]; ring]
    exact hv
  · rw [show Nat.ble 8388608 k = false by rw [← Bool.not_eq_true]; exact fun h => hb (Nat.le_of_ble_eq_true h)] at h
    have hr : RotNear p 0 0 [2 ^ (p + 10) + 2 ^ p, 2 ^ (p + 10)] 0 :=
      rot_base hlt (by rw [Real.cos_zero, dec_unit]) Real.sin_zero
    obtain ⟨v, hv, hc⟩ := rotateK_spec hD hp us hus hl.symm hE hr h
    rw [e42] at hv
    refine ⟨v, ?_, hc⟩
    have hkr : (k : ℝ) = (k % 2 ^ 23 : ℕ) := by
      have : k = k % 2 ^ 23 := by omega
      exact_mod_cast this
    rw [show 2 * Real.pi * ((k : ℝ) / 2 ^ 24) = 0 + ((k % 2 ^ 23 : ℕ) : ℝ) * (Real.pi / 2 ^ (0 + 23)) by rw [hkr]; ring]
    exact hv

/-- The digit `a` is near a quarter of `R / 2 ^ p` times the digit `c`. -/
def quarterK (p R c a : ℕ) : Bool :=
  force (Nat.add (Nat.shiftLeft a (Nat.add p 2)) (Nat.shiftLeft R (Nat.add p 10))) fun X =>
  force (Nat.add (Nat.mul R c) (Nat.shiftLeft 1 (Nat.add (Nat.mul 2 p) 12))) fun Y =>
  force (Nat.pow 2 (Nat.add p 58)) fun T => guard (Nat.ble X (Nat.add Y T)) (Nat.ble Y (Nat.add X T))

private theorem quarterK_spec {p R c a : ℕ} (h : quarterK p R c a = true) :
    |R * ulp p * dec p (p + 10) c / 4 - dec p (p + 10) a| ≤ 2 ^ 56 * ulp p := by
  simp only [quarterK, force_eq] at h
  obtain ⟨h₁, h₂⟩ := of_guard h
  have g₁ : a <<< (p + 2) + R <<< (p + 10) ≤ R * c + 1 <<< (2 * p + 12) + 2 ^ (p + 58) := Nat.le_of_ble_eq_true h₁
  have g₂ : R * c + 1 <<< (2 * p + 12) ≤ a <<< (p + 2) + R <<< (p + 10) + 2 ^ (p + 58) := Nat.le_of_ble_eq_true h₂
  rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.shiftLeft_eq, one_mul] at g₁ g₂
  have r₁ : (a : ℝ) * 2 ^ (p + 2) + R * 2 ^ (p + 10) ≤ R * c + 2 ^ (2 * p + 12) + 2 ^ (p + 58) := by exact_mod_cast g₁
  have r₂ : (R : ℝ) * c + 2 ^ (2 * p + 12) ≤ a * 2 ^ (p + 2) + R * 2 ^ (p + 10) + 2 ^ (p + 58) := by exact_mod_cast g₂
  have hw : (0 : ℝ) < 2 ^ p := by positivity
  have e : R * ulp p * dec p (p + 10) c / 4 - dec p (p + 10) a =
      ((R * c + 2 ^ (2 * p + 12)) - (a * 2 ^ (p + 2) + R * 2 ^ (p + 10))) / (4 * (2 ^ p * 2 ^ p)) := by
    unfold dec ulp
    rw [pow_add 2 p 10, pow_add 2 p 2, pow_add 2 (2 * p) 12, two_mul, pow_add 2 p p]
    field_simp
    ring
  have e2 : 2 ^ 56 * ulp p = 2 ^ (p + 58) / (4 * ((2 : ℝ) ^ p * 2 ^ p)) := by
    unfold ulp
    rw [pow_add 2 p 58]
    field_simp
    norm_num
  rw [e, e2, abs_div, abs_of_pos (show (0 : ℝ) < 4 * (2 ^ p * 2 ^ p) by positivity)]
  refine div_le_div_of_nonneg_right ?_ (by positivity)
  rw [abs_le]
  constructor <;> linarith

/-- Entries `2 k` and `2 k + 1` of the weight stream. -/
def pairK (p N s : ℕ) (us : List (List ℕ)) (k R a b : ℕ) : Bool :=
  force (Nat.mul 2 k) fun i => force (Nat.succ i) fun i' =>
  wordK stream i fun w => guard (Nat.ble (Nat.succ w) 16777216) <| force (Nat.sub 16777216 w) fun rem =>
  guard (radiusK p N s rem R) <| wordK stream i' fun w => guard (Nat.ble (Nat.succ w) 16777216) <|
  angleK p us w fun v => two v fun c d => guard (quarterK p R c a) (quarterK p R d b)

/-- The digit `a` is near the entry at `offset` of the weight stream. -/
def EntryNear (p offset a : ℕ) : Prop :=
  |normalEntry stream offset (1 / 16) - dec p (p + 10) a| ≤ 2 ^ 59 * ulp p

private theorem entry_bounds {r ρ c γ a u : ℝ} (hc : |c| ≤ 1) (hr : |r - ρ| ≤ 2 ^ 25 * u) (hρ : |ρ| ≤ 8) (hγ : |c - γ| ≤ 2 ^ 42 * u)
    (ha : |ρ * γ / 4 - a| ≤ 2 ^ 56 * u) (hu : 0 ≤ u) : |1 / 4 * r * c - a| ≤ 2 ^ 59 * u := by
  have e : 1 / 4 * r * c - a = (r - ρ) * c / 4 + ρ * (c - γ) / 4 + (ρ * γ / 4 - a) := by ring
  have m₁ : |(r - ρ) * c| ≤ 2 ^ 25 * u * 1 := by
    rw [abs_mul]
    exact mul_le_mul hr hc (abs_nonneg _) (by positivity)
  have m₂ : |ρ * (c - γ)| ≤ 8 * (2 ^ 42 * u) := by
    rw [abs_mul]
    exact mul_le_mul hρ hγ (abs_nonneg _) (by norm_num)
  have t₁ := abs_add_le ((r - ρ) * c / 4 + ρ * (c - γ) / 4) (ρ * γ / 4 - a)
  have t₂ := abs_add_le ((r - ρ) * c / 4) (ρ * (c - γ) / 4)
  rw [abs_div, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 4)] at t₂
  rw [e]
  linarith

theorem pairK_spec {p N s D : ℕ} (hp : 64 ≤ p) (hs : 1 ≤ s)
    (hN : 2 ^ (p + (s + 7) + 8) ≤ (N + 1).factorial * 2 ^ (s * (N + 1))) (hD : 4 * D + 1 ≤ 2 ^ 19) {us : List (List ℕ)}
    (hus : UnitsNear p D 0 us) (hl : us.length = 23) {k R a b : ℕ} (h : pairK p N s us k R a b = true) :
    EntryNear p (2 * k) a ∧ EntryNear p (2 * k + 1) b := by
  simp only [pairK, force_eq] at h
  have h := wordK_spec h
  obtain ⟨h₁, h⟩ := of_guard h
  obtain ⟨h₂, h⟩ := of_guard h
  have h := wordK_spec h
  obtain ⟨h₃, h⟩ := of_guard h
  change angleK p us (streamWord stream (2 * k + 1) >>> 40) _ = true at h
  have hw₁ : streamWord stream (2 * k) >>> 40 < 2 ^ 24 := Nat.le_of_ble_eq_true h₁
  have hw₂ : streamWord stream (2 * k + 1) >>> 40 < 2 ^ 24 := Nat.le_of_ble_eq_true h₃
  obtain ⟨v, hv, h⟩ := angleK_spec hD hp hus hl hw₂ h
  obtain ⟨c, d, hcd, h⟩ := two_spec (v := v) h
  subst hcd
  obtain ⟨h₄, h₅⟩ := of_guard h
  obtain ⟨hR, hRle⟩ := radiusK_spec hp hs hN (Nat.sub_pos_of_lt hw₁) (Nat.sub_le _ _) h₂
  have hrem : ((2 ^ 24 - streamWord stream (2 * k) >>> 40 : ℕ) : ℝ) / 2 ^ 24 = 1 - unitDraw stream (2 * k) := by
    rw [Nat.cast_sub hw₁.le, Nat.cast_pow, Nat.cast_ofNat, sub_div, div_self (by positivity), unitDraw]
  rw [hrem] at hR
  have hρ : |(R : ℝ) * ulp p| ≤ 8 := by
    rw [abs_of_nonneg (mul_nonneg (Nat.cast_nonneg _) (ulp_pos p).le)]
    have : (R : ℝ) ≤ 2 ^ p * 8 := by
      have : (R : ℝ) ≤ 2 ^ (p + 3) := by exact_mod_cast hRle
      rw [pow_add] at this
      linarith
    have := mul_le_mul_of_nonneg_right this (ulp_pos p).le
    rwa [mul_right_comm, two_pow_mul_ulp, one_mul] at this
  have hsq : Real.sqrt (1 / 16) = 1 / 4 := by
    rw [show (1 : ℝ) / 16 = (1 / 4) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have hc := hv.cos
  have hd := hv.sin
  change |Real.cos _ - dec p (p + 10) c| ≤ _ at hc
  change |Real.sin _ - dec p (p + 10) d| ≤ _ at hd
  rw [Nat.cast_pow, Nat.cast_ofNat] at hc hd
  constructor
  · unfold EntryNear normalEntry
    dsimp only
    rw [show 2 * (2 * k / 2) = 2 * k by omega, ite_eq_left (by omega), hsq]
    exact entry_bounds (Real.abs_cos_le_one _) hR hρ hc (quarterK_spec h₄) (ulp_pos p).le
  · unfold EntryNear normalEntry
    dsimp only
    rw [show 2 * ((2 * k + 1) / 2) = 2 * k by omega, ite_eq_right (by omega), hsq]
    exact entry_bounds (Real.abs_sin_le_one _) hR hρ hd (quarterK_spec h₅) (ulp_pos p).le

end

end Transformer.Rotate90.CapriNano
