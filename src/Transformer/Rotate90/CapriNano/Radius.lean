module

public import Transformer.Rotate90.CapriNano.Soft
public import Transformer.Rotate90.CapriNano.Rotate
public import Transformer.Rotate90.CapriNano.Adam
public import Transformer.Rotate90.CapriNano.Batch

/-!
# Box–Muller draws on the grid

The radius `√(-2 log x)` is claimed, and one exponential checks it. The pair
of entries is the radius times a rotation at a dyadic angle.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Finset Transformer.Rotate90.Reference

noncomputable section

/-- The claim that `R / 2 ^ p` is near `√(-2 log (rem / 2 ^ 24))`. -/
def radiusK (p N s rem R : ℕ) : Bool :=
  force (Nat.add s 7) fun h => force (Nat.add (Nat.add p h) 8) fun W =>
  force (Nat.shiftRight (Nat.mul R R) (Nat.add p 1)) fun Q => guard (Nat.ble Q (Nat.pow 2 (Nat.add p 7))) <|
  force (expN p W (Nat.pow 2 W) N h Q) fun E =>
  force (Nat.mul E rem) fun X => force (Nat.pow 2 (Nat.add 24 W)) fun Y => force (Nat.pow 2 (Nat.add h 40)) fun T =>
  guard (Nat.ble X (Nat.add Y T)) <| guard (Nat.ble Y (Nat.add X T)) <|
  guard (Nat.ble (Nat.pow 2 p) (Nat.mul R 8192)) <| Nat.ble R (Nat.pow 2 (Nat.add p 3))

private theorem log_bounds {y u : ℝ} (hu : 512 * u ≤ 1 / 2) (h₁ : 1 - 512 * u ≤ y) (h₂ : y ≤ 1 + 512 * u) :
    |Real.log y| ≤ 1024 * u := by
  have hy : 0 < y := by linarith
  have hu0 : 0 ≤ u := by linarith
  rw [abs_le]
  constructor
  · have := Real.one_sub_inv_le_log_of_pos hy
    have h3 : y⁻¹ ≤ 1 + 1024 * u := by
      rw [inv_le_comm₀ hy (by linarith), inv_le_iff_one_le_mul₀ (by linarith)]
      nlinarith
    linarith
  · linarith [Real.log_le_sub_one_of_pos hy]

private theorem radius_bounds {L q ρ u : ℝ} (hL : 0 ≤ L) (hu : 0 ≤ u) (hq : |q - L| ≤ 1024 * u) (h₁ : ρ ^ 2 / 2 - u ≤ q)
    (h₂ : q ≤ ρ ^ 2 / 2) (hρ : 1 / 8192 ≤ ρ) : |Real.sqrt (2 * L) - ρ| ≤ 2 ^ 25 * u := by
  set r := Real.sqrt (2 * L)
  have hr : 0 ≤ r := Real.sqrt_nonneg _
  have hr2 : r ^ 2 = 2 * L := Real.sq_sqrt (by linarith)
  obtain ⟨q₁, q₂⟩ := abs_le.1 hq
  have hs : |r - ρ| * (r + ρ) ≤ 2050 * u := by
    rw [← abs_of_nonneg (by linarith : 0 ≤ r + ρ), ← abs_mul]
    have e : (r - ρ) * (r + ρ) = 2 * L - ρ ^ 2 := by
      rw [← hr2]
      ring
    rw [e, abs_le]
    constructor <;> linarith
  have h3 : |r - ρ| * (1 / 8192) ≤ |r - ρ| * (r + ρ) := mul_le_mul_of_nonneg_left (by linarith) (abs_nonneg _)
  linarith

private theorem exp_mul_bounds {E A y r W2 u x : ℝ} (hW : 0 < W2) (hx : 0 < x) (hu : 0 ≤ u) (hu1 : u ≤ 1 / 2 ^ 20) (hr : r = x * 2 ^ 24)
    (e₁ : E ≤ y * W2) (e₂ : y * W2 * (1 - u / 32) ≤ E) (hA : A = 256 * u * (2 ^ 24 * W2))
    (r₂ : E * r ≤ 2 ^ 24 * W2 + A) (r₃ : 2 ^ 24 * W2 ≤ E * r + A) :
    1 - 512 * u ≤ y * x ∧ y * x ≤ 1 + 512 * u := by
  have hc : (0 : ℝ) < 2 ^ 24 * W2 := by positivity
  have hr0 : 0 ≤ r := by rw [hr]; positivity
  have m₁ := mul_le_mul_of_nonneg_right e₁ hr0
  have m₂ := mul_le_mul_of_nonneg_right e₂ hr0
  rw [hA] at r₂ r₃
  have f₁ : y * W2 * r = y * x * (2 ^ 24 * W2) := by rw [hr]; ring
  have f₂ : y * W2 * (1 - u / 32) * r = y * x * (1 - u / 32) * (2 ^ 24 * W2) := by rw [hr]; ring
  rw [f₁] at m₁
  rw [f₂] at m₂
  constructor
  · have := le_of_mul_le_mul_right (show (1 - 256 * u) * (2 ^ 24 * W2) ≤ y * x * (2 ^ 24 * W2) by linarith) hc
    linarith
  · have h1 := le_of_mul_le_mul_right (show y * x * (1 - u / 32) * (2 ^ 24 * W2) ≤ (1 + 256 * u) * (2 ^ 24 * W2) by linarith) hc
    have h2 : (1 + 256 * u) ≤ (1 + 512 * u) * (1 - u / 32) := by nlinarith
    exact le_of_mul_le_mul_right (h1.trans h2) (by linarith)

private theorem two_pow_slack (p s : ℕ) : (2 : ℝ) ^ (s + 7 + 40) = 256 * ulp p * (2 ^ 24 * 2 ^ (p + (s + 7) + 8)) := by
  have hup : (2 : ℝ) ^ p * ulp p = 1 := two_pow_mul_ulp p
  calc (2 : ℝ) ^ (s + 7 + 40) = 2 ^ (s + 7 + 40) * (2 ^ p * ulp p) := by rw [hup, mul_one]
    _ = _ := by rw [pow_add _ (s + 7) 40, pow_add _ (p + (s + 7)) 8, pow_add _ p (s + 7)]; ring

private theorem square_half (p R : ℕ) : ((R * R : ℕ) : ℝ) / ((2 ^ (p + 1) : ℕ) : ℝ) * ulp p = (R * ulp p) ^ 2 / 2 := by
  rw [Nat.cast_mul, Nat.cast_pow, Nat.cast_ofNat, pow_succ, ulp]
  field_simp

private theorem log_near {p W rem Q E : ℕ} (hp : 64 ≤ p) (hrem : 0 < rem)
    (e₁ : (E : ℝ) ≤ Real.exp (Q * ulp p) * 2 ^ W) (e₂ : Real.exp (Q * ulp p) * 2 ^ W * (1 - ulp p / 32) ≤ E) {T : ℕ}
    (hT : (2 : ℝ) ^ T = 256 * ulp p * (2 ^ 24 * 2 ^ W)) (g₂ : E * rem ≤ 2 ^ (24 + W) + 2 ^ T) (g₃ : 2 ^ (24 + W) ≤ E * rem + 2 ^ T) :
    |Q * ulp p + Real.log ((rem : ℝ) / 2 ^ 24)| ≤ 1024 * ulp p := by
  have hu := ulp_pos p
  have hsmall : ulp p ≤ 1 / 2 ^ 64 := by
    rw [ulp]
    exact one_div_le_one_div_of_le (by positivity) (pow_le_pow_right₀ (by norm_num) hp)
  have hs1 : ulp p ≤ 1 / 2 ^ 20 := hsmall.trans (by norm_num)
  have r₂ : (E : ℝ) * rem ≤ 2 ^ 24 * 2 ^ W + 2 ^ T := by
    rw [← pow_add]
    exact_mod_cast g₂
  have r₃ : (2 : ℝ) ^ 24 * 2 ^ W ≤ E * rem + 2 ^ T := by
    rw [← pow_add]
    exact_mod_cast g₃
  have hremR : (0 : ℝ) < rem := by exact_mod_cast hrem
  have hx0 : 0 < (rem : ℝ) / 2 ^ 24 := by positivity
  obtain ⟨y₁, y₂⟩ := exp_mul_bounds (by positivity) hx0 hu.le hs1 (by field_simp) e₁ e₂ hT r₂ r₃
  have hlog := log_bounds (by linarith) y₁ y₂
  rwa [Real.log_mul (Real.exp_pos _).ne' hx0.ne', Real.log_exp] at hlog

theorem radiusK_spec {p N s rem R : ℕ} (hp : 64 ≤ p) (hs : 1 ≤ s)
    (hN : 2 ^ (p + (s + 7) + 8) ≤ (N + 1).factorial * 2 ^ (s * (N + 1))) (hrem : 0 < rem) (hrem' : rem ≤ 2 ^ 24)
    (h : radiusK p N s rem R = true) :
    |Real.sqrt (-2 * Real.log ((rem : ℝ) / 2 ^ 24)) - R * ulp p| ≤ 2 ^ 25 * ulp p ∧ R ≤ 2 ^ (p + 3) := by
  simp only [radiusK, force_eq] at h
  obtain ⟨h₁, h⟩ := of_guard h
  obtain ⟨h₂, h⟩ := of_guard h
  obtain ⟨h₃, h⟩ := of_guard h
  obtain ⟨h₄, h₅⟩ := of_guard h
  refine ⟨?_, Nat.le_of_ble_eq_true h₅⟩
  have hQ : Nat.shiftRight (Nat.mul R R) (Nat.add p 1) = R * R / 2 ^ (p + 1) := Nat.shiftRight_eq_div_pow _ _
  rw [hQ] at h₁ h₂ h₃
  obtain ⟨d₁, d₂⟩ := div_floor (a := R * R) (b := 2 ^ (p + 1)) (by positivity)
  generalize R * R / 2 ^ (p + 1) = Q at h₁ h₂ h₃ d₁ d₂
  obtain ⟨e₁, e₂⟩ := expN_bounds hs rfl rfl (Nat.le_of_ble_eq_true h₁) hN
  have hlog := log_near hp hrem e₁ e₂ (two_pow_slack p s) (Nat.le_of_ble_eq_true h₂) (Nat.le_of_ble_eq_true h₃)
  have g₄ : 2 ^ p ≤ R * 8192 := Nat.le_of_ble_eq_true h₄
  clear h₁ h₂ h₃ h₄ h₅ h hQ e₁ e₂
  have hu := ulp_pos p
  have hremR : (0 : ℝ) < rem := by exact_mod_cast hrem
  have hx0 : 0 < (rem : ℝ) / 2 ^ 24 := by positivity
  have hx1 : (rem : ℝ) / 2 ^ 24 ≤ 1 := by
    rw [div_le_one (by positivity)]
    exact_mod_cast hrem'
  rw [show -2 * Real.log ((rem : ℝ) / 2 ^ 24) = 2 * (-Real.log ((rem : ℝ) / 2 ^ 24)) by ring]
  refine radius_bounds (q := Q * ulp p) (neg_nonneg.2 (Real.log_nonpos hx0.le hx1)) hu.le (by rwa [sub_neg_eq_add]) ?_ ?_ ?_
  · have := mul_le_mul_of_nonneg_right d₂ hu.le
    rw [square_half] at this
    linarith
  · have := mul_le_mul_of_nonneg_right d₁ hu.le
    rw [square_half] at this
    linarith
  · have : (2 : ℝ) ^ p ≤ R * 8192 := by exact_mod_cast g₄
    have := mul_le_mul_of_nonneg_right this hu.le
    rw [two_pow_mul_ulp] at this
    linarith

end

end Transformer.Rotate90.CapriNano
