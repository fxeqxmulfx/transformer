module

public import Transformer.Rotate90.CapriNano.Near
public import Transformer.Rotate90.CapriNano.Root
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

/-!
# Rotations on the grid

The cosines and sines of `π / 2 ^ n` are claimed and checked by the
half-angle formulas. A dyadic angle is a product of these rotations.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Finset

noncomputable section

/-- The digits of the cosine and the sine of an angle. -/
structure RotNear (p Ec Es : ℕ) (v : List ℕ) (θ : ℝ) : Prop where
  length : v.length = 2
  digits : Digits (p + 10) v
  cos : |Real.cos θ - dec p (p + 10) (at' v 0)| ≤ Ec * ulp p
  sin : |Real.sin θ - dec p (p + 10) (at' v 1)| ≤ Es * ulp p

/-- The second entry of a list. -/
def two (v : List ℕ) (k : ℕ → ℕ → Bool) : Bool :=
  List.rec (motive := fun _ => Bool) false (fun a t _ => List.rec (motive := fun _ => Bool) false
    (fun b t _ => List.rec (motive := fun _ => Bool) (k a b) (fun _ _ _ => false) t) t) v

theorem two_spec {v : List ℕ} {k : ℕ → ℕ → Bool} (h : two v k = true) : ∃ a b, v = [a, b] ∧ k a b = true := by
  match v with
  | [] => exact absurd h Bool.false_ne_true
  | [_] => exact absurd h Bool.false_ne_true
  | [a, b] => exact ⟨a, b, rfl, h⟩
  | _ :: _ :: _ :: _ => exact absurd h Bool.false_ne_true

/-- The rotation `u` is one half of `v`, for angles at most a right one. -/
def halfK (p : ℕ) (v u : List ℕ) : Bool :=
  two v fun a b => two u fun a' b' => force (Nat.pow 2 p) fun one => force (Nat.pow 2 (Nat.add p 10)) fun G =>
  guard (Nat.ble G a) <| guard (Nat.ble G b) <| guard (Nat.ble G a') <| guard (Nat.ble G b') <|
  guard (Nat.ble (Nat.succ a') (Nat.pow 2 (Nat.add p 11))) <| guard (Nat.ble (Nat.succ b') (Nat.pow 2 (Nat.add p 11))) <|
  force (Nat.sub a G) fun A => force (Nat.sub b G) fun B => force (Nat.sub a' G) fun A' => force (Nat.sub b' G) fun B' =>
  guard (Nat.ble one (Nat.mul 2 A')) <|
  guard (Nat.ble (Nat.mul 2 (Nat.mul A' A')) (Nat.mul one (Nat.add (Nat.add one A) 8))) <|
  guard (Nat.ble (Nat.mul one (Nat.add one A)) (Nat.add (Nat.mul 2 (Nat.mul A' A')) (Nat.mul one 8))) <|
  guard (Nat.ble (Nat.mul 2 (Nat.mul A' B')) (Nat.mul one (Nat.add B 8))) <|
  Nat.ble (Nat.mul one B) (Nat.add (Nat.mul 2 (Nat.mul A' B')) (Nat.mul one 8))

private theorem dec_sub {p D : ℕ} (h : 2 ^ (p + 10) ≤ D) : dec p (p + 10) D = ((D - 2 ^ (p + 10) : ℕ) : ℝ) * ulp p := by
  rw [Nat.cast_sub h]
  unfold dec ulp
  push_cast
  ring

/-- The scaled form of an integer comparison with slack. -/
private theorem abs_le_of_scaled {p X Y : ℕ} (h₁ : X ≤ 2 ^ p * (Y + 8)) (h₂ : 2 ^ p * Y ≤ X + 2 ^ p * 8) :
    |(X : ℝ) * (ulp p * ulp p) - Y * ulp p| ≤ 8 * ulp p := by
  have hu := ulp_pos p
  have e : (2 : ℝ) ^ p * ulp p = 1 := two_pow_mul_ulp p
  have r₁ : (X : ℝ) ≤ 2 ^ p * (Y + 8) := by exact_mod_cast h₁
  have r₂ : (2 : ℝ) ^ p * Y ≤ X + 2 ^ p * 8 := by exact_mod_cast h₂
  have s₁ := mul_le_mul_of_nonneg_right r₁ (mul_pos hu hu).le
  have s₂ := mul_le_mul_of_nonneg_right r₂ (mul_pos hu hu).le
  have t₁ : (2 : ℝ) ^ p * (Y + 8) * (ulp p * ulp p) = (Y + 8) * ulp p := by
    calc _ = (Y + 8) * (2 ^ p * ulp p) * ulp p := by ring
      _ = _ := by rw [e, mul_one]
  have t₂ : (2 : ℝ) ^ p * Y * (ulp p * ulp p) = Y * ulp p := by
    calc _ = Y * (2 ^ p * ulp p) * ulp p := by ring
      _ = _ := by rw [e, mul_one]
  have t₃ : ((X : ℝ) + 2 ^ p * 8) * (ulp p * ulp p) = X * (ulp p * ulp p) + 8 * ulp p := by
    calc _ = X * (ulp p * ulp p) + 8 * (2 ^ p * ulp p) * ulp p := by ring
      _ = _ := by rw [e, mul_one]
  rw [t₁] at s₁
  rw [t₂, t₃] at s₂
  rw [abs_le]
  constructor <;> linarith

private theorem half_bounds {C S c s α β α' β' e Ec Es : ℝ} (hc2 : c ^ 2 = 1 / 2 + C / 2) (hs2 : S = 2 * s * c) (hcp : 0 ≤ c)
    (hsp : 0 ≤ s) (hs1 : s ≤ 1) (hα : 1 / 2 ≤ α') (hC : |C - α| ≤ Ec) (hS : |S - β| ≤ Es)
    (h₁ : |2 * α' ^ 2 - (1 + α)| ≤ e) (h₂ : |2 * (α' * β') - β| ≤ e) :
    |c - α'| ≤ Ec + e ∧ |s - β'| ≤ Es + 2 * (Ec + e) + e := by
  have ec : |c - α'| ≤ Ec + e := by
    have e1 : 2 * ((c - α') * (c + α')) = (C - α) - (2 * α' ^ 2 - (1 + α)) := by
      calc 2 * ((c - α') * (c + α')) = 2 * c ^ 2 - 2 * α' ^ 2 := by ring
        _ = _ := by rw [hc2]; ring
    have e2 := abs_sub (C - α) (2 * α' ^ 2 - (1 + α))
    rw [← e1, abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2), abs_of_nonneg (by linarith : 0 ≤ c + α')] at e2
    have h3 : |c - α'| * (1 / 2) ≤ |c - α'| * (c + α') := mul_le_mul_of_nonneg_left (by linarith) (abs_nonneg _)
    linarith
  refine ⟨ec, ?_⟩
  have e1 : 2 * ((s - β') * α') = (S - β) - 2 * (s * (c - α')) - (2 * (α' * β') - β) := by
    rw [hs2]
    ring
  have e2 := abs_sub ((S - β) - 2 * (s * (c - α'))) (2 * (α' * β') - β)
  have e3 := abs_sub (S - β) (2 * (s * (c - α')))
  rw [← e1, abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2), abs_of_nonneg (by linarith : 0 ≤ α')] at e2
  rw [abs_mul 2, abs_mul s, abs_of_pos (by norm_num : (0 : ℝ) < 2), abs_of_nonneg hsp] at e3
  have h3 : |s - β'| * (1 / 2) ≤ |s - β'| * α' := mul_le_mul_of_nonneg_left hα (abs_nonneg _)
  have h4 : s * |c - α'| ≤ 1 * |c - α'| := mul_le_mul_of_nonneg_right hs1 (abs_nonneg _)
  linarith

private theorem scaled_cos (p A A' : ℕ) : ((2 * (A' * A') : ℕ) : ℝ) * (ulp p * ulp p) - ((2 ^ p + A : ℕ) : ℝ) * ulp p =
    2 * (A' * ulp p) ^ 2 - (1 + A * ulp p) := by
  have e : (2 : ℝ) ^ p * ulp p = 1 := two_pow_mul_ulp p
  rw [Nat.cast_add, add_mul, Nat.cast_pow, Nat.cast_ofNat, e, Nat.cast_mul, Nat.cast_mul, Nat.cast_ofNat]
  ring

private theorem scaled_sin (p A' B' B : ℕ) : ((2 * (A' * B') : ℕ) : ℝ) * (ulp p * ulp p) - (B : ℝ) * ulp p =
    2 * (A' * ulp p * (B' * ulp p)) - B * ulp p := by
  rw [Nat.cast_mul, Nat.cast_mul, Nat.cast_ofNat]
  ring

theorem halfK_spec {p Ec Es : ℕ} {v u : List ℕ} {θ : ℝ} (hv : RotNear p Ec Es v θ) (h0 : 0 ≤ θ) (hπ : θ ≤ Real.pi)
    (h : halfK p v u = true) : RotNear p (Ec + 8) (Es + 2 * (Ec + 8) + 8) u (θ / 2) := by
  obtain ⟨a, b, hva, g⟩ := two_spec (v := v) h
  obtain ⟨a', b', hub, g⟩ := two_spec (v := u) g
  subst hva hub
  clear h
  simp only [force_eq] at g
  obtain ⟨h₁, h⟩ := of_guard g
  obtain ⟨h₂, h⟩ := of_guard h
  obtain ⟨h₃, h⟩ := of_guard h
  obtain ⟨h₄, h⟩ := of_guard h
  obtain ⟨h₅, h⟩ := of_guard h
  obtain ⟨h₆, h⟩ := of_guard h
  obtain ⟨h₇, h⟩ := of_guard h
  obtain ⟨h₈, h⟩ := of_guard h
  obtain ⟨h₉, h⟩ := of_guard h
  obtain ⟨h₁₀, h₁₁⟩ := of_guard h
  have hu := ulp_pos p
  have hc := hv.cos
  have hs := hv.sin
  change |Real.cos θ - dec p (p + 10) a| ≤ _ at hc
  change |Real.sin θ - dec p (p + 10) b| ≤ _ at hs
  rw [dec_sub (show 2 ^ (p + 10) ≤ a from Nat.le_of_ble_eq_true h₁)] at hc
  rw [dec_sub (show 2 ^ (p + 10) ≤ b from Nat.le_of_ble_eq_true h₂)] at hs
  have g₇ : 2 ^ p ≤ 2 * (a' - 2 ^ (p + 10)) := Nat.le_of_ble_eq_true h₇
  have g₈ : 2 * ((a' - 2 ^ (p + 10)) * (a' - 2 ^ (p + 10))) ≤ 2 ^ p * (2 ^ p + (a - 2 ^ (p + 10)) + 8) := Nat.le_of_ble_eq_true h₈
  have g₉ : 2 ^ p * (2 ^ p + (a - 2 ^ (p + 10))) ≤ 2 * ((a' - 2 ^ (p + 10)) * (a' - 2 ^ (p + 10))) + 2 ^ p * 8 := Nat.le_of_ble_eq_true h₉
  have g₁₀ : 2 * ((a' - 2 ^ (p + 10)) * (b' - 2 ^ (p + 10))) ≤ 2 ^ p * (b - 2 ^ (p + 10) + 8) := Nat.le_of_ble_eq_true h₁₀
  have g₁₁ : 2 ^ p * (b - 2 ^ (p + 10)) ≤ 2 * ((a' - 2 ^ (p + 10)) * (b' - 2 ^ (p + 10))) + 2 ^ p * 8 := Nat.le_of_ble_eq_true h₁₁
  have hca := abs_le_of_scaled g₈ g₉
  have hsa := abs_le_of_scaled g₁₀ g₁₁
  have hc' := dec_sub (show 2 ^ (p + 10) ≤ a' from Nat.le_of_ble_eq_true h₃)
  have hs' := dec_sub (show 2 ^ (p + 10) ≤ b' from Nat.le_of_ble_eq_true h₄)
  generalize a' - 2 ^ (p + 10) = A' at g₇ hca hsa hc'
  have hhalf : (1 : ℝ) / 2 ≤ (A' : ℝ) * ulp p := by
    have : (2 : ℝ) ^ p ≤ 2 * (A' : ℝ) := by exact_mod_cast g₇
    have := mul_le_mul_of_nonneg_right this hu.le
    rw [two_pow_mul_ulp] at this
    linarith
  rw [scaled_cos] at hca
  rw [scaled_sin] at hsa
  have hc2 := Real.cos_sq (θ / 2)
  rw [show 2 * (θ / 2) = θ by ring] at hc2
  have hs2 := Real.sin_two_mul (θ / 2)
  rw [show 2 * (θ / 2) = θ by ring] at hs2
  obtain ⟨ec, es⟩ := half_bounds hc2 hs2
    (Real.cos_nonneg_of_mem_Icc ⟨by linarith [Real.pi_pos], by linarith⟩)
    (Real.sin_nonneg_of_nonneg_of_le_pi (by linarith) (by linarith [Real.pi_pos])) (Real.sin_le_one _) hhalf hc hs hca hsa
  rw [← hc'] at ec
  rw [← hs'] at es
  refine ⟨rfl, ((Digits.nil _).cons (Nat.le_of_ble_eq_true h₆)).cons (Nat.le_of_ble_eq_true h₅), ?_, ?_⟩
  · change |Real.cos (θ / 2) - dec p (p + 10) a'| ≤ _
    refine ec.trans (le_of_eq ?_)
    push_cast
    ring
  · change |Real.sin (θ / 2) - dec p (p + 10) b'| ≤ _
    refine es.trans (le_of_eq ?_)
    push_cast
    ring

end

end Transformer.Rotate90.CapriNano
