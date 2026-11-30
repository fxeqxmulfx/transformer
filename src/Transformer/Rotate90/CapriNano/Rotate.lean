module

public import Transformer.Rotate90.CapriNano.Turn

/-!
# Products of rotations on the grid

The rotations by `π / 2 ^ n` halve each other, and a dyadic angle takes those
at its bits.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini
noncomputable section

/-- Each rotation is one half of the one before. -/
def chainK (p : ℕ) (us : List (List ℕ)) : List ℕ → Bool :=
  List.rec (motive := fun _ => List ℕ → Bool) (fun _ => true) (fun u _ ih v => guard (halfK p v u) (ih u)) us

/-- The rotations at the bits of `k` below `m`, from the top. -/
def rotateK (p k : ℕ) (us : List (List ℕ)) : ℕ → List ℕ → (List ℕ → Bool) → Bool :=
  List.rec (motive := fun _ => ℕ → List ℕ → (List ℕ → Bool) → Bool) (fun _ v c => c v)
    (fun u _ ih m v c => force (Nat.sub m 1) fun m => Bool.rec (motive := fun _ => Bool) (ih m v c)
      (turnK p v u fun v => ih m v c) (Nat.beq (Nat.mod (Nat.shiftRight k m) 2) 1)) us

/-- The rotations by `π / 2 ^ (n + 1)`, `π / 2 ^ (n + 2)`, and so on. -/
def UnitsNear (p D n : ℕ) (us : List (List ℕ)) : Prop :=
  ∀ (i : ℕ) (hi : i < us.length), RotNear p D D us[i] (Real.pi / 2 ^ (n + 1 + i))

theorem chainK_spec {p : ℕ} (us : List (List ℕ)) : ∀ {v : List ℕ} {n m : ℕ}, RotNear p (8 * m) (64 * m ^ 2) v (Real.pi / 2 ^ n) →
    chainK p us v = true → ∀ (i : ℕ) (hi : i < us.length),
      RotNear p (8 * (m + 1 + i)) (64 * (m + 1 + i) ^ 2) us[i] (Real.pi / 2 ^ (n + 1 + i)) := by
  induction us with
  | nil => exact fun _ _ i hi => absurd hi (Nat.not_lt_zero i)
  | cons u us ih =>
    intro v n m hv h i hi
    obtain ⟨h₁, h⟩ := of_guard h
    have h0 : 0 ≤ Real.pi / 2 ^ n := div_nonneg Real.pi_pos.le (by positivity)
    have hπ : Real.pi / 2 ^ n ≤ Real.pi := div_le_self Real.pi_pos.le (one_le_pow₀ (by norm_num))
    have hu := (halfK_spec hv h0 hπ h₁).mono (Ec' := 8 * (m + 1)) (Es' := 64 * (m + 1) ^ 2) (by omega) (by nlinarith)
    rw [div_div, ← pow_succ] at hu
    cases i with
    | zero => exact hu
    | succ i =>
      have := ih hu h i (by simpa using hi)
      rw [show n + 1 + 1 + i = n + 1 + (i + 1) by ring, show m + 1 + 1 + i = m + 1 + (i + 1) by ring] at this
      exact this

theorem rotateK_spec {p k D : ℕ} (hD : 4 * D + 1 ≤ 2 ^ 19) (hp : 64 ≤ p) (us : List (List ℕ)) :
    ∀ {n m E : ℕ} {v : List ℕ} {θ : ℝ}, UnitsNear p D n us → m = us.length → 2 ^ m * (E + 2 ^ 19) ≤ 2 ^ 60 →
    RotNear p E E v θ → ∀ {c : List ℕ → Bool}, rotateK p k us m v c = true →
    ∃ v', RotNear p (2 ^ m * (E + 2 ^ 19)) (2 ^ m * (E + 2 ^ 19)) v' (θ + (k % 2 ^ m : ℕ) * (Real.pi / 2 ^ (n + m))) ∧
      c v' = true := by
  induction us with
  | nil =>
    intro n m E v θ _ hm _ hv c h
    subst hm
    refine ⟨v, ?_, h⟩
    simp only [List.length_nil, pow_zero, Nat.mod_one, Nat.cast_zero, zero_mul, add_zero]
    exact hv.mono (by omega) (by omega)
  | cons u us ih =>
    intro n m E v θ hus hm hE hv c h
    obtain ⟨m, rfl⟩ : ∃ q, m = q + 1 := ⟨m - 1, by rw [List.length_cons] at hm; omega⟩
    have hlen : m = us.length := by simpa using hm
    have hrest : UnitsNear p D (n + 1) us := fun i hi => by
      have := hus (i + 1) (by simpa using hi)
      rw [show n + 1 + (i + 1) = n + 1 + 1 + i by ring] at this
      exact this
    have hmod : k % 2 ^ (m + 1) = k / 2 ^ m % 2 * 2 ^ m + k % 2 ^ m := by
      rw [pow_succ, Nat.mod_mul, mul_comm, add_comm]
    have hpow : n + (m + 1) = n + 1 + m := by ring
    have h2 : (2 : ℝ) ^ (n + 1 + m) = 2 ^ (n + 1) * 2 ^ m := pow_add _ _ _
    have hEp : 2 ^ (m + 1) * (E + 2 ^ 19) = 2 ^ m * (2 * E + 2 ^ 19 + 2 ^ 19) := by rw [pow_succ]; ring
    change force (Nat.sub (m + 1) 1) (fun m => Bool.rec (motive := fun _ => Bool) (rotateK p k us m v c)
      (turnK p v u fun v => rotateK p k us m v c) (Nat.beq (Nat.mod (Nat.shiftRight k m) 2) 1)) = true at h
    rw [force_eq] at h
    change Bool.rec (motive := fun _ => Bool) (rotateK p k us m v c)
      (turnK p v u fun v => rotateK p k us m v c) (Nat.beq (Nat.mod (Nat.shiftRight k m) 2) 1) = true at h
    have hbit : Nat.mod (Nat.shiftRight k m) 2 = k / 2 ^ m % 2 := congrArg (· % 2) (Nat.shiftRight_eq_div_pow k m)
    rw [hbit] at h
    rcases Nat.mod_two_eq_zero_or_one (k / 2 ^ m) with hb | hb
    · rw [hb] at h
      obtain ⟨v', hv', hc⟩ := ih hrest hlen (le_trans (by rw [hEp]; exact Nat.mul_le_mul_left _ (by omega)) hE) hv h
      refine ⟨v', ?_, hc⟩
      rw [hmod, hb, zero_mul, zero_add, hpow]
      exact hv'.mono (by rw [hEp]; exact Nat.mul_le_mul_left _ (by omega)) (by rw [hEp]; exact Nat.mul_le_mul_left _ (by omega))
    · rw [hb] at h
      have hulp : (E : ℝ) * ulp p ≤ 1 := by
        have h1 : E ≤ 2 ^ p := by
          have : 1 ≤ 2 ^ (m + 1) := Nat.one_le_two_pow
          calc E ≤ 2 ^ (m + 1) * (E + 2 ^ 19) := by nlinarith
            _ ≤ 2 ^ 60 := hE
            _ ≤ 2 ^ p := Nat.pow_le_pow_right (by norm_num) (by omega)
        have h2 : (E : ℝ) ≤ 2 ^ p := by exact_mod_cast h1
        have := mul_le_mul_of_nonneg_right h2 (ulp_pos p).le
        rwa [two_pow_mul_ulp] at this
      obtain ⟨v', hv', h⟩ := turnK_spec hulp hv (hus 0 (by simp)) h
      obtain ⟨v'', hv'', hc⟩ := ih hrest hlen (E := 2 * E + 2 ^ 19)
        (by rw [← hEp]; exact hE) (hv'.mono (by omega) (by omega)) h
      refine ⟨v'', ?_, hc⟩
      rw [hmod, hb, one_mul, hpow, hEp, h2]
      have e : θ + ((2 ^ m + k % 2 ^ m : ℕ) : ℝ) * (Real.pi / (2 ^ (n + 1) * 2 ^ m)) =
          θ + Real.pi / 2 ^ (n + 1 + 0) + ((k % 2 ^ m : ℕ) : ℝ) * (Real.pi / 2 ^ (n + 1 + m)) := by
        rw [h2, add_zero]
        push_cast
        field_simp
        ring
      rw [e]
      exact hv''

end

end Transformer.Rotate90.CapriNano
