module

public import Transformer.Rotate90.CapriMini.Grid.Vec

/-!
# ReLU and its gate on grid vectors

A sign is taken only where it is certain.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Grid

noncomputable section

/-- `max y 0`, where each entry of `y` is farther than `r` grid units from zero. -/
def reluK (e r : ℕ) (ys : List ℕ) (k : List ℕ → Bool) : Bool :=
  force (Nat.pow 2 e) fun G => force (Nat.pow 2 (Nat.succ e)) fun G2 => force (Nat.add G r) fun Gr =>
  mapK G2 (fun y => Bool.rec (motive := fun _ => Bool) (Nat.ble (Nat.succ (Nat.add y r)) G) true (Nat.ble (Nat.succ Gr) y))
    (fun y => pick (Nat.ble (Nat.succ G) y) y G) ys k

private theorem dec_pos_iff {p e D : ℕ} : 0 < dec p e D ↔ 2 ^ e < D := by
  unfold dec
  rw [lt_div_iff₀ (by positivity), zero_mul, sub_pos]
  exact_mod_cast Iff.rfl

theorem dec_bias (p e : ℕ) : dec p e (2 ^ e) = 0 := by
  unfold dec
  push_cast
  rw [sub_self, zero_div]

theorem reluK_spec {p e r : ℕ} {ys : List ℕ} {k : List ℕ → Bool} (h : reluK e r ys k = true) :
    ∃ out : List ℕ, out.length = ys.length ∧ Digits e out ∧
      (∀ i, i < ys.length → (r : ℝ) / 2 ^ p < |dec p e (at' ys i)| ∧
        dec p e (at' out i) = max (dec p e (at' ys i)) 0) ∧ k out = true := by
  obtain ⟨out, hlen, hdig, hout, hk⟩ := mapK_spec ys h
  refine ⟨out, hlen, hdig, fun i hi => ?_, hk⟩
  obtain ⟨hc, ho⟩ := hout i hi
  have hp : (0 : ℝ) < 2 ^ p := by positivity
  rw [pick_eq] at ho
  constructor
  · unfold dec
    rw [abs_div, abs_of_pos hp, div_lt_div_iff_of_pos_right hp, lt_abs]
    cases hb : Nat.ble (Nat.succ (2 ^ e + r)) (at' ys i) with
    | true =>
      left
      have hle := Nat.le_of_ble_eq_true hb
      have : ((2 ^ e + r + 1 : ℕ) : ℝ) ≤ at' ys i := by exact_mod_cast hle
      push_cast at this
      linarith
    | false =>
      right
      change Bool.rec (motive := fun _ => Bool) (Nat.ble (Nat.succ (at' ys i + r)) (2 ^ e)) true
        (Nat.ble (Nat.succ (2 ^ e + r)) (at' ys i)) = true at hc
      rw [hb] at hc
      have hle := Nat.le_of_ble_eq_true hc
      have : ((at' ys i + r + 1 : ℕ) : ℝ) ≤ (2 ^ e : ℕ) := by exact_mod_cast hle
      push_cast at this
      linarith
  · split at ho
    next hb =>
      rw [ho, max_eq_left (dec_pos_iff.2 (Nat.le_of_ble_eq_true hb)).le]
    next hb =>
      have hle : ¬ 2 ^ e < at' ys i := fun hlt => hb (Nat.ble_eq_true_of_le hlt)
      rw [ho, max_eq_right (not_lt.1 fun hpos => hle (dec_pos_iff.1 hpos))]
      exact dec_bias p e

/-- The entries of `t` where `y` is positive, and zero elsewhere. -/
def gateK (e : ℕ) (ys ts : List ℕ) (k : List ℕ → Bool) : Bool :=
  force (Nat.pow 2 e) fun G => force (Nat.pow 2 (Nat.succ e)) fun G2 =>
  map2K G2 (fun _ _ => true) (fun y t => pick (Nat.ble (Nat.succ G) y) t G) ys ts k

theorem gateK_spec {p e : ℕ} {ys ts : List ℕ} {k : List ℕ → Bool} (h : gateK e ys ts k = true) :
    ∃ out : List ℕ, out.length = ys.length ∧ Digits e out ∧
      (∀ i, i < ys.length →
        dec p e (at' out i) = if 0 < dec p e (at' ys i) then dec p e (at' ts i) else 0) ∧ k out = true := by
  obtain ⟨out, hlen, hdig, hout, hk⟩ := map2K_spec ys h
  refine ⟨out, hlen, hdig, fun i hi => ?_, hk⟩
  have ho := (hout i hi).2
  rw [pick_eq] at ho
  split at ho
  next hb => rw [ho, ite_eq_left (dec_pos_iff.2 (Nat.le_of_ble_eq_true hb))]
  next hb =>
    rw [ho, ite_eq_right fun hpos => hb (Nat.ble_eq_true_of_le (dec_pos_iff.1 hpos))]
    exact dec_bias p e

end

end Transformer.Rotate90.CapriMini.Grid
