module

public import Transformer.Rotate90.CapriMini.Grid.Lin

/-!
# Entrywise operations on grid vectors

Scaling by a nonnegative grid number, sums and the two-vector combination in
the adjoint of RMSNorm. Each entry is checked to be a digit.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Grid

open Finset

noncomputable section

/-- `f` of each entry, each of which satisfies `c` and gives a number below `G2`. -/
def mapK (G2 : ℕ) (c : ℕ → Bool) (f : ℕ → ℕ) (xs : List ℕ) : (List ℕ → Bool) → Bool :=
  List.rec (motive := fun _ => (List ℕ → Bool) → Bool) (fun k => k [])
    (fun x _ ih k => guard (c x) <| force (f x) fun out => guard (Nat.ble (Nat.succ out) G2) <|
      ih fun l => k (List.cons out l)) xs

/-- `f` of each pair of entries. -/
def map2K (G2 : ℕ) (c : ℕ → ℕ → Bool) (f : ℕ → ℕ → ℕ) (xs : List ℕ) : List ℕ → (List ℕ → Bool) → Bool :=
  List.rec (motive := fun _ => List ℕ → (List ℕ → Bool) → Bool) (fun _ k => k [])
    (fun x _ ih ys k => List.rec (motive := fun _ => Bool) false (fun y yt _ =>
      guard (c x y) <| force (f x y) fun out => guard (Nat.ble (Nat.succ out) G2) <|
        ih yt fun l => k (List.cons out l)) ys) xs

theorem mapK_spec {e : ℕ} {c : ℕ → Bool} {f : ℕ → ℕ} (xs : List ℕ) : ∀ {k : List ℕ → Bool},
    mapK (2 ^ (e + 1)) c f xs k = true → ∃ out : List ℕ, out.length = xs.length ∧ Digits e out ∧
      (∀ i, i < xs.length → c (at' xs i) = true ∧ at' out i = f (at' xs i)) ∧ k out = true := by
  induction xs with
  | nil => intro k h; exact ⟨[], rfl, Digits.nil e, fun i hi => absurd hi (Nat.not_lt_zero i), h⟩
  | cons x xs ih =>
    intro k h
    obtain ⟨hc, h⟩ := of_guard h
    change guard (Nat.ble (Nat.succ (f x)) (2 ^ (e + 1)))
      (mapK (2 ^ (e + 1)) c f xs fun l => k (f x :: l)) = true at h
    obtain ⟨hf, h⟩ := of_guard h
    obtain ⟨out, hlen, hdig, hout, hk⟩ := ih h
    refine ⟨f x :: out, by simp [hlen], hdig.cons (Nat.le_of_ble_eq_true hf), fun i hi => ?_, hk⟩
    cases i with
    | zero => exact ⟨hc, rfl⟩
    | succ i => exact hout i (by simpa using hi)

theorem map2K_spec {e : ℕ} {c : ℕ → ℕ → Bool} {f : ℕ → ℕ → ℕ} (xs : List ℕ) :
    ∀ {ys : List ℕ} {k : List ℕ → Bool}, map2K (2 ^ (e + 1)) c f xs ys k = true →
    ∃ out : List ℕ, out.length = xs.length ∧ Digits e out ∧
      (∀ i, i < xs.length → c (at' xs i) (at' ys i) = true ∧ at' out i = f (at' xs i) (at' ys i)) ∧
      k out = true := by
  induction xs with
  | nil => intro ys k h; exact ⟨[], rfl, Digits.nil e, fun i hi => absurd hi (Nat.not_lt_zero i), h⟩
  | cons x xs ih =>
    intro ys k h
    cases ys with
    | nil => exact absurd h Bool.false_ne_true
    | cons y ys =>
      obtain ⟨hc, h⟩ := of_guard (c := c x y) h
      change guard (Nat.ble (Nat.succ (f x y)) (2 ^ (e + 1)))
        (map2K (2 ^ (e + 1)) c f xs ys fun l => k (f x y :: l)) = true at h
      obtain ⟨hf, h⟩ := of_guard h
      obtain ⟨out, hlen, hdig, hout, hk⟩ := ih h
      refine ⟨f x y :: out, by simp [hlen], hdig.cons (Nat.le_of_ble_eq_true hf), fun i hi => ?_, hk⟩
      cases i with
      | zero => exact ⟨hc, rfl⟩
      | succ i => exact hout i (by simpa using hi)

/-- `c x`, for a nonnegative grid number `c`. -/
def scaleK (p e c : ℕ) (xs : List ℕ) (k : List ℕ → Bool) : Bool :=
  force (Nat.pow 2 (Nat.succ e)) fun G2 => force (Nat.pow 2 (Nat.add e p)) fun k1 =>
  force (Nat.shiftLeft c e) fun k2 =>
  mapK G2 (fun x => Nat.ble k2 (Nat.add (Nat.mul c x) k1))
    (fun x => Nat.shiftRight (Nat.sub (Nat.add (Nat.mul c x) k1) k2) p) xs k

theorem scaleK_spec {p e c : ℕ} {xs : List ℕ} {k : List ℕ → Bool} (h : scaleK p e c xs k = true) :
    ∃ out : List ℕ, out.length = xs.length ∧ Digits e out ∧
      (∀ i, i < xs.length → dec p e (at' out i) ≤ c / 2 ^ p * dec p e (at' xs i) ∧
        c / 2 ^ p * dec p e (at' xs i) < dec p e (at' out i) + 1 / 2 ^ p) ∧ k out = true := by
  obtain ⟨out, hlen, hdig, hout, hk⟩ := mapK_spec xs h
  refine ⟨out, hlen, hdig, fun i hi => ?_, hk⟩
  obtain ⟨hc, ho⟩ := hout i hi
  have hc := Nat.le_of_ble_eq_true hc
  change c <<< e ≤ c * at' xs i + 2 ^ (e + p) at hc
  change at' out i = (c * at' xs i + 2 ^ (e + p) - c <<< e) >>> p at ho
  rw [Nat.shiftLeft_eq] at hc ho
  rw [Nat.shiftRight_eq_div_pow] at ho
  have hN : ((c * at' xs i + 2 ^ (e + p) - c * 2 ^ e : ℕ) : ℝ) =
      c / 2 ^ p * dec p e (at' xs i) * 2 ^ (p + p) + 2 ^ (e + p) := by
    rw [Nat.cast_sub hc]
    push_cast
    unfold dec
    rw [pow_add 2 p p]
    field_simp
    ring
  have hb := floor_bounds ho hN
  rwa [mul_div_cancel_right₀ _ (by positivity)] at hb

/-- `x + y`. -/
def addK (e : ℕ) (xs ys : List ℕ) (k : List ℕ → Bool) : Bool :=
  force (Nat.pow 2 e) fun G => force (Nat.pow 2 (Nat.succ e)) fun G2 =>
  map2K G2 (fun x y => Nat.ble G (Nat.add x y)) (fun x y => Nat.sub (Nat.add x y) G) xs ys k

theorem addK_spec {p e : ℕ} {xs ys : List ℕ} {k : List ℕ → Bool} (h : addK e xs ys k = true) :
    ∃ out : List ℕ, out.length = xs.length ∧ Digits e out ∧
      (∀ i, i < xs.length → dec p e (at' out i) = dec p e (at' xs i) + dec p e (at' ys i)) ∧ k out = true := by
  obtain ⟨out, hlen, hdig, hout, hk⟩ := map2K_spec xs h
  refine ⟨out, hlen, hdig, fun i hi => ?_, hk⟩
  obtain ⟨hc, ho⟩ := hout i hi
  have hc := Nat.le_of_ble_eq_true hc
  change 2 ^ e ≤ at' xs i + at' ys i at hc
  change at' out i = at' xs i + at' ys i - 2 ^ e at ho
  unfold dec
  rw [ho, Nat.cast_sub hc]
  push_cast
  field_simp
  ring

/-- `c x + d y`, for a nonnegative grid number `c` and a digit `d`. -/
def lin2K (p e c d : ℕ) (xs ys : List ℕ) (k : List ℕ → Bool) : Bool :=
  force (Nat.pow 2 (Nat.succ e)) fun G2 =>
  force (Nat.add (Nat.pow 2 (Nat.add e e)) (Nat.pow 2 (Nat.add e p))) fun k1 =>
  force (Nat.shiftLeft (Nat.add c d) e) fun k2 =>
  map2K G2 (fun x y => Nat.ble (Nat.add (Nat.shiftLeft y e) k2) (Nat.add (Nat.add (Nat.mul c x) (Nat.mul d y)) k1))
    (fun x y => Nat.shiftRight (Nat.sub (Nat.add (Nat.add (Nat.mul c x) (Nat.mul d y)) k1)
      (Nat.add (Nat.shiftLeft y e) k2)) p) xs ys k

theorem lin2K_spec {p e c d : ℕ} {xs ys : List ℕ} {k : List ℕ → Bool} (h : lin2K p e c d xs ys k = true) :
    ∃ out : List ℕ, out.length = xs.length ∧ Digits e out ∧
      (∀ i, i < xs.length →
        dec p e (at' out i) ≤ c / 2 ^ p * dec p e (at' xs i) + dec p e d * dec p e (at' ys i) ∧
        c / 2 ^ p * dec p e (at' xs i) + dec p e d * dec p e (at' ys i) < dec p e (at' out i) + 1 / 2 ^ p) ∧
      k out = true := by
  obtain ⟨out, hlen, hdig, hout, hk⟩ := map2K_spec xs h
  refine ⟨out, hlen, hdig, fun i hi => ?_, hk⟩
  obtain ⟨hc, ho⟩ := hout i hi
  have hc := Nat.le_of_ble_eq_true hc
  change at' ys i <<< e + (c + d) <<< e ≤ c * at' xs i + d * at' ys i + (2 ^ (e + e) + 2 ^ (e + p)) at hc
  change at' out i = (c * at' xs i + d * at' ys i + (2 ^ (e + e) + 2 ^ (e + p)) -
    (at' ys i <<< e + (c + d) <<< e)) >>> p at ho
  rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq] at hc ho
  rw [Nat.shiftRight_eq_div_pow] at ho
  have hN : ((c * at' xs i + d * at' ys i + (2 ^ (e + e) + 2 ^ (e + p)) -
      (at' ys i * 2 ^ e + (c + d) * 2 ^ e) : ℕ) : ℝ) =
      (c / 2 ^ p * dec p e (at' xs i) + dec p e d * dec p e (at' ys i)) * 2 ^ (p + p) + 2 ^ (e + p) := by
    rw [Nat.cast_sub hc]
    push_cast
    unfold dec
    rw [pow_add 2 p p, pow_add 2 e e]
    field_simp
    ring
  have hb := floor_bounds ho hN
  rwa [mul_div_cancel_right₀ _ (by positivity)] at hb

end

end Transformer.Rotate90.CapriMini.Grid
