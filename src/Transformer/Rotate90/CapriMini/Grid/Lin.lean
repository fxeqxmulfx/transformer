module

public import Transformer.Rotate90.CapriMini.Grid.Force
public import Mathlib.Basic.Real.Basic

/-!
# Linear maps on grid vectors

A real number is kept as a natural digit `D` with `p` fractional bits and
bias `2 ^ e`: its value is `(D - 2 ^ e) / 2 ^ p`, for `D < 2 ^ (e + 1)`.
`linK` combines packed vectors with such coefficients, removes the biases
and rounds each entry down to the grid.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Grid

open Finset

noncomputable section

/-- The value of a digit. -/
def dec (p e D : ℕ) : ℝ := ((D : ℝ) - 2 ^ e) / 2 ^ p

/-- Every entry of the list is a digit. -/
def Digits (e : ℕ) (l : List ℕ) : Prop := ∀ i, at' l i < 2 ^ (e + 1)

theorem Digits.nil (e : ℕ) : Digits e [] := fun i => by simp

theorem Digits.cons {e D : ℕ} {l : List ℕ} (hD : D < 2 ^ (e + 1)) (h : Digits e l) : Digits e (D :: l) := by
  intro i
  cases i with
  | zero => exact hD
  | succ i => exact h i

theorem Digits.tail {e D : ℕ} {l : List ℕ} (h : Digits e (D :: l)) : Digits e l := fun i => h (i + 1)

/-- Split a packed number into its slots, subtract the biases and round down. -/
def digitsK (p e b M G2 C sa : ℕ) (SX : List ℕ) : ℕ → (List ℕ → Bool) → Bool :=
  List.rec (motive := fun _ => ℕ → (List ℕ → Bool) → Bool) (fun _ k => k [])
    (fun s _ ih X k =>
      force (Nat.add (Nat.land X M) C) fun S =>
      force (Nat.shiftLeft (Nat.add s sa) e) fun gs =>
      guard (Nat.ble gs S) <|
      force (Nat.shiftRight (Nat.sub S gs) p) fun out =>
      guard (Nat.ble (Nat.succ out) G2) <|
      force (Nat.shiftRight X b) fun X' => ih X' fun l => k (List.cons out l)) SX

/-- The length of a list. -/
def lenL (as : List ℕ) : ℕ := List.rec (motive := fun _ => ℕ) 0 (fun _ _ ih => Nat.succ ih) as

theorem lenL_eq (as : List ℕ) : lenL as = as.length := by
  induction as with
  | nil => rfl
  | cons a as ih => exact congrArg Nat.succ ih

/-- `∑ a_k X_k` on the grid, for packed `X_k` whose digits sum to `SX`. -/
def linK (p e b : ℕ) (as Xs SX : List ℕ) (k : List ℕ → Bool) : Bool :=
  force (Nat.sub (Nat.pow 2 b) 1) fun M => force (Nat.pow 2 (Nat.succ e)) fun G2 =>
  force (dotP as Xs) fun X => force (sumL as) fun sa =>
  force (Nat.add (Nat.pow 2 (Nat.add e p)) (Nat.mul (lenL as) (Nat.pow 2 (Nat.add e e)))) fun C =>
  digitsK p e b M G2 C sa SX X k

private theorem digitsK_spec {p e b C sa : ℕ} (SX : List ℕ) : ∀ {f : ℕ → ℕ} {k : List ℕ → Bool},
    (∀ i, i < SX.length → f i < 2 ^ b) →
    digitsK p e b (2 ^ b - 1) (2 ^ (e + 1)) C sa SX (packF b SX.length f) k = true →
    ∃ out : List ℕ, out.length = SX.length ∧ Digits e out ∧
      (∀ i, i < SX.length → 2 ^ e * (at' SX i + sa) ≤ f i + C ∧
        at' out i = (f i + C - 2 ^ e * (at' SX i + sa)) / 2 ^ p) ∧ k out = true := by
  induction SX with
  | nil =>
    intro f k _ h
    exact ⟨[], rfl, Digits.nil e, fun i hi => absurd hi (Nat.not_lt_zero i), h⟩
  | cons s SX ih =>
    intro f k hf h
    have h0 : f 0 < 2 ^ b := hf 0 (by simp)
    change guard (Nat.ble ((s + sa) <<< e) ((packF b (SX.length + 1) f &&& (2 ^ b - 1)) + C))
      (guard (Nat.ble ((((packF b (SX.length + 1) f &&& (2 ^ b - 1)) + C - (s + sa) <<< e) >>> p) + 1) (2 ^ (e + 1)))
        (digitsK p e b (2 ^ b - 1) (2 ^ (e + 1)) C sa SX (packF b (SX.length + 1) f >>> b)
          fun l => k ((((packF b (SX.length + 1) f &&& (2 ^ b - 1)) + C - (s + sa) <<< e) >>> p) :: l))) = true at h
    rw [Nat.and_two_pow_sub_one_eq_mod, packF_mod h0, packF_shiftRight h0, Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow, mul_comm (s + sa)] at h
    obtain ⟨h₁, h⟩ := of_guard h
    obtain ⟨h₂, h⟩ := of_guard h
    obtain ⟨out, hlen, hdig, hout, hk⟩ := ih (f := fun i => f (i + 1))
      (fun i hi => hf (i + 1) (by simpa using hi)) h
    refine ⟨_ :: out, by simp [hlen], Digits.cons (Nat.le_of_ble_eq_true h₂) hdig, fun i hi => ?_, hk⟩
    cases i with
    | zero => exact ⟨Nat.le_of_ble_eq_true h₁, rfl⟩
    | succ i => exact hout i (by simpa using hi)

/-- A digit computed by a shift lies within one grid unit below the exact value. -/
theorem floor_bounds {p e N D : ℕ} {r : ℝ} (hD : D = N / 2 ^ p) (hN : (N : ℝ) = r + 2 ^ (e + p)) :
    dec p e D ≤ r / 2 ^ (p + p) ∧ r / 2 ^ (p + p) < dec p e D + 1 / 2 ^ p := by
  have hp : (0 : ℝ) < 2 ^ p := by positivity
  have hlo : (D : ℝ) * 2 ^ p ≤ N := by
    rw [hD]
    exact_mod_cast Nat.div_mul_le_self N (2 ^ p)
  have hhi : (N : ℝ) < (D + 1) * 2 ^ p := by
    have h := Nat.lt_mul_div_succ N (show 0 < 2 ^ p by positivity)
    rw [← hD, mul_comm] at h
    exact_mod_cast h
  rw [hN, pow_add] at hlo hhi
  unfold dec
  rw [pow_add]
  constructor
  · rw [div_le_div_iff₀ hp (by positivity)]
    nlinarith
  · rw [← add_div, div_lt_div_iff₀ (by positivity) hp]
    nlinarith

/-- Entry `i` of the exact combination. -/
def combR (p e : ℕ) (as : List ℕ) (xs : List (List ℕ)) (i : ℕ) : ℝ :=
  ∑ k ∈ range as.length, dec p e (at' as k) * dec p e (at' (xs.getD k []) i)

/-- Column sums of digits. -/
def colSum (n : ℕ) (xs : List (List ℕ)) (i : ℕ) : ℕ := ∑ k ∈ range n, at' (xs.getD k []) i

private theorem comb_bias {p e C : ℕ} {as : List ℕ} {xs : List (List ℕ)} {i s N : ℕ}
    (hs : s = colSum as.length xs i) (hC : C = 2 ^ (e + p) + as.length * 2 ^ (e + e))
    (hle : 2 ^ e * (s + sumL as) ≤ comb as xs i + C) (hN : N = comb as xs i + C - 2 ^ e * (s + sumL as)) :
    (N : ℝ) = combR p e as xs i * 2 ^ (p + p) + 2 ^ (e + p) := by
  have hp : (2 : ℝ) ^ p ≠ 0 := by positivity
  rw [hN, Nat.cast_sub hle, hs, hC, sumL_eq]
  push_cast
  unfold combR comb colSum dec
  push_cast
  have e1 : ∀ k, ((at' as k : ℝ) - 2 ^ e) / 2 ^ p * (((at' (xs.getD k []) i : ℝ) - 2 ^ e) / 2 ^ p) * 2 ^ (p + p) =
      (at' as k : ℝ) * at' (xs.getD k []) i - 2 ^ e * at' (xs.getD k []) i - 2 ^ e * at' as k + 2 ^ (e + e) := by
    intro k
    rw [pow_add, pow_add]
    field_simp
    ring
  rw [sum_mul, sum_congr rfl fun k _ => e1 k, sum_add_distrib, sum_sub_distrib, sum_sub_distrib, ← mul_sum,
    ← mul_sum, sum_const, card_range, nsmul_eq_mul]
  ring

private theorem comb_lt {e b K : ℕ} {as : List ℕ} {xs : List (List ℕ)} (hK : as.length ≤ K) (hb : K * 2 ^ (2 * e + 2) < 2 ^ b)
    (has : Digits e as) (hxs : ∀ x ∈ xs, Digits e x) (i : ℕ) : comb as xs i < 2 ^ b := by
  refine lt_of_le_of_lt ?_ hb
  have hterm : ∀ k ∈ range as.length, at' as k * at' (xs.getD k []) i ≤ 2 ^ (2 * e + 2) := by
    intro k _
    have hx : Digits e (xs.getD k []) := by
      by_cases hk : k < xs.length
      · rw [List.getD_eq_getElem _ _ hk]
        exact hxs _ (List.getElem_mem hk)
      · rw [List.getD_eq_default _ _ (by omega)]
        exact Digits.nil e
    calc at' as k * at' (xs.getD k []) i ≤ 2 ^ (e + 1) * 2 ^ (e + 1) := Nat.mul_le_mul (has k).le (hx i).le
      _ = 2 ^ (2 * e + 2) := by rw [← pow_add]; congr 1; omega
  refine (sum_le_card_nsmul _ _ _ hterm).trans ?_
  rw [card_range, smul_eq_mul]
  exact Nat.mul_le_mul_right _ hK

/-- `linK` returns the combination, rounded down to the grid. -/
theorem linK_spec {p e b n : ℕ} {as Xs SX : List ℕ} {xs : List (List ℕ)} {k : List ℕ → Bool}
    (hX : Xs = xs.map (pack b)) (hlen : xs.length = as.length) (hn : ∀ x ∈ xs, x.length = n)
    (hSX : SX.length = n) (hsum : ∀ i, i < n → at' SX i = colSum as.length xs i)
    (has : Digits e as) (hxs : ∀ x ∈ xs, Digits e x) (hb : as.length * 2 ^ (2 * e + 2) < 2 ^ b)
    (h : linK p e b as Xs SX k = true) :
    ∃ out : List ℕ, out.length = n ∧ Digits e out ∧
      (∀ i, i < n → dec p e (at' out i) ≤ combR p e as xs i ∧
        combR p e as xs i < dec p e (at' out i) + 1 / 2 ^ p) ∧ k out = true := by
  change digitsK p e b (2 ^ b - 1) (2 ^ (e + 1)) (2 ^ (e + p) + lenL as * 2 ^ (e + e)) (sumL as) SX (dotP as Xs) k = true at h
  rw [hX, dotP_pack b n as xs hlen hn, ← hSX, lenL_eq] at h
  obtain ⟨out, hol, hdig, hout, hk⟩ := digitsK_spec SX
    (fun i _ => comb_lt le_rfl hb has hxs i) h
  refine ⟨out, hol.trans hSX, hdig, fun i hi => ?_, hk⟩
  obtain ⟨hle, heq⟩ := hout i (hSX ▸ hi)
  have hN := comb_bias (p := p) (hsum i hi) rfl hle rfl
  have hb := floor_bounds heq hN
  have hpp : (2 : ℝ) ^ (p + p) ≠ 0 := by positivity
  rwa [mul_div_cancel_right₀ _ hpp] at hb

end

end Transformer.Rotate90.CapriMini.Grid
