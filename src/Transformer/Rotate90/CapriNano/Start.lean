module

public import Transformer.Rotate90.CapriNano.Draw
public import Transformer.Rotate90.CapriNano.UpdateSound

/-!
# The initial weights on the grid

The table and the matrices are 225 consecutive rows of the weight stream,
each of sixteen pairs.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural Transformer.Grokking.AdamW

noncomputable section

/-- Consecutive pairs of entries from pair `k`, with their claimed radii. -/
def drawsK (p N s : ℕ) (us : List (List ℕ)) (Rs : List ℕ) : ℕ → List ℕ → Bool :=
  List.rec (motive := fun _ => ℕ → List ℕ → Bool)
    (fun _ row => List.rec (motive := fun _ => Bool) true (fun _ _ _ => false) row)
    (fun R _ ih k row => List.rec (motive := fun _ => Bool) false (fun a t _ => List.rec (motive := fun _ => Bool) false
      (fun b t _ => guard (pairK p N s us k R a b) (force (Nat.succ k) fun k => ih k t)) t) row) Rs

private theorem drawsK_spec {p N s D : ℕ} (hp : 64 ≤ p) (hs : 1 ≤ s)
    (hN : 2 ^ (p + (s + 7) + 8) ≤ (N + 1).factorial * 2 ^ (s * (N + 1))) (hD : 4 * D + 1 ≤ 2 ^ 19) {us : List (List ℕ)}
    (hus : UnitsNear p D 0 us) (hl : us.length = 23) (Rs : List ℕ) : ∀ {k : ℕ} {row : List ℕ}, drawsK p N s us Rs k row = true →
    row.length = 2 * Rs.length ∧ ∀ i, i < row.length → EntryNear p (2 * k + i) (at' row i) := by
  induction Rs with
  | nil =>
    intro k row h
    cases row with
    | nil => exact ⟨rfl, fun i hi => absurd hi (Nat.not_lt_zero i)⟩
    | cons a t => exact absurd h Bool.false_ne_true
  | cons R Rs ih =>
    intro k row h
    match row, h with
    | [], h => exact absurd h Bool.false_ne_true
    | [_], h => exact absurd h Bool.false_ne_true
    | a :: b :: t, h =>
      obtain ⟨h₁, h⟩ := of_guard h
      rw [force_eq] at h
      obtain ⟨ha, hb⟩ := pairK_spec hp hs hN hD hus hl h₁
      obtain ⟨hlen, hi⟩ := ih h
      refine ⟨by rw [List.length_cons, List.length_cons, hlen, List.length_cons]; ring, fun i hlt => ?_⟩
      match i with
      | 0 => exact ha
      | 1 => exact hb
      | i + 2 =>
        have := hi i (by rw [List.length_cons, List.length_cons] at hlt; omega)
        rw [show 2 * Nat.succ k + i = 2 * k + (i + 2) by rw [Nat.succ_eq_add_one]; ring] at this
        exact this

/-- The row `r` of the weight stream. -/
def SeedRow (p r : ℕ) (v : List ℕ) : Prop := v.length = 32 ∧ ∀ i, i < 32 → EntryNear p (32 * r + i) (at' v i)

/-- The first rows of the stream from `r`. -/
def SeedRows (p r : ℕ) (A : List (List ℕ)) : Prop := ∀ i (hi : i < A.length), SeedRow p (r + i) A[i]

theorem SeedRows.nil (p r : ℕ) : SeedRows p r [] := fun i hi => absurd hi (Nat.not_lt_zero i)

theorem SeedRows.cons {p r : ℕ} {v : List ℕ} {A : List (List ℕ)} (h : SeedRow p r v) (hA : SeedRows p (r + 1) A) :
    SeedRows p r (v :: A) := fun i hi => by
  cases i with
  | zero => exact h
  | succ i =>
    have := hA i (by simpa using hi)
    rw [show r + 1 + i = r + (i + 1) by ring] at this
    exact this

theorem SeedRows.at {p r : ℕ} {A : List (List ℕ)} (h : SeedRows p r A) {i : ℕ} (hi : i < A.length) : SeedRow p (r + i) (row A i) := by
  unfold row
  rw [List.getD_eq_getElem _ _ hi]
  exact h i hi

/-- The constants of the starting checks. -/
def seedK (p N s : ℕ) (us : List (List ℕ)) : Bool :=
  force (Nat.pow 2 (Nat.add p 10)) fun G => force (Nat.add G (Nat.pow 2 p)) fun G1 =>
  guard (Nat.ble 64 p) <| guard (Nat.ble 1 s) <|
  guard (Nat.ble (Nat.pow 2 (Nat.add (Nat.add p (Nat.add s 7)) 8)) (Nat.mul (factN (Nat.succ N)) (Nat.pow 2 (Nat.mul s (Nat.succ N))))) <|
  guard (Nat.beq (List.rec (motive := fun _ => ℕ) 0 (fun _ _ ih => Nat.succ ih) us) 22) <| chainK p us (List.cons G (List.cons G1 []))

/-- The checked constants. -/
structure SeedData (p N s : ℕ) (us : List (List ℕ)) : Prop where
  large : 64 ≤ p
  pos : 1 ≤ s
  degree : 2 ^ (p + (s + 7) + 8) ≤ (N + 1).factorial * 2 ^ (s * (N + 1))
  length : us.length = 22
  units : UnitsNear p 30976 0 ([2 ^ (p + 10), 2 ^ (p + 10) + 2 ^ p] :: us)

theorem seedK_spec {p N s : ℕ} {us : List (List ℕ)} (h : seedK p N s us = true) : SeedData p N s us := by
  simp only [seedK, force_eq] at h
  obtain ⟨h₁, h⟩ := of_guard h
  obtain ⟨h₂, h⟩ := of_guard h
  obtain ⟨h₃, h⟩ := of_guard h
  obtain ⟨h₄, h⟩ := of_guard h
  have hlen := Nat.eq_of_beq_eq_true h₄
  rw [length_rec] at hlen
  have h₃' := Nat.le_of_ble_eq_true h₃
  rw [factN_eq] at h₃'
  have hlt : 2 ^ (p + 10) + 2 ^ p < 2 ^ (p + 11) := by
    have : 2 ^ p < 2 ^ (p + 10) := Nat.pow_lt_pow_right (by norm_num) (by omega)
    rw [show p + 11 = p + 10 + 1 by ring, pow_succ 2 (p + 10)]
    omega
  have h0 : RotNear p 0 0 [2 ^ (p + 10), 2 ^ (p + 10) + 2 ^ p] (Real.pi / 2 ^ 1) := by
    rw [pow_one]
    refine ⟨rfl, ((Digits.nil _).cons hlt).cons (Nat.pow_lt_pow_right (by norm_num) (by omega)), ?_, ?_⟩
    · change |Real.cos _ - dec p (p + 10) (2 ^ (p + 10))| ≤ _
      rw [Real.cos_pi_div_two, dec_bias, sub_self, abs_zero, Nat.cast_zero, zero_mul]
    · change |Real.sin _ - dec p (p + 10) (2 ^ (p + 10) + 2 ^ p)| ≤ _
      rw [Real.sin_pi_div_two, dec_unit, sub_self, abs_zero, Nat.cast_zero, zero_mul]
  have hchain := chainK_spec us (n := 1) (m := 0) h0 h
  refine ⟨Nat.le_of_ble_eq_true h₁, Nat.le_of_ble_eq_true h₂, h₃', hlen, fun i hi => ?_⟩
  cases i with
  | zero => exact h0.mono (by norm_num) (by norm_num)
  | succ i =>
    have hi' : i < us.length := by simpa using hi
    have := hchain i hi'
    rw [show 1 + 1 + i = 0 + 1 + (i + 1) by ring] at this
    refine this.mono (by omega) ?_
    have : 0 + 1 + i ≤ 22 := by omega
    calc 64 * (0 + 1 + i) ^ 2 ≤ 64 * 22 ^ 2 := by gcongr
      _ = 30976 := by norm_num

/-- One row of the weight stream. -/
def rowStartK (p N s : ℕ) (us : List (List ℕ)) (r : ℕ) (Rs v : List ℕ) : Bool :=
  force (Nat.pow 2 (Nat.add p 10)) fun G => force (Nat.add G (Nat.pow 2 p)) fun G1 =>
  guard (Nat.beq (lenL Rs) 16) <| force (Nat.mul 16 r) fun k => drawsK p N s (List.cons (List.cons G (List.cons G1 [])) us) Rs k v

theorem rowStartK_spec {p N s r : ℕ} {us : List (List ℕ)} {Rs v : List ℕ} (hS : SeedData p N s us)
    (h : rowStartK p N s us r Rs v = true) : SeedRow p r v := by
  simp only [rowStartK, force_eq] at h
  obtain ⟨h₁, h⟩ := of_guard h
  have hlen := Nat.eq_of_beq_eq_true h₁
  rw [lenL_eq] at hlen
  obtain ⟨hl, hi⟩ := drawsK_spec hS.large hS.pos hS.degree (D := 30976) (by norm_num) hS.units
    (by rw [List.length_cons, hS.length]) Rs h
  rw [hlen] at hl
  refine ⟨hl, fun i hlt => ?_⟩
  have := hi i (by omega)
  rw [show 2 * Nat.mul 16 r + i = 32 * r + i by rw [Nat.mul_eq]; ring] at this
  exact this

end

end Transformer.Rotate90.CapriNano
