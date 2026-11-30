module

public import Transformer.Rotate90.CapriNano.Near

/-!
# Matrices of digits, packed by rows and by columns

A matrix is a list of rows. `packK` packs each row into one number and
adds up the columns, which `linK` needs to remove the biases.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Finset Landscape.Neural

noncomputable section

/-- Row `i` of a list of rows. -/
abbrev row (A : List (List ℕ)) (i : ℕ) : List ℕ := A.getD i []

/-- Every entry is below `G2`, and there are `n` of them. -/
def digitsOk (n G2 : ℕ) (l : List ℕ) : Bool :=
  guard (Nat.beq (lenL l) n) (List.rec (motive := fun _ => Bool) true (fun d _ ih => guard (Nat.ble (Nat.succ d) G2) ih) l)

theorem digitsOk_spec {n e : ℕ} {l : List ℕ} (h : digitsOk n (2 ^ (e + 1)) l = true) :
    l.length = n ∧ Digits e l := by
  obtain ⟨h₁, h₂⟩ := of_guard h
  refine ⟨(lenL_eq l).symm.trans (Nat.eq_of_beq_eq_true h₁), ?_⟩
  clear h h₁
  induction l with
  | nil => exact Digits.nil e
  | cons d l ih =>
    obtain ⟨h₃, h₄⟩ := of_guard h₂
    exact (ih h₄).cons (Nat.le_of_ble_eq_true h₃)

/-- Entrywise sums of two lists of the same length. -/
def zipAddK (xs : List ℕ) : List ℕ → (List ℕ → Bool) → Bool :=
  List.rec (motive := fun _ => List ℕ → (List ℕ → Bool) → Bool) (fun _ k => k [])
    (fun x _ ih ys k => List.rec (motive := fun _ => Bool) false (fun y yt _ =>
      force (Nat.add x y) fun s => ih yt fun l => k (List.cons s l)) ys) xs

theorem zipAddK_spec (xs : List ℕ) : ∀ {ys : List ℕ} {k : List ℕ → Bool}, zipAddK xs ys k = true →
    ∃ out : List ℕ, out.length = xs.length ∧ (∀ i, i < xs.length → at' out i = at' xs i + at' ys i) ∧ k out = true := by
  induction xs with
  | nil => exact fun h => ⟨[], rfl, fun i hi => absurd hi (Nat.not_lt_zero i), h⟩
  | cons x xs ih =>
    intro ys k h
    cases ys with
    | nil => exact absurd h Bool.false_ne_true
    | cons y ys =>
      change force (Nat.add x y) (fun s => zipAddK xs ys fun l => k (List.cons s l)) = true at h
      rw [force_eq] at h
      obtain ⟨out, hlen, hout, hk⟩ := ih h
      refine ⟨_, by simp [hlen], fun i hi => ?_, hk⟩
      cases i with
      | zero => rfl
      | succ i => exact hout i (by simpa using hi)

/-- `n` zeros. -/
def zerosL (n : ℕ) : List ℕ := Nat.rec (motive := fun _ => List ℕ) [] (fun _ ih => List.cons 0 ih) n

theorem zerosL_spec (n : ℕ) : (zerosL n).length = n ∧ ∀ i, at' (zerosL n) i = 0 := by
  induction n with
  | zero => exact ⟨rfl, fun i => by simp [zerosL]⟩
  | succ n ih =>
    refine ⟨congrArg Nat.succ ih.1, fun i => ?_⟩
    cases i with
    | zero => rfl
    | succ i => exact ih.2 i

/-- The packed rows and the column sums. -/
def packK (p n : ℕ) (A : List (List ℕ)) : (List ℕ → List ℕ → Bool) → Bool :=
  List.rec (motive := fun _ => (List ℕ → List ℕ → Bool) → Bool) (fun k => k [] (zerosL n))
    (fun r _ ih k => guard (digitsOk n (Nat.pow 2 (Nat.add p 11)) r) <| ih fun Xs s =>
      force (pack (Nat.add (Nat.mul 2 p) 32) r) fun X => zipAddK r s fun s => k (List.cons X Xs) s) A

/-- A matrix of digits with `m` rows of `n` entries. -/
structure IsMat (p m n : ℕ) (A : List (List ℕ)) : Prop where
  length : A.length = m
  width : ∀ r ∈ A, r.length = n
  digits : ∀ r ∈ A, Digits (p + 10) r

/-- The packed rows and column sums of a matrix. -/
structure Packed (p n : ℕ) (A : List (List ℕ)) (Xs s : List ℕ) : Prop where
  packs : Xs = A.map (pack (2 * p + 32))
  length : s.length = n
  sums : ∀ i, i < n → at' s i = colSum A.length A i

theorem colSum_cons (n : ℕ) (r : List ℕ) (A : List (List ℕ)) (i : ℕ) :
    colSum (n + 1) (r :: A) i = at' r i + colSum n A i := by
  unfold colSum
  rw [sum_range_succ', add_comm]
  rfl

theorem packK_spec {p n : ℕ} (A : List (List ℕ)) : ∀ {k : List ℕ → List ℕ → Bool}, packK p n A k = true →
    ∃ Xs s, IsMat p A.length n A ∧ Packed p n A Xs s ∧ k Xs s = true := by
  induction A with
  | nil =>
    intro k h
    refine ⟨[], zerosL n, ⟨rfl, by simp, by simp⟩, ⟨rfl, (zerosL_spec n).1, fun i _ => ?_⟩, h⟩
    rw [(zerosL_spec n).2]
    rfl
  | cons r A ih =>
    intro k h
    obtain ⟨hr, h⟩ := of_guard h
    obtain ⟨Xs, s, hA, hP, h⟩ := ih h
    rw [force_eq] at h
    obtain ⟨out, hlen, hout, hk⟩ := zipAddK_spec r h
    obtain ⟨hrn, hrd⟩ := digitsOk_spec hr
    refine ⟨_, out, ⟨rfl, ?_, ?_⟩, ⟨?_, hlen.trans hrn, fun i hi => ?_⟩, hk⟩
    · intro t ht
      rcases List.mem_cons.1 ht with rfl | ht
      · exact hrn
      · exact hA.width t ht
    · intro t ht
      rcases List.mem_cons.1 ht with rfl | ht
      · exact hrd
      · exact hA.digits t ht
    · rw [List.map_cons, hP.packs]
      rfl
    · rw [hout i (by omega), hP.sums i hi, List.length_cons, colSum_cons]

/-- The first entries of the rows, and the rest of each row. -/
def headsK (A : List (List ℕ)) : (List ℕ → List (List ℕ) → Bool) → Bool :=
  List.rec (motive := fun _ => (List ℕ → List (List ℕ) → Bool) → Bool) (fun k => k [] [])
    (fun r _ ih k => List.rec (motive := fun _ => Bool) false
      (fun h t _ => ih fun hs ts => k (List.cons h hs) (List.cons t ts)) r) A

/-- The first `n` columns. -/
def columnsK (n : ℕ) : List (List ℕ) → (List (List ℕ) → Bool) → Bool :=
  Nat.rec (motive := fun _ => List (List ℕ) → (List (List ℕ) → Bool) → Bool) (fun _ k => k [])
    (fun _ ih A k => headsK A fun hs ts => ih ts fun cols => k (List.cons hs cols)) n

private theorem headsK_spec (A : List (List ℕ)) : ∀ {k : List ℕ → List (List ℕ) → Bool}, headsK A k = true →
    ∃ hs ts, hs.length = A.length ∧ ts.length = A.length ∧
      (∀ i, i < A.length → at' hs i = at' (row A i) 0 ∧ ∀ j, at' (row ts i) j = at' (row A i) (j + 1)) ∧
      k hs ts = true := by
  induction A with
  | nil => exact fun h => ⟨[], [], rfl, rfl, fun i hi => absurd hi (Nat.not_lt_zero i), h⟩
  | cons r A ih =>
    intro k h
    cases r with
    | nil => exact absurd h Bool.false_ne_true
    | cons a r =>
      obtain ⟨hs, ts, h₁, h₂, h₃, hk⟩ := ih h
      refine ⟨a :: hs, r :: ts, by simp [h₁], by simp [h₂], fun i hi => ?_, hk⟩
      cases i with
      | zero => exact ⟨rfl, fun j => rfl⟩
      | succ i => exact h₃ i (by simpa using hi)

theorem columnsK_spec (n : ℕ) : ∀ {A : List (List ℕ)} {k : List (List ℕ) → Bool}, columnsK n A k = true →
    ∃ cols, cols.length = n ∧ (∀ j, j < n → (row cols j).length = A.length ∧
      ∀ i, i < A.length → at' (row cols j) i = at' (row A i) j) ∧ k cols = true := by
  induction n with
  | zero => exact fun h => ⟨[], rfl, fun j hj => absurd hj (Nat.not_lt_zero j), h⟩
  | succ n ih =>
    intro A k h
    obtain ⟨hs, ts, h₁, h₂, h₃, h⟩ := headsK_spec A h
    obtain ⟨cols, hlen, hcols, hk⟩ := ih h
    refine ⟨hs :: cols, by simp [hlen], fun j hj => ?_, hk⟩
    cases j with
    | zero => exact ⟨h₁, fun i hi => (h₃ i hi).1⟩
    | succ j =>
      obtain ⟨hl, hc⟩ := hcols j (by omega)
      rw [h₂] at hl hc
      exact ⟨hl, fun i hi => (hc i hi).trans ((h₃ i hi).2 j)⟩

end

end Transformer.Rotate90.CapriNano
