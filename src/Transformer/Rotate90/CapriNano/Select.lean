module

public import Transformer.Rotate90.CapriNano.Gather
public import Transformer.Rotate90.CapriNano.Row

/-!
# The gradient of one row of the tied table on the grid

A token's gradient combines the normalized states with the token's
cotangents, and adds the input cotangents of the rows with that operand.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

/-- Add the vector `v` to a combination if `c` holds. -/
def addIf (p : ℕ) (c : Bool) (one : ℕ) (v as Xs s : List ℕ) (k : List ℕ → List ℕ → List ℕ → Bool) : Bool :=
  Bool.rec (motive := fun _ => Bool) (k as Xs s)
    (force (pack (Nat.add (Nat.mul 2 p) 32) v) fun X => zipAddK v s fun s => k (List.cons one as) (List.cons X Xs) s) c

/-- Add the input cotangents of the rows with the operand `q`. -/
def selK (p one q : ℕ) (as Xs s : List ℕ) (Rs : List RowOut) : (List ℕ → List ℕ → List ℕ → Bool) → Bool :=
  List.rec (motive := fun _ => (List ℕ → List ℕ → List ℕ → Bool) → Bool) (fun k => k as Xs s)
    (fun R _ ih k => ih fun as Xs s => addIf p (Nat.beq (RowOut.left R) q) one (RowOut.input R) as Xs s fun as Xs s =>
      addIf p (Nat.beq (RowOut.right R) q) one (RowOut.inputBack R) as Xs s k) Rs

/-- A combination of digit vectors with the data that `linK` uses. -/
structure Combo (p c : ℕ) (as Xs s : List ℕ) (M : List (List ℕ)) : Prop where
  mat : IsMat p M.length 32 M
  packed : Packed p 32 M Xs s
  length : as.length = M.length
  digits : Digits (p + 10) as
  small : M.length ≤ c

private theorem combR_cons (p e a : ℕ) (as : List ℕ) (x : List ℕ) (xs : List (List ℕ)) (i : ℕ) :
    combR p e (a :: as) (x :: xs) i = dec p e a * dec p e (at' x i) + combR p e as xs i := by
  unfold combR
  rw [List.length_cons, sum_range_succ', add_comm]
  rfl

private theorem dec_one (p : ℕ) : dec p (p + 10) (2 ^ (p + 10) + 2 ^ p) = 1 := by
  rw [dec_bias_add]
  push_cast
  exact two_pow_mul_ulp p

private theorem addIf_spec {p n : ℕ} {c : Bool} {v as Xs s : List ℕ} {M : List (List ℕ)} (hM : Combo p n as Xs s M)
    (hv : v.length = 32) (hvd : Digits (p + 10) v) {k : List ℕ → List ℕ → List ℕ → Bool}
    (h : addIf p c (2 ^ (p + 10) + 2 ^ p) v as Xs s k = true) :
    ∃ as' Xs' s' M', Combo p (n + 1) as' Xs' s' M' ∧ (∀ i, combR p (p + 10) as' M' i =
      combR p (p + 10) as M i + if c = true then dec p (p + 10) (at' v i) else 0) ∧ k as' Xs' s' = true := by
  cases c with
  | false =>
    refine ⟨as, Xs, s, M, ⟨hM.mat, hM.packed, hM.length, hM.digits, hM.small.trans (Nat.le_succ n)⟩, fun i => ?_, h⟩
    rw [ite_eq_right Bool.false_ne_true, add_zero]
  | true =>
    change force (pack (Nat.add (Nat.mul 2 p) 32) v) (fun X => zipAddK v s fun s =>
      k (List.cons (2 ^ (p + 10) + 2 ^ p) as) (List.cons X Xs) s) = true at h
    rw [force_eq] at h
    obtain ⟨s', hlen, hs', hk⟩ := zipAddK_spec v h
    have hone : 2 ^ (p + 10) + 2 ^ p < 2 ^ (p + 10 + 1) := by
      have : 2 ^ p < 2 ^ (p + 10) := Nat.pow_lt_pow_right (by norm_num) (by omega)
      have h2 : 2 ^ (p + 10 + 1) = 2 * 2 ^ (p + 10) := by rw [pow_succ, mul_comm]
      omega
    refine ⟨(2 ^ (p + 10) + 2 ^ p) :: as, pack (2 * p + 32) v :: Xs, s', v :: M, ⟨⟨rfl, ?_, ?_⟩, ⟨?_, hlen.trans hv, fun i hi => ?_⟩, congrArg Nat.succ hM.length,
      hM.digits.cons hone, Nat.succ_le_succ hM.small⟩, fun i => ?_, hk⟩
    · intro t ht
      rcases List.mem_cons.1 ht with rfl | ht
      · exact hv
      · exact hM.mat.width t ht
    · intro t ht
      rcases List.mem_cons.1 ht with rfl | ht
      · exact hvd
      · exact hM.mat.digits t ht
    · rw [List.map_cons, hM.packed.packs]
    · rw [hs' i (by omega), hM.packed.sums i hi, List.length_cons, colSum_cons]
    · rw [combR_cons, dec_one, one_mul, ite_eq_left rfl, add_comm]

/-- The value that a row adds to the gradient of token `q`, beyond the readout's part. -/
def inputValue (p q : ℕ) (R : RowOut) (i : ℕ) : ℝ :=
  (if R.left = q then dec p (p + 10) (at' R.input i) else 0) +
    if R.right = q then dec p (p + 10) (at' R.inputBack i) else 0

/-- The input cotangents of a row are lists of 32 digits. -/
def InputOk (p : ℕ) (R : RowOut) : Prop :=
  (R.input.length = 32 ∧ Digits (p + 10) R.input) ∧ R.inputBack.length = 32 ∧ Digits (p + 10) R.inputBack

theorem selK_spec {p n q : ℕ} {as Xs s : List ℕ} {M : List (List ℕ)} (hM : Combo p n as Xs s M) (Rs : List RowOut) :
    ∀ {k : List ℕ → List ℕ → List ℕ → Bool}, (∀ R ∈ Rs, InputOk p R) →
    selK p (2 ^ (p + 10) + 2 ^ p) q as Xs s Rs k = true →
    ∃ as' Xs' s' M', Combo p (n + 2 * Rs.length) as' Xs' s' M' ∧ (∀ i, combR p (p + 10) as' M' i =
      combR p (p + 10) as M i + (Rs.map fun R => inputValue p q R i).sum) ∧ k as' Xs' s' = true := by
  induction Rs with
  | nil => exact fun _ h => ⟨as, Xs, s, M, hM, fun i => by simp, h⟩
  | cons R Rs ih =>
    intro k hR h
    obtain ⟨hRl, hRr⟩ := hR R List.mem_cons_self
    obtain ⟨as₁, Xs₁, s₁, M₁, hM₁, hc₁, h⟩ := ih (fun R' hm => hR R' (List.mem_cons_of_mem _ hm)) h
    obtain ⟨as₂, Xs₂, s₂, M₂, hM₂, hc₂, h⟩ := addIf_spec hM₁ hRl.1 hRl.2 h
    obtain ⟨as₃, Xs₃, s₃, M₃, hM₃, hc₃, hk⟩ := addIf_spec hM₂ hRr.1 hRr.2 h
    refine ⟨as₃, Xs₃, s₃, M₃, ?_, fun i => ?_, hk⟩
    · rw [List.length_cons, Nat.mul_succ]
      exact hM₃
    · have hb (a : ℕ) : Nat.beq a q = true ↔ a = q := ⟨Nat.eq_of_beq_eq_true, fun h => h ▸ Nat.beq_refl a⟩
      rw [hc₃, hc₂, hc₁, List.map_cons, List.sum_cons, inputValue]
      simp only [hb]
      ring

/-- A checked combination. -/
theorem combo_row {p n : ℕ} {as Xs s r : List ℕ} {M : List (List ℕ)} (hM : Combo p n as Xs s M) (hn : n < 1024)
    (h : (linK p (Nat.add p 10) (Nat.add (Nat.mul 2 p) 32) as Xs s fun out => eqL out r) = true) :
    r.length = 32 ∧ Digits (p + 10) r ∧
      ∀ i, i < 32 → |combR p (p + 10) as M i - dec p (p + 10) (at' r i)| ≤ ulp p := by
  obtain ⟨out, hl, hd, hout, he⟩ := linK_spec (n := 32) hM.packed.packs hM.length.symm hM.mat.width hM.packed.length
    (by rw [hM.length]; exact hM.packed.sums) hM.digits hM.mat.digits (by
      rw [hM.length]
      exact slot_bound p (hM.small.trans_lt hn)) h
  rw [eqL_spec out he] at hl hd hout
  exact ⟨hl, hd, fun i hi => abs_floor (hout i hi)⟩

end

end Transformer.Rotate90.CapriNano
