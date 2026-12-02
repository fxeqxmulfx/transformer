module

public import Transformer.Rotate90.CapriMicro.Grid.Layer

/-!
# The input and the scores of capri-micro on the grid

Source: the tied input `r_a + J r_b` and the tied readout `⟨x, r_q⟩` of
`Transformer.Rotate90.CapriMicro.CapriNorm`.

On a digit `D` with bias `G`, the negation is `2 G - D`, so `rotL` applies the quarter-turn
`J(u, v) = (-v, u)` to each pair of digits (`vec_rotL`), and `inputK` adds the two rows.
`scoresK` multiplies the final digits by the transposed table of rows and checks, with
`gapsK`, that the score of the answer `t` exceeds every other score by the margin `μ`
plus twice the error of a score. That error is at most `4096 ρ + 1` grid units: the
Euclidean radius `ρ` times the norm `4096` of a column of digits, and the rounding.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.Grid

open Transformer.Rotate90.CapriNano
open Finset Landscape.Neural

noncomputable section

/-- Entry `n` of a list, or `d`. -/
def nthL {α : Type} (d : α) (l : List α) : ℕ → α :=
  List.rec (motive := fun _ => ℕ → α) (fun _ => d)
    (fun a _ ih n => Nat.rec (motive := fun _ => α) a (fun m _ => ih m) n) l

theorem nthL_eq {α : Type} (d : α) (l : List α) : ∀ n, nthL d l n = l.getD n d := by
  induction l with
  | nil => exact fun n => by simp [nthL]
  | cons a l ih =>
    intro n
    cases n with
    | zero => rfl
    | succ n => exact ih n

/-- The quarter-turn `(u, v) ↦ (-v, u)` on each pair of digits, with `G2` twice the bias. -/
def rotL (G2 : ℕ) : List ℕ → List ℕ
  | u :: v :: t => Nat.sub G2 v :: u :: rotL G2 t
  | l => l

theorem rotL_pair (G2 : ℕ) (k : ℕ) : ∀ l : List ℕ, 2 * k + 1 < l.length →
    at' (rotL G2 l) (2 * k) = G2 - at' l (2 * k + 1) ∧ at' (rotL G2 l) (2 * k + 1) = at' l (2 * k) := by
  induction k with
  | zero =>
    intro l hl
    match l, hl with
    | u :: v :: t, _ => exact ⟨rfl, rfl⟩
  | succ k ih =>
    intro l hl
    match l, hl with
    | u :: v :: t, hl =>
      have h := ih t (by simp at hl; omega)
      rw [show 2 * (k + 1) = 2 * k + 1 + 1 by ring, show 2 * k + 1 + 1 + 1 = 2 * k + 1 + 1 + 1 from rfl]
      simp only [rotL, List.getD_cons_succ]
      exact h

theorem dec_reflect {p e D : ℕ} (h : D < 2 ^ (e + 1)) : dec p e (2 ^ (e + 1) - D) = -dec p e D := by
  unfold dec
  rw [Nat.cast_sub h.le]
  push_cast
  rw [pow_succ]
  ring

theorem vec_rotL {p : ℕ} {l : List ℕ} (hl : l.length = 16) (hd : Digits (p + 10) l)
    (i : CapriMini.Paired.Channel 8) :
    (vec p (rotL (2 ^ (p + 11)) l) : CapriMini.Paired.Channel 8 → ℝ) i = rotate90 (vec p l) i := by
  obtain ⟨k, c⟩ := i
  have hk8 : k.val < 8 := k.isLt
  have hk : 2 * k.val + 1 < l.length := by rw [hl]; omega
  obtain ⟨h₀, h₁⟩ := rotL_pair (2 ^ (p + 11)) k.val l hk
  fin_cases c
  · simp only [vec, idx_channel, rotate90]
    change dec p (p + 10) (at' (rotL (2 ^ (p + 11)) l) (2 * k.val + 0)) =
      -dec p (p + 10) (at' l (2 * k.val + 1))
    rw [add_zero, h₀]
    exact dec_reflect (hd _)
  · simp only [vec, idx_channel, rotate90]
    change dec p (p + 10) (at' (rotL (2 ^ (p + 11)) l) (2 * k.val + 1)) =
      dec p (p + 10) (at' l (2 * k.val + 0))
    rw [add_zero, h₁]

/-- The tied input `A + J B` of two rows of digits. -/
def inputK (p : ℕ) (A B : List ℕ) (k : List ℕ → Bool) : Bool :=
  lin2K p (Nat.add p 10) (Nat.pow 2 p) (Nat.add (Nat.pow 2 (Nat.add p 10)) (Nat.pow 2 p)) A
    (rotL (Nat.pow 2 (Nat.add p 11)) B) k

theorem inputK_near {p : ℕ} {A B : List ℕ} (hA : A.length = 16) (hB : B.length = 16) (hBd : Digits (p + 10) B) {k : List ℕ → Bool} (h : inputK p A B k = true) :
    ∃ X, Near p 4 X (fun i : CapriMini.Paired.Channel 8 => vec p A i + rotate90 (vec p B) i) ∧
      k X = true := by
  obtain ⟨out, hlen, hdig, hout, hk⟩ := lin2K_spec h
  refine ⟨out, ⟨hlen.trans hA, hdig, ?_⟩, hk⟩
  have hu := ulp_pos p
  have hone : ((Nat.pow 2 p : ℕ) : ℝ) / 2 ^ p = 1 := by
    rw [show Nat.pow 2 p = 2 ^ p from rfl, Nat.cast_pow, Nat.cast_ofNat, div_self (by positivity)]
  have hd : dec p (Nat.add p 10) (Nat.add (Nat.pow 2 (Nat.add p 10)) (Nat.pow 2 p)) = 1 := by
    change dec p (p + 10) (2 ^ (p + 10) + 2 ^ p) = 1
    unfold dec
    push_cast
    rw [add_sub_cancel_left, div_self (by positivity)]
  refine (nrm_le_four (ι := CapriMini.Paired.Channel 8) hu.le fun i => ?_).trans (by norm_num)
  obtain ⟨h₁, h₂⟩ := hout (idx i) (by rw [hA]; exact idx_lt i)
  rw [hone, hd, one_mul, one_mul] at h₁ h₂
  have e := vec_rotL hB hBd i
  change dec p (p + 10) (at' (rotL (2 ^ (p + 11)) B) (idx i)) = rotate90 (vec p B) i at e
  change dec p (p + 10) (at' out (idx i)) ≤ vec p A i +
    dec p (p + 10) (at' (rotL (2 ^ (p + 11)) B) (idx i)) at h₁
  change vec p A i + dec p (p + 10) (at' (rotL (2 ^ (p + 11)) B) (idx i)) <
    dec p (p + 10) (at' out (idx i)) + 1 / 2 ^ p at h₂
  rw [e] at h₁ h₂
  change |vec p A i + rotate90 (vec p B) i - dec p (p + 10) (at' out (idx i))| ≤ ulp p
  rw [abs_le, ulp]
  constructor <;> linarith

/-- All digits but the one at `t` are below `top` by more than `gap`. -/
def gapsK (t top gap : ℕ) (Z : List ℕ) : ℕ → Bool :=
  List.rec (motive := fun _ => ℕ → Bool) (fun _ => true)
    (fun z _ ih q => guard (Bool.rec (motive := fun _ => Bool) (Nat.ble (Nat.succ (Nat.add z gap)) top)
      true (Nat.beq q t)) (ih (Nat.succ q))) Z

theorem gapsK_spec {t top gap : ℕ} (Z : List ℕ) : ∀ {q : ℕ}, gapsK t top gap Z q = true →
    ∀ i, i < Z.length → q + i ≠ t → at' Z i + gap < top := by
  induction Z with
  | nil => exact fun _ i hi => absurd hi (Nat.not_lt_zero i)
  | cons z Z ih =>
    intro q h i hi hne
    obtain ⟨h₁, h⟩ := of_guard h
    cases i with
    | zero =>
      have hb : Nat.beq q t = false := by
        rw [← Bool.not_eq_true]
        exact fun hb => hne (Nat.eq_of_beq_eq_true hb)
      rw [hb] at h₁
      exact Nat.le_of_ble_eq_true h₁
    | succ i => exact ih h i (by simpa using hi) (by omega)

/-- The scores of 97 classes from the transposed table, and the margin of the answer `t`. -/
def scoresK (p : ℕ) (rows sums : List ℕ) (μ t ρ : ℕ) (X : List ℕ) : Bool :=
  linK p (Nat.add p 10) (Nat.add (Nat.mul 2 p) 32) X rows sums fun Z =>
  force (nthL 0 Z t) fun top =>
  gapsK t top (Nat.add (Nat.mul 2 (Nat.add (Nat.mul 4096 ρ) 1)) μ) Z 0

theorem scoresK_margin {p μ ρ : ℕ} {T : List (List ℕ)} {rows sums X : List ℕ}
    {x : CapriMini.Paired.Channel 8 → ℝ} (hT : IsMat p 16 97 T) (hP : Packed p 97 T rows sums)
    (hx : Near p ρ X x) {t : Fin 97} (h : scoresK p rows sums μ t.val ρ X = true) (q : Fin 97)
    (hq : q ≠ t) :
    μ * ulp p ≤ dense (matv p T : CapriMini.Paired.Channel 8 → Fin 97 → ℝ) x t -
      dense (matv p T : CapriMini.Paired.Channel 8 → Fin 97 → ℝ) x q := by
  obtain ⟨Z, hl, hd, hout, hk⟩ :=
    linK_matv (κ := CapriMini.Paired.Channel 8) (ι := Fin 97) hT hP hx.length hx.digits
      (by norm_num) h
  rw [force_eq, nthL_eq] at hk
  have hu := ulp_pos p
  have hcol (j : Fin 97) : nrm (fun i => (matv p T : CapriMini.Paired.Channel 8 → Fin 97 → ℝ) i j) ≤ 4096 := by
    have hrow (i : CapriMini.Paired.Channel 8) : Digits (p + 10) (row T (idx i)) := by
      rw [row, List.getD_eq_getElem _ _ (by rw [hT.length]; exact idx_lt i)]
      exact hT.digits _ (List.getElem_mem _)
    have := nrm_le_four (ι := CapriMini.Paired.Channel 8) (by norm_num)
      fun i => abs_dec_le (hrow i (idx j))
    exact this.trans (by norm_num)
  have herr (j : Fin 97) : |dense (matv p T : CapriMini.Paired.Channel 8 → Fin 97 → ℝ) x j -
      (vec p Z : Fin 97 → ℝ) j| ≤ (4096 * ρ + 1) * ulp p := by
    have e : dense (matv p T : CapriMini.Paired.Channel 8 → Fin 97 → ℝ) x j -
        dense (matv p T) (vec p X : CapriMini.Paired.Channel 8 → ℝ) j =
          ∑ i, (x i - vec p X i) * matv p T i j := by
      simp only [dense, ← sum_sub_distrib, sub_mul]
    have h₁ : |dense (matv p T : CapriMini.Paired.Channel 8 → Fin 97 → ℝ) x j -
        dense (matv p T) (vec p X : CapriMini.Paired.Channel 8 → ℝ) j| ≤ ρ * ulp p * 4096 := by
      rw [e]
      exact (abs_inner_le _ _).trans (mul_le_mul hx.near (hcol j) (nrm_nonneg _) (by positivity))
    have h₂ := hout j
    have := abs_sub_le (dense (matv p T : CapriMini.Paired.Channel 8 → Fin 97 → ℝ) x j)
      (dense (matv p T) (vec p X : CapriMini.Paired.Channel 8 → ℝ) j) ((vec p Z : Fin 97 → ℝ) j)
    linarith
  have hgap := gapsK_spec Z hk q.val (by rw [hl]; exact q.isLt)
    (by rw [zero_add]; exact fun e => hq (Fin.ext e))
  have hz : ((at' Z q.val + (2 * (4096 * ρ + 1) + μ) + 1 : ℕ) : ℝ) ≤ at' Z (t.val) := by
    exact_mod_cast hgap
  push_cast at hz
  have hv : (vec p Z : Fin 97 → ℝ) t - vec p Z q = ((at' Z t.val : ℝ) - at' Z q.val) * ulp p := by
    change dec p (p + 10) (at' Z t.val) - dec p (p + 10) (at' Z q.val) = _
    unfold dec ulp
    ring
  have hlow : (2 * (4096 * ρ + 1) + μ + 1) * ulp p ≤ (vec p Z : Fin 97 → ℝ) t - vec p Z q := by
    rw [hv]
    exact mul_le_mul_of_nonneg_right (by linarith) hu.le
  have ht := abs_le.1 (herr t)
  have hq' := abs_le.1 (herr q)
  nlinarith

end

end Transformer.Rotate90.CapriMicro.Grid
