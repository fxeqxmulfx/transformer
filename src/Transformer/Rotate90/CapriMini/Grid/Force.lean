module

public import Mathlib.Algebra.BigOperators.Intervals
public import Mathlib.Algebra.BigOperators.Ring.Finset
public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Data.List.GetD
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.GCongr
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring

/-!
# Natural-number programs for the kernel

The grid replay runs by reduction in Lean's kernel, whose natural-number
operations are exact and fast on numbers of many bits. A program is
written in continuation-passing style over lists of naturals. `force`
makes the kernel evaluate a number once before the rest of the program
uses it, and a failed `guard` gives `false`. The recursions use the
recursors themselves, so a step of a program is a step of the kernel.

A vector of naturals below `2 ^ b` is packed into one number with a slot
of `b` bits for each entry.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Grid

open Finset

noncomputable section

/-- Evaluate `x`, then continue with the term, whose numeral the kernel keeps. -/
def force (x : ℕ) (k : ℕ → Bool) : Bool :=
  Bool.rec (motive := fun _ => Bool) false (k x) (Nat.ble 0 x)

theorem force_eq (x : ℕ) (k : ℕ → Bool) : force x k = k x := by
  unfold force
  rw [Nat.ble_eq_true_of_le (Nat.zero_le x)]

/-- Continue only if `c` holds. -/
def guard (c k : Bool) : Bool := Bool.rec (motive := fun _ => Bool) false k c

theorem of_guard {c k : Bool} (h : guard c k = true) : c = true ∧ k = true := by
  cases c
  · exact absurd h Bool.false_ne_true
  · exact ⟨rfl, h⟩

/-- A choice between two numbers. -/
def pick (c : Bool) (a b : ℕ) : ℕ := Bool.rec (motive := fun _ => ℕ) b a c

theorem pick_eq (c : Bool) (a b : ℕ) : pick c a b = if c = true then a else b := by
  cases c <;> rfl

/-- `∑ a_k X_k`. -/
def dotP (as : List ℕ) : List ℕ → ℕ :=
  List.rec (motive := fun _ => List ℕ → ℕ) (fun _ => 0)
    (fun a _ ih Xs => List.rec (motive := fun _ => ℕ) 0 (fun X Xt _ => Nat.add (Nat.mul a X) (ih Xt)) Xs) as

/-- `∑ a_k`. -/
def sumL (as : List ℕ) : ℕ := List.rec (motive := fun _ => ℕ) 0 (fun a _ ih => Nat.add a ih) as

/-- The entries of a list in slots of `b` bits. -/
def pack (b : ℕ) (as : List ℕ) : ℕ :=
  List.rec (motive := fun _ => ℕ) 0 (fun a _ ih => Nat.add a (Nat.shiftLeft ih b)) as

/-- An entry of a list as a function on all indices. -/
abbrev at' (l : List ℕ) (i : ℕ) : ℕ := l.getD i 0

private theorem dotP_cons (a X : ℕ) (as Xs : List ℕ) : dotP (a :: as) (X :: Xs) = a * X + dotP as Xs := rfl

theorem dotP_eq (as : List ℕ) : ∀ Xs : List ℕ, Xs.length = as.length →
    dotP as Xs = ∑ k ∈ range as.length, at' as k * at' Xs k := by
  induction as with
  | nil => intro Xs _; simp [dotP]
  | cons a as ih =>
    intro Xs hXs
    cases Xs with
    | nil => simp at hXs
    | cons X Xs =>
      rw [dotP_cons, ih Xs (by simpa using hXs), List.length_cons, sum_range_succ', add_comm]
      simp

private theorem sumL_cons (a : ℕ) (as : List ℕ) : sumL (a :: as) = a + sumL as := rfl

theorem sumL_eq (as : List ℕ) : sumL as = ∑ k ∈ range as.length, at' as k := by
  induction as with
  | nil => rfl
  | cons a as ih =>
    rw [sumL_cons, ih, List.length_cons, sum_range_succ', add_comm]
    simp

/-- A packed number as a sum over its slots. -/
def packF (b n : ℕ) (f : ℕ → ℕ) : ℕ := ∑ i ∈ range n, f i * 2 ^ (b * i)

theorem packF_succ (b n : ℕ) (f : ℕ → ℕ) :
    packF b (n + 1) f = f 0 + 2 ^ b * packF b n (fun i => f (i + 1)) := by
  rw [packF, sum_range_succ', packF, mul_sum, add_comm]
  congr 1
  · simp
  · refine sum_congr rfl fun i _ => ?_
    rw [mul_add, mul_one, pow_add]
    ring

private theorem pack_cons (b a : ℕ) (as : List ℕ) : pack b (a :: as) = a + 2 ^ b * pack b as := by
  change a + pack b as <<< b = _
  rw [Nat.shiftLeft_eq, mul_comm]

private theorem pack_eq (b : ℕ) (as : List ℕ) : pack b as = packF b as.length (at' as) := by
  induction as with
  | nil => rfl
  | cons a as ih =>
    rw [pack_cons, ih, List.length_cons, packF_succ]
    rfl

/-- A packed number's first entry and the rest. -/
theorem packF_mod {b n : ℕ} {f : ℕ → ℕ} (h : f 0 < 2 ^ b) : packF b (n + 1) f % 2 ^ b = f 0 := by
  rw [packF_succ, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt h]

theorem packF_shiftRight {b n : ℕ} {f : ℕ → ℕ} (h : f 0 < 2 ^ b) :
    packF b (n + 1) f >>> b = packF b n (fun i => f (i + 1)) := by
  rw [packF_succ, Nat.shiftRight_eq_div_pow, Nat.add_mul_div_left _ _ (by positivity),
    Nat.div_eq_of_lt h, zero_add]

/-- Entry `i` of the combination of vectors `xs` with coefficients `as`. -/
def comb (as : List ℕ) (xs : List (List ℕ)) (i : ℕ) : ℕ :=
  ∑ k ∈ range as.length, at' as k * at' (xs.getD k []) i

theorem dotP_pack (b n : ℕ) (as : List ℕ) : ∀ xs : List (List ℕ), xs.length = as.length →
    (∀ x ∈ xs, x.length = n) → dotP as (xs.map (pack b)) = packF b n (comb as xs) := by
  induction as with
  | nil => intro xs _ _; simp [dotP, packF, comb]
  | cons a as ih =>
    intro xs hxs hn
    cases xs with
    | nil => simp at hxs
    | cons x xs =>
      rw [List.map_cons, dotP_cons, ih xs (by simpa using hxs) fun y hy => hn y (List.mem_cons_of_mem _ hy),
        pack_eq, hn x List.mem_cons_self]
      unfold packF
      rw [mul_sum, ← sum_add_distrib]
      refine sum_congr rfl fun i _ => ?_
      unfold comb
      rw [List.length_cons, sum_range_succ', add_comm, ← mul_assoc, ← add_mul]
      simp

end

end Transformer.Rotate90.CapriMini.Grid
