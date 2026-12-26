module

public import Transformer.TwoBases.TablePrice.PackedStretch

/-!
# What a character gets out of a matrix, and how much two rows share

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `RecordedReal.lean`.
The rows of a table are numbered by the remainders modulo 97. At a *lag* each row meets the one so
many places on.

* `waveTotal middle table`: the sums of the products at each lag, how far they are from one number,
  added up. No character but the trivial one gets more out of the table (`size_wave_sq_le`).
* `overlapsBelow limit table`: no two different rows have products that sum to more than `limit`
  (`square_le_of_overlaps`).
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

/-- The rows of one list against those of another, each with the one at its place. -/
def lagSum (slot : ℕ) : List ℕ → List ℕ → ℕ
  | [], _ => 0
  | _ :: _, [] => 0
  | row :: rows, other :: others => Nat.add (meet slot row other) (lagSum slot rows others)

/-- How far two numbers are apart. -/
def distance (first second : ℕ) : ℕ := Nat.add (Nat.sub first second) (Nat.sub second first)

/-- How far the sums at the next lags are from one number, added up. -/
def lagTotal (slot middle : ℕ) (ahead : List ℕ) : ℕ → List ℕ → ℕ
  | 0, _ => 0
  | _ + 1, [] => 0
  | count + 1, row :: rows =>
      Nat.add (strictly (fun total => distance total middle) (lagSum slot ahead (row :: rows)))
        (lagTotal slot middle ahead count rows)

/-- No row of one list meets the row at its place in the other by more than `limit`. -/
def lagBelow (slot limit : ℕ) : List ℕ → List ℕ → Bool
  | [], _ => true
  | _ :: _, [] => true
  | row :: rows, other :: others =>
      Nat.ble (meet slot row other) limit && lagBelow slot limit rows others

/-- The same at the next lags. -/
def lagsBelow (slot limit : ℕ) (ahead : List ℕ) : ℕ → List ℕ → Bool
  | 0, _ => true
  | _ + 1, [] => true
  | count + 1, row :: rows =>
      lagBelow slot limit ahead (row :: rows) && lagsBelow slot limit ahead count rows

/-- The packed rows of a table, and once more packed backward, twice around from a first one. -/
def around {A : Type} (table : ℕ → ℕ → ℕ) (first count : ℕ) (use : List ℕ → List ℕ → A) : A :=
  forEach (fun row => forward (Nat.pow 2 76) (table row) places) places fun ahead =>
    forEach (fun row => backward (Nat.pow 2 76) (table (Nat.mod row 97)) places 0)
      (List.range' first count) fun back => use ahead back

/-- **The sums at all lags**, how far they are from `middle`, added up. -/
def waveTotal (middle : ℕ) (table : ℕ → ℕ → ℕ) : ℕ :=
  around table 0 194 fun ahead back => lagTotal 76 middle ahead 97 back

/-- **No two different rows share more than `limit`.** -/
def overlapsBelow (limit : ℕ) (table : ℕ → ℕ → ℕ) : Bool :=
  around table 1 193 fun ahead back => lagsBelow 76 limit ahead 96 back

/-! ## What the kernel works out -/

lemma lagSum_eq {slot : ℕ} (value change : ℕ → ℕ) : ∀ (count more first second : ℕ),
    lagSum slot ((List.range' first count).map value)
        ((List.range' second (count + more)).map change) =
      ∑ place ∈ range count, meet slot (value (first + place)) (change (second + place))
  | 0, _, _, _ => rfl
  | count + 1, more, first, second => by
      rw [show count + 1 + more = count + more + 1 by ring, List.range'_succ, List.range'_succ,
        List.map_cons, List.map_cons, lagSum, lagSum_eq value change count more, sum_range_succ',
        Nat.add_eq, add_zero, add_zero, add_comm]
      refine congrArg (· + _) (sum_congr rfl fun place _ => ?_)
      rw [show first + 1 + place = first + (place + 1) by ring,
        show second + 1 + place = second + (place + 1) by ring]

lemma lagTotal_eq {slot middle : ℕ} (value change : ℕ → ℕ) (width : ℕ) :
    ∀ (count first : ℕ), lagTotal slot middle ((List.range' 0 width).map value) count
        ((List.range' first (count + width)).map change) =
      ∑ lag ∈ range count, distance (∑ place ∈ range width,
        meet slot (value place) (change (first + lag + place))) middle
  | 0, _ => rfl
  | count + 1, first => by
      have all := lagSum_eq (slot := slot) value change width (count + 1) 0 first
      rw [show width + (count + 1) = count + width + 1 by ring, List.range'_succ,
        List.map_cons] at all
      rw [show count + 1 + width = count + width + 1 by ring, List.range'_succ, List.map_cons,
        lagTotal, strictly_eq, all, lagTotal_eq value change width count, sum_range_succ',
        Nat.add_eq, add_comm]
      simp only [zero_add, add_zero]
      refine congrArg (· + _) (sum_congr rfl fun lag _ => ?_)
      simp only [show ∀ place, first + 1 + lag + place = first + (lag + 1) + place by
        intro place; ring]

lemma le_of_lagBelow {slot limit : ℕ} (value change : ℕ → ℕ) : ∀ (count more first second : ℕ),
    lagBelow slot limit ((List.range' first count).map value)
        ((List.range' second (count + more)).map change) = true →
      ∀ place < count, meet slot (value (first + place)) (change (second + place)) ≤ limit
  | 0, _, _, _, _, place, inside => absurd inside (Nat.not_lt_zero place)
  | count + 1, more, first, second, all, place, inside => by
      rw [show count + 1 + more = count + more + 1 by ring, List.range'_succ, List.range'_succ,
        List.map_cons, List.map_cons, lagBelow, Bool.and_eq_true, Nat.ble_eq] at all
      rcases place with _ | place
      · exact all.1
      · have h := le_of_lagBelow value change count more (first + 1) (second + 1) all.2 place
          (Nat.lt_of_succ_lt_succ inside)
        rwa [show first + 1 + place = first + (place + 1) by ring,
          show second + 1 + place = second + (place + 1) by ring] at h

lemma le_of_lagsBelow {slot limit : ℕ} (value change : ℕ → ℕ) (width : ℕ) :
    ∀ (count first : ℕ), lagsBelow slot limit ((List.range' 0 width).map value) count
        ((List.range' first (count + width)).map change) = true →
      ∀ lag < count, ∀ place < width,
        meet slot (value place) (change (first + lag + place)) ≤ limit
  | 0, _, _, lag, inside => absurd inside (Nat.not_lt_zero lag)
  | count + 1, first, all, lag, inside => fun place small => by
      rw [show count + 1 + width = count + width + 1 by ring, List.range'_succ, List.map_cons,
        lagsBelow, Bool.and_eq_true] at all
      rcases lag with _ | lag
      · have here := le_of_lagBelow (slot := slot) (limit := limit) value change width (count + 1)
          0 first (by
            rw [show width + (count + 1) = count + width + 1 by ring, List.range'_succ,
              List.map_cons]
            exact all.1) place small
        rwa [zero_add] at here
      · have h := le_of_lagsBelow value change width count (first + 1) all.2 lag
          (Nat.lt_of_succ_lt_succ inside) place small
        rwa [show first + 1 + lag + place = first + (lag + 1) + place by ring] at h

variable {table : ℕ → ℕ → ℕ}

lemma meet_table (le : ∀ row place, table row place ≤ 2 ^ 34) (row other : ℕ) :
    meet 76 (forward (2 ^ 76) (table row) places) (backward (2 ^ 76) (table other) places 0) =
      square table row other := meet_eq (le row) (le other) (by norm_num)

/-- **What the kernel works out for the lags.** -/
theorem waveTotal_eq (middle : ℕ) (le : ∀ row place, table row place ≤ 2 ^ 34) :
    waveTotal middle table = ∑ lag ∈ range 97, distance (∑ place ∈ range 97,
      square table place ((lag + place) % 97)) middle := by
  rw [waveTotal, around, forEach_eq, forEach_eq]
  have h := lagTotal_eq (slot := 76) (middle := middle)
    (fun row => forward (2 ^ 76) (table row) places)
    (fun row => backward (2 ^ 76) (table (row % 97)) places 0) 97 97 0
  simp only [meet_table le, zero_add] at h
  exact h

/-- **What the kernel checks of two different rows.** -/
theorem square_le_of_overlaps {limit : ℕ} (le : ∀ row place, table row place ≤ 2 ^ 34)
    (below : overlapsBelow limit table = true) {x y : ZMod 97} (other : x ≠ y) :
    square table x.val y.val ≤ limit := by
  rw [overlapsBelow, around, forEach_eq, forEach_eq, places] at below
  have small_lags := le_of_lagsBelow (slot := 76) (limit := limit)
    (fun row => forward (2 ^ 76) (table row) (List.range' 0 97))
    (fun row => backward (2 ^ 76) (table (row % 97)) (List.range' 0 97) 0) 97 96 1
  replace small_lags := small_lags below
  have step : (y - x).val ≠ 0 := (ZMod.val_ne_zero _).mpr (sub_ne_zero.mpr other.symm)
  have small := ZMod.val_lt (y - x)
  have h := small_lags ((y - x).val - 1) (by omega) x.val (ZMod.val_lt x)
  have there : (1 + ((y - x).val - 1) + x.val) % 97 = y.val := by
    rw [show 1 + ((y - x).val - 1) + x.val = (y - x).val + x.val by omega, ← ZMod.val_add,
      sub_add_cancel]
  rwa [there, ← places, meet_table le] at h

end Transformer.TwoBases.TablePrice
