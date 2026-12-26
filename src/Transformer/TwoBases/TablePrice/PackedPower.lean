module

public import Transformer.TwoBases.TablePrice.PackedRows
public import Transformer.TwoBases.TablePrice.EvenTable

/-!
# How large a matrix is, by the eighth power of its square

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `RecordedReal.lean`.
The largest factor by which a matrix `table` of 97 rows and columns stretches a function of mean
zero, to the power 16, is at most the sum of the squares of the entries of the fourth power of
`table · tableᵀ`, less what the means of its rows give. The kernel squares a symmetric matrix three
times for it, in natural numbers and without rounding.

* `forEach`: works out a list of values before it hands the list on (`forEach_eq`).
* `square table`: the products of each two rows, `table · tableᵀ`.
* `powerExcess table`: `97` times that sum, worked out with packed rows (`powerExcess_eq`).

The bound is `size_table_le` in `PackedStretch.lean`.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

/-! ## Working out a list -/

/-- Hands on what depends on a number, which is worked out first. -/
def strictly {A : Type} (use : ℕ → A) : ℕ → A
  | 0 => use 0
  | less + 1 => use (less + 1)

lemma strictly_eq {A : Type} (use : ℕ → A) (number : ℕ) : strictly use number = use number := by
  cases number <;> rfl

/-- Works out the values at a list of places, one after the other, and hands on the list. -/
def forEach {A : Type} (value : ℕ → ℕ) : List ℕ → (List ℕ → A) → A
  | [], use => use []
  | place :: places, use =>
      strictly (fun known => forEach value places fun rest => use (known :: rest)) (value place)

lemma forEach_eq {A : Type} (value : ℕ → ℕ) : ∀ (list : List ℕ) (use : List ℕ → A),
    forEach value list use = use (list.map value)
  | [], _ => rfl
  | place :: rest, use => by
      rw [forEach, strictly_eq, forEach_eq value rest, List.map_cons]

/-! ## The powers -/

/-- The sums of the products of each two rows. -/
def square (table : ℕ → ℕ → ℕ) (row other : ℕ) : ℕ :=
  ∑ place ∈ range 97, table row place * table other place

lemma square_le {table : ℕ → ℕ → ℕ} {most : ℕ} (le : ∀ row place, table row place ≤ most)
    (row other : ℕ) : square table row other ≤ 97 * most ^ 2 := by
  refine (sum_le_card_nsmul _ _ (most ^ 2) fun place _ => ?_).trans_eq (by
    rw [card_range, smul_eq_mul])
  rw [sq]
  exact Nat.mul_le_mul (le _ _) (le _ _)

/-- The rows of a matrix, packed forward and backward. -/
def start {A : Type} (slot : ℕ) (table : ℕ → ℕ → ℕ) (use : List ℕ → List ℕ → A) : A :=
  forEach (fun row => forward (Nat.pow 2 slot) (table row) places) places fun ahead =>
    forEach (fun row => backward (Nat.pow 2 slot) (table row) places 0) places fun back =>
      use ahead back

/-- The rows of the square of a matrix, out of its own packed rows. -/
def next {A : Type} (slot wide : ℕ) (ahead back : List ℕ) (use : List ℕ → List ℕ → A) : A :=
  forEach (fun row => forward (Nat.pow 2 wide) (meet slot row) back) ahead fun next_ahead =>
    forEach (fun row => backward (Nat.pow 2 wide) (meet slot row) back 0) ahead fun next_back =>
      use next_ahead next_back

/-- `97` times the sum of the squares of the products of a row with all rows, less the square of
their sum. -/
def rowExcess (slot row : ℕ) : List ℕ → ℕ → ℕ → ℕ
  | [], total, squares => Nat.sub (Nat.mul 97 squares) (Nat.mul total total)
  | other :: rest, total, squares =>
      strictly (fun value => rowExcess slot row rest (Nat.add total value)
        (Nat.add squares (Nat.mul value value))) (meet slot row other)

/-- The sum of the values at a list of numbers. -/
def sumOver (value : ℕ → ℕ) : List ℕ → ℕ
  | [] => 0
  | number :: rest => Nat.add (value number) (sumOver value rest)

/-- **`97` times the squares of the fourth power of `table · tableᵀ`**, less what the means of its
rows give, for entries up to `2 ^ 34`. -/
def powerExcess (table : ℕ → ℕ → ℕ) : ℕ :=
  start 76 table fun ahead back => next 76 157 ahead back fun ahead back =>
    next 157 320 ahead back fun ahead back =>
      sumOver (fun row => rowExcess 320 row back 0 0) ahead

/-! ## What the kernel works out -/

lemma start_eq {A : Type} (slot : ℕ) (table : ℕ → ℕ → ℕ) (use : List ℕ → List ℕ → A) :
    start slot table use = use (places.map fun row => forward (2 ^ slot) (table row) places)
      (places.map fun row => backward (2 ^ slot) (table row) places 0) := by
  rw [start, forEach_eq, forEach_eq]
  rfl

lemma next_eq {A : Type} {slot wide most : ℕ} {table : ℕ → ℕ → ℕ}
    (le : ∀ row place, table row place ≤ most) (enough : 97 * most ^ 2 < 2 ^ slot)
    (use : List ℕ → List ℕ → A) :
    next slot wide (places.map fun row => forward (2 ^ slot) (table row) places)
        (places.map fun row => backward (2 ^ slot) (table row) places 0) use =
      use (places.map fun row => forward (2 ^ wide) (square table row) places)
        (places.map fun row => backward (2 ^ wide) (square table row) places 0) := by
  have value : ∀ row other, meet slot (forward (2 ^ slot) (table row) places)
      (backward (2 ^ slot) (table other) places 0) = square table row other := fun row other =>
    meet_eq (le row) (le other) enough
  rw [next, forEach_eq, forEach_eq, List.map_map, List.map_map]
  simp only [Function.comp_def, forward_map, backward_map, value]
  rfl

lemma rowExcess_eq {slot row : ℕ} (value : ℕ → ℕ) : ∀ (count first total squares : ℕ),
    rowExcess slot row ((List.range' first count).map value) total squares =
      97 * (squares + ∑ place ∈ range count, meet slot row (value (first + place)) ^ 2) -
        (total + ∑ place ∈ range count, meet slot row (value (first + place))) ^ 2
  | 0, first, total, squares => by
      rw [sq]
      rfl
  | count + 1, first, total, squares => by
      rw [List.range'_succ, List.map_cons, rowExcess, strictly_eq, rowExcess_eq value count,
        sum_range_succ', sum_range_succ', Nat.add_eq, Nat.add_eq, Nat.mul_eq, add_zero]
      have places : ∀ place, first + 1 + place = first + (place + 1) := fun place => by ring
      simp only [places]
      congr 2 <;> ring

lemma sumOver_range (value change : ℕ → ℕ) : ∀ count first : ℕ,
    sumOver value ((List.range' first count).map change) =
      ∑ place ∈ range count, value (change (first + place))
  | 0, _ => rfl
  | count + 1, first => by
      rw [List.range'_succ, List.map_cons, sumOver, sumOver_range value change count,
        sum_range_succ', Nat.add_eq, add_zero, add_comm]
      refine congrArg (· + value (change first)) (sum_congr rfl fun place _ => ?_)
      rw [show first + 1 + place = first + (place + 1) by ring]

/-- **What the kernel works out.** -/
theorem powerExcess_eq {table : ℕ → ℕ → ℕ} (le : ∀ row place, table row place ≤ 2 ^ 34) :
    powerExcess table = ∑ row ∈ range 97,
      (97 * ∑ other ∈ range 97, square (square (square table)) row other ^ 2 -
        (∑ other ∈ range 97, square (square (square table)) row other) ^ 2) := by
  have first := square_le le
  have second := square_le first
  have last : ∀ row other, meet 320 (forward (2 ^ 320) (square (square table) row) places)
      (backward (2 ^ 320) (square (square table) other) places 0) =
        square (square (square table)) row other := fun row other =>
    meet_eq (second row) (second other) (by
      rw [show 320 = 160 + 160 from rfl, pow_add]
      norm_num)
  rw [powerExcess, start_eq, next_eq le (by norm_num), next_eq first (by norm_num)]
  unfold places at last ⊢
  rw [sumOver_range]
  refine sum_congr rfl fun row _ => ?_
  rw [rowExcess_eq, zero_add, zero_add]
  simp only [zero_add, last]

end Transformer.TwoBases.TablePrice
