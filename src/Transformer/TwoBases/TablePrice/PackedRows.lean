module

public import Transformer.TwoBases.TablePrice.Masks

/-!
# Rows of a matrix packed in one number, for the kernel

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `RecordedReal.lean`.
The kernel has the arithmetic of large natural numbers built in. A row of 97 numbers is packed in
one number, so that one multiplication gives the sum of the products of two rows.

* `digit number slot place`: `slot` bits of a number.
* `forward`, `backward`: a list of values, packed with the first or the last value lowest.
* `meet`: one digit of the product of a row packed forward and one packed backward. It is the sum
  of the products (`meet_eq`), if the slots are wide enough.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset

/-- The `slot` bits of a number at a place. -/
def digit (number slot place : ℕ) : ℕ :=
  Nat.mod (Nat.shiftRight number (Nat.mul slot place)) (Nat.pow 2 slot)

lemma digit_eq (number slot place : ℕ) :
    digit number slot place = number / (2 ^ slot) ^ place % 2 ^ slot := by
  rw [← pow_mul, ← Nat.shiftRight_eq_div_pow]
  rfl

lemma digit_lt (number slot place : ℕ) : digit number slot place < 2 ^ slot :=
  Nat.mod_lt _ (pow_pos two_pos _)

/-- **A digit of a sum of powers**, if no coefficient is too large. -/
lemma digit_sum {slot : ℕ} {coefficient : ℕ → ℕ} {count place : ℕ}
    (small : ∀ power, coefficient power < 2 ^ slot) (inside : place < count) :
    digit (∑ power ∈ range count, coefficient power * (2 ^ slot) ^ power) slot place =
      coefficient place := by
  have base_pos : 0 < 2 ^ slot := pow_pos two_pos slot
  have low : ∀ below, ∑ power ∈ range below, coefficient power * (2 ^ slot) ^ power <
      (2 ^ slot) ^ below := fun below => by
    induction below with
    | zero => simp
    | succ below step =>
        rw [sum_range_succ, pow_succ]
        have h := Nat.mul_le_mul_right ((2 ^ slot) ^ below) (Nat.succ_le_of_lt (small below))
        rw [Nat.succ_mul, mul_comm (2 ^ slot)] at h
        omega
  obtain ⟨more, rfl⟩ := Nat.exists_eq_add_of_lt inside
  have split : ∑ power ∈ range (place + more + 1), coefficient power * (2 ^ slot) ^ power =
      ∑ power ∈ range place, coefficient power * (2 ^ slot) ^ power + (2 ^ slot) ^ place *
        (coefficient place + 2 ^ slot *
          ∑ power ∈ range more, coefficient (place + (power + 1)) * (2 ^ slot) ^ power) := by
    rw [add_assoc, sum_range_add, sum_range_succ', add_zero, mul_add, mul_sum, mul_sum,
      add_comm (∑ _ ∈ range more, _), mul_comm (coefficient place)]
    refine congrArg _ (congrArg _ (sum_congr rfl fun power _ => ?_))
    ring
  rw [digit_eq, split, Nat.add_mul_div_left _ _ (pow_pos base_pos place),
    Nat.div_eq_of_lt (low place), zero_add, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (small _)]

/-! ## Lists of values -/

/-- The values at a list of places, the first one lowest. -/
def forward (base : ℕ) (value : ℕ → ℕ) : List ℕ → ℕ
  | [] => 0
  | place :: places => Nat.add (value place) (Nat.mul base (forward base value places))

/-- The values at a list of places, the last one lowest, after what is known already. -/
def backward (base : ℕ) (value : ℕ → ℕ) : List ℕ → ℕ → ℕ
  | [], known => known
  | place :: places, known =>
      backward base value places (Nat.add (Nat.mul known base) (value place))

/-- The numbers below 97. -/
def places : List ℕ := List.range' 0 97

lemma forward_map (base : ℕ) (value change : ℕ → ℕ) : ∀ list : List ℕ,
    forward base value (list.map change) = forward base (fun place => value (change place)) list
  | [] => rfl
  | place :: rest => by rw [List.map_cons, forward, forward, forward_map base value change rest]

lemma backward_map (base : ℕ) (value change : ℕ → ℕ) : ∀ (list : List ℕ) (known : ℕ),
    backward base value (list.map change) known =
      backward base (fun place => value (change place)) list known
  | [], _ => rfl
  | place :: rest, known => by
      rw [List.map_cons, backward, backward, backward_map base value change rest]

lemma forward_range (base : ℕ) (value : ℕ → ℕ) : ∀ count first : ℕ,
    forward base value (List.range' first count) =
      ∑ place ∈ range count, value (first + place) * base ^ place
  | 0, _ => rfl
  | count + 1, first => by
      rw [List.range'_succ, forward, forward_range base value count, sum_range_succ', Nat.add_eq,
        Nat.mul_eq, add_zero, pow_zero, mul_one, mul_sum, add_comm]
      refine congrArg (· + value first) (sum_congr rfl fun place _ => ?_)
      rw [show first + 1 + place = first + (place + 1) by ring]
      ring

lemma backward_range (base : ℕ) (value : ℕ → ℕ) : ∀ count first known : ℕ,
    backward base value (List.range' first count) known =
      known * base ^ count +
        ∑ place ∈ range count, value (first + place) * base ^ (count - 1 - place)
  | 0, _, _ => by simp [backward]
  | count + 1, first, known => by
      rw [List.range'_succ, backward, backward_range base value count, sum_range_succ']
      change (known * base + value first) * base ^ count + _ = _
      have term : ∀ place ∈ range count, value (first + 1 + place) * base ^ (count - 1 - place) =
          value (first + (place + 1)) * base ^ (count + 1 - 1 - (place + 1)) := fun place _ => by
        rw [show first + 1 + place = first + (place + 1) by ring,
          show count - 1 - place = count + 1 - 1 - (place + 1) by omega]
      rw [sum_congr rfl term, add_zero, Nat.add_sub_cancel, Nat.sub_zero]
      ring

/-! ## The sum of the products of two rows -/

/-- One digit of the product of a row packed forward and one packed backward. -/
def meet (slot first second : ℕ) : ℕ := digit (Nat.mul first second) slot 96

/-- The digit of the product that collects the products of two rows. -/
lemma digit_product {slot most last : ℕ} {first second : ℕ → ℕ}
    (first_le : ∀ place, first place ≤ most) (second_le : ∀ place, second place ≤ most)
    (wide : (last + 1) * most ^ 2 < 2 ^ slot) :
    digit ((∑ place ∈ range (last + 1), first place * (2 ^ slot) ^ place) *
      ∑ place ∈ range (last + 1), second place * (2 ^ slot) ^ (last - place)) slot last =
        ∑ place ∈ range (last + 1), first place * second place := by
  set pairs := range (last + 1) ×ˢ range (last + 1)
  have inside : ∀ {pair : ℕ × ℕ}, pair ∈ pairs ↔ pair.1 < last + 1 ∧ pair.2 < last + 1 :=
    fun {pair} => by rw [mem_product, mem_range, mem_range]
  set coefficient : ℕ → ℕ := fun power =>
    ∑ pair ∈ pairs with pair.1 + (last - pair.2) = power, first pair.1 * second pair.2
      with coefficient_def
  have small : ∀ power, coefficient power < 2 ^ slot := fun power => by
    refine lt_of_le_of_lt ?_ wide
    calc _ ≤ #{pair ∈ pairs | pair.1 + (last - pair.2) = power} • (most * most) :=
          sum_le_card_nsmul _ _ _ fun pair _ => Nat.mul_le_mul (first_le _) (second_le _)
      _ ≤ (last + 1) * most ^ 2 := by
          rw [smul_eq_mul, sq]
          refine Nat.mul_le_mul_right _ ((card_le_card_of_injOn (t := range (last + 1)) Prod.fst
            (fun pair member => ?_) fun pair member other other_member same => ?_).trans_eq
              (card_range _))
          · exact mem_coe.mpr (mem_range.mpr (inside.mp (mem_filter.mp (mem_coe.mp member)).1).1)
          · obtain ⟨here, sum⟩ := mem_filter.mp (mem_coe.mp member)
            obtain ⟨there, other_sum⟩ := mem_filter.mp (mem_coe.mp other_member)
            have here := (inside.mp here).2
            have there := (inside.mp there).2
            refine Prod.ext same ?_
            omega
  have product : (∑ place ∈ range (last + 1), first place * (2 ^ slot) ^ place) *
      ∑ place ∈ range (last + 1), second place * (2 ^ slot) ^ (last - place) =
        ∑ power ∈ range (last + last + 1), coefficient power * (2 ^ slot) ^ power := by
    rw [sum_mul_sum, ← sum_product', ← sum_fiberwise_of_maps_to (s := pairs)
      (t := range (last + last + 1)) (g := fun pair : ℕ × ℕ => pair.1 + (last - pair.2))
        fun pair member => by
          have here := (inside.mp member).1
          exact mem_range.mpr (by omega)]
    refine sum_congr rfl fun power _ => ?_
    rw [coefficient_def, sum_mul]
    refine sum_congr rfl fun pair member => ?_
    rw [← (mem_filter.mp member).2, pow_add]
    ring
  rw [product, digit_sum small (by omega), coefficient_def]
  refine sum_nbij' Prod.fst (fun place => (place, place)) (fun pair member => ?_)
    (fun place member => ?_) (fun pair member => ?_) (fun _ _ => rfl) fun pair member => ?_
  · exact mem_range.mpr (inside.mp (mem_filter.mp member).1).1
  · have here := mem_range.mp member
    exact mem_filter.mpr ⟨inside.mpr ⟨here, here⟩, by simp only; omega⟩
  · obtain ⟨here, sum⟩ := mem_filter.mp member
    have here := (inside.mp here).2
    exact Prod.ext rfl (by simp only; omega)
  · obtain ⟨here, sum⟩ := mem_filter.mp member
    have here := (inside.mp here).2
    rw [show pair.2 = pair.1 by omega]

/-- **The sum of the products of two rows**, if the slots are wide enough for it. -/
theorem meet_eq {slot most : ℕ} {first second : ℕ → ℕ} (first_le : ∀ place, first place ≤ most)
    (second_le : ∀ place, second place ≤ most) (wide : 97 * most ^ 2 < 2 ^ slot) :
    meet slot (forward (2 ^ slot) first places) (backward (2 ^ slot) second places 0) =
      ∑ place ∈ range 97, first place * second place := by
  have h := digit_product (last := 96) first_le second_le wide
  rw [meet, places, forward_range, backward_range, zero_mul, zero_add]
  simp only [zero_add]
  exact h

end Transformer.TwoBases.TablePrice
