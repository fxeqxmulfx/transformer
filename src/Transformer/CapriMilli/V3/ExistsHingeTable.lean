module

public import Mathlib.Algebra.BigOperators.Field
public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic

/-!
# Weights that answer with SiLU: a table written by hinges

Source: `experiments/capri_milli_mixed/src/model.rs`, the feed-forward write. With SiLU a unit is a
hinge in the limit of `ExistsHinge`, `max(reading, 0)`, and not a switch as in `ExistsUnits`.

Hinges can write a finite table all the same. Let the places of a line be read as an increasing
function, `level`, and let one hinge stand half a step before each of `count` places. Then the
hinges can take any values at these places, since each one bends the function just before its own
place. Two more hinges before the next place bring the function back to `0` for good
(`exists_hinge_steps`). So `count + 2` units write a table of `count` places and `0` elsewhere.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

/-- Where a hinge stands: half a step before its own place, and the last one a quarter before the
place where the table has ended. -/
noncomputable def hingePlace (start count unit : ℕ) : ℝ :=
  if unit ≤ count then ((start + unit : ℕ) : ℝ) - 1 / 2 else ((start + count : ℕ) : ℝ) - 1 / 4

/-- **Hinges write any table and return to `0`.** With the places read as an increasing function,
`count + 2` hinges or more have factors with which they add up to the value of the table at each of
its `count` places and to `0` at every other place. A table of zeros has the factors `0`. -/
theorem exists_hinge_steps {level : ℝ → ℝ} (increases : StrictMono level) (start count : ℕ)
    {units : ℕ} (enough : count + 2 ≤ units) (table : ℕ → ℝ) :
    ∃ steps : ℕ → ℝ, ((∀ place < count, table place = 0) → steps = 0) ∧
      ∀ place : ℕ, ∑ unit ∈ Finset.range units,
        max (level place - level (hingePlace start count unit)) 0 * steps unit =
          if start ≤ place ∧ place < start + count then table (place - start) else 0 := by
  by_cases empty : ∀ place < count, table place = 0
  · refine ⟨0, fun _ => rfl, fun place => ?_⟩
    simp only [Pi.zero_apply, mul_zero, Finset.sum_const_zero]
    split_ifs with inside
    · exact (empty _ (by omega)).symm
    · rfl
  have off {place unit : ℕ} (before : place < start + unit) (few : unit ≤ count) :
      max (level place - level (hingePlace start count unit)) 0 = 0 := by
    refine max_eq_right (sub_nonpos.2 (increases.monotone ?_))
    have : (place : ℝ) + 1 ≤ (start + unit : ℕ) := by exact_mod_cast before
    rw [hingePlace, ite_eq_left few]
    linarith
  have on {place unit : ℕ} (after : start + unit ≤ place) (few : unit ≤ count) :
      0 < level place - level (hingePlace start count unit) := by
    refine sub_pos.2 (increases ?_)
    have : ((start + unit : ℕ) : ℝ) ≤ place := by exact_mod_cast after
    rw [hingePlace, ite_eq_left few]
    linarith
  have climbs : ∀ height ≤ count, ∃ steps : ℕ → ℝ, ∀ place < start + height,
      ∑ unit ∈ Finset.range height, max (level place - level (hingePlace start count unit)) 0 *
        steps unit = if start ≤ place then table (place - start) else 0 := by
    intro height
    induction height with
    | zero =>
      exact fun _ => ⟨0, fun place before => by rw [Finset.range_zero, Finset.sum_empty,
        ite_eq_right (by omega)]⟩
    | succ height previous =>
      intro few
      obtain ⟨steps, written⟩ := previous (by omega)
      have positive := on (le_refl (start + height)) (by omega : height ≤ count)
      set gap := level (start + height : ℕ) - level (hingePlace start count height)
      refine ⟨Function.update steps height ((table height - ∑ unit ∈ Finset.range height,
        max (level (start + height : ℕ) - level (hingePlace start count unit)) 0 * steps unit) /
          gap), fun place before => ?_⟩
      have same (other : ℕ) : ∑ unit ∈ Finset.range height, max (level other -
          level (hingePlace start count unit)) 0 * Function.update steps height
            ((table height - ∑ unit ∈ Finset.range height, max (level (start + height : ℕ) -
              level (hingePlace start count unit)) 0 * steps unit) / gap) unit =
          ∑ unit ∈ Finset.range height, max (level other -
            level (hingePlace start count unit)) 0 * steps unit :=
        Finset.sum_congr rfl fun unit member => by
          rw [Function.update_of_ne (Finset.mem_range.1 member).ne]
      rw [Finset.sum_range_succ, same, Function.update_self]
      rcases Nat.lt_succ_iff_lt_or_eq.1 (by omega : place < start + height + 1) with less | equal
      · rw [off less (by omega), zero_mul, add_zero, written place less]
      · subst equal
        rw [max_eq_left positive.le, mul_div_cancel₀ _ positive.ne', add_sub_cancel,
          ite_eq_left (Nat.le_add_right _ _), Nat.add_sub_cancel_left]
  obtain ⟨steps, written⟩ := climbs count le_rfl
  set near := level (hingePlace start count count) with near_def
  set close := level (hingePlace start count (count + 1)) with close_def
  have close_place : hingePlace start count (count + 1) = ((start + count : ℕ) : ℝ) - 1 / 4 :=
    ite_eq_right (by omega)
  have apart : 0 < close - near := by
    refine sub_pos.2 (increases ?_)
    rw [close_place, hingePlace, ite_eq_left le_rfl]
    linarith
  set slope := ∑ unit ∈ Finset.range count, steps unit
  set height := ∑ unit ∈ Finset.range count, level (hingePlace start count unit) * steps unit
  set last := (slope * near - height) / (close - near) with last_def
  have balance : last * (close - near) = slope * near - height := div_mul_cancel₀ _ apart.ne'
  refine ⟨fun unit => if unit < count then steps unit else if unit = count then -slope - last
    else if unit = count + 1 then last else 0, fun zeros => absurd zeros empty, fun place => ?_⟩
  have front : ∑ unit ∈ Finset.range count, max (level place -
      level (hingePlace start count unit)) 0 * (if unit < count then steps unit else
        if unit = count then -slope - last else if unit = count + 1 then last else 0) =
          ∑ unit ∈ Finset.range count,
            max (level place - level (hingePlace start count unit)) 0 * steps unit :=
    Finset.sum_congr rfl fun unit member => by rw [ite_eq_left (Finset.mem_range.1 member)]
  rw [← Finset.sum_subset (Finset.range_subset_range.2 enough) fun unit _ outside => by
    have := Finset.mem_range.not.1 outside
    beta_reduce
    rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), mul_zero]]
  beta_reduce
  rw [Finset.sum_range_succ, Finset.sum_range_succ, front, ite_eq_right (lt_irrefl count),
    ite_eq_left rfl, ite_eq_right (by omega : ¬ count + 1 < count),
    ite_eq_right (by omega : ¬ count + 1 = count), ite_eq_left rfl, ← near_def, ← close_def]
  rcases lt_or_ge place (start + count) with inside | past
  · have silent : max (level place - close) 0 = 0 := by
      refine max_eq_right (sub_nonpos.2 (increases.monotone ?_))
      have : (place : ℝ) + 1 ≤ (start + count : ℕ) := by exact_mod_cast inside
      rw [close_place]
      linarith
    rw [near_def, off inside le_rfl, silent, written place inside, zero_mul, zero_mul, add_zero,
      add_zero]
    simp only [inside, and_true]
  · have reached : ((start + count : ℕ) : ℝ) ≤ place := by exact_mod_cast past
    have open_close : 0 < level place - close := by
      refine sub_pos.2 (increases ?_)
      rw [close_place]
      linarith
    have linear : ∑ unit ∈ Finset.range count, max (level place -
        level (hingePlace start count unit)) 0 * steps unit = level place * slope - height := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun unit member => ?_
      have few := Finset.mem_range.1 member
      rw [max_eq_left (on (by omega) few.le).le, sub_mul]
    rw [linear, max_eq_left (on past le_rfl).le, max_eq_left open_close.le,
      ite_eq_right (by omega)]
    linear_combination -balance

/-! The witness: the squares of the first `126` numbers from the place `5` on, with `128` units. -/

example := exists_hinge_steps (level := id) strictMono_id 5 126 (units := 128) (by norm_num)
  fun place => (place : ℝ) ^ 2

end Transformer.CapriMilli.V3
