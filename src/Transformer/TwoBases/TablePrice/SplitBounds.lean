module

public import Transformer.TwoBases.TablePrice.SplitWeights

/-!
# What the kernel checked, for the weights of a recorded split

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `RecordedReal.lean`.
What the kernel checks of the entries (`Certified`) is put here in units of the weights.

* `size_extra_le`, `size_extra_wave_le`, `sum_abs_le`: what a function of mean zero and a character
  get out of the extra weights, and what two of their rows share.
* `weight_seen`, `weight_hidden`: the weight is not negative at a seen pair, and at a hidden one it
  is `-9 / 20` up to `1 / 50000`.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

variable {rows share : ℕ} {lists : Lists}

/-- The entries less their mean, against a function that sums to zero. -/
lemma sum_entry_mul (value : ZMod 97 → ℕ) {function : ZMod 97 → ℂ} (mean : ∑ x, function x = 0) :
    ∑ x, ((((middle : ℝ) - value x) / unit : ℝ) : ℂ) * function x =
      ((-(unit : ℝ)⁻¹ : ℝ) : ℂ) * ∑ x, (value x : ℂ) * function x := by
  have term : ∀ x, ((((middle : ℝ) - value x) / unit : ℝ) : ℂ) * function x =
      (middle : ℂ) / unit * function x -
        ((unit : ℝ)⁻¹ : ℝ) * ((value x : ℂ) * function x) := fun x => by
    push_cast
    ring
  rw [sum_congr rfl fun x _ => term x, sum_sub_distrib, ← mul_sum, ← mul_sum, mean]
  push_cast
  ring

/-- The bound of `size_table_le` in units of the weights. -/
lemma size_extra_le {table : ℕ → ℕ → ℕ} (le : ∀ row place, table row place ≤ 2 ^ 34)
    (small : Nat.ble (powerExcess table) (97 * 7216703000 ^ 16) = true) {function : ZMod 97 → ℂ}
    (mean : ∑ x, function x = 0) :
    size (fun place : ZMod 97 => ∑ x : ZMod 97,
      ((((middle : ℝ) - table x.val place.val) / unit : ℝ) : ℂ) * function x) ≤
        7.67 * size function := by
  have h := size_table_le le (Nat.le_of_ble_eq_true small) mean
  have term : ∀ place : ZMod 97, ∑ x : ZMod 97,
      ((((middle : ℝ) - table x.val place.val) / unit : ℝ) : ℂ) * function x =
        ((-(unit : ℝ)⁻¹ : ℝ) : ℂ) * ∑ x : ZMod 97, (table x.val place.val : ℂ) * function x :=
    fun place => sum_entry_mul (fun x => table x.val place.val) mean
  simp only [term]
  rw [size_mul_of_norm (value := (unit : ℝ)⁻¹) (by positivity) fun _ => by
    rw [Complex.norm_real, norm_neg, Real.norm_of_nonneg (by positivity)]]
  refine (mul_le_mul_of_nonneg_left h (by positivity)).trans_eq ?_
  rw [unit]
  push_cast
  ring

/-- The bound of `size_wave_sq_le` in units of the weights. -/
lemma size_extra_wave_le {table : ℕ → ℕ → ℕ} (le : ∀ row place, table row place ≤ 2 ^ 34)
    (small : Nat.ble (waveTotal (97 ^ 2 * middle ^ 2 - 10 * unit ^ 2) table)
      (97 * 4431639000 ^ 2) = true) {character : AddChar (ZMod 97) ℂ}
    (nontrivial : character ≠ 0) :
    size (fun place : ZMod 97 => ∑ x : ZMod 97,
      ((((middle : ℝ) - table x.val place.val) / unit : ℝ) : ℂ) * character x) ≤
        4.71 * √(Fintype.card (ZMod 97) : ℝ) := by
  have mean : ∑ x, character x = 0 := AddChar.sum_eq_zero_iff_ne_zero.mpr nontrivial
  have h := size_wave_sq_le le (97 ^ 2 * middle ^ 2 - 10 * unit ^ 2) nontrivial
  have cast : ((waveTotal (97 ^ 2 * middle ^ 2 - 10 * unit ^ 2) table : ℕ) : ℝ) ≤
      97 * 4431639000 ^ 2 := by exact_mod_cast Nat.le_of_ble_eq_true small
  have term : ∀ place : ZMod 97, ∑ x : ZMod 97,
      ((((middle : ℝ) - table x.val place.val) / unit : ℝ) : ℂ) * character x =
        ((-(unit : ℝ)⁻¹ : ℝ) : ℂ) * ∑ x : ZMod 97, (table x.val place.val : ℂ) * character x :=
    fun place => sum_entry_mul (fun x => table x.val place.val) mean
  simp only [term]
  rw [size_mul_of_norm (value := (unit : ℝ)⁻¹) (by positivity) fun _ => by
    rw [Complex.norm_real, norm_neg, Real.norm_of_nonneg (by positivity)], ZMod.card]
  refine le_of_sq_le_sq ?_ (by positivity)
  rw [mul_pow, mul_pow, Real.sq_sqrt (by positivity)]
  refine (mul_le_mul_of_nonneg_left (h.trans cast) (by positivity)).trans_eq ?_
  rw [unit]
  norm_num

/-- How far the weights are from their mean, as natural numbers. -/
lemma abs_extraWeight (pair : ZMod 97 × ZMod 97) : |extraWeight rows lists pair| =
    (distance (entry rows lists pair.1.val pair.2.val) middle : ℝ) / unit := by
  rw [extraWeight, abs_div, Nat.abs_cast, cast_distance, abs_sub_comm]

lemma distance_le {value : ℕ} (le : value ≤ 2 ^ 34) : distance value middle ≤ 2 ^ 34 := by
  change value - middle + (middle - value) ≤ 2 ^ 34
  rw [middle]
  omega

/-- What the kernel checks of one entry. -/
lemma fits_entry (certified : Certified rows lists share) (pair : ZMod 97 × ZMod 97) :
    entryFits rows pair.1.val pair.2.val (entry rows lists pair.1.val pair.2.val) = true := by
  have h := of_allBelow (of_allBelow certified.fits _ (ZMod.val_lt pair.1)) _ (ZMod.val_lt pair.2)
  rwa [strictly_eq] at h

lemma extraWeight_sq_le (certified : Certified rows lists share) (pair : ZMod 97 × ZMod 97) :
    extraWeight rows lists pair ^ 2 ≤ 1.3731 ^ 2 := by
  have h := fits_entry certified pair
  rw [entryFits, Bool.and_eq_true] at h
  have cast : ((distance (entry rows lists pair.1.val pair.2.val) middle : ℕ) : ℝ) ≤
      1291949790 := by
    exact_mod_cast Nat.le_of_ble_eq_true h.1
  rw [← sq_abs, abs_extraWeight]
  refine pow_le_pow_left₀ (by positivity) ?_ 2
  rw [div_le_iff₀ (by norm_num [unit]), unit]
  push_cast
  linarith

/-- What two rows of the extra weights share, out of what their distances share. -/
lemma sum_abs_le {table : ℕ → ℕ → ℕ} (le : ∀ row place, table row place ≤ 2 ^ 34) {limit : ℕ}
    (below : overlapsBelow limit (fun row place => distance (table row place) middle) = true)
    {x y : ZMod 97} (other : x ≠ y) :
    ∑ place : ZMod 97, (distance (table x.val place.val) middle : ℝ) / unit *
      ((distance (table y.val place.val) middle : ℝ) / unit) ≤ limit / (unit : ℝ) ^ 2 := by
  have h := square_le_of_overlaps (fun row place => distance_le (le row place)) below other
  have cast := cast_square (fun row place => distance (table row place) middle) x y
  have total : ∑ place : ZMod 97, (distance (table x.val place.val) middle : ℝ) / unit *
      ((distance (table y.val place.val) middle : ℝ) / unit) =
        (∑ place : ZMod 97, (distance (table x.val place.val) middle : ℝ) *
          distance (table y.val place.val) middle) / (unit : ℝ) ^ 2 := by
    rw [sum_div]
    exact sum_congr rfl fun place _ => by ring
  rw [total, cast]
  gcongr

/-! ## The weights themselves -/

/-- The weight of a pair: their mean less the extra weight. -/
lemma mean_sub_extraWeight (pair : ZMod 97 × ZMod 97) : 8684 / 9409 - extraWeight rows lists pair =
    (entry rows lists pair.1.val pair.2.val : ℝ) / unit - 1 := by
  rw [extraWeight, middle, unit]
  push_cast
  ring

lemma entryFits_seen {x c value : ℕ} (seen : hiddenBit rows x c = 0)
    (fits : entryFits rows x c value = true) : unit ≤ value := by
  rw [entryFits, seen, Bool.and_eq_true] at fits
  exact Nat.le_of_ble_eq_true fits.2

lemma entryFits_hidden {x c value : ℕ} (hidden : hiddenBit rows x c ≠ 0)
    (fits : entryFits rows x c value = true) : distance value 517495000 ≤ 18818 := by
  obtain ⟨less, bit⟩ := Nat.exists_eq_succ_of_ne_zero hidden
  rw [entryFits, bit, Bool.and_eq_true] at fits
  exact Nat.le_of_ble_eq_true fits.2

/-- **At a seen pair the weight is not negative.** -/
theorem weight_seen (certified : Certified rows lists share) {seen : Finset (ZMod 97 × ZMod 97)}
    (split : seen = (hiddenOf rows)ᶜ) {pair : ZMod 97 × ZMod 97} (member : pair ∈ seen) :
    0 ≤ 8684 / 9409 - extraWeight rows lists pair := by
  have h := fits_entry certified pair
  rw [split, mem_compl, hiddenBit_eq, not_not] at member
  have cast : (unit : ℝ) ≤ entry rows lists pair.1.val pair.2.val := by
    exact_mod_cast entryFits_seen member h
  rw [mean_sub_extraWeight, sub_nonneg, le_div_iff₀ (by norm_num [unit]), one_mul]
  exact cast

/-- **At a hidden pair the weight is `-9 / 20`**, up to `1 / 50000`. -/
theorem weight_hidden (certified : Certified rows lists share)
    {seen : Finset (ZMod 97 × ZMod 97)} (split : seen = (hiddenOf rows)ᶜ)
    {pair : ZMod 97 × ZMod 97} (outside : pair ∉ seen) :
    |8684 / 9409 - extraWeight rows lists pair + 9 / 20| ≤ 1 / 50000 := by
  have h := fits_entry certified pair
  rw [split, mem_compl, not_not, hiddenBit_eq] at outside
  have cast : ((distance (entry rows lists pair.1.val pair.2.val) 517495000 : ℕ) : ℝ) ≤ 18818 := by
    exact_mod_cast entryFits_hidden outside h
  rw [cast_distance] at cast
  have value : (entry rows lists pair.1.val pair.2.val : ℝ) / unit - 1 + 9 / 20 =
      ((entry rows lists pair.1.val pair.2.val : ℝ) - (517495000 : ℕ)) / unit := by
    rw [unit]
    push_cast
    ring
  rw [mean_sub_extraWeight, value, abs_div, Nat.abs_cast, div_le_iff₀ (by norm_num [unit])]
  refine cast.trans_eq ?_
  norm_num [unit]

end Transformer.TwoBases.TablePrice
