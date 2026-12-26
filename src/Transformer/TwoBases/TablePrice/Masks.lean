module

public import Transformer.TwoBases.TablePrice.Flips
public import Mathlib.Data.Nat.Bitwise
public import Mathlib.Data.ZMod.Basic

/-!
# Hidden pairs as masks that the kernel can count

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `Recorded.lean`. A
set of hidden pairs modulo 97 is given by 97 masks of 97 bits, one for each `x`, packed in one
number: bit `q` of the mask of `x` says whether the pair `(x, q - x)`, whose answer is `q`, is
hidden.

* `hiddenOf rows`: the hidden pairs of such masks.
* `ones`: the number of ones of a mask, one step for each (`ones_eq`).
* `sumBelow`, `allBelow`: sums and checks over the numbers below 97, one after the other.
* `strict`: a function of a number, which the kernel works out before it puts it in. The rest of the
  definitions name the operations on numbers that the kernel has built in.
-/


@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset

/-- The number of ones of a number, taken away from the top one by one. -/
def ones : ℕ → ℕ → ℕ
  | 0, _ => 0
  | _ + 1, 0 => 0
  | fuel + 1, less + 1 =>
      Nat.succ (ones fuel (Nat.xor (less + 1) (Nat.pow 2 (Nat.log2 (less + 1)))))

lemma ones_eq_card (width : ℕ) : ∀ fuel number : ℕ, number < 2 ^ width →
    #{i ∈ range width | number.testBit i} ≤ fuel →
      ones fuel number = #{i ∈ range width | number.testBit i}
  | 0, number, _, few => (Nat.le_zero.mp few).symm
  | fuel + 1, number, below, few => by
      rcases eq_or_ne number 0 with rfl | zero
      · simp [ones]
      · have step : ones (fuel + 1) number = ones fuel (number ^^^ 2 ^ number.log2) + 1 := by
          obtain ⟨less, rfl⟩ := Nat.exists_eq_succ_of_ne_zero zero
          rfl
        have top : number.testBit number.log2 = true := Nat.testBit_log2 zero
        have member : number.log2 ∈ ({i ∈ range width | number.testBit i} : Finset ℕ) :=
          mem_filter.mpr ⟨mem_range.mpr ((Nat.log2_lt zero).mpr below), top⟩
        have cleared : ({i ∈ range width | (number ^^^ 2 ^ number.log2).testBit i} : Finset ℕ) =
            ({i ∈ range width | number.testBit i} : Finset ℕ).erase number.log2 := by
          ext i
          simp only [mem_filter, mem_erase, Nat.testBit_xor, Nat.testBit_two_pow]
          by_cases same : number.log2 = i
          · subst same
            simp [top]
          · simp [same, Ne.symm same]
        have card := card_erase_of_mem member
        have positive := card_pos.mpr ⟨_, member⟩
        have h := ones_eq_card width fuel (number ^^^ 2 ^ number.log2)
          (Nat.xor_lt_two_pow below (Nat.pow_lt_pow_right (by norm_num)
            ((Nat.log2_lt zero).mpr below))) (by rw [cleared]; omega)
        rw [step, h, cleared]
        omega

local instance neZero97 : NeZero 97 := ⟨by norm_num⟩

/-- The ones of a mask of 97 bits are the remainders at which it has a one. -/
lemma ones_eq {mask : ℕ} (below : mask < 2 ^ 97) :
    ones 97 mask = #{q : ZMod 97 | mask.testBit q.val} := by
  rw [ones_eq_card 97 97 mask below ((card_filter_le _ _).trans_eq (card_range 97))]
  refine (card_bij (fun q _ => q.val) (fun q member => ?_) (fun q _ other _ same =>
    ZMod.val_injective 97 same) fun i member => ?_).symm
  · exact mem_filter.mpr ⟨mem_range.mpr (ZMod.val_lt q), (mem_filter.mp member).2⟩
  · obtain ⟨inside, one⟩ := mem_filter.mp member
    have value := ZMod.val_natCast_of_lt (mem_range.mp inside)
    exact ⟨(i : ZMod 97), mem_filter.mpr ⟨mem_univ _, by rwa [value]⟩, value⟩

/-- Masks of 97 bits, one after the other in one number. -/
def packed (masks : List ℕ) : ℕ := masks.foldr (fun mask rest => mask + 2 ^ 97 * rest) 0

/-- One of the masks in such a number. -/
def maskAt (number x : ℕ) : ℕ := Nat.mod (Nat.div number (Nat.pow 2 (Nat.mul 97 x))) (Nat.pow 2 97)

lemma maskAt_lt (number x : ℕ) : maskAt number x < 2 ^ 97 :=
  Nat.mod_lt _ (Nat.pow_pos two_pos)

/-- The hidden pairs of the masks of the `x`, with a one at the answer. -/
def hiddenOf (rows : ℕ) : Finset (ZMod 97 × ZMod 97) :=
  {pair | (maskAt rows pair.1.val).testBit (pair.1 + pair.2).val}

/-- A sum over the numbers below a bound, one after the other. -/
def sumBelow (value : ℕ → ℕ) : ℕ → ℕ
  | 0 => 0
  | bound + 1 => Nat.add (sumBelow value bound) (value bound)

lemma sumBelow_eq (value : ℕ → ℕ) : sumBelow value 97 = ∑ x : ZMod 97, value x.val := by
  have range : ∀ bound, sumBelow value bound = ∑ i ∈ range bound, value i := fun bound => by
    induction bound with
    | zero => rfl
    | succ bound step => rw [sum_range_succ, ← step]; rfl
  rw [range]
  exact (Fin.sum_univ_eq_sum_range value 97).symm

variable {rows columns : ℕ}

lemma mem_seen (pair : ZMod 97 × ZMod 97) :
    pair ∈ (hiddenOf rows)ᶜ ↔ (maskAt rows pair.1.val).testBit (pair.1 + pair.2).val = false := by
  simp [hiddenOf]

/-- The number of the hidden pairs. -/
lemma card_hiddenOf (rows : ℕ) :
    #(hiddenOf rows) = sumBelow (fun x => ones 97 (maskAt rows x)) 97 := by
  rw [sumBelow_eq, hiddenOf, card_filter, Fintype.sum_prod_type]
  refine sum_congr rfl fun x _ => ?_
  rw [ones_eq (maskAt_lt _ _), card_filter]
  exact Equiv.sum_comp (Equiv.addLeft x) fun q =>
    if (maskAt rows x.val).testBit q.val then 1 else 0

/-- A check of the numbers below a bound, one after the other. -/
def allBelow (check : ℕ → Bool) : ℕ → Bool
  | 0 => true
  | bound + 1 => check bound && allBelow check bound

lemma of_allBelow {check : ℕ → Bool} : ∀ {bound : ℕ}, allBelow check bound = true →
    ∀ number < bound, check number = true
  | 0, _, number, below => absurd below (Nat.not_lt_zero number)
  | bound + 1, all, number, below => by
      rw [allBelow, Bool.and_eq_true] at all
      rcases Nat.lt_succ_iff_lt_or_eq.mp below with less | rfl
      · exact of_allBelow all.2 number less
      · exact all.1

/-- The value of a function at a number, which is worked out first. -/
def strict (value : ℕ → ℕ) : ℕ → ℕ
  | 0 => value 0
  | less + 1 => value (less + 1)

lemma strict_eq (value : ℕ → ℕ) (number : ℕ) : strict value number = value number := by
  cases number <;> rfl

end Transformer.TwoBases.TablePrice
