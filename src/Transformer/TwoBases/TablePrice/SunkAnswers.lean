module

public import Transformer.TwoBases.TablePrice.NearWeights
public import Transformer.TwoBases.TablePrice.Overlap
public import Transformer.TwoBases.TablePrice.PackedLags
public import Transformer.TwoBases.TablePrice.Recorded
public import Transformer.TwoBases.TablePrice.SplitWeights

/-!
# The recorded splits: what a layer pays that sinks the hidden answers

Source: `experiments/capri_milli_mixed/README.md`, *What the scores are made of*. There the table of
the pairs is a term of the scores, "what is a function of no two of `x`, `c`, `q` and their sums and
differences", and its lifts of the answers sum to `0` over all pairs: at update 100,000 it lifts
them by `0.81` on the seen pairs and by `-14.19` on the hidden ones. So such a table is not silent
at the hidden pairs, it sinks their answers, and that is dear.

* `recorded_sunk_le`: on a recorded split two values of `x`, or two of `c`, have few hidden pairs
  with the same answers. So the sum of the lifts of the 500 hidden answers is at most `√5` times the
  price, up or down, for any layer.

So a layer whose lifts sum to nothing over all pairs pays much for what it lifts the seen answers
by. `SunkPrice.lean` has the numbers, and `RecordedPairTerm.lean` what they say of the term itself.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice.Splits

/-! ## The hidden pairs that two lines share -/

/-- One if the pair with this `x` and this answer is hidden. -/
def hiddenByRow (rows x answer : ℕ) : ℕ :=
  hiddenBit rows x (Nat.mod (Nat.add answer (Nat.sub 97 x)) 97)

/-- One if the pair with this `c` and this answer is hidden. -/
def hiddenByColumn (rows c answer : ℕ) : ℕ :=
  hiddenBit rows (Nat.mod (Nat.add answer (Nat.sub 97 c)) 97) c

/-- How many answers two values of `x` have hidden together at most, on each recorded split. -/
def rowShare : Fin 10 → ℕ := ![4, 4, 4, 5, 3, 4, 3, 3, 3, 4]

lemma rowShare_le : ∀ seed, rowShare seed ≤ 8 := by decide

/-- The hidden pairs of each recorded split, as the kernel reads them. -/
def hiddenRows : Fin 10 → ℕ :=
  ![rows0, rows1, rows2, rows3, rows4, rows5, rows6, rows7, rows8, rows9]

/-- **Two lines share few hidden answers**: two values of `x` and two of `c` together at most 8. -/
theorem hidden_share : ∀ seed : Fin 10,
    overlapsBelow (rowShare seed) (hiddenByRow (hiddenRows seed)) = true ∧
      overlapsBelow (8 - rowShare seed) (hiddenByColumn (hiddenRows seed)) = true := by
  decide +kernel

lemma hiddenBit_le (rows x c : ℕ) : hiddenBit rows x c ≤ 1 :=
  Nat.lt_succ_iff.mp (Nat.mod_lt _ two_pos)

/-- A number that is one or zero, by what it tells. -/
lemma cast_bit {told : Prop} [Decidable told] {bit : ℕ} (le : bit ≤ 1) (tells : told ↔ bit ≠ 0) :
    (bit : ℝ) = if told then 1 else 0 := by
  by_cases yes : told
  · rw [ite_eq_left yes, le_antisymm le (Nat.one_le_iff_ne_zero.mpr (tells.mp yes)), Nat.cast_one]
  · rw [ite_eq_right yes, by_contra fun nonzero => yes (tells.mpr nonzero), Nat.cast_zero]

/-- What two lines share, in real numbers. -/
lemma sum_abs_hidden_le {table : ℕ → ℕ → ℕ} (le : ∀ row place, table row place ≤ 1) {limit : ℕ}
    (below : overlapsBelow limit table = true) {weight : ZMod 97 → ZMod 97 → ℝ}
    (value : ∀ row place, |weight row place| = table row.val place.val) {x y : ZMod 97}
    (other : x ≠ y) : ∑ place, |weight x place| * |weight y place| ≤ limit := by
  have h := square_le_of_overlaps (fun row place => (le row place).trans (by norm_num)) below other
  simp only [value, cast_square]
  exact_mod_cast h

/-- What a unit gets out of the hidden pairs alone. -/
lemma norm_hidden_pairing_le {rows share : ℕ} (few : share ≤ 8)
    (row_share : overlapsBelow share (hiddenByRow rows) = true)
    (column_share : overlapsBelow (8 - share) (hiddenByColumn rows) = true)
    {weight : ZMod 97 × ZMod 97 → ℝ}
    (value : ∀ pair, weight pair = hiddenBit rows pair.1.val pair.2.val)
    (left right out : ZMod 97 → ℂ) :
    ‖weighedPairing weight left right (centered out)‖ ≤
      √5 * (size left * size right * size out) := by
  have by_row : ∀ x answer : ZMod 97, |weight (x, answer - x)| =
      hiddenByRow rows x.val answer.val := fun x answer => by
    rw [value, Nat.abs_cast, val_sub_eq]
    rfl
  have by_column : ∀ c answer : ZMod 97, |weight (answer - c, c)| =
      hiddenByColumn rows c.val answer.val := fun c answer => by
    rw [value, Nat.abs_cast, val_sub_eq]
    rfl
  have top : ∀ pair, weight pair ^ 2 ≤ 1 := fun pair => by
    rw [value]
    exact pow_le_one₀ (Nat.cast_nonneg _) (Nat.cast_le_one.mpr (hiddenBit_le _ _ _))
  have root := Real.sq_sqrt (show (0 : ℝ) ≤ 5 by norm_num)
  have h := size_meeting_le_of_overlap (rows := share) (columns := (8 - share : ℕ)) (bound := √5)
    (fun x y other => sum_abs_hidden_le (fun x _ => hiddenBit_le rows x _) row_share by_row other)
    (fun c d other => sum_abs_hidden_le (fun c _ => hiddenBit_le rows _ c) column_share by_column
      other) (Nat.cast_nonneg _) (Nat.cast_nonneg _) top (Real.sqrt_nonneg _)
      (by rw [root, Nat.cast_sub few]; push_cast; linarith) left right
  calc _ ≤ _ := norm_pairing_centered_le _ left right out
    _ ≤ √5 * (size left * size right) * size out :=
        mul_le_mul_of_nonneg_right ((size_centered_le _).trans h) (zero_le_size out)
    _ = _ := by ring

/-- **The lifts of the 500 hidden answers sum to at most `√5` times the price**, up or down. Nothing
is asked of the layer, and its weights may be complex. -/
theorem recorded_sunk_le (seed : Fin 10) (layer : Layer (ZMod 97)) :
    |∑ pair ∈ (recordedSeen seed)ᶜ, layer.lift pair| ≤ √5 * layer.price := by
  obtain ⟨row_share, column_share⟩ := hidden_share seed
  have split : (recordedSeen seed)ᶜ = hiddenOf (hiddenRows seed) := compl_compl _
  set weight : ZMod 97 × ZMod 97 → ℝ := fun pair =>
    if pair ∈ (recordedSeen seed)ᶜ then 1 else 0
  have value : ∑ pair ∈ (recordedSeen seed)ᶜ, layer.lift pair =
      ∑ j, (weighedPairing weight (layer.left j) (layer.right j) (centered (layer.out j))).re := by
    rw [sum_re_weighedPairing]
    simp only [weight, ite_mul, one_mul, zero_mul, sum_ite_mem, univ_inter]
  rw [value, Layer.price, mul_sum]
  have told : ∀ pair, weight pair = hiddenBit (hiddenRows seed) pair.1.val pair.2.val := fun pair =>
    (cast_bit (hiddenBit_le _ _ _) (by rw [split]; exact hiddenBit_eq pair)).symm
  exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => (Complex.abs_re_le_norm _).trans
    (norm_hidden_pairing_le (rowShare_le seed) row_share column_share told _ _ _))

end Transformer.TwoBases.TablePrice
