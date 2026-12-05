module

public import Transformer.CapriFourBit.RoundingCoins

/-!
# Three random bits plus one optional bit

Capri backward rounding, finite-coin experiment. Fix the endpoints and the
four-bit comparator before drawing. Its sixteen possible ranks form eight
adjacent pairs. A tie breaker is useful only when the two ranks in a pair
disagree. The fallback bit is uniform conditional on its prefix.
-/

@[expose] public section
namespace Transformer.CapriFourBit.RoundingCoins

/-- All sixteen reference ranks have a unique three-bit prefix and one-bit suffix. -/
def joinNibble : Fin 8 × Fin 2 ≃ Fin 16 where
  toFun p := ⟨2 * p.1.val + p.2.val, by have := p.1.isLt; have := p.2.isLt; omega⟩
  invFun n := (⟨n.val / 2, by have := n.isLt; omega⟩, ⟨n.val % 2, by omega⟩)
  left_inv := by
    rintro ⟨a, b⟩
    apply Prod.ext <;> apply Fin.ext <;> dsimp <;> have := b.isLt <;> omega
  right_inv n := by apply Fin.ext; dsimp; omega

/-- Inspect the two possible full ranks without drawing their last bit. -/
def inspectThree (cut top : ℕ) : Decision :=
  if 2 * top + 1 < cut then .high
  else if 2 * top < cut then .refine else .low

def threeOneHigh (cut : ℕ) (top : Fin 8) (bit : Fin 2) : Prop :=
  match inspectThree cut top.val with
  | .high => True
  | .low => False
  | .refine => bit.val = 0

/-- Three-plus-one comparison. The decision is pointwise identical to the
eager four-bit comparator on the same prefix and bit, including either endpoint. -/
theorem three_one_iff_four (cut : ℕ) (a : Fin 8) (b : Fin 2) :
    threeOneHigh cut a b ↔ (joinNibble (a, b)).val < cut := by
  have hb := b.isLt
  by_cases both : 2*a.val+1 < cut
  · simp [threeOneHigh, inspectThree, both, joinNibble]; omega
  · by_cases first : 2*a.val < cut
    · simp [threeOneHigh, inspectThree, both, first, joinNibble]; omega
    · simp [threeOneHigh, inspectThree, both, first, joinNibble]; omega

/-- Relative to the original 24-bit comparison, zero-filling the omitted
twenty bits gives exactly the fixed four-bit decisions from RoundingCoins. -/
theorem three_one_iff_zero_suffix (cut : ℕ) (a : Fin 8) (b : Fin 2) :
    threeOneHigh ((cut + 1048575) / 1048576) a b ↔
      (joinNibble (a, b)).val * 1048576 < cut := by
  rw [three_one_iff_four]
  omega

/-- For an even four-bit cutoff all eight pairs are homogeneous. For an odd
one exactly the prefix containing the cutoff consumes the fourth bit. -/
theorem fourth_bit_count (cut : ℕ) (hc : cut ≤ 16) :
    ((Finset.range 8).filter (fun a => inspectThree cut a = .refine)).card = cut % 2 := by
  have refine (a : ℕ) : inspectThree cut a = .refine ↔ 2*a+1 = cut := by
    unfold inspectThree
    split_ifs <;> simp_all <;> omega
  by_cases even : cut % 2 = 0
  · have none (a : ℕ) : ¬(2*a+1 = cut) := by omega
    simp [refine, none, even]
  · have inside : cut/2 < 8 := by omega
    have same : (Finset.range 8).filter (fun a => inspectThree cut a = .refine) = {cut/2} := by
      ext a
      simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_singleton, refine]
      omega
    rw [same, Finset.card_singleton]
    omega

/-- Under uniform three-bit prefixes, average requested randomness is three
bits at even cutoffs and 25/8 bits at odd cutoffs. -/
theorem three_one_expected_bits (cut : ℕ) (hc : cut ≤ 16) :
    3 + ((((Finset.range 8).filter (fun a => inspectThree cut a = .refine)).card : ℚ) / 8)
      = if cut % 2 = 0 then 3 else 25/8 := by
  rw [fourth_bit_count cut hc]
  split
  · rename_i h; simp [h]
  · have h : cut % 2 = 1 := by omega
    norm_num [h]

example : ((Finset.range 8).filter (fun a => inspectThree 1 a = .refine)).card = 1 := by
  rw [fourth_bit_count 1 (by decide)]

example : 3 + ((((Finset.range 8).filter (fun a => inspectThree 2 a = .refine)).card : ℚ) / 8)
    = 3 := by rw [three_one_expected_bits 2 (by decide)]; norm_num

end Transformer.CapriFourBit.RoundingCoins
