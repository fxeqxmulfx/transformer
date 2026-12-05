module

public import Transformer.CapriFourBit.ThreePlusOne

/-!
# Native Capri NVFP4 alternatives to three-plus-one

For a fixed four-bit cutoff the first two bits group the sixteen ranks into
four intervals of length four. We may settle an entire interval at once.
A fixed three-bit comparator instead discards the low bit of the four-bit rank.
-/

@[expose] public section
namespace Transformer.CapriFourBit.RoundingCoins

/-- The sixteen four-bit ranks partition into four equally likely pairs
of two-bit fields when the source word is uniform. -/
def joinTwoTwo : Fin 4 × Fin 4 ≃ Fin 16 := finProdFinEquiv

def inspectTwo (cut a : ℕ) : Decision :=
  if 4*a + 3 < cut then .high else if 4*a < cut then .refine else .low

def twoTwoHigh (cut : ℕ) (a b : Fin 4) : Prop :=
  match inspectTwo cut a.val with
  | .high => True
  | .low => False
  | .refine => b.val < cut % 4

/-- The two-plus-two decoder gives the eager four-bit decision for each word.
Only a cutoff strictly inside the four-rank interval can require its suffix. -/
theorem two_two_iff_four (cut : ℕ) (a b : Fin 4) :
    twoTwoHigh cut a b ↔ (joinTwoTwo (a,b)).val < cut := by
  change twoTwoHigh cut a b ↔ b.val + 4*a.val < cut
  have hb := b.isLt
  by_cases both : 4*a.val + 3 < cut
  · simp [twoTwoHigh, inspectTwo, both]; omega
  · by_cases first : 4*a.val < cut
    · simp [twoTwoHigh, inspectTwo, both, first]; omega
    · simp [twoTwoHigh, inspectTwo, both, first]; omega

/-- Under a uniform two-bit prefix either no prefix or exactly one of four
needs the final two bits, according to the four-bit cutoff modulo four. -/
theorem final_pair_count (cut : ℕ) (hc : cut ≤ 16) :
    ((Finset.range 4).filter (fun a => inspectTwo cut a = .refine)).card =
      if cut % 4 = 0 then 0 else 1 := by
  have refine (a : ℕ) : inspectTwo cut a = .refine ↔ a = cut/4 ∧ cut%4 ≠ 0 := by
    unfold inspectTwo
    split_ifs <;> simp_all <;> omega
  by_cases aligned : cut % 4 = 0
  · simp [aligned, refine]
  · have inside : cut/4 < 4 := by omega
    have same : (Finset.range 4).filter (fun a => inspectTwo cut a = .refine) = {cut/4} := by
      ext a
      simp [refine, aligned, inside]
    simp [same, aligned]

/-- For the exact four-bit decision, the expected lazy-source budget is two
bits on aligned cutoffs and five halves on all other cutoffs. -/
theorem two_two_expected_bits (cut : ℕ) (hc : cut ≤ 16) :
    2 + 2 * ((((Finset.range 4).filter (fun a => inspectTwo cut a = .refine)).card : ℚ) / 4)
      = if cut%4 = 0 then 2 else 5/2 := by
  rw [final_pair_count cut hc]
  split <;> norm_num

/-- Using the leading three bits alone chooses upper at the left rank of
each two-rank bucket. Relative to an eager four-bit cutoff its excess
probability is zero at even cutoffs and exactly 1/16 at odd cutoffs. -/
theorem fixed_three_excess (cut : ℕ) (hc : cut ≤ 16) :
    ((((Finset.range 8).filter (fun a => 2*a < cut)).card : ℚ) / 8 - (cut : ℚ)/16)
      = (cut%2 : ℕ)/ (16 : ℚ) := by
  have same : (Finset.range 8).filter (fun a => 2*a < cut) = Finset.range ((cut+1)/2) := by
    ext a
    simp only [Finset.mem_filter, Finset.mem_range]
    omega
  have hn : 2 * ((cut+1)/2) = cut + cut%2 := by omega
  have hq : (2:ℚ) * (((cut+1)/2 : ℕ) : ℚ) = (cut : ℚ) + (cut%2 : ℕ) := by exact_mod_cast hn
  rw [same, Finset.card_range]
  linarith

example : ((Finset.range 4).filter (fun a => inspectTwo 5 a = .refine)).card = 1 := by
  rw [final_pair_count 5 (by decide)]; norm_num

example : 2 + 2 * ((((Finset.range 4).filter (fun a => inspectTwo 4 a = .refine)).card : ℚ) / 4)
    = 2 := by rw [two_two_expected_bits 4 (by decide)]; norm_num

example : ((((Finset.range 8).filter (fun a => 2*a < 5)).card : ℚ)/8 - 5/16) = 1/16 := by
  simpa using fixed_three_excess 5 (by decide)

end Transformer.CapriFourBit.RoundingCoins
