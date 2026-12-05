module

public import Mathlib.Data.Finset.Range
public import Mathlib.Tactic

/-!
# Four random bits for Capri stochastic rounding

The Capri NVFP4 experiment uses a discrete 24-bit uniform variate in the
backward encoder. For a fixed pair of endpoints, let `cut` count the reference
words selecting the upper endpoint. We compare testing only the first nibble
(with a zero suffix) and requesting the remaining twenty bits on a boundary.
This is a finite uniform-word model. Neither hash independence nor GPU costs
are assumptions of the arithmetic results.
-/

@[expose] public section

namespace Transformer.CapriFourBit.RoundingCoins

abbrev Prefix := Fin 16
abbrev Suffix := Fin 1048576
abbrev Word := Fin 16777216

/-- Capri finite-coin model. Concatenation counts each 24-bit word once
when the four-bit prefix and twenty-bit suffix are independent and uniform. -/
def joinWords : Prefix × Suffix ≃ Word where
  toFun p := ⟨p.1.val * 1048576 + p.2.val, by have := p.1.isLt; have := p.2.isLt; omega⟩
  invFun w := (⟨w.val / 1048576, by have := w.isLt; omega⟩,
    ⟨w.val % 1048576, by omega⟩)
  left_inv := by
    rintro ⟨a,b⟩
    apply Prod.ext <;> apply Fin.ext <;> dsimp <;> have := b.isLt <;> omega
  right_inv w := by apply Fin.ext; dsimp; omega

/-- Capri finite-coin model. The endpoints correspond to fixed decisions.
A partial prefix interval that contains the cutoff requests more bits. -/
inductive Decision where
  | low | high | refine
  deriving DecidableEq

def inspect (cut : ℕ) (a : ℕ) : Decision :=
  if a < cut / 1048576 then .high
  else if a = cut / 1048576 ∧ cut % 1048576 ≠ 0 then .refine else .low

def adaptiveHigh (cut : ℕ) (a : Prefix) (b : Suffix) : Prop :=
  match inspect cut a.val with
  | .low => False
  | .high => True
  | .refine => b.val < cut % 1048576

/-- Capri adaptive comparison agrees on *every word* with the strict
upper-endpoint test. Any subsequent use of that decision is thus unchanged
under this coupling, including the product of two separately sampled operands. -/
theorem adaptive_iff_word_lt (cut : ℕ) (a : Prefix) (b : Suffix) :
    adaptiveHigh cut a b ↔ (joinWords (a,b)).val < cut := by
  have hb := b.isLt
  by_cases high : a.val < cut / 1048576
  · simp [adaptiveHigh, inspect, high, joinWords]; omega
  · by_cases partialPrefix : a.val = cut / 1048576 ∧ cut % 1048576 ≠ 0
    · simp [adaptiveHigh, inspect, partialPrefix, joinWords]; omega
    · simp [adaptiveHigh, inspect, high, partialPrefix, joinWords]; omega

/-- Capri fixed four-bit comparator. Exactly this many of the sixteen
prefixes select the upper endpoint if the twenty low bits are discarded. -/
theorem fixed_high_count (cut : ℕ) (hc : cut ≤ 16777216) :
    ((Finset.range 16).filter (fun a => a * 1048576 < cut)).card =
      (cut + 1048575) / 1048576 := by
  have same : (Finset.range 16).filter (fun a => a * 1048576 < cut) =
      Finset.range ((cut + 1048575) / 1048576) := by
    ext a
    simp only [Finset.mem_filter, Finset.mem_range]
    omega
  simp [same]

/-- Capri finite-coin model. The discrete 24-bit comparator has exactly
`cut` upper words, including at probability zero and one. -/
theorem reference_high_count (cut : ℕ) (hc : cut ≤ 16777216) :
    ((Finset.range 16777216).filter (· < cut)).card = cut := by
  have same : (Finset.range 16777216).filter (· < cut) = Finset.range cut := by
    ext a
    simp only [Finset.mem_filter, Finset.mem_range]
    omega
  simp [same]

/-- A bracket of width `width` gains `width` whenever the upper value is
chosen. In the direct four-bit comparator the increase in the mean is at
most 1,048,575 / 16,777,216 of that width. Cutoff one attains the bound. -/
theorem fixed_mean_error (cut : ℕ) (width : ℚ) (hw : 0 ≤ width) :
    let bias := width * ((((cut + 1048575) / 1048576 : ℕ) : ℚ) / 16 - (cut : ℚ) / 16777216)
    0 ≤ bias ∧ bias ≤ width * (1048575 / 16777216) := by
  have lo : cut ≤ ((cut + 1048575) / 1048576) * 1048576 := by omega
  have hi : ((cut + 1048575) / 1048576) * 1048576 ≤ cut + 1048575 := by omega
  have lo' : (cut : ℚ) ≤ (((cut + 1048575) / 1048576 : ℕ) : ℚ) * 1048576 := by exact_mod_cast lo
  have hi' : (((cut + 1048575) / 1048576 : ℕ) : ℚ) * 1048576 ≤ (cut : ℚ) + 1048575 := by exact_mod_cast hi
  dsimp only
  constructor
  · apply mul_nonneg hw; linarith
  · apply mul_le_mul_of_nonneg_left _ hw; linarith

/-- Capri finite-coin counterexample. On the unit bracket the target
probability 1/32 is representable by the 24-bit generator. Every decision
based solely on one uniformly drawn nibble has probability `j/16` for
some integer count `j`, and none of those equals 1/32. -/
theorem four_bits_cannot_represent_one_over_32 (j : ℕ) : (j : ℚ) / 16 ≠ 1/32 := by
  intro h
  have h' : (2 : ℚ) * j = 1 := by linarith
  have hn : 2 * j = 1 := by exact_mod_cast h'
  omega

/-- At an aligned cutoff, every nibble decides immediately. At any other
admissible cutoff exactly one of the sixteen prefixes requests a suffix. -/
theorem refinement_count (cut : ℕ) (hc : cut ≤ 16777216) :
    ((Finset.range 16).filter (fun a => inspect cut a = .refine)).card =
      if cut % 1048576 = 0 then 0 else 1 := by
  have refine (a : ℕ) : inspect cut a = .refine ↔ a = cut / 1048576 ∧ cut % 1048576 ≠ 0 := by
    unfold inspect
    split_ifs <;> simp_all
    omega
  by_cases aligned : cut % 1048576 = 0
  · simp [refine, aligned]
  · have same : (Finset.range 16).filter (fun a => inspect cut a = .refine) =
          {cut / 1048576} := by
      have inside : cut / 1048576 < 16 := by omega
      ext a
      simp [refine, aligned, inside]
    simp [same, aligned]

/-- Expected bits requested from a lazy source. Four are always read and
twenty more only at the unique undecided prefix, giving at most 5.25 bits. -/
theorem adaptive_expected_bits (cut : ℕ) (hc : cut ≤ 16777216) :
    4 + 20 * ((((Finset.range 16).filter (fun a => inspect cut a = .refine)).card : ℚ) / 16)
      = if cut % 1048576 = 0 then 4 else 21 / 4 := by
  rw [refinement_count cut hc]
  split <;> norm_num

example : ((Finset.range 16).filter (fun a => a * 1048576 < 524288)).card = 1 := by
  rw [fixed_high_count 524288 (by decide)]

example : ((Finset.range 16777216).filter (· < 524288)).card = 524288 :=
  reference_high_count _ (by decide)

example : 4 + 20 * ((((Finset.range 16).filter (fun a => inspect 524288 a = .refine)).card : ℚ) / 16)
    = 21 / 4 := by rw [adaptive_expected_bits 524288 (by decide)]; norm_num

example : (0 : ℚ) ≤ 1 := by decide
example : (1 : ℚ) / 16 - 1 / 16777216 = 1048575 / 16777216 := by norm_num

end Transformer.CapriFourBit.RoundingCoins
