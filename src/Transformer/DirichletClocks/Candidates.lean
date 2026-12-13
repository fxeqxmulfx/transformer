module

public import Transformer.DirichletClocks.Notches

/-!
# What one character sees

Source: Field Notes, *Capri-Micro divides with Dirichlet clocks*, § *What does division do to the
arrows?*, § *How do you combine the hints?* and § *How can it answer a pair it never saw?*
(`experiments/rotate90_analytic/blog/src/dirichlet-clocks.ts`).

* `card_chi_eq_one`: on a cell with `a, b ≠ 0`, the arrow `χₖ(a/(bq))` points at 1 for exactly
  `gcd(k, 96)` candidates `q`. The note's cases: "At k = 1 … only the answer points at 1"
  (`card_chi_one_eq_one`), "At k = 12 the arrow points at 1 for twelve candidates at once"
  (`card_chi_twelve_eq_one`), and at `k = 48` "Forty-eight" (`card_chi_48_eq_one`).
* `chi_neg`, `re_chi_neg`: "χ₉₆₋ₖ is the mirror image of χₖ and has the same real part" (`96 − k` is
  `-k` in `ZMod 96`).
* `chi_three_entries`, `chi_div_of_three`: "For a ≠ 0, any entry follows from three others,
  χₖ(a′/b′) = χₖ(a′/b) · χₖ(a/b′) / χₖ(a/b)". The note's table has no column `b = 0`, so the
  division form also takes `b ≠ 0`; the product form holds for all four entries.
-/

@[expose] public section

namespace Transformer.DirichletClocks

open Complex
open scoped ComplexConjugate

local instance fact97Candidates : Fact (Nat.Prime 97) := ⟨by decide⟩

lemma wave_eq_one_iff (k d : ZMod 96) : wave k d = 1 ↔ k * d = 0 := by
  rw [wave, ← AddChar.map_zero_eq_one (ZMod.stdAddChar (N := 96))]
  exact ZMod.injective_stdAddChar.eq_iff

lemma ne_zero_of_chi_eq_one {k : ZMod 96} {a b q : ZMod 97} (h : chi k (a / (b * q)) = 1) :
    q ≠ 0 := by
  rintro rfl
  rw [mul_zero, div_zero, chi_zero] at h
  exact zero_ne_one h

/-- The number of `d` modulo 96 with `k · d = 0` is `gcd(k, 96)`. -/
lemma card_mul_eq_zero (k : ZMod 96) :
    (Finset.univ.filter fun d : ZMod 96 => k * d = 0).card = Nat.gcd k.val 96 := by
  revert k
  decide +kernel

/-- **One character points at 1 for `gcd(k, 96)` candidates.** -/
theorem card_chi_eq_one (k : ZMod 96) {a b : ZMod 97} (ha : a ≠ 0) (hb : b ≠ 0) :
    (Finset.univ.filter fun q => chi k (a / (b * q)) = 1).card = Nat.gcd k.val 96 := by
  rw [← card_mul_eq_zero]
  refine Finset.card_nbij (notch a b) (fun q hq => ?_) (fun q hq q' hq' h => ?_) fun d hd => ?_
  · have h1 := (Finset.mem_filter.mp (Finset.mem_coe.mp hq)).2
    rw [chi_div_mul k ha hb (ne_zero_of_chi_eq_one h1), wave_eq_one_iff] at h1
    exact Finset.mem_coe.mpr (Finset.mem_filter.mpr ⟨Finset.mem_univ _, h1⟩)
  · exact notch_bijOn.injOn
      (ne_zero_of_chi_eq_one (Finset.mem_filter.mp (Finset.mem_coe.mp hq)).2)
      (ne_zero_of_chi_eq_one (Finset.mem_filter.mp (Finset.mem_coe.mp hq')).2) h
  · obtain ⟨q, hq, rfl⟩ := (notch_bijOn (a := a) (b := b)).surjOn (Set.mem_univ d)
    refine ⟨q, Finset.mem_coe.mpr (Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩), rfl⟩
    rw [chi_div_mul k ha hb hq, wave_eq_one_iff]
    exact (Finset.mem_filter.mp (Finset.mem_coe.mp hd)).2

/-- At `k = 1` only the answer points at 1. -/
theorem card_chi_one_eq_one {a b : ZMod 97} (ha : a ≠ 0) (hb : b ≠ 0) :
    (Finset.univ.filter fun q => chi 1 (a / (b * q)) = 1).card = 1 :=
  card_chi_eq_one 1 ha hb

/-- At `k = 12` the arrow points at 1 for twelve candidates. -/
theorem card_chi_twelve_eq_one {a b : ZMod 97} (ha : a ≠ 0) (hb : b ≠ 0) :
    (Finset.univ.filter fun q => chi 12 (a / (b * q)) = 1).card = 12 :=
  card_chi_eq_one 12 ha hb

/-- At `k = 48` the arrow points at 1 for forty-eight candidates. -/
theorem card_chi_48_eq_one {a b : ZMod 97} (ha : a ≠ 0) (hb : b ≠ 0) :
    (Finset.univ.filter fun q => chi 48 (a / (b * q)) = 1).card = 48 :=
  card_chi_eq_one 48 ha hb

/-- **`χ₋ₖ` is the mirror image of `χₖ`.** -/
theorem chi_neg (k : ZMod 96) (a : ZMod 97) : chi (-k) a = conj (chi k a) := by
  by_cases ha : a = 0
  · simp [ha, chi_zero]
  · rw [chi_apply_of_ne _ ha, chi_apply_of_ne _ ha, wave, wave, neg_mul,
      AddChar.map_neg_eq_conj]

/-- `χ₋ₖ` and `χₖ` have the same real part. -/
theorem re_chi_neg (k : ZMod 96) (a : ZMod 97) : (chi (-k) a).re = (chi k a).re := by
  rw [chi_neg, conj_re]

/-- **The three-entry rule, product form**: `χₖ(a′/b′) · χₖ(a/b) = χₖ(a′/b) · χₖ(a/b′)`. -/
theorem chi_three_entries (k : ZMod 96) (a b a' b' : ZMod 97) :
    chi k (a' / b') * chi k (a / b) = chi k (a' / b) * chi k (a / b') := by
  simp only [chi_div]
  ring

/-- **Any entry follows from three others** when the cell `(a, b)` has `a, b ≠ 0`. -/
theorem chi_div_of_three (k : ZMod 96) {a b : ZMod 97} (ha : a ≠ 0) (hb : b ≠ 0)
    (a' b' : ZMod 97) : chi k (a' / b') = chi k (a' / b) * chi k (a / b') / chi k (a / b) := by
  have h0 : chi k (a / b) ≠ 0 := by
    rw [← norm_ne_zero_iff, norm_chi k (div_ne_zero ha hb)]
    exact one_ne_zero
  rw [eq_div_iff h0, chi_three_entries]

example := card_chi_eq_one 7 (a := 68) (b := 52) (by decide) (by decide)

example := card_chi_one_eq_one (a := 68) (b := 52) (by decide) (by decide)

example := card_chi_twelve_eq_one (a := 68) (b := 52) (by decide) (by decide)

example := card_chi_48_eq_one (a := 68) (b := 52) (by decide) (by decide)

example := chi_div_of_three 1 (a := 68) (b := 52) (by decide) (by decide) 61 1

example := ne_zero_of_chi_eq_one (k := 0) (a := 1) (b := 1) (q := 1) (by
  rw [mul_one, div_one, (chi_eq_one_iff 0).mpr rfl, MulChar.one_apply isUnit_one])

end Transformer.DirichletClocks
