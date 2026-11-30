import Mathlib.Algebra.Group.Units.Equiv
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Data.ZMod.Basic

/-!
# Operand interactions in CAPRI Nano's division task

Logits before the first branch are a sum of one numerator term and one
denominator term, up to a common positive RMS normalization factor. The
two quotient diagonals used below each visit every numerator and denominator
once. Their sums force opposite inequalities on the same pair of totals.
-/

namespace Transformer.Grokking.FiniteRecovery.CapriNano

open scoped BigOperators

/-- Strict group-division classification on the full table requires a score
interaction between operands. This applies to CAPRI Nano's nonzero residues. -/
theorem exists_failure_of_additive_scores {G : Type*} [Group G] [Fintype G]
    (left right : G → G → ℝ) {q r : G} (hqr : q ≠ r) :
    ∃ a b rival : G, rival ≠ a / b ∧
      left a (a / b) + right b (a / b) ≤ left a rival + right b rival := by
  classical
  by_contra! strict
  let total (c : G) := (∑ a : G, left a c) + ∑ b : G, right b c
  have diagonal (v c : G) : (∑ b : G, (left (v * b) c + right b c)) = total c := by
    rw [Finset.sum_add_distrib]
    exact congrArg (fun x => x + ∑ b : G, right b c)
      (Equiv.sum_comp (Equiv.mulLeft v) fun a : G => left a c)
  have wins {v c : G} (hne : c ≠ v) : total c < total v := by
    have hb (b : G) : left (v * b) c + right b c < left (v * b) v + right b v := by
      simpa only [mul_div_cancel_right] using strict (v * b) b c
        (by simpa only [mul_div_cancel_right] using hne)
    have h := Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty (fun b _ => hb b)
    rwa [diagonal, diagonal] at h
  exact (lt_asymm (wins hqr) (wins hqr.symm))

example (left right : (ZMod 97)ˣ → (ZMod 97)ˣ → ℝ) :
    ∃ a b rival : (ZMod 97)ˣ, rival ≠ a / b ∧
      left a (a / b) + right b (a / b) ≤ left a rival + right b rival :=
  exists_failure_of_additive_scores left right (q := 1) (r := -1) (by decide)

#print axioms exists_failure_of_additive_scores

end Transformer.Grokking.FiniteRecovery.CapriNano
