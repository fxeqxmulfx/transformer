module

public import Mathlib.Algebra.GroupWithZero.Units.Equiv
public import Transformer.TwoBases.Clocks

/-!
# The ledger of `a / b + c`: the parts that lift every answer by 0 in all

Source: Field Notes, *Capri-Milli computes a / b + c in two bases*, § *What eats the clock's
lead?* (`experiments/rotate90_analytic/blog/src/two-bases.ts`). The table has the 903,264 triples
`(a, b, c)` with `b ≠ 0` (`card_triples`), with answer `a / b + c`. A part of the scores that
depends on one input `u` and the candidate `q`, and averages to 0 over the candidates, lifts the
answer of each triple by its value at the answer.

* `sum_lift_input`: such a part of `a`, of `b`, of `c` or of the quotient `a / b` lifts the
  answers by exactly 0 in total over the table, because each input, held fixed, still meets every
  answer equally often.
* `sum_lift_answer`: so does a part `S(s, q)` of the answer with `Σₛ S(s, s) = 0`, such as a bias
  of the candidate alone.
* `lift_balance`: for any set `T` of triples, the total lift over `T` and over the other triples
  add up to 0, so on two halves of equal size the mean lifts are opposite.
-/

@[expose] public section

namespace Transformer.TwoBases

local instance fact97Ledger : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- A triple `(a, b, c)` of the table. -/
abbrev Triple := ZMod 97 × ZMod 97 × ZMod 97

/-- **The triples of the table**: every `a` and `c`, and `b ≠ 0`. -/
def triples : Finset Triple := Finset.univ ×ˢ ((Finset.univ.erase 0) ×ˢ Finset.univ)

/-- **The answer of a triple**, `a / b + c`. -/
def answer (t : Triple) : ZMod 97 := t.1 / t.2.1 + t.2.2

/-- The table has 97 · 96 · 97 = 903,264 triples. -/
theorem card_triples : triples.card = 903264 := by
  rw [triples, Finset.card_product, Finset.card_product,
    Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ, ZMod.card]

lemma sum_triples (f : Triple → ℝ) :
    ∑ t ∈ triples, f t = ∑ a, ∑ b ∈ Finset.univ.erase 0, ∑ c, f (a, b, c) := by
  rw [triples, Finset.sum_product]
  exact Finset.sum_congr rfl fun a _ => Finset.sum_product _ _ _

/-- Shifting by `x` permutes the remainders. -/
lemma sum_shift (g : ZMod 97 → ℝ) (x : ZMod 97) : ∑ c, g (x + c) = ∑ q, g q :=
  Equiv.sum_comp (Equiv.addLeft x) g

/-- For `b ≠ 0`, `a ↦ a / b + c` permutes the remainders. -/
lemma sum_div_shift (g : ZMod 97 → ℝ) {b : ZMod 97} (hb : b ≠ 0) (c : ZMod 97) :
    ∑ a, g (a / b + c) = ∑ q, g q :=
  Equiv.sum_comp ((Equiv.divRight₀ b hb).trans (Equiv.addRight c)) g

/-- **The parts of `a`, `b`, `c` and the quotient lift the answers by exactly 0 in total.** -/
theorem sum_lift_input (P : ZMod 97 → ZMod 97 → ℝ) (hP : ∀ u, ∑ q, P u q = 0) :
    ∑ t ∈ triples, P t.1 (answer t) = 0 ∧ ∑ t ∈ triples, P t.2.1 (answer t) = 0 ∧
      ∑ t ∈ triples, P t.2.2 (answer t) = 0 ∧ ∑ t ∈ triples, P (t.1 / t.2.1) (answer t) = 0 := by
  simp only [sum_triples, answer]
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp [sum_shift (P _), hP]
  · simp [sum_shift (P _), hP]
  · rw [Finset.sum_comm]
    refine Finset.sum_eq_zero fun b hb => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_eq_zero fun c _ => ?_
    rw [sum_div_shift (P c) (Finset.ne_of_mem_erase hb) c, hP]
  · simp [sum_shift (P _), hP]

/-- **A part of the answer with `Σₛ S(s, s) = 0` lifts the answers by exactly 0 in total.** -/
theorem sum_lift_answer (S : ZMod 97 → ZMod 97 → ℝ) (hS : ∑ s, S s s = 0) :
    ∑ t ∈ triples, S (answer t) (answer t) = 0 := by
  simp only [sum_triples, answer]
  simp [sum_shift (fun s => S s s), hS]

/-- **The lift over a set of triples and over the others add up to the total.** -/
theorem lift_balance (f : Triple → ℝ) (hf : ∑ t ∈ triples, f t = 0) {T : Finset Triple}
    (hT : T ⊆ triples) : ∑ t ∈ T, f t + ∑ t ∈ triples \ T, f t = 0 := by
  rw [add_comm, Finset.sum_sdiff hT, hf]

/-- A part that votes 96 for `q = u` and −1 for the other candidates averages to 0 over them. -/
lemma sum_vote (u : ZMod 97) : ∑ q : ZMod 97, (if q = u then (96 : ℝ) else -1) = 0 := by
  rw [Finset.sum_ite, Finset.filter_eq', Finset.filter_ne']
  simp [Finset.card_erase_of_mem, ZMod.card]

/-- The vote of the first input for itself lifts the answers by 0 in total. -/
example : ∑ t ∈ triples, (if answer t = t.1 then (96 : ℝ) else -1) = 0 :=
  (sum_lift_input (fun u q => if q = u then (96 : ℝ) else -1) sum_vote).1

/-- A bias of 96 for candidate 0 and −1 for the others lifts the answers by 0 in total. -/
example : ∑ t ∈ triples, (if answer t = 0 then (96 : ℝ) else -1) = 0 :=
  sum_lift_answer (fun _ q => if q = 0 then (96 : ℝ) else -1) (sum_vote 0)

/-- On the triples with `a = 0` and the others, that vote's lifts add up to 0. -/
example : ∑ t ∈ triples.filter (·.1 = 0), (if answer t = t.1 then (96 : ℝ) else -1) +
    ∑ t ∈ triples \ triples.filter (·.1 = 0), (if answer t = t.1 then (96 : ℝ) else -1) = 0 :=
  lift_balance _ (sum_lift_input (fun u q => if q = u then (96 : ℝ) else -1) sum_vote).1
    (Finset.filter_subset _ _)

end Transformer.TwoBases
