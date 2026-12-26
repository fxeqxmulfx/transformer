module

public import Transformer.TwoBases.HiddenPairs.EvenClock
public import Transformer.TwoBases.HiddenPairs.HiddenRow
public import Transformer.TwoBases.HiddenPairs.SilentLine

/-!
# All hidden pairs on one line: a few times `√|G|` seen pairs of it are enough

Source: `experiments/hidden_pair_margin/README.md`, § *What it found*, the row `x = 0`, and § *The
theorem to aim at*. A line is a row, a column or the pairs with one answer. `FewSeen` shows that a
line with fewer than `√|G|` seen pairs is too much hidden, whatever else is seen. Here is the other
side for a single line.

* `exists_balanced_of_hidden_line`: if every pair off the line is seen, and `s` pairs on it with
  `6 |G| ≤ s²`, the seen pairs carry balanced weights that are positive and steady.
* `fitsLabels_of_hidden_line`: **so the least layer for the seen pairs reproduces the labels of the
  hidden ones.** `lead_eq_of_hidden_line` has the same for the largest margin.

Modulo 97 `s = 25` is enough, so up to `72` pairs of one line may be hidden. With `s ≤ 9` the clock is
not a least layer. So for the clock to be the least layer, when all pairs off the line are seen, the
line needs a number of seen pairs between `√|G|` and `√6 √|G|`. It grows like the root of `|G|`, and the
share of the line that may be hidden goes to one. Whether the least layer still puts the right answers
of the hidden pairs first when fewer pairs of the line are seen, but at least one, is open.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

omit [DecidableEq G] in
/-- Weights that are balanced and vanish on the hidden pairs. -/
lemma Balanced.of_univ {seen : Finset (G × G)} {weight : G → G → ℝ}
    (balanced : Balanced univ weight) (hidden : ∀ x y, (x, y) ∉ seen → weight x y = 0) :
    Balanced seen weight :=
  ⟨hidden, balanced.row, balanced.column, balanced.answer⟩

/-- **Weights when all hidden pairs are on one line**, a row, a column or the pairs with one answer,
and `s` pairs of it are seen, with `6 |G| ≤ s²`. -/
theorem exists_balanced_of_hidden_line {seen : Finset (G × G)} {direction : Fin 3} {line : G}
    (on_line : ∀ pair ∉ seen, place direction pair = line)
    (enough : 6 * Fintype.card G ≤ #(seenOn seen direction line) ^ 2) :
    ∃ weight : G → G → ℝ, Balanced seen weight ∧ (∀ x y, (x, y) ∈ seen → 0 < weight x y) ∧
      Steady (41 / 100) weight := by
  rw [seenOn, card_filter] at enough
  fin_cases direction
  · obtain ⟨weight, balanced, hidden, positive, steady⟩ := exists_balanced_of_hidden_row
      (seen := seen) (top := line) (values := {y | (line, y) ∈ seen})
      (fun x y outside => on_line (x, y) outside) (fun y => by simp)
      (by rwa [card_filter, ← sum_onLine_zero fun pair => if pair ∈ seen then 1 else 0])
    exact ⟨weight, balanced.of_univ hidden, positive, .inl steady⟩
  · obtain ⟨weight, balanced, hidden, positive, steady⟩ := exists_balanced_of_hidden_row
      (seen := {pair | (pair.2, pair.1) ∈ seen}) (top := line) (values := {x | (x, line) ∈ seen})
      (fun x y outside => on_line (y, x) (by simpa using outside)) (fun y => by simp)
      (by rwa [card_filter, ← sum_onLine_one fun pair => if pair ∈ seen then 1 else 0])
    refine ⟨fun x y => weight y x, balanced.swap.of_univ fun x y outside =>
      hidden y x (by simpa using outside), fun x y mem => positive y x (by simpa using mem),
      .inl fun z => ?_⟩
    rw [← Equiv.sum_comp (Equiv.subLeft z)]
    simpa using steady z
  · obtain ⟨weight, balanced, hidden, positive, steady⟩ := exists_balanced_of_hidden_row
      (seen := {pair | (pair.1 + pair.2, -pair.2) ∈ seen}) (top := line)
      (values := {y | (line + y, -y) ∈ seen})
      (fun x y outside => by
        have := on_line (x + y, -y) (by simpa using outside)
        simpa [place] using this) (fun y => by simp) (by
        rw [card_filter]
        refine enough.trans_eq (congrArg (· ^ 2) ?_)
        refine (sum_onLine_two (fun pair => if pair ∈ seen then 1 else 0) line).trans ?_
        rw [← Equiv.sum_comp (Equiv.addLeft line)]
        simp)
    have turned : Balanced univ fun x y => weight (x + y) (-y) :=
      { hidden := fun _ _ outside => absurd (mem_univ _) outside
        row := fun x => (sum_congr rfl fun y _ => by simp).trans
          ((Equiv.sum_comp (Equiv.addLeft x) fun y => weight y (x - y)).trans (balanced.answer x))
        column := fun y =>
          (Equiv.sum_comp (Equiv.addRight y) fun x => weight x (-y)).trans (balanced.column (-y))
        answer := fun z => (sum_congr rfl fun x _ => by simp).trans
          ((Equiv.sum_comp (Equiv.subRight z) (weight z)).trans (balanced.row z)) }
    refine ⟨_, turned.of_univ fun x y outside => hidden (x + y) (-y) (by simpa using outside),
      fun x y mem => positive (x + y) (-y) (by simpa using mem), .inr (.inr fun x => ?_)⟩
    refine le_of_eq_of_le ?_ (steady x)
    rw [← Equiv.sum_comp (Equiv.addLeft x) fun y => (weight y (x - y) - 1) ^ 2]
    exact sum_congr rfl fun y _ => by simp

variable {k : Type*} [Fintype k] {left right out : k → G → ℂ} {seen : Finset (G × G)}
  {direction : Fin 3} {line : G}

/-- **The least layer answers the hidden pairs of one line** when `s` pairs of the line are seen, with
`6 |G| ≤ s²`, and all pairs off it. -/
theorem fitsLabels_of_hidden_line (on_line : ∀ pair ∉ seen, place direction pair = line)
    (enough : 6 * Fintype.card G ≤ #(seenOn seen direction line) ^ 2)
    (fits : FitsSeen seen left right out)
    (least : cost left right out ≤ (Fintype.card G : ℝ) ^ (3 / 2 : ℝ)) :
    FitsLabels left right out :=
  let ⟨_, balanced, _, steady⟩ := exists_balanced_of_hidden_line on_line enough
  fitsLabels_of_least_cost balanced (by norm_num) (by norm_num) steady fits least

/-- **The largest margin is the same on the hidden pairs of one line**, under the same condition. -/
theorem lead_eq_of_hidden_line {margin : ℝ} (on_line : ∀ pair ∉ seen, place direction pair = line)
    (enough : 6 * Fintype.card G ≤ #(seenOn seen direction line) ^ 2)
    (leads : ∀ x y, (x, y) ∈ seen → ∀ q, q ≠ x + y → margin ≤ lead left right out x y q)
    (largest : cost left right out ≤ margin * (√(Fintype.card G) * (Fintype.card G - 1)))
    (x y : G) {q : G} (wrong : q ≠ x + y) : lead left right out x y q = margin :=
  let ⟨_, balanced, positive, steady⟩ := exists_balanced_of_hidden_line on_line enough
  lead_eq_of_largest_margin balanced positive (by norm_num) (by norm_num) steady leads largest x y
    wrong

/-! The witness: modulo 97 the pairs `(0, 0), …, (0, 24)` of the row `0` are seen, and all pairs of
the other rows. -/

lemma rowWith_on_line (top : G) (values : Finset G) :
    ∀ pair ∉ rowWith top values, place 0 pair = top := by
  intro pair outside
  by_contra other
  exact outside (mem_filter.mpr ⟨mem_univ _, fun same => absurd same other⟩)

lemma card_seenOn_rowWith (top : G) (values : Finset G) :
    #(seenOn (rowWith top values) 0 top) = #values := by
  rw [seenOn, card_filter, sum_onLine_zero, ← card_filter]
  congr 1
  ext y
  simp [rowWith]

/-- Twenty-five residues. -/
def twentyFive : Finset (ZMod 97) := (range 25).image fun n : ℕ => (n : ZMod 97)

lemma enough_twentyFive : 6 * Fintype.card (ZMod 97) ≤
    #(seenOn (rowWith (0 : ZMod 97) twentyFive) 0 0) ^ 2 := by
  have count : #twentyFive = 25 := by decide
  rw [card_seenOn_rowWith, count, ZMod.card]
  norm_num

example := exists_balanced_of_hidden_line (rowWith_on_line (0 : ZMod 97) twentyFive)
  enough_twentyFive

example := fitsLabels_of_hidden_line (rowWith_on_line (0 : ZMod 97) twentyFive) enough_twentyFive
  (fitsSeen_of_fitsLabels fitsLabels_clock _) cost_clock.le

example (x y q : ZMod 97) (wrong : q ≠ x + y) := lead_eq_of_hidden_line
  (rowWith_on_line (0 : ZMod 97) twentyFive) enough_twentyFive
  (fun x y _ _ wrong => (lead_evenClock x y wrong).ge) (by rw [cost_evenClock, one_mul]) x y wrong

end Transformer.TwoBases.HiddenPairs
