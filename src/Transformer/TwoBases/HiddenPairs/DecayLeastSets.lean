module

public import Transformer.TwoBases.HiddenPairs.DecayLeast
public import Transformer.TwoBases.HiddenPairs.HiddenLine
public import Transformer.TwoBases.HiddenPairs.Recorded

/-!
# Hidden sets for which the clock has the least weight decay

Source: `experiments/capri_milli_mixed/README.md`, § *Pairs `(x, c)` held out whole* and § *Weight decay
and the hidden pairs*, and `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for
product units and the sum of the squares of all weights. `DecayLeast` has the condition on the hidden
set, the one of `Least`, so the sets are the same:

* `le_weightDecay_of_few_hidden`, `fitsLabels_of_few_hidden_of_weightDecay`: at most a tenth of each row,
  column and answer is hidden, in any finite abelian group. Modulo 97 that is up to `9` on each line,
  so any nine pairs (`fitsLabels_of_nine_hidden_of_weightDecay`).
* `le_weightDecay_of_evenlyHidden`, `fitsLabels_of_evenlyHidden_of_weightDecay`: 500 of the 9409 pairs,
  with the counts of `EvenlyHidden`.
* `le_weightDecay_of_recorded`, `fitsLabels_of_recorded_of_weightDecay`: **the 500 pairs that each of the
  ten recorded seeds hides.**
* `le_weightDecay_of_hidden_line`, `fitsLabels_of_hidden_line_of_weightDecay`: all hidden pairs on one line,
  of which `s` pairs with `6 |G| ≤ s²` are seen, modulo 97 at least `25`.

Where there are two theorems the first says that no layer of any width that fits the seen pairs has less weight
decay than the clock, and the second that a layer with no more answers the hidden pairs.

**What it does not say.** That a training with weight decay ends at such a layer, or that the recorded
networks, which have attention and rectified units, are like one. `DecayFewSeen` has hidden sets for which
some layer has less weight decay than the clock: modulo 97 at most one pair of some line is seen. Between
one and `25` seen pairs of a line the question is open.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {k : Type*} [Fintype k]

section General

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {left right out : k → G → ℂ}

/-- **Few hidden pairs on each line take nothing off the least weight decay**: with at most a tenth of
each row, column and answer hidden a layer that fits the others has at least that of the clock. -/
theorem le_weightDecay_of_few_hidden
    (few : ∀ direction line, 10 * #(hiddenOn seen direction line) ≤ Fintype.card G)
    (fits : FitsSeen seen left right out) :
    3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ) ≤ weightDecay left right out :=
  let ⟨_, balanced, _, steady⟩ := exists_balanced_of_few_hidden few
  le_weightDecay_of_fitsSeen balanced (by norm_num) (by norm_num) steady fits

/-- **With no more weight decay than the clock the hidden pairs are right**, when at most a tenth of each
row, column and answer is hidden. -/
theorem fitsLabels_of_few_hidden_of_weightDecay
    (few : ∀ direction line, 10 * #(hiddenOn seen direction line) ≤ Fintype.card G)
    (fits : FitsSeen seen left right out)
    (least : weightDecay left right out ≤ 3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)) :
    FitsLabels left right out :=
  let ⟨_, balanced, _, steady⟩ := exists_balanced_of_few_hidden few
  fitsLabels_of_least_weightDecay balanced (by norm_num) (by norm_num) steady fits least

/-- **Hidden pairs on one line take nothing off the least weight decay** when `s` pairs of the line are seen,
with `6 |G| ≤ s²`, and all pairs off it. A line is a row, a column or the pairs with one answer. -/
theorem le_weightDecay_of_hidden_line {direction : Fin 3} {line : G}
    (on_line : ∀ pair ∉ seen, place direction pair = line)
    (enough : 6 * Fintype.card G ≤ #(seenOn seen direction line) ^ 2)
    (fits : FitsSeen seen left right out) :
    3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ) ≤ weightDecay left right out :=
  let ⟨_, balanced, _, steady⟩ := exists_balanced_of_hidden_line on_line enough
  le_weightDecay_of_fitsSeen balanced (by norm_num) (by norm_num) steady fits

/-- **With no more weight decay than the clock hidden pairs on one line are right**, under the same condition
on the line. -/
theorem fitsLabels_of_hidden_line_of_weightDecay {direction : Fin 3} {line : G}
    (on_line : ∀ pair ∉ seen, place direction pair = line)
    (enough : 6 * Fintype.card G ≤ #(seenOn seen direction line) ^ 2)
    (fits : FitsSeen seen left right out)
    (least : weightDecay left right out ≤ 3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)) :
    FitsLabels left right out :=
  let ⟨_, balanced, _, steady⟩ := exists_balanced_of_hidden_line on_line enough
  fitsLabels_of_least_weightDecay balanced (by norm_num) (by norm_num) steady fits least

end General

variable {seen : Finset (ZMod 97 × ZMod 97)} {left right out : k → ZMod 97 → ℂ} {seed : ℕ}

/-- **Any nine of the 9409 pairs modulo 97 may be hidden**, for the ordinary weight decay too. -/
theorem fitsLabels_of_nine_hidden_of_weightDecay (nine : #seenᶜ ≤ 9)
    (fits : FitsSeen seen left right out)
    (least : weightDecay left right out ≤ 3 * (97 : ℝ) ^ (4 / 3 : ℝ)) : FitsLabels left right out := by
  have count : (97 : ℝ) = Fintype.card (ZMod 97) := by simp
  exact fitsLabels_of_few_hidden_of_weightDecay (few_of_nine_hidden nine) fits (count ▸ least)

/-- **Five hundred evenly hidden pairs take nothing off the least weight decay.** -/
theorem le_weightDecay_of_evenlyHidden (even : EvenlyHidden seen) (fits : FitsSeen seen left right out) :
    3 * (97 : ℝ) ^ (4 / 3 : ℝ) ≤ weightDecay left right out := by
  obtain ⟨weight, balanced, -, steady⟩ := exists_balanced_of_evenlyHidden even
  have count : (97 : ℝ) = Fintype.card (ZMod 97) := by simp
  exact count ▸ le_weightDecay_of_fitsSeen balanced (by norm_num) (by norm_num) steady fits

/-- **With no more weight decay than the clock 500 evenly hidden pairs are right.** -/
theorem fitsLabels_of_evenlyHidden_of_weightDecay (even : EvenlyHidden seen)
    (fits : FitsSeen seen left right out)
    (least : weightDecay left right out ≤ 3 * (97 : ℝ) ^ (4 / 3 : ℝ)) : FitsLabels left right out := by
  obtain ⟨weight, balanced, -, steady⟩ := exists_balanced_of_evenlyHidden even
  have count : (97 : ℝ) = Fintype.card (ZMod 97) := by simp
  exact fitsLabels_of_least_weightDecay balanced (by norm_num) (by norm_num) steady fits (count ▸ least)

/-- **No layer for what a recorded run sees has less weight decay than the clock.** The layer consists of
any number of product units with complex weights, is given `x = a / b` and `c`, and has the scores `1` at
the answer and `0` elsewhere on the `8909` pairs `(x, c)` that the seed leaves. -/
theorem le_weightDecay_of_recorded (recorded : seed < 10)
    (fits : FitsSeen (drawnPairs seed)ᶜ left right out) :
    3 * (97 : ℝ) ^ (4 / 3 : ℝ) ≤ weightDecay left right out :=
  le_weightDecay_of_evenlyHidden (evenlyHidden_of_recorded recorded) fits

/-- **The layer of least weight decay for what a recorded run sees answers the 500 pairs that it does not
see.** A layer as in `le_weightDecay_of_recorded` with the weight decay `3 · 97 ^ (4/3)`, the least that is
possible, has the right scores on the hidden pairs too. It does not say that training finds it. -/
theorem fitsLabels_of_recorded_of_weightDecay (recorded : seed < 10)
    (fits : FitsSeen (drawnPairs seed)ᶜ left right out)
    (least : weightDecay left right out ≤ 3 * (97 : ℝ) ^ (4 / 3 : ℝ)) : FitsLabels left right out :=
  fitsLabels_of_evenlyHidden_of_weightDecay (evenlyHidden_of_recorded recorded) fits least

/-! The witnesses: the clock of `SelfFound.exists_least_decay`. Hidden are the pair `(0, 0)` modulo 11,
`72` pairs of the row `0` modulo 97, the pairs `(0, 0), …, (8, 8)`, and those of the seed `3`. -/

example : ∃ left right out : Fin 11 → ZMod 11 → ℂ, 3 * (Fintype.card (ZMod 11) : ℝ) ^ (4 / 3 : ℝ) ≤
    weightDecay left right out ∧ FitsLabels left right out :=
  let ⟨left, right, out, fits, attained⟩ :=
    exists_least_decay (G := ZMod 11) (k := Fin 11) (by simp)
  ⟨left, right, out,
    le_weightDecay_of_few_hidden few_hidden_eleven (fitsSeen_of_fitsLabels fits _),
    fitsLabels_of_few_hidden_of_weightDecay few_hidden_eleven (fitsSeen_of_fitsLabels fits _)
      attained.le⟩

example : ∃ left right out : Fin 97 → ZMod 97 → ℂ, 3 * (Fintype.card (ZMod 97) : ℝ) ^ (4 / 3 : ℝ) ≤
    weightDecay left right out ∧ FitsLabels left right out :=
  let ⟨left, right, out, fits, attained⟩ :=
    exists_least_decay (G := ZMod 97) (k := Fin 97) (by simp)
  ⟨left, right, out, le_weightDecay_of_hidden_line (rowWith_on_line (0 : ZMod 97) twentyFive)
    enough_twentyFive (fitsSeen_of_fitsLabels fits _), fitsLabels_of_hidden_line_of_weightDecay
    (rowWith_on_line (0 : ZMod 97) twentyFive) enough_twentyFive (fitsSeen_of_fitsLabels fits _)
    attained.le⟩

example : ∃ left right out : Fin 97 → ZMod 97 → ℂ, 3 * (97 : ℝ) ^ (4 / 3 : ℝ) ≤
    weightDecay left right out ∧ FitsLabels left right out := by
  obtain ⟨left, right, out, fits, attained⟩ :=
    exists_least_decay (G := ZMod 97) (k := Fin 97) (by simp)
  have least : weightDecay left right out ≤ 3 * (97 : ℝ) ^ (4 / 3 : ℝ) :=
    (attained.trans (by rw [ZMod.card]; norm_num)).le
  exact ⟨left, right, out,
    le_weightDecay_of_recorded (seed := 3) (by norm_num) (fitsSeen_of_fitsLabels fits _),
    fitsLabels_of_recorded_of_weightDecay (seed := 3) (by norm_num) (fitsSeen_of_fitsLabels fits _)
      least⟩

example : ∃ left right out : Fin 97 → ZMod 97 → ℂ, FitsLabels left right out := by
  obtain ⟨left, right, out, fits, attained⟩ :=
    exists_least_decay (G := ZMod 97) (k := Fin 97) (by simp)
  exact ⟨left, right, out, fitsLabels_of_nine_hidden_of_weightDecay
    (seen := ((range 9).image fun n : ℕ => ((n : ZMod 97), (n : ZMod 97)))ᶜ)
    (by rw [compl_compl]; exact card_image_le) (fitsSeen_of_fitsLabels fits _)
    (attained.trans (by rw [ZMod.card]; norm_num)).le⟩

end Transformer.TwoBases.HiddenPairs
