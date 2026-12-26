module

public import Transformer.TwoBases.HiddenPairs.DecayLeads
public import Transformer.TwoBases.HiddenPairs.DecayLeastSets
public import Transformer.TwoBases.HiddenPairs.RecordedRuns

/-!
# Labels against leads on what the recorded runs see

Source: `experiments/capri_milli_mixed/README.md`, § *Pairs `(x, c)` held out whole* and § *Weight decay
and the hidden pairs*. `DecayLeastSets` says that on the `8909` pairs that a recorded seed leaves a layer that
has the labels as scores, with no more weight decay than the clock of the labels, is right at the `500` hidden
pairs. The runs are trained with the cross-entropy, which asks for leads.

* `exists_leads_wrong_of_many_hidden`: when at least `100` pairs modulo 97 are hidden, some layer leads by `1`
  at all seen pairs with less than this weight decay and is wrong at `100` of the hidden ones.
* `exists_leads_wrong_of_recorded`: **this for the pairs that each of the ten recorded seeds hides.**

The last example shows the contrast on one hidden set, the diagonal `(x, x)`, with one pair on each row,
column and answer: the labels at the other pairs force the answers there, and the leads do not.

**What it does not say.** Nothing about the layer of least weight decay for leads. The one here is not it, for
the eight waves alone lead everywhere with less (`exists_leads_wrong`). Nor does it say what training finds, or
how many of the `500` answers a layer with this weight decay can miss.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

/-- What leads at some pairs leads at fewer. -/
lemma leads_of_subset {G : Type*} [AddCommGroup G] {layer : Layer G} {larger smaller : Finset (G × G)}
    (leads : layer.Leads larger) (inside : smaller ⊆ larger) : layer.Leads smaller :=
  fun pair mem => leads pair (inside mem)

/-- **Leads with the weight decay of the clock of the labels do not force the hidden answers**, when at least
`100` pairs modulo 97 are hidden: some layer leads by `1` at all seen pairs with a weight decay below
`3 · 97 ^ (4/3)`, and at `100` of the hidden pairs every other candidate has a larger score than the right
answer. -/
theorem exists_leads_wrong_of_many_hidden {hidden : Finset (ZMod 97 × ZMod 97)} (many : 100 ≤ #hidden) :
    ∃ (layer : Layer (ZMod 97)) (missed : Finset (ZMod 97 × ZMod 97)),
      layer.Leads hiddenᶜ ∧ layer.decay < 3 * (97 : ℝ) ^ (4 / 3 : ℝ) ∧ missed ⊆ hidden ∧ #missed = 100 ∧
      ∀ pair ∈ missed, ∀ answer, answer ≠ pair.1 + pair.2 →
        (layer.scores pair.1 pair.2 (pair.1 + pair.2)).re < (layer.scores pair.1 pair.2 answer).re := by
  obtain ⟨missed, inside, count⟩ := exists_subset_card_eq many
  obtain ⟨layer, leads, decay, wrong, -⟩ := exists_leads_wrong (seen := missedᶜ)
    (by rw [compl_compl, count])
  exact ⟨layer, missed, leads_of_subset leads (compl_subset_compl.mpr inside), decay, inside, count,
    fun pair mem => wrong pair (by simpa using mem)⟩

/-- **The same for what a recorded run sees.** For each of the seeds `0` to `9` some layer of product units with
complex weights, given `x = a / b` and `c`, leads by `1` at all `8909` seen pairs with a weight decay below
`3 · 97 ^ (4/3)`, and at `100` of the `500` hidden pairs every other candidate has a larger score than the
right answer. The layer of the proof is not the one of least weight decay for leads. -/
theorem exists_leads_wrong_of_recorded {seed : ℕ} (recorded : seed < 10) :
    ∃ (layer : Layer (ZMod 97)) (missed : Finset (ZMod 97 × ZMod 97)),
      layer.Leads (drawnPairs seed)ᶜ ∧ layer.decay < 3 * (97 : ℝ) ^ (4 / 3 : ℝ) ∧
      missed ⊆ drawnPairs seed ∧ #missed = 100 ∧
      ∀ pair ∈ missed, ∀ answer, answer ≠ pair.1 + pair.2 →
        (layer.scores pair.1 pair.2 (pair.1 + pair.2)).re < (layer.scores pair.1 pair.2 answer).re :=
  exists_leads_wrong_of_many_hidden (by rw [card_drawnPairs recorded]; norm_num)

example := exists_leads_wrong_of_recorded (seed := 3) (by norm_num)

/-- The diagonal has at most one pair on each line, when no two elements have the same double. -/
lemma card_hiddenOn_diag_le {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]
    (halves : Function.Injective fun x : G => x + x) (direction : Fin 3) (line : G) :
    #(hiddenOn (univ : Finset G).diagᶜ direction line) ≤ 1 := by
  refine card_le_one.mpr fun ⟨first, first_too⟩ first_mem ⟨second, second_too⟩ second_mem => ?_
  simp only [hiddenOn, mem_filter, mem_onLine, mem_compl, mem_diag, mem_univ, true_and, not_not]
    at first_mem second_mem
  obtain ⟨first_line, rfl⟩ := first_mem
  obtain ⟨second_line, rfl⟩ := second_mem
  have places := first_line.trans second_line.symm
  have same : first = second := by
    fin_cases direction
    exacts [places, places, halves places]
  rw [same]

/-- The witness of `exists_leads_wrong`: the diagonal is hidden, one pair on each row, column and answer. Among
the layers that lead at the other pairs with at most the weight decay of the clock of the labels, one is wrong
on the whole diagonal. Among those that fit the labels there with at most this weight decay each one is right
on it. -/
example : (∃ layer : Layer (ZMod 97), layer.Leads (univ : Finset (ZMod 97)).diagᶜ ∧
      layer.decay < 3 * (97 : ℝ) ^ (4 / 3 : ℝ) ∧ ∀ x answer : ZMod 97, answer ≠ x + x →
        (layer.scores x x (x + x)).re < (layer.scores x x answer).re) ∧
    ∀ layer : Layer (ZMod 97),
      FitsSeen (univ : Finset (ZMod 97)).diagᶜ layer.left layer.right layer.out →
      layer.decay ≤ 3 * (97 : ℝ) ^ (4 / 3 : ℝ) → FitsLabels layer.left layer.right layer.out := by
  refine ⟨?_, fun layer fits least => fitsLabels_of_few_hidden_of_weightDecay (fun direction line => ?_) fits
    (least.trans_eq (by rw [ZMod.card]; norm_num))⟩
  · obtain ⟨layer, leads, decay, wrong, -⟩ := exists_leads_wrong (seen := (univ : Finset (ZMod 97)).diagᶜ)
      (by rw [compl_compl, diag_card, card_univ, ZMod.card]; norm_num)
    exact ⟨layer, leads, decay, fun x => wrong (x, x) (by simp)⟩
  · have double : Function.Injective fun x : ZMod 97 => x + x := fun x y same => by
      have half (z : ZMod 97) : (z + z) * 49 = z := by
        rw [← two_mul, mul_comm (2 : ZMod 97), mul_assoc, show (2 * 49 : ZMod 97) = 1 by decide, mul_one]
      rw [← half x, ← half y]
      exact congrArg (· * 49) same
    have one := card_hiddenOn_diag_le double direction line
    rw [ZMod.card]
    linarith

end Transformer.TwoBases.HiddenPairs
