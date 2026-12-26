module

public import Transformer.TwoBases.HiddenPairs.DecayLeadsRecorded
public import Transformer.TwoBases.LeadsByDecay.LeastLayer

/-!
# With a whole row hidden the least layer does not answer it

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*, for leads. The row of `x`
is all pairs `(x, c)` with this `x`. Let no pair of one row be seen. This is `97` hidden pairs modulo 97, and a
recorded run hides `500`, but spread over all rows.

* `silent_of_least_layer`, `silent_of_least_real_layer`: **each layer of least weight decay that leads by `1` at the
  seen pairs has the score `0` for every candidate on the hidden row**, among all layers, and among those with real
  weights if it has real ones. Such layers exist (`LeastLayer`). So a least layer has no answer there, and it is not a
  clock (`not_isClock_of_silent`).
* `exists_wrong_on_row`, `exists_real_wrong_on_row`: **and some layer leads at the seen pairs with less weight decay
  than every layer that leads by `1` at all pairs, clocks among them, and at each hidden pair every wrong answer is
  ahead of the right one.** With real weights this is for real layers.

The reason is that nothing that is seen depends on what the units read at this `x`. The least layer reads `0`
there. Read with the opposite sign and half as loud it costs less than before and turns the answers round.

So for leads the number of the hidden pairs does not decide whether the least layer is right at them. `SilentLine` and
`DecaySilentLine` in `HiddenPairs` have this for scores that are the labels.

**What it does not say.** Nothing of hidden sets that leave a pair on each row, as those of the recorded runs do. For
a column the proof would be the same; it is not written down. For the pairs with one answer it is another matter,
for this answer is a wrong candidate at the seen pairs.
-/

@[expose] public section

namespace Transformer.TwoBases.LeadsByDecay

open Finset
open Transformer.TwoBases.HiddenPairs
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

variable {G : Type*} [DecidableEq G]

/-- What is saved. -/
lemma decay_rowTimes [Fintype G] (row : G) (factor : ℝ) (layer : Layer G) :
    (rowTimes row factor layer).decay + (1 - factor ^ 2) * ∑ unit, ‖layer.left unit row‖ ^ 2 = layer.decay := by
  have unit (unit : Fin layer.width) : size ((rowTimes row factor layer).left unit) ^ 2 +
      (1 - factor ^ 2) * ‖layer.left unit row‖ ^ 2 = size (layer.left unit) ^ 2 := by
    rw [size_sq_eq_sum, size_sq_eq_sum, ← add_sum_erase _ _ (mem_univ row), ← add_sum_erase _ _ (mem_univ row),
      sum_congr rfl fun x other => show ‖(rowTimes row factor layer).left unit x‖ ^ 2 = ‖layer.left unit x‖ ^ 2 by
        simp only [rowTimes, ne_of_mem_erase other, ite_false]]
    simp only [rowTimes, ite_true, norm_mul, Complex.norm_real, Real.norm_eq_abs, mul_pow, sq_abs]
    ring
  rw [Layer.decay, Layer.decay, weightDecay, weightDecay, mul_sum]
  refine (sum_add_distrib (ι := Fin layer.width)).symm.trans (sum_congr rfl fun j _ => ?_)
  rw [← unit j]
  simp only [rowTimes]
  ring

omit [DecidableEq G] in
/-- A layer that has a score on the row reads something there. -/
lemma sum_row_pos {row c q : G} {layer : Layer G} (some_score : layer.scores row c q ≠ 0) :
    0 < ∑ unit, ‖layer.left unit row‖ ^ 2 := by
  refine lt_of_le_of_ne (sum_nonneg fun _ _ => sq_nonneg _) fun none => some_score ?_
  change ∑ unit, layer.left unit row * layer.right unit c * layer.out unit q = 0
  refine sum_eq_zero fun unit _ => ?_
  have zero := (sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _).mp none.symm unit (mem_univ unit)
  rw [norm_eq_zero.mp (sq_eq_zero_iff.mp zero), zero_mul, zero_mul]

variable [AddCommGroup G] {row : G} {seen : Finset (G × G)}

lemma leads_rowTimes (hidden : ∀ pair ∈ seen, pair.1 ≠ row) (factor : ℝ) {layer : Layer G}
    (leads : layer.Leads seen) : (rowTimes row factor layer).Leads seen := fun pair member answer wrong => by
  rw [scores_rowTimes, scores_rowTimes, ite_eq_right (hidden pair member), ite_eq_right (hidden pair member)]
  exact leads pair member answer wrong

variable [Fintype G]

/-- **On a hidden row a layer of least weight decay gives every candidate the score `0`.** The layer leads by `1` at
the seen pairs, its weights are complex, and no layer that leads there has less. -/
theorem silent_of_least_layer (hidden : ∀ pair ∈ seen, pair.1 ≠ row) {layer : Layer G} (leads : layer.Leads seen)
    (least : ∀ other : Layer G, other.Leads seen → layer.decay ≤ other.decay) (c q : G) :
    layer.scores row c q = 0 := by
  by_contra some_score
  have saved := decay_rowTimes row 0 layer
  linarith [least _ (leads_rowTimes hidden 0 leads), sum_row_pos some_score]

/-- **The same among the layers with real weights.** -/
theorem silent_of_least_real_layer (hidden : ∀ pair ∈ seen, pair.1 ≠ row) {layer : Layer G} (real : layer.IsReal)
    (leads : layer.Leads seen)
    (least : ∀ other : Layer G, other.IsReal → other.Leads seen → layer.decay ≤ other.decay) (c q : G) :
    layer.scores row c q = 0 := by
  by_contra some_score
  have saved := decay_rowTimes row 0 layer
  linarith [least _ (isReal_rowTimes real) (leads_rowTimes hidden 0 leads), sum_row_pos some_score]

omit [DecidableEq G] in
/-- **So it is not a clock**, whatever its weights, if some pair is seen and there are two candidates. -/
theorem not_isClock_of_silent [Nontrivial G] (some_pair : seen.Nonempty) {layer : Layer G}
    (leads : layer.Leads seen) (silent : ∀ c q, layer.scores row c q = 0) : ¬ layer.IsClock := fun clock => by
  obtain ⟨other, wrong⟩ := exists_ne (row + row)
  have h := clock.leads_univ some_pair leads (row, row) (mem_univ _) other wrong
  rw [silent, silent] at h
  norm_num at h

/-- Half as loud and turned round on the row: cheaper, and wrong there. -/
lemma rowTimes_turned [Nontrivial G] {layer : Layer G} (leads : layer.Leads univ) :
    (rowTimes row (-1 / 2) layer).decay < layer.decay ∧ ∀ c answer, answer ≠ row + c →
      ((rowTimes row (-1 / 2) layer).scores row c (row + c)).re + 1 / 2 ≤
        ((rowTimes row (-1 / 2) layer).scores row c answer).re := by
  constructor
  · obtain ⟨other, wrong⟩ := exists_ne (row + row)
    have lead := leads (row, row) (mem_univ _) other wrong
    have some_score : layer.scores row row other ≠ 0 ∨ layer.scores row row (row + row) ≠ 0 := by
      by_contra! none
      rw [none.1, none.2] at lead
      norm_num at lead
    have saved := decay_rowTimes row (-1 / 2) layer
    linarith [some_score.elim sum_row_pos sum_row_pos]
  · intro c answer wrong
    have lead := leads (row, c) (mem_univ _) answer wrong
    rw [scores_rowTimes, scores_rowTimes, ite_eq_left rfl, ite_eq_left rfl, Complex.re_ofReal_mul,
      Complex.re_ofReal_mul]
    linarith

/-- **With a row hidden a layer that is wrong on it is cheaper than every layer that leads by `1` at all pairs.** It
leads by `1` at the seen pairs, and at each pair of the row every wrong answer is ahead of the right one by at
least `1/2`. The weights are complex. That it has the least weight decay is not said; it has not. -/
theorem exists_wrong_on_row [Nontrivial G] (hidden : ∀ pair ∈ seen, pair.1 ≠ row) :
    ∃ layer : Layer G, layer.Leads seen ∧
      (∀ other : Layer G, other.Leads univ → layer.decay < other.decay) ∧ ∀ c answer, answer ≠ row + c →
        (layer.scores row c (row + c)).re + 1 / 2 ≤ (layer.scores row c answer).re := by
  obtain ⟨best, leads, least⟩ := exists_least_layer (univ : Finset (G × G))
  obtain ⟨cheaper, wrong⟩ := rowTimes_turned (row := row) leads
  exact ⟨_, leads_rowTimes hidden _ (leads_of_subset leads (subset_univ _)),
    fun other other_leads => cheaper.trans_le (least other other_leads), wrong⟩

/-- **The same with real weights**, against the layers with real weights. -/
theorem exists_real_wrong_on_row [Nontrivial G] (hidden : ∀ pair ∈ seen, pair.1 ≠ row) :
    ∃ layer : Layer G, layer.IsReal ∧ layer.Leads seen ∧
      (∀ other : Layer G, other.IsReal → other.Leads univ → layer.decay < other.decay) ∧
      ∀ c answer, answer ≠ row + c →
        (layer.scores row c (row + c)).re + 1 / 2 ≤ (layer.scores row c answer).re := by
  obtain ⟨best, real, leads, least⟩ := exists_least_real_layer (univ : Finset (G × G))
  obtain ⟨cheaper, wrong⟩ := rowTimes_turned (row := row) leads
  exact ⟨_, isReal_rowTimes real, leads_rowTimes hidden _ (leads_of_subset leads (subset_univ _)),
    fun other other_real other_leads => cheaper.trans_le (least other other_real other_leads), wrong⟩

/-! The witness: the row `0` modulo 97, 97 pairs of 9409. -/

/-- All pairs off one row. -/
def offRow (row : G) : Finset (G × G) := ({row}ᶜ : Finset G) ×ˢ univ

omit [AddCommGroup G] in
lemma offRow_spec (row : G) : ∀ pair ∈ offRow row, pair.1 ≠ row := fun _ member => by
  simpa [offRow] using member

omit [AddCommGroup G] in
lemma card_compl_offRow (row : G) : #(offRow row)ᶜ = Fintype.card G := by
  have same : (offRow row)ᶜ = {row} ×ˢ univ := by
    ext ⟨x, c⟩
    simp [offRow, eq_comm]
  rw [same, card_product, card_singleton, card_univ, one_mul]

/-- A layer with real weights that is the least for the pairs off one row. It has no answer on the row and is no
clock. -/
theorem exists_least_real_silent [Nontrivial G] (row : G) : ∃ layer : Layer G, layer.IsReal ∧
    layer.Leads (offRow row) ∧
    (∀ other : Layer G, other.IsReal → other.Leads (offRow row) → layer.decay ≤ other.decay) ∧
    (∀ c q, layer.scores row c q = 0) ∧ ¬ layer.IsClock := by
  obtain ⟨other, different⟩ := exists_ne row
  obtain ⟨layer, real, leads, least⟩ := exists_least_real_layer (offRow row)
  have silent := silent_of_least_real_layer (offRow_spec row) real leads least
  exact ⟨layer, real, leads, least, silent,
    not_isClock_of_silent ⟨(other, row), by simp [offRow, different]⟩ leads silent⟩

example : #(offRow (0 : ZMod 97))ᶜ = 97 := (card_compl_offRow _).trans (ZMod.card 97)

lemma nontrivial_ninetySeven : Nontrivial (ZMod 97) := ⟨0, 1, by decide⟩

example := have := nontrivial_ninetySeven; exists_least_real_silent (0 : ZMod 97)

example := have := nontrivial_ninetySeven; exists_wrong_on_row (offRow_spec (0 : ZMod 97))

example := have := nontrivial_ninetySeven; exists_real_wrong_on_row (offRow_spec (0 : ZMod 97))

example : ∃ layer : Layer (ZMod 97), layer.Leads (offRow 0) ∧ ∀ c q, layer.scores 0 c q = 0 :=
  let ⟨layer, leads, least⟩ := exists_least_layer (offRow (0 : ZMod 97))
  ⟨layer, leads, silent_of_least_layer (offRow_spec 0) leads least⟩

end Transformer.TwoBases.LeadsByDecay
