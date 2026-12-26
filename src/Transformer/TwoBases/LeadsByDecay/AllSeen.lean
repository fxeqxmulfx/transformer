module

public import Transformer.DirichletClocks.Certificate
public import Transformer.GPTMini.Convex.Structured.Basic
public import Transformer.TwoBases.LeadsByDecay.Waves

/-!
# With every pair seen no layer is better than a clock, for leads and for the cross-entropy

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*. The runs are
trained with the cross-entropy, which asks for leads. `HiddenPairs.DecayLeast` is about scores that are the
labels, and which layer has the least weight decay for leads was open even with every pair seen.

Let every pair `(x, c)` be seen. For any layer of product units with complex weights, of any width, there is a
clock with the same weight decay, and it is at least as good:

* `leads_byWaves`: **if the layer leads by `1` at every pair, so does the clock.**
* `sum_loss_byWaves_le`: **the loss of the clock, summed over all pairs, is at most that of the layer**, for
  every loss that is a convex function of the scores by their distance from the answer.
* `exists_clock_crossEntropy_le`: this for the cross-entropy. So with any coefficient on the weight decay a
  layer is never better than the best clock.

The clock has at each distance from the answer the mean of the scores of the layer (`Waves`), so its lead is a
mean of leads and its loss is at most a mean of losses.

**What it does not say.** With pairs hidden the mean over all pairs has the hidden ones in it, and nothing is
known of these. Which waves the best clock has is not said, nor that every best layer is a clock. The weights
are complex. It is about the best layers and not about where training ends.
-/

@[expose] public section

namespace Transformer.TwoBases.LeadsByDecay

open Finset
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- The real parts of the scores of a layer at a pair, by the distance of the candidate from the answer. -/
def scoresByDistance (layer : Layer G) (pair : G × G) (distance : G) : ℝ :=
  (layer.scores pair.1 pair.2 (distance + pair.1 + pair.2)).re

/-- **At each distance from the answer the clock has the mean of the scores of the layer.** -/
theorem scoresByDistance_byWaves (layer : Layer G) (pair : G × G) (distance : G) :
    scoresByDistance (byWaves layer) pair distance =
      (∑ other, scoresByDistance layer other distance) / (Fintype.card G : ℝ) ^ 2 := by
  rw [scoresByDistance, re_scores_byWaves, clockPart_eq, Fintype.sum_prod_type]
  simp only [scoresByDistance]
  rw [show distance + pair.1 + pair.2 - pair.1 - pair.2 = distance by abel]

omit [Fintype G] in
/-- A layer leads by `1` at a pair when the distance `0` leads by `1`. -/
lemma leads_iff_scoresByDistance {layer : Layer G} {seen : Finset (G × G)} : layer.Leads seen ↔
    ∀ pair ∈ seen, ∀ distance, distance ≠ 0 →
      scoresByDistance layer pair distance + 1 ≤ scoresByDistance layer pair 0 := by
  refine forall₂_congr fun pair _ => ⟨fun leads distance other => ?_, fun leads answer wrong => ?_⟩
  · have h := leads (distance + pair.1 + pair.2) fun same => other (by
      rwa [add_assoc, add_eq_right] at same)
    simpa only [scoresByDistance, zero_add] using h
  · have h := leads (answer - pair.1 - pair.2) fun zero => wrong (sub_sub_eq_zero.mp zero)
    simpa only [scoresByDistance, zero_add, sub_sub, add_assoc, sub_add_cancel] using h

/-- **With every pair seen the clock of a layer leads by `1` when the layer does**, at the same weight decay
(`decay_byWaves`). So among the layers that lead by `1` at every pair none has less weight decay than all
clocks. -/
theorem leads_byWaves {layer : Layer G} (leads : layer.Leads univ) : (byWaves layer).Leads univ := by
  rw [leads_iff_scoresByDistance] at leads ⊢
  intro pair _ distance other
  have card_pos : (0 : ℝ) < (Fintype.card G : ℝ) ^ 2 :=
    pow_pos (by exact_mod_cast Fintype.card_pos) 2
  rw [scoresByDistance_byWaves, scoresByDistance_byWaves, div_add_one card_pos.ne']
  refine div_le_div_of_nonneg_right ?_ card_pos.le
  have h := sum_le_sum fun (pair : G × G) (_ : pair ∈ univ) => leads pair (mem_univ pair) distance other
  rw [sum_add_distrib, sum_const, card_univ, Fintype.card_prod, nsmul_eq_mul, mul_one] at h
  push_cast at h
  linarith

/-- **With every pair seen the clock of a layer has at most its loss**, for every loss that is a convex
function of the scores, taken by their distance from the answer. -/
theorem sum_loss_byWaves_le {loss : (G → ℝ) → ℝ} (convex : ConvexOn ℝ Set.univ loss) (layer : Layer G) :
    ∑ pair, loss (scoresByDistance (byWaves layer) pair) ≤ ∑ pair, loss (scoresByDistance layer pair) := by
  have card_ne : (Fintype.card (G × G) : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have mean (pair : G × G) : scoresByDistance (byWaves layer) pair =
      ∑ other, (Fintype.card (G × G) : ℝ)⁻¹ • scoresByDistance layer other := by
    ext distance
    rw [scoresByDistance_byWaves, Fintype.sum_apply, Fintype.card_prod]
    simp only [Pi.smul_apply, smul_eq_mul, ← mul_sum]
    push_cast
    rw [div_eq_inv_mul, sq]
  have jensen := convex.map_sum_le (t := univ) (w := fun _ : G × G => (Fintype.card (G × G) : ℝ)⁻¹)
    (p := scoresByDistance layer) (fun _ _ => by positivity)
    (by rw [sum_const, card_univ, nsmul_eq_mul, mul_inv_cancel₀ card_ne]) fun _ _ => Set.mem_univ _
  simp only [mean, sum_const, card_univ, nsmul_eq_mul]
  refine (mul_le_mul_of_nonneg_left jensen (Nat.cast_nonneg _)).trans_eq ?_
  simp only [smul_eq_mul, ← mul_sum]
  rw [mul_inv_cancel_left₀ card_ne]

/-- The cross-entropy is a convex function of the scores. -/
lemma convexOn_crossEntropy {ι : Type*} [Fintype ι] (answer : ι) :
    ConvexOn ℝ Set.univ fun scores : ι → ℝ => DirichletClocks.crossEntropy scores answer := by
  have : Nonempty ι := ⟨answer⟩
  have partition := GPTMini.Convex.Structured.logPartition_convex
    (fun q : ι => LinearMap.proj (R := ℝ) (φ := fun _ : ι => ℝ) q) fun _ => 0
  have linear := (LinearMap.proj (R := ℝ) (φ := fun _ : ι => ℝ) answer).concaveOn convex_univ
  refine (partition.sub linear).congr fun scores _ => ?_
  simp [DirichletClocks.crossEntropy, GPTMini.Convex.Structured.partition,
    GPTMini.Convex.Structured.energy]

/-- The cross-entropy at a pair, by the distances from the answer. -/
lemma crossEntropy_scoresByDistance (layer : Layer G) (pair : G × G) :
    DirichletClocks.crossEntropy (scoresByDistance layer pair) 0 =
      DirichletClocks.crossEntropy (fun q => (layer.scores pair.1 pair.2 q).re) (pair.1 + pair.2) := by
  rw [DirichletClocks.crossEntropy, DirichletClocks.crossEntropy,
    ← Equiv.sum_comp (Equiv.addRight (pair.1 + pair.2)) fun q =>
      Real.exp (layer.scores pair.1 pair.2 q).re]
  simp only [scoresByDistance, zero_add, Equiv.coe_addRight, add_assoc]

/-- **With every pair seen, for any layer some clock has the same weight decay and at most its
cross-entropy.** So for any coefficient `decay` on the squares of the weights no layer of product units with
complex weights has a smaller sum of cross-entropy and weight decay than all clocks have. The sum is over all
pairs alike, and none is hidden. It does not say which clock is the best, or that training finds one. -/
theorem exists_clock_crossEntropy_le (layer : Layer G) : ∃ clock : Layer G, clock.IsClock ∧
    clock.decay = layer.decay ∧
    ∑ pair : G × G, DirichletClocks.crossEntropy (fun q => (clock.scores pair.1 pair.2 q).re)
        (pair.1 + pair.2) ≤
      ∑ pair : G × G, DirichletClocks.crossEntropy (fun q => (layer.scores pair.1 pair.2 q).re)
        (pair.1 + pair.2) := by
  refine ⟨byWaves layer, isClock_byWaves layer, decay_byWaves layer, ?_⟩
  simp only [← crossEntropy_scoresByDistance]
  exact sum_loss_byWaves_le (convexOn_crossEntropy 0) layer

example : (byWaves (tableLayer (univ : Finset (ZMod 5 × ZMod 5)))).Leads univ :=
  leads_byWaves (leads_tableLayer univ)

example := exists_clock_crossEntropy_le (tableLayer ({(1, 3)} : Finset (ZMod 5 × ZMod 5)))

end Transformer.TwoBases.LeadsByDecay
