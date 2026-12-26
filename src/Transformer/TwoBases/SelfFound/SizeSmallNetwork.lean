module

public import Transformer.TwoBases.SelfFound.SizeSmallLayer
public import Transformer.TwoBases.SelfFound.SizeTwoSpectrum

/-!
# With small weight decay the minima for `a / b + c` come close to the two bases

Source: the question whether a network that learns `a / b + c` modulo 97 from the plain labels finds
its two bases by itself: Dirichlet characters for the division and additive waves for the sum. The
objective is the squared error against the plain labels over all questions and candidates, plus
`rate` times the sum of the squares of all weights of both layers.

* `two_bases_of_small_decay`: with at least `97` units in each layer and at least `97` channels, and
  for every distance, there is a bound on `rate` below which each global minimum of the objective
  is, in every weight, within that distance of a network with one Dirichlet character in each unit
  of the first layer and one additive wave in each unit of the second.
* `two_bases_of_low_loss`: the same for every network whose objective is close enough to the least,
  whether it is a minimum or not.
* `exists_minimum_network`: the objective has a global minimum at every positive `rate`.

The convergence is that of the global minima as `rate` goes to zero, uniformly over all of them.
The bound on `rate` comes from compactness and has no formula here. Whether gradient descent reaches
a global minimum is another question, and it is not answered here.

What is built in: a unit multiplies one function of each input, the first layer sees `a` and `b`
only, the second sees `c` and the channels, the weights are complex, and the loss sees all
questions.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l channel : Type*} [Fintype k] [Fintype l] [Fintype channel]

/-- The squared error of two layers against the plain labels of `a / b + c`, over all questions and
candidates. -/
noncomputable def quotientSumLoss (numerator : k → ZMod 97 → ℂ) (denominator : k → (ZMod 97)ˣ → ℂ)
    (write : k → channel → ℂ) (read : l → channel → ℂ) (summand out : l → ZMod 97 → ℂ) : ℝ :=
  ∑ question : Question, ∑ candidate,
    ‖twoLayerScores numerator denominator write read summand out question candidate -
      if candidate = answer question then 1 else 0‖ ^ 2

lemma quotientSumLoss_nonneg (numerator : k → ZMod 97 → ℂ) (denominator : k → (ZMod 97)ˣ → ℂ)
    (write : k → channel → ℂ) (read : l → channel → ℂ) (summand out : l → ZMod 97 → ℂ) :
    0 ≤ quotientSumLoss numerator denominator write read summand out := by
  unfold quotientSumLoss
  positivity

lemma quotientSumLoss_eq_zero_iff {numerator : k → ZMod 97 → ℂ} {denominator : k → (ZMod 97)ˣ → ℂ}
    {write : k → channel → ℂ} {read : l → channel → ℂ} {summand out : l → ZMod 97 → ℂ} :
    quotientSumLoss numerator denominator write read summand out = 0 ↔
      FitsQuotientSum numerator denominator write read summand out := by
  have hterm : ∀ question candidate, 0 ≤ ‖twoLayerScores numerator denominator write read summand
      out question candidate - if candidate = answer question then 1 else 0‖ ^ 2 :=
    fun _ _ => sq_nonneg _
  rw [quotientSumLoss, Fintype.sum_eq_zero_iff_of_nonneg fun question =>
    Finset.sum_nonneg fun candidate _ => hterm question candidate]
  refine ⟨fun h question candidate => ?_, fun h => funext fun question =>
    Finset.sum_eq_zero fun candidate _ => ?_⟩
  · have hcandidate := congrFun ((Fintype.sum_eq_zero_iff_of_nonneg fun candidate =>
      hterm question candidate).mp (congrFun h question)) candidate
    rwa [Pi.zero_apply, sq_eq_zero_iff, norm_eq_zero, sub_eq_zero] at hcandidate
  · rw [h, sub_self, norm_zero, sq, mul_zero]

variable (k l channel) in
/-- All weights of the two layers. -/
abbrev Network := ((k → ZMod 97 → ℂ) × (k → (ZMod 97)ˣ → ℂ) × (k → channel → ℂ)) ×
  ((l → channel → ℂ) × (l → ZMod 97 → ℂ) × (l → ZMod 97 → ℂ))

/-- The loss as a function of all weights. -/
noncomputable def networkLoss (network : Network k l channel) : ℝ :=
  quotientSumLoss network.1.1 network.1.2.1 network.1.2.2 network.2.1 network.2.2.1 network.2.2.2

/-- The weight decay as a function of all weights: the sum of all their squares. -/
noncomputable def networkDecay (network : Network k l channel) : ℝ :=
  weightDecay network.1.1 network.1.2.1 network.1.2.2 +
    weightDecay network.2.1 network.2.2.1 network.2.2.2

lemma continuous_networkLoss : Continuous (networkLoss (k := k) (l := l) (channel := channel)) := by
  unfold networkLoss quotientSumLoss twoLayerScores
  fun_prop

lemma continuous_networkDecay :
    Continuous (networkDecay (k := k) (l := l) (channel := channel)) :=
  (continuous_weightDecay.comp continuous_fst).add (continuous_weightDecay.comp continuous_snd)

lemma isBounded_networkDecay (level : ℝ) :
    Bornology.IsBounded {network : Network k l channel | networkDecay network ≤ level} := by
  refine ((isBounded_weightDecay level).prod (isBounded_weightDecay level)).subset
    fun network h => ⟨?_, ?_⟩
  · have := weightDecay_nonneg network.2.1 network.2.2.1 network.2.2.2
    have h' : _ + _ ≤ level := h
    exact (le_add_of_nonneg_right this).trans h'
  · have := weightDecay_nonneg network.1.1 network.1.2.1 network.1.2.2
    have h' : _ + _ ≤ level := h
    exact (le_add_of_nonneg_left this).trans h'

/-- **Every network with an objective close to the least one is close to the two bases.** For every
`distance` there is a `small` such that at each `rate` below `small` this holds: if the squared
error plus `rate` times the weight decay is at most `rate * (least + small)`, for the least weight
decay `least = 6 * 97 * (97 * 96) ^ (1 / 6)` of a network that reproduces the labels, then the
network is as close to the two bases as in `two_bases_of_small_decay`. It need not be a minimum. -/
theorem two_bases_of_low_loss {distance : ℝ} (distance_pos : 0 < distance) :
    ∃ small > 0, ∀ rate > 0, rate < small → ∀ network : Network k l channel,
        networkLoss network + rate * networkDecay network ≤
          rate * (6 * 97 * (97 * 96 : ℝ) ^ (1 / 6 : ℝ) + small) →
        ∃ (near : Network k l channel) (first : Option (MulChar (ZMod 97) ℂ) ↪ k)
          (second : AddChar (ZMod 97) ℂ ↪ l), networkLoss near = 0 ∧
          (∀ character,
            IsDirichletUnit near.1.1 near.1.2.1 (first (some character)) character) ∧
          IsDirichletUnit near.1.1 near.1.2.1 (first none) 1 ∧
          (∀ wave, IsWaveUnit near.2.2.1 near.2.2.2 (second wave) wave) ∧
          (∀ j ∉ Set.range first, near.1.1 j = 0 ∧ near.1.2.1 j = 0 ∧ near.1.2.2 j = 0) ∧
          (∀ u ∉ Set.range second, near.2.1 u = 0 ∧ near.2.2.1 u = 0 ∧ near.2.2.2 u = 0) ∧
          ((∀ j a, ‖network.1.1 j a - near.1.1 j a‖ < distance) ∧
            (∀ j b, ‖network.1.2.1 j b - near.1.2.1 j b‖ < distance) ∧
            ∀ j i, ‖network.1.2.2 j i - near.1.2.2 j i‖ < distance) ∧
          (∀ u i, ‖network.2.1 u i - near.2.1 u i‖ < distance) ∧
          (∀ u c, ‖network.2.2.1 u c - near.2.2.1 u c‖ < distance) ∧
          ∀ u q, ‖network.2.2.2 u q - near.2.2.2 u q‖ < distance := by
  obtain ⟨small, small_pos, h⟩ := near_cheapest_fit (E := Network k l channel)
    continuous_networkLoss continuous_networkDecay (fun _ => quotientSumLoss_nonneg _ _ _ _ _ _)
    isBounded_networkDecay (least := 6 * 97 * (97 * 96 : ℝ) ^ (1 / 6 : ℝ))
    (fun _ hfit => least_decay_two_layers (quotientSumLoss_eq_zero_iff.mp hfit))
    (fun _ => add_nonneg (weightDecay_nonneg _ _ _) (weightDecay_nonneg _ _ _)) distance_pos
  refine ⟨small, small_pos, fun rate rate_pos rate_small network low => ?_⟩
  obtain ⟨near, hnear, hcheap, hclose⟩ := h rate rate_pos rate_small network low
  obtain ⟨first, second, hfirstRest, hsecondRest, hfirst, hextra, hsecond, -, -⟩ :=
    spectrum_of_least_decay_two_layers (quotientSumLoss_eq_zero_iff.mp hnear) hcheap
  rw [Prod.dist_eq, max_lt_iff] at hclose
  exact ⟨near, first, second, hnear, hfirst, hextra, hsecond, hfirstRest, hsecondRest,
    norm_sub_lt_of_dist_lt hclose.1, norm_sub_lt_of_dist_lt hclose.2⟩

/-- A network that reproduces the labels with the least weight decay. -/
lemma exists_cheapest_network (firstWidth : 97 ≤ Fintype.card k)
    (secondWidth : 97 ≤ Fintype.card l) (channels : 97 ≤ Fintype.card channel) :
    ∃ network : Network k l channel, networkLoss network = 0 ∧
      networkDecay network = 6 * 97 * (97 * 96 : ℝ) ^ (1 / 6 : ℝ) := by
  obtain ⟨numerator, denominator, write, read, summand, out, fits, least⟩ :=
    exists_least_decay_two_layers firstWidth secondWidth channels
  exact ⟨((numerator, denominator, write), (read, summand, out)),
    quotientSumLoss_eq_zero_iff.mpr fits, least⟩

/-- **With small weight decay the minima for `a / b + c` come close to the two bases.** With at
least `97` units in each layer and at least `97` channels, and for every `distance`, there is a
`small` such that, at a `rate` below `small`, each global minimum of the squared error plus `rate`
times the weight decay is within `distance`, in every weight, of a network whose first layer has one
Dirichlet character in each unit, and whose second layer has one additive wave in each unit; every
character and every wave occurs, and the units left over are zero. -/
theorem two_bases_of_small_decay (firstWidth : 97 ≤ Fintype.card k)
    (secondWidth : 97 ≤ Fintype.card l) (channels : 97 ≤ Fintype.card channel) {distance : ℝ}
    (distance_pos : 0 < distance) : ∃ small > 0, ∀ rate > 0, rate < small →
      ∀ network : Network k l channel,
        (∀ other : Network k l channel, networkLoss network + rate * networkDecay network ≤
          networkLoss other + rate * networkDecay other) →
        ∃ (near : Network k l channel) (first : Option (MulChar (ZMod 97) ℂ) ↪ k)
          (second : AddChar (ZMod 97) ℂ ↪ l), networkLoss near = 0 ∧
          (∀ character,
            IsDirichletUnit near.1.1 near.1.2.1 (first (some character)) character) ∧
          IsDirichletUnit near.1.1 near.1.2.1 (first none) 1 ∧
          (∀ wave, IsWaveUnit near.2.2.1 near.2.2.2 (second wave) wave) ∧
          (∀ j ∉ Set.range first, near.1.1 j = 0 ∧ near.1.2.1 j = 0 ∧ near.1.2.2 j = 0) ∧
          (∀ u ∉ Set.range second, near.2.1 u = 0 ∧ near.2.2.1 u = 0 ∧ near.2.2.2 u = 0) ∧
          ((∀ j a, ‖network.1.1 j a - near.1.1 j a‖ < distance) ∧
            (∀ j b, ‖network.1.2.1 j b - near.1.2.1 j b‖ < distance) ∧
            ∀ j i, ‖network.1.2.2 j i - near.1.2.2 j i‖ < distance) ∧
          (∀ u i, ‖network.2.1 u i - near.2.1 u i‖ < distance) ∧
          (∀ u c, ‖network.2.2.1 u c - near.2.2.1 u c‖ < distance) ∧
          ∀ u q, ‖network.2.2.2 u q - near.2.2.2 u q‖ < distance := by
  obtain ⟨small, small_pos, close⟩ :=
    two_bases_of_low_loss (k := k) (l := l) (channel := channel) distance_pos
  refine ⟨small, small_pos, fun rate rate_pos rate_small network minimal => ?_⟩
  obtain ⟨fit, zero, least⟩ := exists_cheapest_network firstWidth secondWidth channels
  have low := minimal fit
  rw [zero, least, zero_add] at low
  exact close rate rate_pos rate_small network
    (low.trans (mul_le_mul_of_nonneg_left (by linarith) rate_pos.le))

/-- `128` units in each layer and `128` channels, for which `exists_cheapest_network` has one. -/
example := two_bases_of_low_loss (k := Fin 128) (l := Fin 128) (channel := Fin 128) one_pos

/-- `128` units in each layer and `128` channels. -/
example := two_bases_of_small_decay (k := Fin 128) (l := Fin 128) (channel := Fin 128) (by simp)
  (by simp) (by simp) one_pos

/-- The objective has a global minimum at every positive `rate`. -/
theorem exists_minimum_network {rate : ℝ} (rate_pos : 0 < rate) :
    ∃ network : Network k l channel, ∀ other : Network k l channel,
      networkLoss network + rate * networkDecay network ≤
        networkLoss other + rate * networkDecay other :=
  exists_minimum continuous_networkLoss continuous_networkDecay
    (fun _ => quotientSumLoss_nonneg _ _ _ _ _ _) isBounded_networkDecay rate_pos

example := exists_minimum_network (k := Fin 128) (l := Fin 128) (channel := Fin 128) one_pos

end Transformer.TwoBases.SelfFound
