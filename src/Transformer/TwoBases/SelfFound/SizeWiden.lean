module

public import Transformer.TwoBases.SelfFound.SizeTwoLayers

/-!
# Units and channels that stay at zero cost nothing

Source: the question whether weight decay makes product units find their bases by themselves. A fit
with few units and channels is also a fit with many: the surplus stays at zero.

* `widen` puts the units of a layer among the units of a wider one, `widenChannels` does the same
  for the channels.
* `exists_wider`: two layers that reproduce the labels of `a / b + c` give two layers with any
  larger numbers of units and channels that reproduce them too, at the same weight decay.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open Transformer.Grokking.FlatSpectrum.DivisionSum

section Widen

variable {A B C D k K : Type*}

/-- The functions of the units of a layer, among the units of a wider layer that are zero. -/
noncomputable def widen (place : k ↪ K) (function : k → A → ℂ) : K → A → ℂ :=
  Function.extend place function 0

/-- Functions of the channels, on more channels: zero on the new ones. -/
noncomputable def widenChannels (place : C ↪ D) (function : k → C → ℂ) : k → D → ℂ :=
  fun j => Function.extend place (function j) 0

lemma widen_apply (place : k ↪ K) (function : k → A → ℂ) (j : k) :
    widen place function (place j) = function j := place.injective.extend_apply _ _ _

lemma widen_rest (place : k ↪ K) (function : k → A → ℂ) {j : K} (hj : j ∉ Set.range place) :
    widen place function j = 0 := Function.extend_apply' _ _ _ hj

variable [Fintype k] [Fintype K]

lemma unitTable_widen (place : k ↪ K) (left : k → A → ℂ) (right : k → B → ℂ) (out : k → C → ℂ) :
    unitTable (widen place left) (widen place right) (widen place out) =
      unitTable left right out := by
  ext inputs answer
  refine (Fintype.sum_of_injective place place.injective _ _ (fun j hj => ?_) fun j => ?_).symm
  · simp [widen_rest place _ hj]
  · simp only [widen_apply]

variable [Fintype A] [Fintype B] [Fintype C] [Fintype D]

lemma weightDecay_widen (place : k ↪ K) (left : k → A → ℂ) (right : k → B → ℂ) (out : k → C → ℂ) :
    weightDecay (widen place left) (widen place right) (widen place out) =
      weightDecay left right out := by
  refine (Fintype.sum_of_injective place place.injective _ _ (fun j hj => ?_) fun j => ?_).symm
  · simp [widen_rest place _ hj, size]
  · simp only [widen_apply]

omit [Fintype k] in
lemma size_widenChannels (place : C ↪ D) (function : k → C → ℂ) (j : k) :
    size (widenChannels place function j) = size (function j) := by
  refine congrArg Real.sqrt (Fintype.sum_of_injective place place.injective _ _ (fun i hi => ?_)
    fun i => ?_).symm
  · simp [widenChannels, Function.extend_apply' _ _ _ hi]
  · rw [widenChannels, place.injective.extend_apply]

lemma weightDecay_widenChannels (place : C ↪ D) (left : k → A → ℂ) (right : k → B → ℂ)
    (out : k → C → ℂ) :
    weightDecay left right (widenChannels place out) = weightDecay left right out := by
  simp only [weightDecay, size_widenChannels]

end Widen

/-- The scores do not see channels that stay at zero. -/
lemma twoLayerScores_widenChannels {k l C D : Type*} [Fintype k] [Fintype l] [Fintype C]
    [Fintype D] (place : C ↪ D) (numerator : k → ZMod 97 → ℂ)
    (denominator : k → (ZMod 97)ˣ → ℂ) (write : k → C → ℂ) (read : l → C → ℂ)
    (summand out : l → ZMod 97 → ℂ) (question : Question) (candidate : ZMod 97) :
    twoLayerScores numerator denominator (widenChannels place write) (widenChannels place read)
      summand out question candidate =
    twoLayerScores numerator denominator write read summand out question candidate := by
  refine Finset.sum_congr rfl fun u _ => ?_
  congr 2
  refine (Fintype.sum_of_injective place place.injective _ _ (fun i hi => ?_) fun i => ?_).symm
  · simp [widenChannels, Function.extend_apply' _ _ _ hi]
  · simp only [widenChannels, place.injective.extend_apply]

/-- **More units and more channels cost nothing.** A fit gives a fit of the same weight decay at
every larger width. -/
theorem exists_wider {k l C K L D : Type*} [Fintype k] [Fintype l] [Fintype C] [Fintype K]
    [Fintype L] [Fintype D] {numerator : k → ZMod 97 → ℂ} {denominator : k → (ZMod 97)ˣ → ℂ}
    {write : k → C → ℂ} {read : l → C → ℂ} {summand out : l → ZMod 97 → ℂ}
    (fits : FitsQuotientSum numerator denominator write read summand out)
    (firstWidth : Fintype.card k ≤ Fintype.card K) (secondWidth : Fintype.card l ≤ Fintype.card L)
    (channels : Fintype.card C ≤ Fintype.card D) :
    ∃ (numerator' : K → ZMod 97 → ℂ) (denominator' : K → (ZMod 97)ˣ → ℂ) (write' : K → D → ℂ)
      (read' : L → D → ℂ) (summand' out' : L → ZMod 97 → ℂ),
      FitsQuotientSum numerator' denominator' write' read' summand' out' ∧
      weightDecay numerator' denominator' write' + weightDecay read' summand' out' =
        weightDecay numerator denominator write + weightDecay read summand out := by
  obtain ⟨first⟩ := Function.Embedding.nonempty_of_card_le firstWidth
  obtain ⟨second⟩ := Function.Embedding.nonempty_of_card_le secondWidth
  obtain ⟨place⟩ := Function.Embedding.nonempty_of_card_le channels
  refine ⟨widen first numerator, widen first denominator, widen first (widenChannels place write),
    widen second (widenChannels place read), widen second summand, widen second out,
    fun question candidate => ?_, ?_⟩
  · rw [twoLayerScores_eq_mul, unitTable_widen, unitTable_widen, ← twoLayerScores_eq_mul,
      twoLayerScores_widenChannels, fits]
  · have hrotate : ∀ (read : l → C → ℂ), ∑ u, (size (read u) ^ 2 + size (summand u) ^ 2 +
        size (out u) ^ 2) = weightDecay read summand out := fun _ => rfl
    rw [weightDecay_widen, weightDecay_widen, weightDecay_widenChannels, ← hrotate]
    simp only [weightDecay, size_widenChannels]

end Transformer.TwoBases.SelfFound
