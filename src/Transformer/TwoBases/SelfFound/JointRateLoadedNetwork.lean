module

public import Transformer.TwoBases.SelfFound.ForcedQuotientLayer
public import Transformer.TwoBases.SelfFound.JointRateLoadedStep

/-!
# A loaded network at the widths `97` and `98`

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `loadedNetwork`: the first layer has one unit for each of the `96` Dirichlet characters. They
  answer `a / b` for `a ≠ 0`, with one channel for each quotient that is not `0`. The second layer
  has one unit for each of the `97` waves. They add `c`. On the channel `0` one more unit of each
  layer has five weights `height`, at the denominator `1`, the summand `0` and the candidate `0`.
* `isLoaded_loadedNetwork`: this network is right for `a ≠ 0` and `IsLoaded`. Its size is in
  `JointRateSharpest`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open Transformer.Grokking.FlatSpectrum.DivisionSum
open scoped ComplexConjugate

attribute [local instance] fact97

/-- The weights of the units of the first layer: a character, or for `none` the unit that waits. -/
noncomputable def loadedFirst (height : ℝ) : Option (MulChar (ZMod 97) ℂ) →
    (ZMod 97 ⊕ (ZMod 97)ˣ ⊕ ZMod 97) → ℂ
  | some character, .inl a => character a
  | some character, .inr (.inl b) => conj (character b)
  | some character, .inr (.inr i) => conj (character i) / 96
  | none, .inl _ => 0
  | none, .inr (.inl b) => if b = 1 then (height : ℂ) else 0
  | none, .inr (.inr i) => if i = 0 then (height : ℂ) else 0

/-- The weights of the units of the second layer: a wave that does not read the channel `0`, or for
`none` the unit that waits. -/
noncomputable def loadedSecond (height : ℝ) : Option (AddChar (ZMod 97) ℂ) →
    (ZMod 97 ⊕ ZMod 97 ⊕ ZMod 97) → ℂ
  | some wave, .inl i => if i = 0 then 0 else wave i
  | some wave, .inr (.inl c) => wave c
  | some wave, .inr (.inr q) => wave (-q) / 97
  | none, .inl i => if i = 0 then (height : ℂ) else 0
  | none, .inr (.inl c) => if c = 0 then (height : ℂ) else 0
  | none, .inr (.inr q) => if q = 0 then (height : ℂ) else 0

variable {k l : Type*}

/-- The network with these units at the places `first` and `second`, and no other weights. -/
noncomputable def loadedNetwork (first : Option (MulChar (ZMod 97) ℂ) ↪ k)
    (second : Option (AddChar (ZMod 97) ℂ) ↪ l) (height : ℝ) : AllWeights k l :=
  WithLp.toLp 2 (Sum.elim
    (fun place => Function.extend first (loadedFirst height) 0 place.1 place.2)
    fun place => Function.extend second (loadedSecond height) 0 place.1 place.2)

/-- A sum over all units of something that vanishes for units without weights. -/
lemma sum_extend {units index places value : Type*} [Fintype units] [Fintype index]
    [AddCommMonoid value] (place : index ↪ units) (table : index → places → ℂ)
    (term : (places → ℂ) → value) (zero : term 0 = 0) :
    ∑ unit, term (Function.extend place table 0 unit) = ∑ i, term (table i) := by
  refine (Fintype.sum_of_injective place place.injective _ _ (fun unit outside => ?_)
    fun i => ?_).symm
  · rw [Function.extend_apply' _ _ _ fun ⟨i, same⟩ => outside ⟨i, same⟩]
    exact zero
  · rw [place.injective.extend_apply]

variable [Fintype k] [Fintype l] (first : Option (MulChar (ZMod 97) ℂ) ↪ k)
  (second : Option (AddChar (ZMod 97) ℂ) ↪ l) (height : ℝ)

omit [Fintype k] in
/-- What the second layer makes of a channel. -/
lemma sum_second_loadedNetwork (i c q : ZMod 97) :
    ∑ u, reads (loadedNetwork first second height) u i *
      summands (loadedNetwork first second height) u c *
        outs (loadedNetwork first second height) u q =
        (if i = 0 ∧ c = 0 ∧ q = 0 then (height : ℂ) ^ 3 else 0) +
          if i ≠ 0 ∧ q = i + c then 1 else 0 := by
  refine (sum_extend second (loadedSecond height)
    (fun table => table (.inl i) * table (.inr (.inl c)) * table (.inr (.inr q)))
      (by simp)).trans ?_
  rw [Fintype.sum_option]
  congr 1
  · simp only [loadedSecond, ite_and]
    split_ifs <;> ring
  · by_cases zero : i = 0
    · simp [loadedSecond, zero]
    · have term (wave : AddChar (ZMod 97) ℂ) : loadedSecond height (some wave) (.inl i) *
          loadedSecond height (some wave) (.inr (.inl c)) *
            loadedSecond height (some wave) (.inr (.inr q)) = wave (i + c - q) / 97 := by
        simp only [loadedSecond, zero, ite_false, sub_eq_add_neg, AddChar.map_add_eq_mul]
        ring
      simp only [term, ← sum_div]
      rw [AddChar.sum_apply_eq_ite, ZMod.card]
      simp only [sub_eq_zero, ne_eq, zero, not_false_eq_true, true_and, eq_comm (a := q)]
      split_ifs <;> norm_num

omit [Fintype l] in
/-- What the first layer makes of a question. -/
lemma sum_first_loadedNetwork (a : ZMod 97) (b : (ZMod 97)ˣ) (i : ZMod 97) :
    ∑ j, numerators (loadedNetwork first second height) j a *
      denominators (loadedNetwork first second height) j b *
        writes (loadedNetwork first second height) j i =
          if a ≠ 0 ∧ i = a / (b : ZMod 97) then 1 else 0 := by
  refine (sum_extend first (loadedFirst height)
    (fun table => table (.inl a) * table (.inr (.inl b)) * table (.inr (.inr i)))
      (by simp)).trans ?_
  have h := quotientLayer_fits a b i
  rw [Fintype.sum_option] at h ⊢
  simp only [quotientNumerator, quotientDenominator, quotientOut] at h
  simp only [loadedFirst, zero_mul, zero_add]
  by_cases zero : a = 0
  · simp [zero, MulChar.map_zero]
  · simpa [zero] using h

/-- **The network is loaded.** -/
theorem isLoaded_loadedNetwork [DecidableEq k] :
    IsLoaded (loadedNetwork first second height) (first none) height where
  quiet j := by
    change Function.extend first (loadedFirst height) 0 j (.inl 0) = 0
    by_cases inside : ∃ i, first i = j
    · obtain ⟨i, rfl⟩ := inside
      rw [first.injective.extend_apply]
      cases i <;> simp [loadedFirst, MulChar.map_zero]
    · rw [Function.extend_apply' _ _ _ inside]
      rfl
  right a nonzero b c q := by
    have quotient : a / (b : ZMod 97) ≠ 0 := div_ne_zero nonzero b.ne_zero
    rw [jointScores_eq]
    simp only [sum_first_loadedNetwork, nonzero, ne_eq, not_false_eq_true, true_and, mul_ite,
      mul_one, mul_zero, sum_ite_eq', mem_univ, ite_true, sum_second_loadedNetwork, quotient,
      false_and, ite_false, zero_add, answer]
    congr
  writes_eq j b := by
    change Function.extend first (loadedFirst height) 0 j (.inr (.inl b)) *
      Function.extend first (loadedFirst height) 0 j (.inr (.inr 0)) = _
    by_cases inside : ∃ i, first i = j
    · obtain ⟨i, rfl⟩ := inside
      rw [first.injective.extend_apply]
      simp only [first.injective.eq_iff]
      cases i with
      | none =>
        simp only [loadedFirst, true_and, ite_true]
        split_ifs <;> ring
      | some character => simp [loadedFirst, MulChar.map_zero]
    · rw [Function.extend_apply' _ _ _ inside, ite_eq_right fun same => inside ⟨none, same.1.symm⟩]
      simp
  reads_eq i c := by
    rw [sum_second_loadedNetwork]
    by_cases zero : i = 0
    · simp [zero]
    · have moved : c ≠ i + c := fun same => zero (by simpa using same)
      simp [zero, moved]

open Classical in
/-- The error and the slopes of the smallest such network, with the weights `10` in the units that
wait. -/
example : jointError (loadedNetwork (.refl _) (.refl _) 10) = 4656 ∧ ∀ decay,
    gradient (jointLoss decay) (loadedNetwork (.refl _) (.refl _) 10) =
      decay • loadedNetwork (.refl _) (.refl _) 10 +
        EuclideanSpace.single (.inl (none, .inl 0)) (((-10 ^ 5 : ℝ)) : ℂ) :=
  ⟨(isLoaded_loadedNetwork _ _ _).error_eq, (isLoaded_loadedNetwork _ _ _).gradient_eq⟩

end Transformer.TwoBases.SelfFound
