module

public import Transformer.TwoBases.SelfFound.SizeTwoCount

/-!
# Every character and every wave has its unit, and the trivial character has two

Source: the question whether weight decay makes product units find the two bases of `a / b + c` by
themselves.

* `IsDirichletUnit`, `IsWaveUnit`: a unit is one given Dirichlet character, or one given wave.
* `exists_dirichlet_unit`, `exists_wave_unit`: in two layers that reproduce the labels, and
  whose units are zero or carry something, every character and every wave is carried.
* `exists_second_trivial`: the trivial character is carried by at least two units. The numerator `0`
  needs a unit of its own, because no other character can see it.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l channel : Type*}
  {numerator : k → ZMod 97 → ℂ} {denominator : k → (ZMod 97)ˣ → ℂ} {write : k → channel → ℂ}
  {read : l → channel → ℂ} {summand out : l → ZMod 97 → ℂ}

/-- Unit `j` of the first layer is the Dirichlet character: its conjugate in `b`, itself at every
nonzero `a`, and itself at `a = 0` too unless it is the trivial one. For the trivial one the scale
in `a` may be `0`: a unit that reads only whether `a = 0` counts as well. -/
def IsDirichletUnit (numerator : k → ZMod 97 → ℂ) (denominator : k → (ZMod 97)ˣ → ℂ) (j : k)
    (character : MulChar (ZMod 97) ℂ) : Prop :=
  (∃ scale ≠ 0, ∀ b : (ZMod 97)ˣ, denominator j b = scale * conj (character b)) ∧
    (∃ scale, ∀ a ≠ 0, numerator j a = scale * character a) ∧
    (character = 1 ∨ ∃ scale ≠ 0, ∀ a, numerator j a = scale * character a)

/-- Unit `u` of the second layer is the additive wave: itself in `c` and its conjugate in the
answer. -/
def IsWaveUnit (summand out : l → ZMod 97 → ℂ) (u : l) (wave : AddChar (ZMod 97) ℂ) : Prop :=
  (∃ scale ≠ 0, ∀ c, summand u c = scale * wave c) ∧
    ∃ scale ≠ 0, ∀ q, out u q = scale * conj (wave q)

/-- A unit has at most one Dirichlet character. -/
lemma IsDirichletUnit.unique {j : k} {first second : MulChar (ZMod 97) ℂ}
    (hfirst : IsDirichletUnit numerator denominator j first)
    (hsecond : IsDirichletUnit numerator denominator j second) : first = second := by
  obtain ⟨⟨scale, hscale, h⟩, -⟩ := hfirst
  obtain ⟨⟨scale', -, h'⟩, -⟩ := hsecond
  have hone := (h 1).symm.trans (h' 1)
  simp only [Units.val_one, map_one, mul_one] at hone
  refine MulChar.ext fun b => (starRingEnd ℂ).injective (mul_left_cancel₀ hscale ?_)
  rw [← h, h', hone]

/-- A unit has at most one wave. -/
lemma IsWaveUnit.unique {u : l} {first second : AddChar (ZMod 97) ℂ}
    (hfirst : IsWaveUnit summand out u first) (hsecond : IsWaveUnit summand out u second) :
    first = second := by
  obtain ⟨⟨scale, hscale, h⟩, -⟩ := hfirst
  obtain ⟨⟨scale', -, h'⟩, -⟩ := hsecond
  have hone := (h 0).symm.trans (h' 0)
  simp only [AddChar.map_zero_eq_one, mul_one] at hone
  ext c
  exact mul_left_cancel₀ hscale (by rw [← h, h', hone])

/-- Averaged against a Dirichlet character over the denominators, a unit that does not carry it
gives nothing. -/
lemma sum_denominator_eq_zero {j : k} {character : MulChar (ZMod 97) ℂ}
    (single : denominator j = 0 ∨ ∃ other, IsDirichletUnit numerator denominator j other)
    (other : ¬ IsDirichletUnit numerator denominator j character) :
    ∑ b : (ZMod 97)ˣ, character b * denominator j b = 0 := by
  rcases single with h | ⟨second, hsecond⟩
  · simp [h]
  · obtain ⟨scale, -, h⟩ := hsecond.1
    have hne : character ≠ second := fun heq => other (heq ▸ hsecond)
    calc _ = scale * ∑ b : (ZMod 97)ˣ, character b * conj (second b) := by
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl fun b _ => by rw [h]; ring
      _ = 0 := by rw [sum_dirichlet_mul_conj hne, mul_zero]

variable [Fintype k] [Fintype l] [Fintype channel]

/-- The labels at the summand `0`, averaged against a Dirichlet character over the denominators. -/
lemma sum_character_labels_quotient
    (fits : FitsQuotientSum numerator denominator write read summand out)
    (character : MulChar (ZMod 97) ℂ) (a q : ZMod 97) :
    ∑ b : (ZMod 97)ˣ, character b * (if q = a / (b : ZMod 97) then 1 else 0) =
      ∑ j, numerator j a * (∑ b : (ZMod 97)ˣ, character b * denominator j b) *
        ∑ i, write j i * unitTable summand out read (0, q) i := by
  have hscore : ∀ b : (ZMod 97)ˣ, (if q = a / (b : ZMod 97) then (1 : ℂ) else 0) =
      ∑ j, numerator j a * denominator j b *
        ∑ i, write j i * unitTable summand out read (0, q) i := fun b => by
    rw [← twoLayerScores_eq_sum_first (a, b) 0 q, fits]
    simp [answer]
  simp only [hscore, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun b _ => by ring

/-- **Every Dirichlet character has a unit.** -/
theorem exists_dirichlet_unit
    (fits : FitsQuotientSum numerator denominator write read summand out)
    (single : ∀ j, denominator j = 0 ∨ ∃ other, IsDirichletUnit numerator denominator j other)
    (character : MulChar (ZMod 97) ℂ) : ∃ j, IsDirichletUnit numerator denominator j character := by
  by_contra! h
  have hlabels := sum_character_labels_quotient fits character 1 1
  rw [Finset.sum_eq_zero (s := (univ : Finset k)) fun j _ => by
    rw [sum_denominator_eq_zero (single j) (h j), mul_zero, zero_mul],
    Finset.sum_eq_single 1 (fun b _ hb => ?_) (by simp)] at hlabels
  · rw [Units.val_one, div_one, ite_eq_left rfl, map_one, mul_one] at hlabels
    exact one_ne_zero hlabels
  · have : (1 : ZMod 97) ≠ 1 / (b : ZMod 97) := fun h => hb (by
      rw [eq_div_iff b.ne_zero, one_mul] at h
      exact Units.ext h)
    rw [ite_eq_right this, mul_zero]

/-- **The trivial character has a second unit**, because the numerator `0` needs one. -/
theorem exists_second_trivial
    (fits : FitsQuotientSum numerator denominator write read summand out)
    (single : ∀ j, denominator j = 0 ∨ ∃ other, IsDirichletUnit numerator denominator j other)
    (j : k) : ∃ i, i ≠ j ∧ IsDirichletUnit numerator denominator i 1 := by
  by_contra! h
  have hlabels : ∀ a q : ZMod 97, ∑ b : (ZMod 97)ˣ, (if q = a / (b : ZMod 97) then (1 : ℂ) else 0) =
      numerator j a * ((∑ b : (ZMod 97)ˣ, (1 : MulChar (ZMod 97) ℂ) b * denominator j b) *
        ∑ i, write j i * unitTable summand out read (0, q) i) := fun a q => by
    have hsum := sum_character_labels_quotient fits 1 a q
    rw [Finset.sum_eq_single j (fun i _ hij => by
      rw [sum_denominator_eq_zero (single i) (h i hij), mul_zero, zero_mul]) (by simp)] at hsum
    rw [← mul_assoc, ← hsum]
    exact Finset.sum_congr rfl fun b _ => by rw [MulChar.one_apply_coe, one_mul]
  have hzero := hlabels 0 0
  have hcross := hlabels 1 0
  have hone := hlabels 1 1
  have hoff : ∀ b : (ZMod 97)ˣ, (0 : ZMod 97) ≠ 1 / (b : ZMod 97) := fun b =>
    (div_ne_zero one_ne_zero b.ne_zero).symm
  have hunit : ∀ b : (ZMod 97)ˣ, (1 : ZMod 97) = 1 / (b : ZMod 97) ↔ b = 1 := fun b => by
    rw [eq_div_iff b.ne_zero, one_mul, ← Units.val_one, Units.val_inj]
  simp only [zero_div, ite_true, Finset.sum_const, Finset.card_univ, card_nonzero, nsmul_eq_mul,
    mul_one] at hzero
  simp only [hoff, ite_false, Finset.sum_const_zero] at hcross
  simp only [hunit, Finset.sum_ite_eq', Finset.mem_univ, ite_true] at hone
  rcases mul_eq_zero.mp hcross.symm with hnumerator | hrest
  · rw [hnumerator, zero_mul] at hone
    exact one_ne_zero hone
  · rw [hrest, mul_zero] at hzero
    norm_num at hzero

/-- **Every additive wave has a unit.** -/
theorem exists_wave_unit
    (fits : FitsQuotientSum numerator denominator write read summand out)
    (single : ∀ u, summand u = 0 ∨ ∃ other, IsWaveUnit summand out u other)
    (wave : AddChar (ZMod 97) ℂ) : ∃ u, IsWaveUnit summand out u wave := by
  by_contra! h
  have hzero : ∀ u, ∑ c, conj (wave c) * summand u c = 0 := fun u => by
    rcases single u with hu | ⟨second, hsecond⟩
    · simp [hu]
    · obtain ⟨scale, -, hs⟩ := hsecond.1
      have hne : wave ≠ second := fun heq => h u (heq ▸ hsecond)
      calc _ = scale * ∑ c, conj (wave c) * second c := by
            rw [Finset.mul_sum]
            exact Finset.sum_congr rfl fun c _ => by rw [hs]; ring
        _ = 0 := by rw [sum_wave_mul_conj hne, mul_zero]
  have hlabels : ∑ c, conj (wave c) *
      twoLayerScores numerator denominator write read summand out ((0, 1), c) 0 = 1 := by
    simp only [fits _ _, answer, zero_div, zero_add]
    simp
  have hscores : ∑ c, conj (wave c) *
      twoLayerScores numerator denominator write read summand out ((0, 1), c) 0 =
      ∑ u, (∑ i, read u i * ∑ j, numerator j 0 * denominator j 1 * write j i) *
        (∑ c, conj (wave c) * summand u c) * out u 0 := by
    simp only [twoLayerScores]
    simp_rw [Finset.mul_sum (s := (univ : Finset l))]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun u _ => ?_
    rw [Finset.mul_sum, Finset.sum_mul]
    exact Finset.sum_congr rfl fun c _ => by ring
  rw [hscores] at hlabels
  simp [hzero] at hlabels

end Transformer.TwoBases.SelfFound
