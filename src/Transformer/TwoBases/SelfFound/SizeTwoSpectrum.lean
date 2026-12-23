module

public import Transformer.TwoBases.SelfFound.SizeTwoCarries
public import Transformer.TwoBases.SelfFound.SizeTwoFourier
public import Mathlib.NumberTheory.DirichletCharacter.Orthogonality

/-!
# What the cheapest network for `a / b + c` looks like

Source: the question whether a network that learns `a / b + c` modulo 97 from the plain labels finds
its two bases by itself: Dirichlet characters for the division and additive waves for the sum.

* `spectrum_of_least_decay_two_layers`: two layers of product units, with any numbers of units and
  channels, that reproduce the labels with the least weight decay. Exactly `97` units of each layer
  are not zero. In the first layer each of the `95` nontrivial Dirichlet characters has one unit and
  the trivial character has two; in the second each of the `97` additive waves has one unit. Every
  function of every such unit has the squared size `(97 · 96) ^ (1/6)`.

The second unit of the trivial character is what the zero numerator costs: `0` is the only numerator
with the quotient `0`, and all other characters vanish there.

What is built in: a unit multiplies one function of each input, the first layer sees `a` and `b`
only, the second sees `c` and the channels, and the weights are complex. The channels may mix the
units in any way: nothing is said about `write` and `read` but their sizes.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l channel : Type*} [Fintype k] [Fintype l] [Fintype channel]
  {numerator : k → ZMod 97 → ℂ} {denominator : k → (ZMod 97)ˣ → ℂ} {write : k → channel → ℂ}
  {read : l → channel → ℂ} {summand out : l → ZMod 97 → ℂ}

lemma card_dirichlet : Fintype.card (MulChar (ZMod 97) ℂ) = 96 := by
  have h : Nat.card (MulChar (ZMod 97) ℂ) = Nat.totient 97 :=
    DirichletCharacter.card_eq_totient_of_hasEnoughRootsOfUnity ℂ 97
  rw [Nat.totient_prime (by decide)] at h
  rw [← Nat.card_eq_fintype_card, h]

/-- As many different units as there are units that are not zero: they are all of them. -/
lemma mem_range_of_card {frequency unit : Type*} [Fintype frequency] {alive : unit → Prop}
    [Fintype unit] [DecidablePred alive] (place : frequency ↪ unit)
    (places_alive : ∀ character, alive (place character))
    (count : (univ.filter alive).card = Fintype.card frequency) {j : unit} (hj : alive j) :
    j ∈ Set.range place := by
  classical
  have h : univ.map place = univ.filter alive :=
    Finset.eq_of_subset_of_card_le (fun i hi => by
      obtain ⟨character, -, rfl⟩ := Finset.mem_map.mp hi
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, places_alive character⟩)
      (by rw [count, Finset.card_map, Finset.card_univ])
  have hmem : j ∈ univ.map place := h ▸ Finset.mem_filter.mpr ⟨Finset.mem_univ _, hj⟩
  obtain ⟨character, -, hcharacter⟩ := Finset.mem_map.mp hmem
  exact ⟨character, hcharacter⟩

example := mem_range_of_card (alive := fun _ : Fin 2 => True) (Function.Embedding.refl (Fin 2))
  (fun _ => trivial) (by simp) (j := 0) trivial

/-- **The cheapest network for `a / b + c`.** In two layers of product units that reproduce the
labels with the least weight decay, the units `first` and `second` are all that are not zero:
`first (some character)` carries the Dirichlet character, `first none` carries the trivial one a
second time, and `second wave` carries the additive wave. All their functions have the same size. -/
theorem spectrum_of_least_decay_two_layers
    (fits : FitsQuotientSum numerator denominator write read summand out)
    (attained : weightDecay numerator denominator write + weightDecay read summand out =
      6 * 97 * (97 * 96 : ℝ) ^ (1 / 6 : ℝ)) :
    ∃ (first : Option (MulChar (ZMod 97) ℂ) ↪ k) (second : AddChar (ZMod 97) ℂ ↪ l),
      (∀ j ∉ Set.range first, numerator j = 0 ∧ denominator j = 0 ∧ write j = 0) ∧
      (∀ u ∉ Set.range second, read u = 0 ∧ summand u = 0 ∧ out u = 0) ∧
      (∀ character, CarriesDirichlet numerator denominator (first (some character)) character) ∧
      CarriesDirichlet numerator denominator (first none) 1 ∧
      (∀ wave, CarriesWave summand out (second wave) wave) ∧
      (∀ j, size (numerator (first j)) ^ 2 = (97 * 96 : ℝ) ^ (1 / 6 : ℝ) ∧
        size (denominator (first j)) ^ 2 = (97 * 96 : ℝ) ^ (1 / 6 : ℝ) ∧
        size (write (first j)) ^ 2 = (97 * 96 : ℝ) ^ (1 / 6 : ℝ)) ∧
      ∀ wave, size (read (second wave)) ^ 2 = (97 * 96 : ℝ) ^ (1 / 6 : ℝ) ∧
        size (summand (second wave)) ^ 2 = (97 * 96 : ℝ) ^ (1 / 6 : ℝ) ∧
        size (out (second wave)) ^ 2 = (97 * 96 : ℝ) ^ (1 / 6 : ℝ) := by
  classical
  have hbases := two_bases_of_least_decay fits attained
  have hwhole := alive_or_zero_two_layers fits attained
  have heven := even_of_least_decay fits attained
  have hhalves := halves_of_least_decay fits attained
  have hpositive : 0 < (97 * 96 : ℝ) ^ (1 / 6 : ℝ) := by positivity
  have hfirstCount := card_alive_of_even hpositive heven.1 hwhole.1 hhalves.1
  have hsecondCount := card_alive_of_even hpositive heven.2 hwhole.2
    (by rw [← weightDecay_rotate read summand out]; exact hhalves.2)
  -- the first layer
  have hsingle : ∀ j, denominator j = 0 ∨
      ∃ other, CarriesDirichlet numerator denominator j other := fun j =>
    (hbases.1 j).imp (fun h => h.2.1) id
  have hfirstAlive : ∀ {j character}, CarriesDirichlet numerator denominator j character →
      Alive numerator denominator write j := fun {j character} h => by
    refine (hwhole.1 j).resolve_right fun hzero => ?_
    obtain ⟨scale, hscale, hd⟩ := h.1
    have := hd 1
    rw [hzero.2.1, Units.val_one, map_one, map_one, mul_one] at this
    exact hscale this.symm
  choose dirichlet hdirichlet using exists_carries_dirichlet fits hsingle
  obtain ⟨extra, hextra_ne, hextra⟩ := exists_second_trivial fits hsingle (dirichlet 1)
  have hfirst_injective : Function.Injective fun index : Option (MulChar (ZMod 97) ℂ) =>
      index.elim extra dirichlet := by
    have hcross : ∀ character, dirichlet character ≠ extra := fun character h => by
      have hone : character = 1 := (h ▸ hdirichlet character).unique hextra
      exact hextra_ne (by rw [← h, hone])
    rintro (_ | character) (_ | other) h
    · rfl
    · exact absurd h.symm (hcross other)
    · exact absurd h (hcross character)
    · have h' : dirichlet character = dirichlet other := h
      exact congrArg some ((hdirichlet character).unique (h' ▸ hdirichlet other))
  set first : Option (MulChar (ZMod 97) ℂ) ↪ k := ⟨_, hfirst_injective⟩
  have hfirst_alive : ∀ index, Alive numerator denominator write (first index) := by
    rintro (_ | character)
    · exact hfirstAlive hextra
    · exact hfirstAlive (hdirichlet character)
  -- the second layer
  have hsingle' : ∀ u, summand u = 0 ∨ ∃ other, CarriesWave summand out u other := fun u =>
    (hbases.2 u).imp (fun h => h.2.1) id
  choose wave hwave using exists_carries_wave fits hsingle'
  set second : AddChar (ZMod 97) ℂ ↪ l :=
    ⟨wave, fun one other h => (hwave one).unique (h ▸ hwave other)⟩
  have hsecond_alive : ∀ index, Alive summand out read (second index) := fun index => by
    refine (hwhole.2 _).resolve_right fun hzero => ?_
    obtain ⟨scale, hscale, hs⟩ := (hwave index).1
    have := hs 0
    rw [AddChar.map_zero_eq_one, mul_one] at this
    exact hscale (this.symm.trans (congrFun hzero.1 0))
  refine ⟨first, second, fun j hj => (hwhole.1 j).resolve_left fun alive => hj
      (mem_range_of_card first hfirst_alive (by
        rw [hfirstCount, Fintype.card_option, card_dirichlet]) alive),
    fun u hu => ?_, hdirichlet, hextra, hwave, fun j => ?_, fun u => ?_⟩
  · have h := (hwhole.2 u).resolve_left fun alive => hu
      (mem_range_of_card second hsecond_alive (by
        rw [hsecondCount, AddChar.card_eq, ZMod.card]) alive)
    exact ⟨h.2.2, h.1, h.2.1⟩
  · have h := heven.1 (first j)
    have alive := hfirst_alive j
    exact ⟨h.1.resolve_left alive.1, h.2.1.resolve_left alive.2.1, h.2.2.resolve_left alive.2.2⟩
  · have h := heven.2 (second u)
    have alive := hsecond_alive u
    exact ⟨h.2.2.resolve_left alive.2.2, h.1.resolve_left alive.1, h.2.1.resolve_left alive.2.1⟩

section Examples

/-- The network of `exists_least_decay_two_layers` with `100` units in each layer and `97` channels
discharges the hypotheses of the theorems on two layers. -/
example : ∃ (numerator : Fin 100 → ZMod 97 → ℂ) (denominator : Fin 100 → (ZMod 97)ˣ → ℂ)
    (first : Option (MulChar (ZMod 97) ℂ) ↪ Fin 100),
    ∀ character, CarriesDirichlet numerator denominator (first (some character)) character :=
  let ⟨numerator, denominator, _, _, _, _, fits, attained⟩ :=
    exists_least_decay_two_layers (k := Fin 100) (l := Fin 100) (channel := Fin 97) (by simp)
      (by simp) (by simp)
  let ⟨first, _, _, _, carries, _⟩ := spectrum_of_least_decay_two_layers fits attained
  ⟨numerator, denominator, first, carries⟩

example : ∃ (numerator : Fin 97 → ZMod 97 → ℂ) (denominator : Fin 97 → (ZMod 97)ˣ → ℂ)
    (write read : Fin 97 → Fin 97 → ℂ) (summand out : Fin 97 → ZMod 97 → ℂ),
    6 * 97 * (97 * 96 : ℝ) ^ (1 / 6 : ℝ) ≤
      weightDecay numerator denominator write + weightDecay read summand out ∧
    (∀ u, ∃ difference : ZMod 97 → ℂ, ∀ c q, summand u c * out u q = difference (q - c)) ∧
    weightDecay numerator denominator write / 291 = (97 * 96 : ℝ) ^ (1 / 6 : ℝ) ∧
    (∀ j, EvenlySized numerator denominator write ((97 * 96 : ℝ) ^ (1 / 6 : ℝ)) j) ∧
    (∃ j, CarriesDirichlet numerator denominator j 1) ∧
    (∃ i, i ≠ 0 ∧ CarriesDirichlet numerator denominator i 1) ∧
    ∃ u, CarriesWave summand out u 0 :=
  let ⟨numerator, denominator, write, read, summand, out, fits, attained⟩ :=
    exists_least_decay_two_layers (k := Fin 97) (l := Fin 97) (channel := Fin 97) (by simp)
      (by simp) (by simp)
  have bases := two_bases_of_least_decay fits attained
  have single := fun j => (bases.1 j).imp (fun h => h.2.1) id
  ⟨numerator, denominator, write, read, summand, out, least_decay_two_layers fits,
    (products_of_least_decay fits attained).2, (halves_of_least_decay fits attained).1,
    (even_of_least_decay fits attained).1, exists_carries_dirichlet fits single 1,
    exists_second_trivial fits single 0,
    exists_carries_wave fits (fun u => (bases.2 u).imp (fun h => h.2.1) id) 0⟩

end Examples

end Transformer.TwoBases.SelfFound
