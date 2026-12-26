module

public import Transformer.TwoBases.SelfFound.SpeedBlindSecond

/-!
# The rates fit the blind start and all starts near it

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, here how many steps are needed, for the training of `Main` from `blindStart`.

* `eventually_ratesFit`: the condition `RatesFit` of `two_bases_at_every_rate` holds near
  `blindStart` for all rates `1 / (number + 1)` with `number ≥ 100000000`. So nothing that goes
  wrong there comes from a rate that is too large.
* `continuous_descentNetworkFor`: a training with given numbers of steps is continuous in the start.
* `dense_units`: what holds for almost every start holds for some start near any given one.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset MeasureTheory Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {number : (Fin 97 → ℕ) × (Fin 97 → ℕ)}

/-- A rate that fits a start with room to spare fits all starts near it. -/
lemma eventually_fitsRate_near {A B C : Type*} [Fintype A] [Fintype B] [Fintype C]
    {gain margin : ℝ} {number : ℕ} {start : ProductUnit A B C}
    (small : 64 * gain * (totalSize start + margin) ^ 2 < number + 1)
    (apart : ∀ role other, role ≠ other → gain * (totalSize start + margin) ^ 3 <
      (number + 1) * |roleSize start role - roleSize start other|) :
    ∀ᶠ near in 𝓝 start, FitsRate gain margin number near := by
  have total : Continuous (totalSize : ProductUnit A B C → ℝ) :=
    continuous_finsetSum _ fun role _ => continuous_roleSize role
  have first : ∀ᶠ near in 𝓝 start, 64 * gain * (totalSize near + margin) ^ 2 < number + 1 :=
    (by fun_prop : Continuous fun near : ProductUnit A B C =>
      64 * gain * (totalSize near + margin) ^ 2).continuousAt.eventually_lt_const small
  have second : ∀ᶠ near in 𝓝 start, ∀ role other, role ≠ other →
      gain * (totalSize near + margin) ^ 3 <
        (number + 1) * |roleSize near role - roleSize near other| := by
    refine eventually_all.mpr fun role => eventually_all.mpr fun other => ?_
    by_cases same : role = other
    · exact Eventually.of_forall fun _ h => absurd same h
    · have left : Continuous fun near : ProductUnit A B C =>
          gain * (totalSize near + margin) ^ 3 := by fun_prop
      have right : Continuous fun near : ProductUnit A B C =>
          ((number : ℝ) + 1) * |roleSize near role - roleSize near other| :=
        continuous_const.mul ((continuous_roleSize role).sub (continuous_roleSize other)).abs
      exact (left.continuousAt.eventually_lt right.continuousAt (apart role other same)).mono
        fun _ h _ => h
  exact (first.and second).mono fun _ h => ⟨h.1.le, h.2⟩

/-- The units of `blindStart` have squared sizes between `0` and `96`, with differences of `1` or
more. -/
lemma eventually_fits {gain : ℝ} (gain_le : gain ≤ 96) {number : ℕ}
    (large : 100000000 ≤ number) {A B C : Type*} [Fintype A] [Fintype B] [Fintype C]
    {start : ProductUnit A B C} (total_le : totalSize start ≤ 101)
    (apart : ∀ role other, role ≠ other → 1 ≤ |roleSize start role - roleSize start other|)
    (room : gain * (totalSize start + 5) ^ 3 ≤ 100000000 ∨ ∀ role other, role ≠ other →
      3 ≤ |roleSize start role - roleSize start other|) :
    ∀ᶠ near in 𝓝 start, FitsRate gain 5 number near := by
  have cast : (100000000 : ℝ) ≤ number := by exact_mod_cast large
  have nonneg := totalSize_nonneg start
  have square : (totalSize start + 5) ^ 2 ≤ 106 ^ 2 :=
    pow_le_pow_left₀ (by linarith) (by linarith) 2
  have cube : (totalSize start + 5) ^ 3 ≤ 106 ^ 3 :=
    pow_le_pow_left₀ (by linarith) (by linarith) 3
  refine eventually_fitsRate_near ?_ fun role other differ => ?_
  · have := mul_le_mul gain_le square (sq_nonneg _) (by norm_num)
    linarith
  · obtain small | far := room
    · have := mul_le_mul_of_nonneg_left (apart role other differ)
        (show (0 : ℝ) ≤ number + 1 by positivity)
      linarith
    · have one := mul_le_mul gain_le cube (pow_nonneg (by linarith) 3) (by norm_num)
      have two := mul_le_mul_of_nonneg_left (far role other differ)
        (show (0 : ℝ) ≤ number + 1 by positivity)
      linarith

/-- The three squared sizes of the units of `blindStart`. -/
lemma roleSize_blind : roleSize (blindFirst 0) = ![1, 2, 96] ∧
    (∀ j ≠ 0, roleSize (blindFirst j) = ![0, 2, 1]) ∧
      roleSize (blindSecond 0) = ![96, 1, 4] ∧
        ∀ unit ≠ 0, roleSize (blindSecond unit) = ![0, 1, 4] := by
  have one (place : ZMod 97) : size (Pi.single place 1 : ZMod 97 → ℂ) ^ 2 = 1 :=
    (size_single_sq place 1).trans (by simp)
  have two : size (Pi.single 1 2 : ZMod 97 → ℂ) ^ 2 = 4 :=
    (size_single_sq 1 2).trans (by norm_num)
  have none : size (0 : ZMod 97 → ℂ) ^ 2 = 0 := by
    rw [(size_eq_zero_iff _).mpr rfl, zero_pow two_ne_zero]
  refine ⟨?_, fun j j_ne => ?_, ?_, fun unit unit_ne => ?_⟩
  · simp only [roleSize, blindFirst, ite_true, one, size_oddPair, size_offZero]
  · simp only [roleSize, blindFirst, ite_eq_right j_ne, none, one, size_oddPair]
  · simp only [roleSize, blindSecond, ite_true, one, two, size_offZero]
  · simp only [roleSize, blindSecond, ite_eq_right unit_ne, none, one, two]

/-- **The rates fit `blindStart` and all starts near it.** -/
theorem eventually_ratesFit (first_large : ∀ j, 100000000 ≤ number.1 j)
    (second_large : ∀ unit, 100000000 ≤ number.2 unit) :
    ∀ᶠ start in 𝓝 blindStart, RatesFit number start := by
  obtain ⟨one, two, three, four⟩ := roleSize_blind
  have first (j : Fin 97) : ∀ᶠ near in 𝓝 (blindFirst j), FitsRate 1 5 (number.1 j) near := by
    by_cases zero : j = 0
    · subst zero
      have total : totalSize (blindFirst 0) = 99 := by
        rw [totalSize, one]; norm_num [Fin.sum_univ_three]
      refine eventually_fits (by norm_num) (first_large 0) (by rw [total]; norm_num)
        (fun role other differ => ?_) (.inl (by rw [total]; norm_num))
      rw [one]
      fin_cases role <;> fin_cases other <;> first | exact absurd rfl differ | norm_num [abs]
    · have total : totalSize (blindFirst j) = 3 := by
        rw [totalSize, two j zero]; norm_num [Fin.sum_univ_three]
      refine eventually_fits (by norm_num) (first_large j) (by rw [total]; norm_num)
        (fun role other differ => ?_) (.inl (by rw [total]; norm_num))
      rw [two j zero]
      fin_cases role <;> fin_cases other <;> first | exact absurd rfl differ | norm_num [abs]
  have second (unit : Fin 97) :
      ∀ᶠ near in 𝓝 (blindSecond unit), FitsRate 96 5 (number.2 unit) near := by
    by_cases zero : unit = 0
    · subst zero
      have total : totalSize (blindSecond 0) = 101 := by
        rw [totalSize, three]; norm_num [Fin.sum_univ_three]
      have far (role other : Fin 3) (differ : role ≠ other) :
          3 ≤ |roleSize (blindSecond 0) role - roleSize (blindSecond 0) other| := by
        rw [three]
        fin_cases role <;> fin_cases other <;> first | exact absurd rfl differ | norm_num [abs]
      exact eventually_fits le_rfl (second_large 0) total.le
        (fun role other differ => (by norm_num : (1 : ℝ) ≤ 3).trans (far role other differ))
          (.inr far)
    · have total : totalSize (blindSecond unit) = 5 := by
        rw [totalSize, four unit zero]; norm_num [Fin.sum_univ_three]
      refine eventually_fits le_rfl (second_large unit) (by rw [total]; norm_num)
        (fun role other differ => ?_) (.inl (by rw [total]; norm_num))
      rw [four unit zero]
      fin_cases role <;> fin_cases other <;> first | exact absurd rfl differ | norm_num [abs]
  have all_first : ∀ᶠ start in 𝓝 blindStart, ∀ j, FitsRate 1 5 (number.1 j) (start.1 j) :=
    eventually_all.mpr fun j => (((continuous_apply j).comp continuous_fst).tendsto
      blindStart).eventually (first j)
  have all_second : ∀ᶠ start in 𝓝 blindStart, ∀ unit, FitsRate 96 5 (number.2 unit)
      (start.2 unit) :=
    eventually_all.mpr fun unit => (((continuous_apply unit).comp continuous_snd).tendsto
      blindStart).eventually (second unit)
  exact (all_first.and all_second).mono fun _ h => ⟨h.1, h.2⟩

/-- A training with given numbers of steps is continuous in the start. -/
lemma continuous_descentNetworkFor (number stop : (Fin 97 → ℕ) × (Fin 97 → ℕ)) :
    Continuous (descentNetworkFor number stop) := by
  have first : Continuous fun start : ProductNetwork => trainedOnData numeratorInput quotientLabels
      (descendFor number.1 stop.1 start.1) := by
    have h := (continuous_trainedOnData quotientLabels number.1 stop.1).comp
      ((continuous_const (y := numeratorInput)).prodMk
        (continuous_fst : Continuous (Prod.fst : ProductNetwork → FirstLayer)))
    rw [Function.comp_def] at h
    exact h
  have h := (continuous_trainedOnData allLabels number.2 stop.2).comp
    ((continuous_firstOutput.comp first).prodMk
      (continuous_snd : Continuous (Prod.snd : ProductNetwork → SecondLayer)))
  rw [Function.comp_def] at h
  exact first.prodMk h

section Dense

private lemma dense_starts {E F : Type*} [TopologicalSpace E] [MeasureSpace E]
    [SigmaFinite (volume : Measure E)] [(volume : Measure E).IsOpenPosMeasure] [TopologicalSpace F]
    [MeasureSpace F] [SigmaFinite (volume : Measure F)] [(volume : Measure F).IsOpenPosMeasure]
    {width : ℕ} {good : (Fin width → E) × (Fin width → F) → Prop}
    (all : ∀ᵐ start ∂(volume : Measure (Fin width → E)).prod (volume : Measure (Fin width → F)),
      good start) : Dense {start | good start} :=
  Measure.dense_of_ae all

private lemma volume_unit_open {X Y Z : Type*} [Fintype X] [Fintype Y] [Fintype Z] :
    (volume : Measure (ProductUnit X Y Z)).IsOpenPosMeasure := by
  have pair : (volume : Measure ((Y → ℂ) × (Z → ℂ))).IsOpenPosMeasure := by
    rw [Measure.volume_eq_prod]
    infer_instance
  rw [Measure.volume_eq_prod]
  infer_instance

/-- What holds for almost every start of two layers holds for a start near any given one. -/
lemma dense_units {X Y Z U V W : Type*} [Fintype X] [Fintype Y] [Fintype Z] [Fintype U]
    [Fintype V] [Fintype W] {width : ℕ}
    {good : (Fin width → ProductUnit X Y Z) × (Fin width → ProductUnit U V W) → Prop}
    (all : ∀ᵐ start ∂(volume : Measure (Fin width → ProductUnit X Y Z)).prod
      (volume : Measure (Fin width → ProductUnit U V W)), good start) :
    Dense {start | good start} := by
  have first := volume_unit_open (X := X) (Y := Y) (Z := Z)
  have second := volume_unit_open (X := U) (Y := V) (Z := W)
  exact dense_starts all

end Dense

/-- All units at the rate `1 / 100000001`. -/
example := eventually_ratesFit (number := (fun _ => 100000000, fun _ => 100000000))
  (fun _ => le_rfl) fun _ => le_rfl

end Transformer.TwoBases.SelfFound
