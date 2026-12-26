module

public import Transformer.TwoBases.SelfFound.SpeedBlindRates

/-!
# Blind starts that given rates fit, and the starts near them

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, here how many steps are needed, for the training of `Main`.

* `exists_blind_fits`: let the rates fit some start. Then the functions of `blindStart` can be
  scaled so that the same rates fit the scaled start and all starts near it. So whatever goes wrong
  there does not come from a rate that is too large.
* `continuous_descentNetworkFor`: a training with given numbers of steps is continuous in the start.
* `dense_units`: what holds for almost every start holds for some start near any given one.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset MeasureTheory Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

/-- **A rate that fits some unit fits a scaled copy of any other one**, with room to spare, if the
second and the third function of this other one are not zero. The copy may write as little as the
square of its size `1`. -/
lemma exists_scales {A B C X Y Z : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype X]
    [Fintype Y] [Fintype Z] {gain : ℝ} {one : ℕ} {some : ProductUnit X Y Z}
    {unit : ProductUnit A B C} (gain_pos : 0 < gain) (fits : FitsRate gain 5 one some)
    (second_pos : 0 < roleSize unit 1) (third_pos : 0 < roleSize unit 2) :
    ∃ scales : ℝ × ℝ × ℝ, 0 < scales.1 * scales.2.1 * scales.2.2 ∧
      (scales.1 * scales.2.1 * scales.2.2) ^ 2 *
        (roleSize unit 0 * roleSize unit 1 * roleSize unit 2) ≤ 1 ∧
      ∀ᶠ near in 𝓝 (faded scales unit), FitsRate gain 5 one near := by
  have order (least second third : Fin 3) (one_ne : least ≠ second) (two_ne : least ≠ third)
      (three_ne : second ≠ third) (sum : roleSize some least + roleSize some second +
        roleSize some third = totalSize some)
      (le : ∀ role, roleSize some least ≤ roleSize some role) :=
    exists_room (limit := one + 1) gain_pos (roleSize_nonneg some least) (le second) (le third)
      (by rw [sum]; exact fits.small) (by rw [sum]; exact fits.apart _ _ one_ne)
      (by rw [sum]; exact fits.apart _ _ two_ne) (by rw [sum]; exact fits.apart _ _ three_ne)
  have total : totalSize some = roleSize some 0 + roleSize some 1 + roleSize some 2 := by
    rw [totalSize, Fin.sum_univ_three]
  obtain ⟨least, le⟩ := Finite.exists_min (roleSize some)
  obtain ⟨first, middle, last, first_pos, middle_pos, last_pos, light, silent, room⟩ :
      ∃ first middle last : ℝ, 0 < first ∧ 0 < middle ∧ 0 < last ∧ first * middle * last ≤ 1 ∧
        HasRoom gain (one + 1) (0, middle, last) ∧
          HasRoom gain (one + 1) (first, middle, last) := by
    fin_cases least
    · exact order 0 1 2 (by decide) (by decide) (by decide) (by rw [total]) le
    · exact order 1 0 2 (by decide) (by decide) (by decide) (by rw [total]; ring) le
    · exact order 2 0 1 (by decide) (by decide) (by decide) (by rw [total]; ring) le
  have square {size other : ℝ} (size_pos : 0 < size) (other_pos : 0 < other) :
      √(size / other) ^ 2 * other = size := by
    rw [Real.sq_sqrt (by positivity), div_mul_cancel₀ _ other_pos.ne']
  have two := square middle_pos second_pos
  have three := square last_pos third_pos
  obtain zero | positive := (roleSize_nonneg unit 0).eq_or_lt'
  · refine ⟨(1, √(middle / roleSize unit 1), √(last / roleSize unit 2)), by positivity,
      by simp [zero], HasRoom.eventually_fits ?_⟩
    rw [sizesOf, roleSize_faded]
    simpa only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, two, three, zero,
      mul_zero] using silent
  · have one := square first_pos positive
    refine ⟨(√(first / roleSize unit 0), √(middle / roleSize unit 1), √(last / roleSize unit 2)),
      by positivity, ?_, HasRoom.eventually_fits ?_⟩
    · refine le_trans (le_of_eq ?_) light
      calc _ = (√(first / roleSize unit 0) ^ 2 * roleSize unit 0) *
            (√(middle / roleSize unit 1) ^ 2 * roleSize unit 1) *
              (√(last / roleSize unit 2) ^ 2 * roleSize unit 2) := by ring
        _ = _ := by rw [one, two, three]
    · rw [sizesOf, roleSize_faded]
      simpa only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, one, two, three]
        using room

variable {number : (Fin 97 → ℕ) × (Fin 97 → ℕ)} {fitted : ProductNetwork}

/-- **Rates that fit any start at all fit a blind one** and all starts near it. -/
theorem exists_blind_fits (fits : RatesFit number fitted) :
    ∃ scales : (Fin 97 → ℝ × ℝ × ℝ) × (Fin 97 → ℝ × ℝ × ℝ),
      0 < (scales.1 0).1 * (scales.1 0).2.1 * (scales.1 0).2.2 ∧
      (scales.1 0).1 * (scales.1 0).2.1 * (scales.1 0).2.2 ≤ 1 ∧
      0 < (scales.2 0).1 * (scales.2 0).2.1 * (scales.2 0).2.2 ∧
      ∀ᶠ start in 𝓝 (scaledBlindStart scales), RatesFit number start := by
  obtain ⟨one, two, three, four⟩ := roleSize_blind
  have first (j : Fin 97) := exists_scales (unit := blindFirst j) one_pos (fits.first j)
    (by by_cases zero : j = 0 <;> [rw [zero, one]; rw [two j zero]] <;> norm_num)
    (by by_cases zero : j = 0 <;> [rw [zero, one]; rw [two j zero]] <;> norm_num)
  have second (unit : Fin 97) := exists_scales (unit := blindSecond unit) (by norm_num)
    (fits.second unit)
    (by by_cases zero : unit = 0 <;> [rw [zero, three]; rw [four unit zero]] <;> norm_num)
    (by by_cases zero : unit = 0 <;> [rw [zero, three]; rw [four unit zero]] <;> norm_num)
  choose first_scales first_pos first_light first_fits using first
  choose second_scales second_pos second_light second_fits using second
  refine ⟨(first_scales, second_scales), first_pos 0, ?_, second_pos 0, ?_⟩
  · have light := first_light 0
    rw [one] at light
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val] at light
    exact le_of_abs_le (abs_le_one_iff_mul_self_le_one.mpr (by nlinarith))
  · have all_first : ∀ᶠ start in 𝓝 (scaledBlindStart (first_scales, second_scales)), ∀ j,
        FitsRate 1 5 (number.1 j) (start.1 j) :=
      eventually_all.mpr fun j => (((continuous_apply j).comp continuous_fst).tendsto
        (scaledBlindStart (first_scales, second_scales))).eventually (first_fits j)
    have all_second : ∀ᶠ start in 𝓝 (scaledBlindStart (first_scales, second_scales)), ∀ unit,
        FitsRate 96 5 (number.2 unit) (start.2 unit) :=
      eventually_all.mpr fun unit => (((continuous_apply unit).comp continuous_snd).tendsto
        (scaledBlindStart (first_scales, second_scales))).eventually (second_fits unit)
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

example := exists_blind_fits ratesFit_oneRate

end Transformer.TwoBases.SelfFound
