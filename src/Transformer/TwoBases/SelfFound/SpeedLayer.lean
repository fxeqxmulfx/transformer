module

public import Transformer.TwoBases.SelfFound.SpeedOne
public import Transformer.TwoBases.SelfFound.SpeedReady

/-!
# A layer finds its characters at every choice of rates that fit the starts

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast, for the training of `DescentLayer`.

* `ae_layer_by_every_rate`: for almost every choice of the starts, every choice of constant rates
  `1 / (number j + 1)` that fit the starts (`FitsRate`), one for each unit, leads to a layer that
  has found the characters and reproduces the labels. `ae_layer_by_descent` says this of some rates.
  Its last part says what every unit meets: a table of the form of the labels.
* `eventually_fitsRate`: almost every start is fitted by every large number. So all units may have
  the same rate, if it fits all of them.
* `ae_exists_floor_layer`: one bound does for all units.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix MeasureTheory Filter Topology
open scoped ComplexConjugate

section Fits

variable {A B C : Type*} [Fintype A] [Fintype B] [Fintype C] {gain margin : ℝ} {number : ℕ}
  {start : ProductUnit A B C}

/-- A smaller rate fits as well. -/
lemma FitsRate.mono (fits : FitsRate gain margin number start) {larger : ℕ}
    (le : number ≤ larger) : FitsRate gain margin larger start := by
  have cast : (number : ℝ) + 1 ≤ larger + 1 := by exact_mod_cast Nat.succ_le_succ le
  exact ⟨fits.small.trans cast, fun role other differ => (fits.apart role other differ).trans_le
    (mul_le_mul_of_nonneg_right cast (abs_nonneg _))⟩

/-- **Every small enough rate fits a start whose three functions have different sizes.** -/
lemma eventually_fitsRate (different : Function.Injective (roleSize start)) (gain margin : ℝ) :
    ∀ᶠ number : ℕ in atTop, FitsRate gain margin number start := by
  have large : Tendsto (fun number : ℕ => (number : ℝ) + 1) atTop atTop :=
    tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop
  have gaps : ∀ᶠ number : ℕ in atTop, ∀ role other, role ≠ other →
      gain * (totalSize start + margin) ^ 3 <
        ((number : ℝ) + 1) * |roleSize start role - roleSize start other| := by
    refine eventually_all.mpr fun role => eventually_all.mpr fun other => ?_
    by_cases differ : role = other
    · exact Eventually.of_forall fun _ h => absurd differ h
    · have positive : 0 < |roleSize start role - roleSize start other| :=
        abs_pos.mpr (sub_ne_zero.mpr (different.ne differ))
      filter_upwards [(large.atTop_mul_const positive).eventually_gt_atTop
        (gain * (totalSize start + margin) ^ 3)] with number h _ using h
  filter_upwards [large.eventually_ge_atTop (64 * gain * (totalSize start + margin) ^ 2), gaps]
    with number small apart using ⟨small, apart⟩

/-- A unit with one place in each function, of the squared sizes `1`, `4` and `9`. -/
example := eventually_fitsRate (start := ((fun _ : Fin 1 => 1), (fun _ : Fin 1 => 2),
  fun _ : Fin 1 => 3)) (by norm_num [Function.Injective, Fin.forall_fin_succ, roleSize, size]) 1 5

lemma measurableSet_fitsRate (gain margin : ℝ) (number : ℕ) :
    MeasurableSet {start : ProductUnit A B C | FitsRate gain margin number start} := by
  have total : Continuous (totalSize : ProductUnit A B C → ℝ) :=
    continuous_finsetSum _ fun role _ => continuous_roleSize role
  have own : {start : ProductUnit A B C | FitsRate gain margin number start} =
      {start | 64 * gain * (totalSize start + margin) ^ 2 ≤ number + 1} ∩
        ⋂ role, ⋂ other, {start | role ≠ other → gain * (totalSize start + margin) ^ 3 <
          (number + 1) * |roleSize start role - roleSize start other|} := by
    ext start
    simp only [Set.mem_inter_iff, Set.mem_iInter, Set.mem_ofPred_eq]
    exact ⟨fun fits => ⟨fits.small, fits.apart⟩, fun fits => ⟨fits.1, fits.2⟩⟩
  have borel : OpensMeasurableSpace (ProductUnit A B C) :=
    have pair : OpensMeasurableSpace ((B → ℂ) × (C → ℂ)) := Prod.opensMeasurableSpace
    Prod.opensMeasurableSpace
  rw [own]
  refine (isClosed_le (by fun_prop) continuous_const).measurableSet.inter
    (MeasurableSet.iInter fun role => MeasurableSet.iInter fun other => ?_)
  by_cases same : role = other
  · simp [same]
  · simp only [ne_eq, same, not_false_iff, true_implies]
    exact (isOpen_lt (by fun_prop) (continuous_const.mul
      ((continuous_roleSize role).sub (continuous_roleSize other)).abs)).measurableSet

/-- What holds for almost every entry holds for almost every tuple at all places. -/
lemma ae_all_entries {E : Type*} [MeasureSpace E] [SigmaFinite (volume : Measure E)] {width : ℕ}
    {good : E → Prop} (h : ∀ᵐ entry, good entry) : ∀ᵐ start : Fin width → E, ∀ j, good (start j) :=
  ae_all_iff.mpr fun j =>
    (Measure.quasiMeasurePreserving_eval (fun _ : Fin width => (volume : Measure E)) j).ae h

/-- **Almost every choice of the starts of a layer is fitted by every large number**, with one bound
for all units. -/
theorem ae_exists_floor_layer [Nonempty B] [Nonempty C] (gain margin : ℝ) (width : ℕ) :
    ∀ᵐ start : Fin width → ProductUnit A B C, ∃ floor : ℕ, ∀ j, ∀ number ≥ floor,
      FitsRate gain margin number (start j) := by
  filter_upwards [ae_all_entries ae_roleSize_injective] with start different
  obtain ⟨floor, fits⟩ :=
    (eventually_all.mpr fun j => eventually_fitsRate (different j) gain margin).exists
  exact ⟨floor, fun j number le => (fits j).mono le⟩

end Fits

variable {A B D I : Type*} [Fintype A] [DecidableEq A] [Fintype B] [Fintype D] [Fintype I]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features : D → A → ℂ}
  {mass featureMass margin : ℝ} {width : ℕ}

open Classical in
/-- The descent on the data at rates that fit the start, and `alternation` elsewhere, where nothing
is claimed. -/
private noncomputable def fittedRules (scale gain margin : ℝ) (number : ℕ) : Rule A B A :=
  fun table start round => if FitsRate gain margin number start then
    gatheredRules scale number table start round else alternation table start round

/-- **A layer finds its characters at every choice of rates that fit the starts.** The features have
to be orthogonal and of one size, and the layer has exactly as many units as the labels have
dimensions. -/
theorem ae_layer_by_every_rate (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) (parts : IsParts part)
    (dimensions : ∑ i, (part i).trace = width) (margin_pos : 0 < margin)
    (mass_le : mass ≤ margin ^ 3) :
    ∀ᵐ start : Fin width → ProductUnit A B A, ∀ number : Fin width → ℕ,
      (∀ j, FitsRate featureMass margin (number j) (start j)) →
      let labels := formData features wave part
      let layer := trainedOnData features labels (descendToTheEnd number start)
      (∀ j, Tendsto (runOnData features labels number start j) atTop (𝓝 (layer j))) ∧
        (∃ character : Fin width → I,
          (∀ j, SingleWave wave part (character j) (layer j)) ∧
          (∀ i, (#{j | character j = i} : ℂ) = (part i).trace) ∧
          ∑ j, contribution features (layer j) = labels) ∧
        (∀ near ∈ 𝓝 layer, ∀ late : ℕ, ∃ stop : Fin width → ℕ, (∀ j, late ≤ stop j) ∧
          ∀ᶠ other in 𝓝 features,
            trainedOnData other labels (descendFor number stop start) ∈ near) ∧
        ∀ j, ∃ rest, IsParts rest ∧ leftOnData features labels (descendToTheEnd number start)
          j.castSucc = formData features wave rest ∧ ∃ i, SingleWave wave rest i (layer j) := by
  obtain ⟨scale, scale_pos, cube⟩ := exists_scale orthogonal.mass_pos
  have seenRun (number : ℕ) (residual : D → B → A → ℂ) (start : ProductUnit A B A) :=
    gatheredRules_seen orthogonal scale_pos.ne' cube number residual start
  have measurable (number round : ℕ) :
      Measurable fun input : (A → B → A → ℂ) × ProductUnit A B A =>
        fittedRules scale featureMass margin number input.1 input.2 round :=
    Measurable.ite (measurable_snd (measurableSet_fitsRate featureMass margin number))
      (measurable_gatheredRules scale number round) (measurable_alternation round)
  refine ae_all_iff.mpr fun number => ?_
  filter_upwards [ae_ends_numbered waves orthogonal parts dimensions measurable number
    fun j part parts nonzero => by
      filter_upwards [one_unit_of_rate parts waves orthogonal nonzero margin_pos mass_le (number j),
        one_unit_of_alternation waves orthogonal part parts nonzero] with start fitted other
      by_cases fits : FitsRate featureMass margin (number j) start
      · obtain ⟨i, unit, single, tends⟩ := fitted fits
        refine ⟨i, unit, single, tends.congr fun round => ?_⟩
        rw [fittedRules, ite_eq_left fits, seenRun]
      · obtain ⟨i, unit, single, tends⟩ := other
        refine ⟨i, unit, single, tends.congr fun round => ?_⟩
        rw [fittedRules, ite_eq_right fits]] with start ends fits
  have own (j : Fin width) (table : A → B → A → ℂ) :
      fittedRules scale featureMass margin (number j) table (start j) =
        gatheredRules scale (number j) table (start j) :=
    funext fun round => by rw [fittedRules, ite_eq_left (fits j)]
  have same : findNumbered (fittedRules scale featureMass margin) number start =
      findNumbered (gatheredRules scale) number start := by
    funext j table
    rw [findNumbered, findNumbered, own]
  simp only [same, own] at ends
  exact layer_of_ends waves orthogonal parts dimensions scale_pos cube ends

/-- A layer of one unit for eight data that share one channel. -/
example := ae_layer_by_every_rate (width := 1) (isOrthogonal_diagonal (J := Fin 1))
  (features := fun (_ : Fin 8) _ => 1) isOrthogonal_shared isParts_diagonal
  (by simpa using sum_trace_diagonal (I := Fin 1)) one_pos (by norm_num)

end Transformer.TwoBases.SelfFound
