module

public import Transformer.TwoBases.SelfFound.DescentSpread
public import Transformer.TwoBases.SelfFound.DescentTable

/-!
# Gradient descent on one unit keeps its three functions, for almost every start

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
rule `descend` of `TrainingDescent`.

`ae_descent_keeps_functions`: on any table that is not zero, for almost every start and every late
enough rate of a sequence that goes to `0`, the run of `descend` converges to a critical point that
is no strict saddle and keeps its three functions. On a table of characters such a point has a
single character (`singleWave_of_critical`). `one_unit_of_descent` of `DescentOne` draws this
conclusion for gradient descent on the data.

`almost_every_start_finds_character` of `DynamicsAlmostEvery` is about the full table of labels of
one group. The tables here may also lack characters, have a numerator `0`, or be a multiple of such
a table.

How small the rate must be depends on the start and on the table. No number is given for it here.
For a table of characters `one_unit_of_rate` of `SpeedOne` has one. No single rate is proved to work
for almost all starts, and no number of steps is given.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology MeasureTheory Matrix
open scoped ComplexConjugate
open Transformer.Landscape.SaddleAvoidance

/-- What holds almost everywhere holds almost everywhere after a linear change of coordinates. -/
lemma ae_of_continuousLinearEquiv {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [FiniteDimensional ℝ E] [MeasureSpace E] [BorelSpace E]
    [(volume : Measure E).IsAddHaarMeasure] [NormedAddCommGroup F] [NormedSpace ℝ F]
    [FiniteDimensional ℝ F] [MeasureSpace F] [BorelSpace F]
    [(volume : Measure F).IsAddHaarMeasure] (change : E ≃L[ℝ] F) {holds : F → Prop}
    (often : ∀ᵐ point, holds point) : ∀ᵐ point, holds (change point) := by
  have haar : (volume.map change : Measure F).IsAddHaarMeasure :=
    change.isAddHaarMeasure_map volume
  exact (QuasiMeasurePreserving.mk change.continuous.measurable.aemeasurable
    (Measure.absolutelyContinuous_isAddHaarMeasure _ _)).ae often

variable {A B C : Type*} [Fintype A] [Fintype B] [Fintype C]

/-- A function drawn at random does not have a given size. -/
lemma ae_size_ne [Nonempty A] (value : ℝ) : ∀ᵐ function : A → ℂ, size function ≠ value := by
  have sphere : ∀ᵐ point : EuclideanSpace ℂ A, ‖point‖ ≠ value := by
    rw [ae_iff]
    simpa [Metric.sphere, dist_zero_right] using
      Measure.addHaar_sphere (volume : Measure (EuclideanSpace ℂ A)) 0 value
  filter_upwards [ae_of_continuousLinearEquiv
    (PiLp.continuousLinearEquiv 2 ℝ fun _ : A => ℂ).symm sphere] with function h
  rwa [EuclideanSpace.norm_eq] at h

/-- Two functions drawn at random have different sizes. -/
lemma ae_size_ne_size [Nonempty B] :
    ∀ᵐ functions : (A → ℂ) × (B → ℂ), size functions.1 ≠ size functions.2 := by
  have measurable : MeasurableSet {functions : (A → ℂ) × (B → ℂ) |
      size functions.1 ≠ size functions.2} :=
    (isOpen_ne_fun (continuous_size.comp continuous_fst)
      (continuous_size.comp continuous_snd)).measurableSet
  rw [Measure.volume_eq_prod, Measure.ae_prod_iff_ae_ae measurable]
  exact Eventually.of_forall fun first => (ae_size_ne (size first)).mono fun _ => Ne.symm

/-- **The three functions of a unit drawn at random have different sizes.** -/
lemma ae_roleSize_injective [Nonempty B] [Nonempty C] :
    ∀ᵐ unit : ProductUnit A B C, Function.Injective (roleSize unit) := by
  have measurable : MeasurableSet {unit : ProductUnit A B C |
      size unit.1 ≠ size unit.2.1 ∧ size unit.1 ≠ size unit.2.2} := by
    have first : Continuous fun unit : ProductUnit A B C => size unit.1 :=
      continuous_size.comp continuous_fst
    have second : Continuous fun unit : ProductUnit A B C => size unit.2.1 :=
      continuous_size.comp (continuous_fst.comp continuous_snd)
    have third : Continuous fun unit : ProductUnit A B C => size unit.2.2 :=
      continuous_size.comp (continuous_snd.comp continuous_snd)
    exact ((isOpen_ne_fun first second).inter (isOpen_ne_fun first third)).measurableSet
  have first : ∀ᵐ unit : ProductUnit A B C,
      size unit.1 ≠ size unit.2.1 ∧ size unit.1 ≠ size unit.2.2 := by
    rw [Measure.volume_eq_prod, Measure.ae_prod_iff_ae_ae measurable]
    refine Eventually.of_forall fun left => ?_
    rw [Measure.volume_eq_prod]
    filter_upwards [Measure.quasiMeasurePreserving_fst.ae (ae_size_ne (A := B) (size left)),
      Measure.quasiMeasurePreserving_snd.ae (ae_size_ne (A := C) (size left))] with rest one two
    exact ⟨one.symm, two.symm⟩
  have second : ∀ᵐ unit : ProductUnit A B C, size unit.2.1 ≠ size unit.2.2 := by
    rw [Measure.volume_eq_prod]
    exact Measure.quasiMeasurePreserving_snd.ae ae_size_ne_size
  filter_upwards [first, second] with unit one two
  have squares {X Y : ℝ} (first : 0 ≤ X) (second : 0 ≤ Y) (differ : X ≠ Y) : X ^ 2 ≠ Y ^ 2 :=
    fun same => differ ((pow_left_inj₀ first second two_ne_zero).mp same)
  have zero_one := squares (size_nonneg _) (size_nonneg _) one.1
  have zero_two := squares (size_nonneg _) (size_nonneg _) one.2
  have one_two := squares (size_nonneg _) (size_nonneg _) two
  intro role other same
  fin_cases role <;> fin_cases other <;> first
    | rfl
    | exact absurd same zero_one
    | exact absurd same zero_two
    | exact absurd same one_two
    | exact absurd same.symm zero_one
    | exact absurd same.symm zero_two
    | exact absurd same.symm one_two

/-- **On any table that is not zero gradient descent keeps the three functions of a unit**, for
almost every start and every late enough rate of a sequence that goes to `0`. -/
theorem ae_descent_keeps_functions {table : A → B → C → ℂ} (nonzero : table ≠ 0) {rate : ℕ → ℝ}
    (positive : ∀ count, 0 < rate count) (vanishes : Tendsto rate atTop (𝓝 0)) :
    ∀ᵐ start : ProductUnit A B C, ∀ᶠ count in atTop, ∃ limit : UnitWeights A B C,
      Tendsto (fun step => (descend (rate count) table)^[step] start) atTop (𝓝 (unitOf limit)) ∧
        gradient (tableLoss table) limit = 0 ∧ ¬ IsStrictSaddle (tableLoss table) limit ∧
          (unitOf limit).1 ≠ 0 ∧ (unitOf limit).2.1 ≠ 0 ∧ (unitOf limit).2.2 ≠ 0 := by
  obtain ⟨-, b, c, -⟩ := exists_entry_ne_zero nonzero
  have pair_haar : (volume : Measure ((B → ℂ) × (C → ℂ))).IsAddHaarMeasure :=
    Measure.prod.instIsAddHaarMeasure _ _
  have unit_haar : (volume : Measure (ProductUnit A B C)).IsAddHaarMeasure :=
    Measure.prod.instIsAddHaarMeasure _ _
  have second_nonempty : Nonempty B := ⟨b⟩
  have last_nonempty : Nonempty C := ⟨c⟩
  choose largest largest_pos finds using fun size : ℕ =>
    descent_keeps_functions nonzero (size : ℝ) (gap := 1 / ((size : ℝ) + 1)) (by positivity)
  have all : ∀ᵐ start : UnitWeights A B C, ∀ size count : ℕ,
      rate count < largest size → ‖start‖ ≤ size →
      (∀ role other, role ≠ other → 1 / ((size : ℝ) + 1) ≤
        |roleSize (unitOf start) role - roleSize (unitOf start) other|) → ∃ limit,
      Tendsto (fun step => (gradientStep (tableLoss table) (rate count))^[step] start)
        atTop (𝓝 limit) ∧ gradient (tableLoss table) limit = 0 ∧
          ¬ IsStrictSaddle (tableLoss table) limit ∧
          (unitOf limit).1 ≠ 0 ∧ (unitOf limit).2.1 ≠ 0 ∧ (unitOf limit).2.2 ≠ 0 := by
    refine ae_all_iff.2 fun size => ae_all_iff.2 fun count => ?_
    by_cases small : rate count < largest size
    · filter_upwards [finds size _ (positive count) small] with start hstart _ using hstart
    · exact Eventually.of_forall fun start h => absurd h small
  filter_upwards [ae_of_continuousLinearEquiv (unitOf (A := A) (B := B) (C := C)).symm all,
    ae_roleSize_injective] with start found different
  have apart (role other : Fin 3) : ∀ᶠ size : ℕ in atTop, role ≠ other →
      1 / ((size : ℝ) + 1) ≤ |roleSize start role - roleSize start other| := by
    by_cases same : role = other
    · exact Eventually.of_forall fun _ h => absurd same h
    · have gap_pos : 0 < |roleSize start role - roleSize start other| :=
        abs_pos.2 (sub_ne_zero.2 (different.ne same))
      filter_upwards [(tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).eventually
        (gt_mem_nhds gap_pos)] with size small _ using small.le
  obtain ⟨size, inside, far⟩ := ((tendsto_natCast_atTop_atTop.eventually_ge_atTop
    ‖(unitOf (A := A) (B := B) (C := C)).symm start‖).and
      (eventually_all.mpr fun role => eventually_all.mpr fun other => apart role other)).exists
  filter_upwards [vanishes.eventually (gt_mem_nhds (largest_pos size))] with count small
  obtain ⟨limit, tends, rest⟩ := found size count small inside fun role other differ => by
    rw [ContinuousLinearEquiv.apply_symm_apply]
    exact far role other differ
  refine ⟨limit, ((unitOf.continuous.tendsto limit).comp tends).congr fun step => ?_, rest⟩
  rw [Function.comp_apply, iterate_descend, ContinuousLinearEquiv.apply_symm_apply]

example := ae_descent_keeps_functions (table := fun _ _ _ : Fin 2 => 1) (Function.ne_iff.mpr
  ⟨0, Function.ne_iff.mpr ⟨0, Function.ne_iff.mpr ⟨0, one_ne_zero⟩⟩⟩)
  (fun _ => by positivity) (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ))

end Transformer.TwoBases.SelfFound
