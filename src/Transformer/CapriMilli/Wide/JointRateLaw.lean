module

public import Transformer.CapriMilli.Wide.JointRateGroup

/-!
# A much wider Capri-Milli at one learning rate: the law of a group of units

The start of a wide network draws all weights independently. So the start of the network that a
group of its units makes (`thinned`) has the law of the start of a network with that many units,
with the same variances and the zero matrix `Down` (`initialLaw_map_thinned`). The number of units
of the wide network does not appear in it.

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, which
`experiments/capri_milli_v3` shares, for the independent draws. The variances are free here.
-/

@[expose] public section

open MeasureTheory
open ProbabilityTheory (gaussianReal)
open Transformer.CapriMilli.V3
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw)

namespace Transformer.CapriMilli.Wide

/-- Some of the numbers of a product law, read in any order, have the product of their laws. -/
theorem product_map_place {coordinate place : Type*} [Fintype coordinate] [Fintype place]
    (laws : coordinate → Measure ℝ) [∀ index, IsProbabilityMeasure (laws index)]
    {entry : place → coordinate} (different : Function.Injective entry) :
    (Measure.pi laws).map (fun point index => point (entry index)) =
      Measure.pi fun index => laws (entry index) := by
  classical
  refine (Measure.pi_eq fun sets sets_measurable => ?_).symm
  rw [Measure.map_apply (by fun_prop) (.univ_pi sets_measurable)]
  have box : (fun (point : coordinate → ℝ) index => point (entry index)) ⁻¹' Set.univ.pi sets =
      Set.univ.pi fun other => ⋂ index, ⋂ _ : entry index = other, sets index := by
    ext point
    simp only [Set.mem_preimage, Set.mem_univ_pi, Set.mem_iInter]
    exact ⟨fun inside other index same => same ▸ inside index, fun inside index =>
      inside _ index rfl⟩
  rw [box, Measure.pi_pi, ← Finset.prod_mul_prod_compl (Finset.univ.image entry),
    Finset.prod_image fun _ _ _ _ same => different same]
  have outside : ∏ other ∈ (Finset.univ.image entry)ᶜ,
      laws other (⋂ index, ⋂ _ : entry index = other, sets index) = 1 := by
    refine Finset.prod_eq_one fun other absent => ?_
    have never (index : place) : entry index ≠ other := fun same =>
      (Finset.mem_compl.1 absent) (Finset.mem_image.2 ⟨index, Finset.mem_univ _, same⟩)
    simp [never]
  rw [outside, mul_one]
  refine Finset.prod_congr rfl fun index _ => ?_
  congr 1
  ext number
  simp only [Set.mem_iInter]
  exact ⟨fun inside => inside index rfl, fun inside other same => different same ▸ inside⟩

variable {heads bands few units : ℕ+}

/-- The variances of the thinned network. -/
def thinnedVariance (chosen : Fin few → Fin units)
    (variance : Coordinate (divisionShape (widened heads bands units)) → NNReal) :
    Coordinate (divisionShape (widened heads bands few)) → NNReal
  | .down _ _ _ => 0
  | other => variance (groupPlace chosen other)

/-- The matrix `Down` of the thinned network is `0`, and all other weights are read as they are. -/
noncomputable def cleared (coordinate : Coordinate (divisionShape (widened heads bands few))) :
    ℝ → ℝ :=
  match coordinate with
  | .down _ _ _ => fun _ => 0
  | _ => id

theorem measurable_cleared (coordinate : Coordinate (divisionShape (widened heads bands few))) :
    Measurable (cleared coordinate) := by
  cases coordinate
  case down => exact measurable_const
  all_goals exact measurable_id

theorem thinned_eq (chosen : Fin few → Fin units)
    (weights : Weights (divisionShape (widened heads bands units))) :
    thinned chosen weights =
      fun coordinate => cleared coordinate (weights (groupPlace chosen coordinate)) := by
  funext coordinate
  cases coordinate with
  | down block input output =>
    have only : block = lastBlock (divisionShape (widened heads bands few)) :=
      Subsingleton.elim (α := Fin 1) _ _
    simp [thinned, withLast, only, cleared]
  | _ => rfl

theorem measurable_thinned (chosen : Fin few → Fin units) :
    Measurable (thinned (heads := heads) (bands := bands) chosen) := by
  rw [funext (thinned_eq chosen)]
  exact measurable_pi_iff.2 fun coordinate =>
    (measurable_cleared coordinate).comp (measurable_pi_apply _)

/-- **The start of a group of units is the start of a network with these units.** -/
theorem initialLaw_map_thinned {chosen : Fin few → Fin units}
    (different : Function.Injective chosen)
    (variance : Coordinate (divisionShape (widened heads bands units)) → NNReal)
    (fixed : Coordinate (divisionShape (widened heads bands units)) → ℝ) :
    (initialLaw decays variance fixed).map (thinned chosen) =
      initialLaw decays (thinnedVariance chosen variance)
        fun coordinate => fixed (groupPlace chosen coordinate) := by
  have each (index : Coordinate (divisionShape (widened heads bands units))) :
      IsProbabilityMeasure (if decays index then gaussianReal 0 (variance index) else
        Measure.dirac (fixed index)) := by
    split_ifs <;> infer_instance
  have read := product_map_place (fun index => if decays index then
    gaussianReal 0 (variance index) else Measure.dirac (fixed index))
      (groupPlace_injective (heads := heads) (bands := bands) different)
  have clears : Measurable fun (point : Weights (divisionShape (widened heads bands few)))
      coordinate => cleared coordinate (point coordinate) :=
    measurable_pi_iff.2 fun coordinate =>
      (measurable_cleared coordinate).comp (measurable_pi_apply coordinate)
  have twice := Measure.map_map (μ := initialLaw decays variance fixed) clears
    (f := fun point index => point (groupPlace chosen index)) (by fun_prop)
  rw [funext (thinned_eq chosen)]
  refine twice.symm.trans ?_
  rw [initialLaw, read]
  have finite (index : Coordinate (divisionShape (widened heads bands few))) :
      SigmaFinite ((if decays (groupPlace chosen index) then
        gaussianReal 0 (variance (groupPlace chosen index)) else
          Measure.dirac (fixed (groupPlace chosen index))).map (cleared index)) := by
    have := each (groupPlace chosen index)
    infer_instance
  rw [Measure.pi_map_pi fun index => (measurable_cleared index).aemeasurable, initialLaw]
  congr 1
  funext index
  cases index with
  | down block input output =>
    change (gaussianReal 0 _).map (fun _ => (0 : ℝ)) = gaussianReal 0 0
    rw [Measure.map_const, measure_univ, one_smul, ProbabilityTheory.gaussianReal_zero_var]
  | _ => exact Measure.map_id

/-! The witnesses: two numbers of which the second is read, and the last `903264` of `10 ^ 6` units
of the recorded heads and bands. -/

example := product_map_place (fun _ : Fin 2 => gaussianReal 0 1) (entry := fun _ : Fin 1 => 1)
  fun _ _ _ => Subsingleton.elim _ _

example := initialLaw_map_thinned (heads := 4) (bands := 16) (few := 903264) (units := 1000000)
  (chosen := fun unit => ⟨unit + 96736, by have := unit.isLt; norm_num at this ⊢; omega⟩)
  (fun first second same => Fin.ext (by simpa [Fin.ext_iff] using same)) 1 0

end Transformer.CapriMilli.Wide
