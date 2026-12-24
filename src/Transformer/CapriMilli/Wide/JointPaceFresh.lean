module

public import Transformer.CapriMilli.Wide.FeaturesLater
public import Transformer.CapriMilli.Wide.JointBlocksStep
public import Transformer.CapriMilli.Wide.JointPaceStage
public import Transformer.Grokking.Protocol.AdamConvergence.RegionNetwork

/-!
# A much wider Capri-Milli, all weights trained together: the draw of one matrix

All numbers of the start are drawn independently, so the matrix `Down` of a block may be drawn a
second time, after everything else, without changing the law of the start (`product_map_mix`,
`initialLaw_map_withDown`). A set of starts is therefore null as soon as, whatever the other weights
are, almost no matrix `Down` of this block leads into it (`initialLaw_eq_zero_of_down`). This
carries what holds for almost every start of the matrix over to almost every start of the network.
`initialLaw_eq_zero_of_last` is the case of the last block.

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, which
`experiments/capri_milli_v3` shares, for the law of the start.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory
open Transformer.Capri (Channel Inner Layer)
open Transformer.CapriMilli.V3
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw isProbabilityMeasure_initialLaw)

namespace Transformer.CapriMilli.Wide

/-- **Drawing some coordinates of a product law again leaves the law as it is.** `mix` takes the
coordinates in the range of `entry` from its second argument and the others from its first. -/
theorem product_map_mix {coordinate place : Type*} [Fintype coordinate] [Fintype place]
    (laws : coordinate → Measure ℝ) [∀ index, IsProbabilityMeasure (laws index)]
    {entry : place → coordinate} (different : Function.Injective entry)
    {mix : (coordinate → ℝ) × (place → ℝ) → coordinate → ℝ}
    (fresh : ∀ pair index, mix pair (entry index) = pair.2 index)
    (kept : ∀ pair, ∀ index ∉ Set.range entry, mix pair index = pair.1 index) :
    ((Measure.pi laws).prod (Measure.pi fun index => laws (entry index))).map mix =
      Measure.pi laws := by
  classical
  have measurable : Measurable mix := by
    refine measurable_pi_iff.2 fun index => ?_
    by_cases inside : index ∈ Set.range entry
    · obtain ⟨place, rfl⟩ := inside
      simp only [fresh]
      fun_prop
    · simp only [kept _ index inside]
      fun_prop
  refine (Measure.pi_eq fun sets sets_measurable => ?_).symm
  rw [Measure.map_apply measurable (.univ_pi sets_measurable)]
  have box : mix ⁻¹' Set.univ.pi sets =
      (Set.univ.pi fun index => if index ∈ Set.range entry then Set.univ else sets index) ×ˢ
        Set.univ.pi fun index => sets (entry index) := by
    ext pair
    simp only [Set.mem_preimage, Set.mem_univ_pi, Set.mem_prod]
    constructor
    · refine fun inside => ⟨fun index => ?_, fun index => fresh pair index ▸ inside (entry index)⟩
      split_ifs with drawn
      · trivial
      · exact kept pair index drawn ▸ inside index
    · rintro ⟨first, second⟩ index
      by_cases drawn : index ∈ Set.range entry
      · obtain ⟨place, rfl⟩ := drawn
        rw [fresh]
        exact second place
      · have := first index
        rw [ite_eq_right drawn] at this
        rwa [kept pair index drawn]
  rw [box, Measure.prod_prod, Measure.pi_pi, Measure.pi_pi,
    ← Finset.prod_image (f := fun index => laws index (sets index)) (g := entry)
      (s := Finset.univ) fun _ _ _ _ same => different same,
    ← Finset.prod_mul_prod_compl (Finset.univ.image entry) fun index => laws index (sets index),
    mul_comm]
  congr 1
  rw [← Finset.prod_mul_prod_compl (Finset.univ.image entry)]
  have drawn : ∏ index ∈ Finset.univ.image entry,
      laws index (if index ∈ Set.range entry then Set.univ else sets index) = 1 :=
    Finset.prod_eq_one fun index member => by
      rw [ite_eq_left (by simpa using member), measure_univ]
  rw [drawn, one_mul]
  exact Finset.prod_congr rfl fun index member => by
    rw [ite_eq_right (by simpa using member)]

variable {shape : Shape}

/-- **The start with a second draw of the matrix `Down` of a block has the law of the start.** -/
theorem initialLaw_map_withDown (variance : Coordinate shape → NNReal)
    (fixed : Coordinate shape → ℝ) (block : Layer shape.toShape) :
    ((initialLaw decays variance fixed).prod (Measure.pi fun entry =>
      gaussianReal 0 (variance (downPlace block entry)))).map
        (fun pair => withDown pair.1 block (WithLp.toLp 2 pair.2)) =
      initialLaw decays variance fixed := by
  have each (coordinate : Coordinate shape) : IsProbabilityMeasure (if decays coordinate then
      gaussianReal 0 (variance coordinate) else Measure.dirac (fixed coordinate)) := by
    split_ifs <;> infer_instance
  refine product_map_mix (fun coordinate => if decays coordinate then
    gaussianReal 0 (variance coordinate) else Measure.dirac (fixed coordinate))
    (downPlace_injective block) (fun pair entry => ite_eq_left rfl)
      fun pair coordinate outside => ?_
  have := embedPart_of_notMem (WithLp.toLp 2 pair.1) (WithLp.toLp 2 pair.2) outside
  rwa [embedPart_downPlace] at this

/-- **A set of starts is null if almost no matrix `Down` of a block leads into it**, whatever the
other weights are. -/
theorem initialLaw_eq_zero_of_down {variance : Coordinate shape → NNReal}
    {block : Layer shape.toShape} (variance_pos : ∀ entry, 0 < variance (downPlace block entry))
    (fixed : Coordinate shape → ℝ) {bad : Set (Weights shape)} (measurable : MeasurableSet bad)
    (seldom : ∀ weights, ∀ᵐ down : EuclideanSpace ℝ (Inner shape.toShape × Channel shape.toShape),
      withDown weights block down ∉ bad) :
    initialLaw decays variance fixed bad = 0 := by
  have probability := isProbabilityMeasure_initialLaw decays variance fixed
  have joined : Measurable fun pair : Weights shape × (Inner shape.toShape × Channel shape.toShape →
      ℝ) => withDown pair.1 block (WithLp.toLp 2 pair.2) := by
    refine measurable_pi_iff.2 fun coordinate => ?_
    cases coordinate with
    | down other input output =>
      change Measurable fun pair : Weights shape × (Inner shape.toShape × Channel shape.toShape →
        ℝ) => if other = block then pair.2 (input, output) else pair.1 (.down other input output)
      split_ifs <;> fun_prop
    | _ => exact (measurable_pi_apply _).comp measurable_fst
  rw [← initialLaw_map_withDown variance fixed block, Measure.map_apply joined measurable,
    Measure.measure_prod_null (joined measurable)]
  refine .of_forall fun weights => ?_
  have moved := (gaussianStart_absolutelyContinuous (fun _ => 0) variance_pos).ae_le
    (seldom weights)
  have back := ae_of_ae_map (PiLp.continuous_toLp 2 _).measurable.aemeasurable moved
  rw [ae_iff] at back
  simp only [not_not] at back
  exact back

/-- **A set of starts is null if almost no last matrix leads into it**, whatever the other weights
are. -/
theorem initialLaw_eq_zero_of_last {variance : Coordinate shape → NNReal}
    (variance_pos : ∀ entry, 0 < variance (lastEntry shape entry)) (fixed : Coordinate shape → ℝ)
    {bad : Set (Weights shape)} (measurable : MeasurableSet bad)
    (seldom : ∀ weights, ∀ᵐ down : EuclideanSpace ℝ (Inner shape.toShape × Channel shape.toShape),
      withLast weights down ∉ bad) :
    initialLaw decays variance fixed bad = 0 := by
  refine initialLaw_eq_zero_of_down (block := lastBlock shape) variance_pos fixed measurable
    fun weights => (seldom weights).mono fun down outside => ?_
  have same : withDown weights (lastBlock shape) down = withLast weights down := by
    funext coordinate
    cases coordinate <;> rfl
  rwa [same]

/-! The witnesses: two numbers of which the second is drawn again, and the trained shape. -/

example := product_map_mix (fun _ : Fin 2 => gaussianReal 0 1) (entry := fun _ : Unit => 1)
  (fun _ _ _ => rfl) (mix := fun pair index => if index = 1 then pair.2 () else pair.1 index)
  (fun _ _ => rfl) fun _ _ outside => ite_eq_right fun last => outside ⟨(), last.symm⟩

example := initialLaw_eq_zero_of_down (shape := trainedShape) (block := 2) (variance := 1)
  (fun _ => one_pos) 0 MeasurableSet.empty fun _ => .of_forall fun _ => id

example := initialLaw_eq_zero_of_last (shape := trainedShape) (variance := 1) (fun _ => one_pos) 0
  MeasurableSet.empty fun _ => .of_forall fun _ => id

end Transformer.CapriMilli.Wide
