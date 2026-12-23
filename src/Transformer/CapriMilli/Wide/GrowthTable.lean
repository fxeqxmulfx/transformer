module

public import Transformer.CapriMilli.V3.Cap
public import Transformer.Grokking.Protocol.AdamConvergence.RegionDefs
public import Transformer.Modes.Section2_GaussianCriticalImages
public import Mathlib.Probability.ProductMeasure

/-!
# A much wider Capri-Milli: the law of the table, and its independent rows

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, which v3 shares: every number of
the table is an independent centered Gaussian. `initialLaw` is the law of all numbers of the
network. Reading off the table gives the product law `tableLaw` (`initialLaw_map_table`), which does
not depend on the number of blocks or on any other part of the network.

If there are at most as many tokens as channels, the rows of the table are linearly independent for
almost every table (`ae_linearIndependent_tableLaw`). The variances only have to be positive, and
they may differ between entries.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory
open Transformer.Capri (Channel Token)
open Transformer.CapriMilli.V3 (Coordinate Shape decays)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw)

namespace Transformer.CapriMilli.Wide

section Rows

variable {channel : Type*} [Fintype channel]

/-- A product of real laws without a singular part does not charge a proper subspace. -/
theorem product_submodule_eq_zero (laws : channel → Measure ℝ) [∀ index, SigmaFinite (laws index)]
    (continuous : ∀ index, laws index ≪ volume) {subspace : Submodule ℝ (channel → ℝ)}
    (proper : subspace ≠ ⊤) : Measure.pi laws subspace = 0 := by
  have order := (Fintype.equivFin channel).symm
  have moved := (Modes.absolutelyContinuous_pi_real _ (fun index => laws (order index))
    (fun _ => volume) fun index => continuous (order index)).map
      (MeasurableEquiv.piCongrLeft (fun _ => ℝ) order).measurable
  rw [(measurePreserving_piCongrLeft laws order).map_eq,
    (measurePreserving_piCongrLeft (fun _ : channel => (volume : Measure ℝ)) order).map_eq] at moved
  exact moved (Measure.addHaar_submodule volume subspace proper)

/-- **At most as many independent rows as channels are linearly independent almost surely**, if no
law of a row charges a proper subspace. The rows may have different laws.

By induction on the number of rows, after `Perspective.ae_linearIndependent_pi`, which is the case
of equal laws on the sphere: once the other rows are independent, the last one makes the family
dependent only inside their span, a subspace of a smaller dimension. -/
theorem ae_linearIndependent_rows (count : ℕ) :
    ∀ (laws : Fin count → Measure (channel → ℝ)) [∀ row, IsProbabilityMeasure (laws row)],
      (∀ row, ∀ subspace : Submodule ℝ (channel → ℝ), subspace ≠ ⊤ → laws row subspace = 0) →
      count ≤ Fintype.card channel → ∀ᵐ rows ∂Measure.pi laws, LinearIndependent ℝ rows := by
  induction count with
  | zero => exact fun _ _ _ _ => Filter.Eventually.of_forall fun _ => linearIndependent_empty_type
  | succ count hypothesis =>
    intro laws _ uncharged room
    set split := MeasurableEquiv.piFinSuccAbove (fun _ : Fin (count + 1) => channel → ℝ)
      (Fin.last count)
    have preserves := (measurePreserving_piFinSuccAbove laws (Fin.last count)).symm split
    have measurable : MeasurableSet
        {rows : Fin (count + 1) → channel → ℝ | ¬LinearIndependent ℝ rows} :=
      isOpen_setOfPred_linearIndependent.measurableSet.compl
    rw [ae_iff, ← preserves.measure_preimage measurable.nullMeasurableSet,
      Measure.prod_apply_symm (split.symm.measurable measurable)]
    refine (lintegral_congr_ae ?_).trans lintegral_zero
    filter_upwards [hypothesis (fun row => laws ((Fin.last count).succAbove row))
      (fun row => uncharged _) (by omega)] with others independent
    have proper : Submodule.span ℝ (Set.range others) ≠ ⊤ := by
      intro whole
      have dimension := finrank_span_eq_card independent
      rw [whole, finrank_top, Module.finrank_fintype_fun_eq_card, Fintype.card_fin] at dimension
      omega
    refine measure_mono_null (fun last dependent => ?_) (uncharged (Fin.last count) _ proper)
    by_contra outside
    refine dependent ?_
    have joined : split.symm (last, others) = Fin.snoc others last := by
      funext row
      rw [MeasurableEquiv.piFinSuccAbove_symm_apply, Fin.insertNthEquiv_apply, Fin.insertNth_last']
    rw [joined, linearIndependent_finSnoc]
    exact ⟨independent, outside⟩

/-- The entries that are read into a table with different coordinates of a product law have the
product law of the table. -/
theorem product_map_entries {coordinate token : Type*} [Fintype coordinate] [Fintype token]
    (laws : coordinate → Measure ℝ) [∀ place, IsProbabilityMeasure (laws place)]
    {entry : token × channel → coordinate} (different : Function.Injective entry) :
    (Measure.pi laws).map (fun weights row index => weights (entry (row, index))) =
      Measure.pi fun row => Measure.pi fun index => laws (entry (row, index)) := by
  have independent := (iIndepFun_pi (μ := laws) (X := fun _ => id)
    fun _ => aemeasurable_id).precomp different
  have flat : (Measure.pi laws).map (fun weights place => weights (entry place)) =
      Measure.pi fun place => laws (entry place) :=
    ((iIndepFun_iff_map_fun_eq_pi_map
      fun place => (measurable_pi_apply (entry place)).aemeasurable).1 independent).trans
        (congrArg Measure.pi (funext fun place =>
          (measurePreserving_eval laws (entry place)).map_eq))
  have curried := Measure.infinitePi_map_curry fun row index => laws (entry (row, index))
  simp only [Measure.infinitePi_eq_pi] at curried
  rw [← curried, ← flat, Measure.map_map (MeasurableEquiv.curry token channel ℝ).measurable
    (by fun_prop)]
  rfl

end Rows

variable {shape : Shape}

/-- The law of the table at the start: independent centered Gaussians. It does not name the number
of blocks. -/
noncomputable def tableLaw {token channel : Type*} [Fintype token] [Fintype channel]
    (variance : token → channel → NNReal) : Measure (token → channel → ℝ) :=
  Measure.pi fun row => Measure.pi fun index => gaussianReal 0 (variance row index)

theorem measurable_table : Measurable fun (weights : Coordinate shape → ℝ)
    (token : Token shape.toShape) (channel : Channel shape.toShape) =>
      weights (.table token channel) :=
  measurable_pi_iff.2 fun _ => measurable_pi_iff.2 fun _ => measurable_pi_apply _

/-- **The table of the start has the law `tableLaw`**, whatever the rest of the network is. -/
theorem initialLaw_map_table (variance : Coordinate shape → NNReal) (fixed : Coordinate shape → ℝ) :
    (initialLaw decays variance fixed).map (fun weights token channel =>
      weights (.table token channel)) =
      tableLaw fun (token : Token shape.toShape) (channel : Channel shape.toShape) =>
        variance (.table token channel) := by
  have each (coordinate : Coordinate shape) : IsProbabilityMeasure (if decays coordinate then
      gaussianReal 0 (variance coordinate) else Measure.dirac (fixed coordinate)) := by
    split_ifs <;> infer_instance
  exact product_map_entries (fun coordinate : Coordinate shape => if decays coordinate then
    gaussianReal 0 (variance coordinate) else Measure.dirac (fixed coordinate))
      (entry := fun place => .table place.1 place.2) fun first second same => by
        injection same with tokens channels
        exact Prod.ext tokens channels

/-- **For almost every start the rows of the table are linearly independent**, if there are at most
as many tokens as channels. -/
theorem ae_linearIndependent_tableLaw {vocabulary : ℕ} {channel : Type*} [Fintype channel]
    {variance : Fin vocabulary → channel → NNReal}
    (variance_pos : ∀ token index, 0 < variance token index)
    (room : vocabulary ≤ Fintype.card channel) :
    ∀ᵐ rows ∂tableLaw variance, LinearIndependent ℝ rows :=
  ae_linearIndependent_rows vocabulary _ (fun row _ proper => product_submodule_eq_zero _
    (fun index => gaussianReal_absolutelyContinuous 0 (variance_pos row index).ne') proper) room

instance {token channel : Type*} [Fintype token] [Fintype channel]
    (variance : token → channel → NNReal) : IsProbabilityMeasure (tableLaw variance) := by
  unfold tableLaw
  infer_instance

/-! The witnesses: two standard Gaussian rows of two channels. -/

example := product_submodule_eq_zero (fun _ : Fin 2 => gaussianReal 0 1)
  (fun _ => gaussianReal_absolutelyContinuous 0 one_ne_zero) (subspace := ⊥) bot_ne_top

example := ae_linearIndependent_rows (channel := Fin 2) 2
  (fun _ => Measure.pi fun _ => gaussianReal 0 1) (fun _ _ proper => product_submodule_eq_zero _
    (fun _ => gaussianReal_absolutelyContinuous 0 one_ne_zero) proper) le_rfl

example := product_map_entries (channel := Fin 2) (fun _ : Fin 2 × Fin 2 => gaussianReal 0 1)
  Function.injective_id

example := ae_linearIndependent_tableLaw (vocabulary := 2) (channel := Fin 2)
  (variance := fun _ _ => 1) (fun _ _ => one_pos) le_rfl

end Transformer.CapriMilli.Wide
