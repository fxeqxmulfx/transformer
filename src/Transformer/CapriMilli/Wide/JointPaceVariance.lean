module

public import Transformer.CapriMilli.Wide.JointPacePrepared

/-!
# A much wider Capri-Milli, all weights trained together: small matrices and a gap at the start

Two parts of `Prepared` under the law of the start, for `JointPaceStart.lean`.

* The squares of one matrix add up to `bound` or more with a probability of at most the sum of the
  variances of the matrix divided by `bound` (`initialLaw_matrix_le`).
* With one block and at least one unit for each question, the features of the last block have some
  gap except with a probability below any given one (`exists_gap`). This comes from T9a
  (`target_features`): the features are independent for almost every start. The gap is not computed.

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, which
`experiments/capri_milli_v3` shares, for the law of the start. The variances are free here.
-/

@[expose] public section

open Filter MeasureTheory Topology
open Transformer.Capri (Channel Inner Layer Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw isProbabilityMeasure_initialLaw
  undecayedStart)

namespace Transformer.CapriMilli.Wide

/-- If growing sets cover all but a small part, one of them does. -/
theorem exists_measure_compl_lt {space : Type*} [MeasurableSpace space] {law : Measure space}
    [IsFiniteMeasure law] {sets : ℕ → Set space} (grows : Monotone sets)
    (measurable : ∀ index, MeasurableSet (sets index)) {chance : ENNReal}
    (small : law (⋃ index, sets index)ᶜ < chance) : ∃ index, law (sets index)ᶜ < chance := by
  rw [Set.compl_iUnion] at small
  exact ((tendsto_measure_iInter_atTop (fun index => (measurable index).compl.nullMeasurableSet)
    (fun _ _ le => Set.compl_subset_compl.2 (grows le)) ⟨0, measure_ne_top _ _⟩).eventually_lt_const
      small).exists

/-- What fails with a probability below `1` holds somewhere. -/
theorem exists_of_measure_compl_lt_one {space : Type*} [MeasurableSpace space]
    {law : Measure space} [IsProbabilityMeasure law] {good : space → Prop}
    (few : law {point | good point}ᶜ < 1) : ∃ point, good point := by
  by_contra none
  have all : {point | good point}ᶜ = Set.univ :=
    Set.eq_univ_of_forall fun point holds => none ⟨point, holds⟩
  rw [all, measure_univ] at few
  exact few.false

variable {shape : Shape}

/-- The sum of the variances of the matrix of the values of a block. -/
def valueVariance (variance : Coordinate shape → NNReal) (block : Layer shape.toShape) : ℝ :=
  ∑ output, ∑ input, (variance (.projection block 2 input output) : ℝ)

/-- The sum of the variances of the matrix `Out` of a block. -/
def outVariance (variance : Coordinate shape → NNReal) (block : Layer shape.toShape) : ℝ :=
  ∑ output, ∑ input, (variance (.out block input output) : ℝ)

/-- The squares of a matrix of decayed weights at the start seldom add up to much. -/
theorem initialLaw_matrix_le {output input : Type*} [Fintype output] [Fintype input]
    (variance : Coordinate shape → NNReal) (fixed : Coordinate shape → ℝ)
    {entry : output → input → Coordinate shape}
    (different : Function.Injective fun pair : output × input => entry pair.1 pair.2)
    (inside : ∀ row column, decays (entry row column)) {bound : ℝ} (bound_pos : 0 < bound) :
    initialLaw decays variance fixed
        {start | bound ≤ ∑ row, ∑ column, start (entry row column) ^ 2} ≤
      ENNReal.ofReal ((∑ row, ∑ column, (variance (entry row column) : ℝ)) / bound) := by
  classical
  have total (value : Coordinate shape → ℝ) :
      ∑ place ∈ Finset.univ.image fun pair : output × input => entry pair.1 pair.2, value place =
        ∑ row, ∑ column, value (entry row column) := by
    rw [Finset.sum_image fun _ _ _ _ same => different same, Fintype.sum_prod_type]
  have bounded := initialLaw_sum_sq_le (decayed := decays) variance fixed
    (places := Finset.univ.image fun pair : output × input => entry pair.1 pair.2)
    (fun place member => by
      obtain ⟨pair, -, rfl⟩ := Finset.mem_image.1 member
      exact inside _ _) bound_pos
  rw [total fun place => (variance place : ℝ)] at bounded
  refine (measure_mono fun start large => ?_).trans bounded
  exact (Set.mem_ofPred.1 large).trans_eq (total fun place => start place ^ 2).symm

/-- **For some gap most starts have features with this gap.** -/
theorem exists_gap (one_block : shape.layers = 1)
    (units : Fintype.card Question ≤ shape.projectedWidth) {activationBound : ℝ}
    (bound_pos : 0 < activationBound) {variance : Coordinate (divisionShape shape) → NNReal}
    (variance_pos : ∀ coordinate, decays coordinate → 0 < variance coordinate) {chance : ENNReal}
    (chance_pos : 0 < chance) : ∃ gap > 0,
      initialLaw decays variance (undecayedStart (divisionShape shape))
        {weights | HasGap gap (lastFeatures activationBound weights)}ᶜ < chance := by
  have := isProbabilityMeasure_initialLaw decays variance (undecayedStart (divisionShape shape))
  have : Nonempty Question := ⟨((0, 1), 0)⟩
  have grows : Monotone fun index : ℕ => {weights : Weights (divisionShape shape) |
      HasGap (1 / ((index : ℝ) + 1)) (lastFeatures activationBound weights)} :=
    fun first second le weights has item coefficients unit_coefficient =>
      (one_div_le_one_div_of_le (by positivity) (by gcongr)).trans
        (has item coefficients unit_coefficient)
  obtain ⟨index, small⟩ := exists_measure_compl_lt
    (law := initialLaw decays variance (undecayedStart (divisionShape shape))) grows
    (fun index => (isClosed_hasGap one_block activationBound _).measurableSet)
    (chance := chance) (by
      refine (measure_mono_null (fun weights outside => ?_)
        (ae_iff.1 (target_features units bound_pos variance_pos))).trans_lt chance_pos
      intro independent
      refine outside ?_
      have features : LinearIndependent ℝ (lastFeatures activationBound weights) := by
        have own := independent (lastBlock (divisionShape shape))
        unfold lastFeatures
        rw [lastStream_of_one_block one_block]
        exact own
      obtain ⟨gap, gap_pos, has⟩ := linearIndependent_iff_exists_hasGap.1 features
      obtain ⟨index, index_lt⟩ := exists_nat_one_div_lt gap_pos
      exact Set.mem_iUnion.2 ⟨index, fun item coefficients unit_coefficient =>
        index_lt.le.trans (has item coefficients unit_coefficient)⟩)
  exact ⟨_, Nat.one_div_pos_of_nat, small⟩

/-! The witnesses: two weights, and the recorded shape with one block and one unit for each
question. -/

example := exists_measure_compl_lt (law := (Measure.dirac 0 : Measure ℝ))
  (sets := fun _ => Set.univ) (fun _ _ _ => le_rfl) (fun _ => MeasurableSet.univ) (chance := 1)
  (by simp)

example := exists_of_measure_compl_lt_one (law := (Measure.dirac 0 : Measure ℝ))
  (good := fun number => number = 0) (by simp)

example := initialLaw_matrix_le (shape := oneBlockShape) 1 0
  (entry := fun (_ : Fin 1) (_ : Fin 1) => .out 0 (0, 0, 0) (0, 0, 0))
  (fun _ _ _ => Subsingleton.elim _ _) (fun _ _ => rfl) one_pos

/-- The recorded shape with one block and one unit for each question. -/
abbrev wideBlockShape : Shape := ⟨⟨97, 4, 16, 1, 3, some 903264⟩, 1⟩

example := exists_gap (shape := wideBlockShape) rfl
  Grokking.FlatSpectrum.DivisionSum.card_question.le (activationBound := 6) (by norm_num)
  (variance := 1) (fun _ _ => one_pos) (chance := 1 / 100) (by simp)

end Transformer.CapriMilli.Wide
