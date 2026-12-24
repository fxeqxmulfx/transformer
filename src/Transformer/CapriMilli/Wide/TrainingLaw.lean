module

public import Transformer.CapriMilli.Wide.Training
public import Transformer.CapriMilli.Wide.FeaturesLater

/-!
# A much wider Capri-Milli: the law of the program's start

Source: `initial` of `experiments/capri_milli_v2/capri_milli_v2.cu`, which
`experiments/capri_milli_v3` shares. It draws independent centered Gaussians for the table and the
matrices. The variance is `1 / width` for the table and one over the number of inputs for a matrix:
`1 / width` for the queries, keys and values, `Out` and `Up`, and one over the number of units for
`Down` (`programVariance`).
The training of target T9 draws `Down` of a block anew at its stage. `programDownLaw` is the same
law for this draw. It has no singular part (`programDownLaw_absolutelyContinuous`), so what holds
for almost every `Down` in the sense of Lebesgue measure holds with probability one for it.

`exists_measurable_starts` turns a bound of the probability of failure into a measurable set of
starts of a given probability.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory
open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- The variances of `initial`: `1 / width` for the table and one over the number of inputs for a
matrix. The offsets and the gains are not random, and their variance is not used. -/
noncomputable def programVariance (shape : Shape) : Coordinate shape → NNReal
  | .down _ _ _ => 1 / shape.projectedWidth
  | _ => 1 / shape.width

/-- The law of `Down` of one block in `initial`: independent centered Gaussians of the variance
one over the number of units. -/
noncomputable def programDownLaw (shape : Shape) : Measure (DownMatrix shape) :=
  (Measure.pi fun _ => gaussianReal 0 (1 / shape.projectedWidth)).map (WithLp.toLp 2)

theorem programVariance_pos (units : 0 < shape.projectedWidth) (coordinate : Coordinate shape) :
    0 < programVariance shape coordinate := by
  have width_pos : 0 < shape.width :=
    Nat.mul_pos shape.heads.pos (Nat.mul_pos two_pos shape.bands.pos)
  cases coordinate <;> simp only [programVariance] <;> positivity

theorem programDownLaw_absolutelyContinuous (units : 0 < shape.projectedWidth) :
    programDownLaw shape ≪ volume :=
  gaussianStart_absolutelyContinuous _ fun _ => by positivity

/-- It is a law of probability, so not zero. -/
theorem programDownLaw_ne_zero (shape : Shape) : programDownLaw shape ≠ 0 := by
  have : IsProbabilityMeasure (programDownLaw shape) :=
    (Measure.isProbabilityMeasure_map_iff
      (MeasurableEquiv.toLp 2 _).measurable.aemeasurable).2 inferInstance
  exact IsProbabilityMeasure.ne_zero _

/-- A property that fails with at most the probability `1 - probability` holds on a measurable set
of probability at least `probability`. The set where it holds need not be measurable. -/
theorem exists_measurable_starts {start : Type*} [MeasurableSpace start] {law : Measure start}
    [IsProbabilityMeasure law] {property : start → Prop} {probability : ENNReal}
    (at_most : probability ≤ 1) (fails : law {point | ¬ property point} ≤ 1 - probability) :
    ∃ starts, MeasurableSet starts ∧ probability ≤ law starts ∧
      ∀ point ∈ starts, property point := by
  refine ⟨(toMeasurable law {point | ¬ property point})ᶜ, (measurableSet_toMeasurable _ _).compl,
    ?_, fun point outside => ?_⟩
  · rw [prob_compl_eq_one_sub (measurableSet_toMeasurable _ _), measure_toMeasurable]
    exact (ENNReal.sub_sub_cancel ENNReal.one_ne_top at_most).ge.trans (tsub_le_tsub_left fails 1)
  · by_contra wrong
    exact outside (subset_toMeasurable _ _ wrong)

/-! The witnesses: the recorded shape and the law of its start, and a sure event. -/

example := programVariance_pos (shape := trainedShape) (show 0 < 128 by norm_num) (.table 0 0)

example := programDownLaw_absolutelyContinuous (shape := trainedShape) (show 0 < 128 by norm_num)

example := exists_measurable_starts (law := gaussianReal 0 1) (property := fun _ => True)
  (probability := 1) le_rfl (by simp)

end Transformer.CapriMilli.Wide
