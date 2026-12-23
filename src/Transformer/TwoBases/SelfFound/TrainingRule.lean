module

public import Transformer.TwoBases.SelfFound.TrainingContinuity
public import Transformer.TwoBases.SelfFound.TrainingStarts

/-!
# From a theorem on one unit to a whole layer, for any rule

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of `TrainingDefs`. `TrainingLayer` treats the rule `alternation`. Here the rule is any
measurable one, and a theorem on one unit is a hypothesis.

* `ae_layer_of_one_unit`: suppose that on every table of the form that the residual has, almost
  every start of one unit ends with a single wave. Then almost every choice of the starts of all
  units together ends with a layer that has found the characters and reproduces the labels.
`TrainingRates` does the same when the rate of the rule depends on the start, as it does for
gradient descent.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix MeasureTheory Filter Topology
open scoped ComplexConjugate ComplexOrder

section Line

variable {A : Type*} [Fintype A]

/-- Being a nonzero multiple of a given function, as an equation and an inequality. -/
lemma exists_smul_iff {line function : A → ℂ} (line_ne : line ≠ 0) :
    (∃ scale : ℂ, scale ≠ 0 ∧ function = scale • line) ↔
      function ≠ 0 ∧ (star line ⬝ᵥ line) • function = (star line ⬝ᵥ function) • line := by
  have size_ne := star_dotProduct_self_ne_zero line_ne
  constructor
  · rintro ⟨scale, scale_ne, rfl⟩
    exact ⟨smul_ne_zero scale_ne line_ne, by
      rw [dotProduct_smul, smul_smul, smul_eq_mul, mul_comm]⟩
  · rintro ⟨function_ne, h⟩
    have value : function = ((star line ⬝ᵥ line)⁻¹ * (star line ⬝ᵥ function)) • line := by
      rw [mul_smul, ← h, smul_smul, inv_mul_cancel₀ size_ne, one_smul]
    refine ⟨_, fun zero => function_ne ?_, value⟩
    rw [value, zero, zero_smul]

end Line

variable {A B D I : Type*} [Fintype A] [DecidableEq A] [Fintype B] [Fintype D] [Fintype I]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features : D → A → ℂ}
  {mass featureMass : ℝ} {N : ℕ}

omit [DecidableEq A] [Fintype I] in
/-- A single wave as equations and inequalities. -/
lemma singleWave_iff (waves : IsOrthogonal wave mass) (i : I) (unit : ProductUnit A B A) :
    SingleWave wave part i unit ↔ part i *ᵥ unit.1 = unit.1 ∧ unit.1 ≠ 0 ∧
      (unit.2.1 ≠ 0 ∧ (star (wave i) ⬝ᵥ wave i) • unit.2.1 =
        (star (wave i) ⬝ᵥ unit.2.1) • wave i) ∧
      (unit.2.2 ≠ 0 ∧ (star (star unit.1) ⬝ᵥ star unit.1) • unit.2.2 =
        (star (star unit.1) ⬝ᵥ unit.2.2) • star unit.1) := by
  have wave_ne : wave i ≠ 0 := fun h => by
    have := waves.inner i i
    simp only [h, ite_true] at this
    exact waves.mass_pos.ne' (by simpa using this.symm)
  constructor
  · intro single
    exact ⟨single.within, single.nonzero, (exists_smul_iff wave_ne).mp single.right,
      (exists_smul_iff (star_ne_zero.mpr single.nonzero)).mp single.out⟩
  · rintro ⟨within, nonzero, right, out⟩
    exact ⟨within, nonzero, (exists_smul_iff wave_ne).mpr right,
      (exists_smul_iff (star_ne_zero.mpr nonzero)).mpr out⟩

omit [DecidableEq A] in
/-- Having a single wave of the parts of a table is a measurable condition on the table and the
unit. -/
lemma measurableSet_singleWave (waves : IsOrthogonal wave mass) (scale : ℂ) :
    MeasurableSet {input : (A → B → A → ℂ) × ProductUnit A B A |
      ∃ i, SingleWave wave (fun j => scale • partOf wave input.1 j) i input.2} := by
  have borel : OpensMeasurableSpace (A → B → A → ℂ) := inferInstance
  have countable : SecondCountableTopology (A → B → A → ℂ) := inferInstance
  have borelPair : OpensMeasurableSpace ((A → B → A → ℂ) × ProductUnit A B A) :=
    Prod.opensMeasurableSpace
  simp only [singleWave_iff waves, Set.ofPred_exists]
  refine MeasurableSet.iUnion fun i => ?_
  have first : Continuous fun input : (A → B → A → ℂ) × ProductUnit A B A => input.2.1 := by
    fun_prop
  have second : Continuous fun input : (A → B → A → ℂ) × ProductUnit A B A => input.2.2.1 := by
    fun_prop
  have third : Continuous fun input : (A → B → A → ℂ) × ProductUnit A B A => input.2.2.2 := by
    fun_prop
  have within : Continuous fun input : (A → B → A → ℂ) × ProductUnit A B A =>
      (scale • partOf wave input.1 i) *ᵥ input.2.1 := by
    unfold partOf mulVec dotProduct
    simp only [Matrix.smul_apply, of_apply]
    fun_prop
  have right : Continuous fun input : (A → B → A → ℂ) × ProductUnit A B A =>
      (star (wave i) ⬝ᵥ input.2.2.1) • wave i := by
    unfold dotProduct
    fun_prop
  have out : Continuous fun input : (A → B → A → ℂ) × ProductUnit A B A =>
      (star (star input.2.1) ⬝ᵥ star input.2.1) • input.2.2.2 := by
    unfold dotProduct
    fun_prop
  have out' : Continuous fun input : (A → B → A → ℂ) × ProductUnit A B A =>
      (star (star input.2.1) ⬝ᵥ input.2.2.2) • star input.2.1 := by
    unfold dotProduct
    fun_prop
  exact (isClosed_eq within first).measurableSet.inter
    ((isOpen_ne_fun first continuous_const).measurableSet.inter
      (((isOpen_ne_fun second continuous_const).measurableSet.inter
        (isClosed_eq (second.const_smul (star (wave i) ⬝ᵥ wave i)) right).measurableSet).inter
      ((isOpen_ne_fun third continuous_const).measurableSet.inter
        (isClosed_eq out out').measurableSet)))

/-- The rule ends with a single wave of the parts of the table. -/
def EndsWithWave (wave : I → B → ℂ) (scale : ℂ) (rule : Rule A B A) (table : A → B → A → ℂ)
    (start : ProductUnit A B A) : Prop :=
  ∃ i unit, SingleWave wave (fun j => scale • partOf wave table j) i unit ∧
    Tendsto (rule table start) atTop (𝓝 unit)

omit [DecidableEq A] in
lemma measurableSet_endsWithWave (waves : IsOrthogonal wave mass) (scale : ℂ) {rule : Rule A B A}
    (measurable : ∀ round, Measurable fun input : (A → B → A → ℂ) × ProductUnit A B A =>
      rule input.1 input.2 round) :
    MeasurableSet {input : (A → B → A → ℂ) × ProductUnit A B A |
      EndsWithWave wave scale rule input.1 input.2} := by
  have strong (round : ℕ) : StronglyMeasurable fun input : (A → B → A → ℂ) × ProductUnit A B A =>
    rule input.1 input.2 round := (measurable round).stronglyMeasurable
  have limit : Measurable fun input : (A → B → A → ℂ) × ProductUnit A B A =>
      limUnder atTop (rule input.1 input.2) := (StronglyMeasurable.limUnder strong).measurable
  have both := (StronglyMeasurable.measurableSet_exists_tendsto (l := atTop) strong).inter
    ((measurable_fst.prodMk limit) (measurableSet_singleWave waves scale))
  convert both using 1
  ext input
  constructor
  · rintro ⟨i, unit, single, tends⟩
    exact ⟨⟨unit, tends⟩, i, by simpa only [tends.limUnder_eq] using single⟩
  · rintro ⟨⟨unit, tends⟩, i, single⟩
    exact ⟨i, unit, by simpa only [tends.limUnder_eq] using single, tends⟩

/-- The parts of the table that a layer sees, scaled back. -/
lemma normalized_partOf (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass)
    (part : I → Matrix A A ℂ) : (fun j => ((featureMass * mass : ℝ) : ℂ)⁻¹ •
      partOf wave (seen features (formData features wave part)) j) = part := by
  have total_ne : ((featureMass * mass : ℝ) : ℂ) ≠ 0 :=
    Complex.ofReal_ne_zero.mpr (mul_pos orthogonal.mass_pos waves.mass_pos).ne'
  funext j
  rw [seen_formData orthogonal, partOf_form waves, smul_smul, inv_mul_cancel₀ total_ne, one_smul]

/-- **From one unit to a layer.** Let a measurable rule for one unit end with a single wave from
almost every start, on every table of the form that the residual has. Then for almost every choice
of the starts of all units, every unit of the layer has a single character, every character is
found by as many units as its part has dimensions, and the layer reproduces the labels. -/
theorem ae_layer_of_one_unit (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) (parts : IsParts part)
    (dimensions : ∑ i, (part i).trace = N) {rule : Rule A B A}
    (measurable : ∀ round, Measurable fun input : (A → B → A → ℂ) × ProductUnit A B A =>
      rule input.1 input.2 round)
    (oneUnit : ∀ part, IsParts part → part ≠ 0 → ∀ᵐ start : ProductUnit A B A, ∃ i unit,
      SingleWave wave part i unit ∧
        Tendsto (rule (seen features (formData features wave part)) start) atTop (𝓝 unit)) :
    ∀ᵐ start : Fin N → ProductUnit A B A,
      let layer := trained features (formData features wave part) (findLimit rule start)
      ∃ character : Fin N → I,
        (∀ j, SingleWave wave part (character j) (layer j)) ∧
        (∀ i, (#{j | character j = i} : ℂ) = (part i).trace) ∧
        ∑ j, contribution features (layer j) = formData features wave part := by
  have same := normalized_partOf waves orthogonal (I := I) (A := A)
  have settle (part : I → Matrix A A ℂ) (_ : IsParts part) (start : ProductUnit A B A)
      (h : (seen features (formData features wave part), start) ∈
        {input : (A → B → A → ℂ) × ProductUnit A B A |
          EndsWithWave wave ((featureMass * mass : ℝ) : ℂ)⁻¹ rule input.1 input.2}) :
      ∃ i unit, SingleWave wave part i unit ∧
        Tendsto (rule (seen features (formData features wave part)) start) atTop (𝓝 unit) := by
    have h' := h.out
    simpa only [EndsWithWave, same] using h'
  filter_upwards [ae_all_ready waves orthogonal parts dimensions measurable
    (measurableSet_endsWithWave waves ((featureMass * mass : ℝ) : ℂ)⁻¹ measurable)
    (fun part parts nonzero => by
      filter_upwards [oneUnit part parts nonzero] with start hstart
      simpa only [EndsWithWave, same] using hstart) settle] with start allReady
  exact trained_units waves orthogonal parts dimensions fun j =>
    settles_of_ready settle (allReady j)


/-- The rule `alternation` satisfies the hypothesis on one unit, on every table. -/
lemma one_unit_of_alternation (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) (part : I → Matrix A A ℂ)
    (parts : IsParts part) (nonzero : part ≠ 0) : ∀ᵐ start : ProductUnit A B A, ∃ i unit,
      SingleWave wave part i unit ∧ Tendsto
        (alternation (seen features (formData features wave part)) start) atTop (𝓝 unit) := by
  rw [seen_formData orthogonal]
  filter_upwards [ae_ready waves orthogonal.mass_pos nonzero] with start ready
  exact ready.settles parts waves orthogonal.mass_pos

example := ae_layer_of_one_unit (N := 2) (isOrthogonal_diagonal (J := Fin 2))
  (features := fun d i => diagonalWave i d) isOrthogonal_diagonal isParts_diagonal
  (by simpa using sum_trace_diagonal (I := Fin 2)) measurable_alternation
  (one_unit_of_alternation isOrthogonal_diagonal isOrthogonal_diagonal)

end Transformer.TwoBases.SelfFound
