module

public import Mathlib.Analysis.Complex.Isometry
public import Mathlib.Probability.ConditionalProbability
public import Mathlib.Probability.Distributions.Gaussian.Multivariate
public import Transformer.TwoBases.SelfFound.DynamicsPhases

/-!
# A law of the start that sees no phases

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself. `DynamicsChance` compares the chances of the characters under a law of the start that does
not change when every weight is turned by a phase of its own.

`map_turnPhases_pi`: independent weights, each with a law that does not change under a turn, have
this property. The standard Gaussian weights have it too (`map_turnPhases_stdGaussian`).

`exists_isotropic_law`: there is such a law that has a density, lives in the ball of radius `1`, and
keeps the squared sizes of the first two functions at least `1 / 4` apart. It is the uniform law on
the set of these weights.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open MeasureTheory

variable {index : Type*} [Fintype index]

/-- **Independent weights see no phases** when the law of each one does not change under a turn. -/
theorem map_turnPhases_pi {laws : Fin 3 × index → Measure ℂ}
    [∀ place, IsProbabilityMeasure (laws place)]
    (round : ∀ place, ∀ factor : ℂ, ‖factor‖ = 1 →
      (laws place).map (fun value => factor * value) = laws place)
    (phase : Fin 3 × index → ℂ) (unit : ∀ place, ‖phase place‖ = 1) :
    ((Measure.pi laws).map (WithLp.toLp 2)).map (turnPhases phase unit) =
      (Measure.pi laws).map (WithLp.toLp 2) := by
  have hturn : Measurable (turnPhases phase unit) := (turnPhases phase unit).continuous.measurable
  have hwrite : Measurable (WithLp.toLp 2 : (Fin 3 × index → ℂ) → RoleWeights index) :=
    (PiLp.continuous_toLp 2 _).measurable
  have hplace : ∀ place, Measurable fun value : ℂ => phase place * value := fun place =>
    (continuous_const.mul continuous_id).measurable
  have hall : Measurable fun (values : Fin 3 × index → ℂ) place => phase place * values place :=
    Measurable.of_eval fun place => (hplace place).comp (measurable_pi_apply place)
  have hproduct := Measure.pi_map_pi (μ := laws) fun place => (hplace place).aemeasurable
  simp_rw [fun place => round place (phase place) (unit place)] at hproduct
  conv_rhs => rw [← hproduct]
  rw [Measure.map_map hturn hwrite, Measure.map_map hwrite hall]
  rfl

example := map_turnPhases_pi (index := ZMod 97)
  (laws := fun _ => ProbabilityTheory.stdGaussian ℂ)
  (fun _ factor unit => ProbabilityTheory.stdGaussian_map
    (rotation ⟨factor, mem_sphere_zero_iff_norm.2 unit⟩))
  (fun _ => Complex.I) fun _ => Complex.norm_I

/-- **Standard Gaussian weights see no phases.** -/
theorem map_turnPhases_stdGaussian (phase : Fin 3 × index → ℂ)
    (unit : ∀ place, ‖phase place‖ = 1) :
    (ProbabilityTheory.stdGaussian (RoleWeights index)).map (turnPhases phase unit) =
      ProbabilityTheory.stdGaussian (RoleWeights index) :=
  ProbabilityTheory.stdGaussian_map (turnPhases phase unit)

example := map_turnPhases_stdGaussian (index := ZMod 97) (fun _ => Complex.I)
  fun _ => Complex.norm_I

/-- Turning phases keeps the size of every function. -/
lemma roleSquare_turnPhases (phase : Fin 3 × index → ℂ) (unit : ∀ place, ‖phase place‖ = 1)
    (weights : RoleWeights index) (role : Fin 3) :
    roleSquare (turnPhases phase unit weights) role = roleSquare weights role := by
  simp only [roleSquare, turnPhases_apply, norm_mul, unit, one_mul]

/-- The weights in the unit ball whose first two functions have squared sizes at least `1 / 4`
apart. -/
def unevenBall : Set (RoleWeights index) :=
  {weights | ‖weights‖ ≤ 1 ∧ 1 / 4 ≤ |roleSquare weights 0 - roleSquare weights 1|}

/-- The gap between the first two sizes is continuous. -/
lemma continuous_gap : Continuous fun weights : RoleWeights index =>
    |roleSquare weights 0 - roleSquare weights 1| :=
  ((continuous_roleSquare 0).sub (continuous_roleSquare 1)).abs

/-- The set has positive measure: it holds the open set around the unit whose only weight is
`3 / 4`. -/
lemma volume_unevenBall_ne_zero [Nonempty index] :
    volume (unevenBall : Set (RoleWeights index)) ≠ 0 := by
  classical
  obtain ⟨place⟩ := ‹Nonempty index›
  set center : RoleWeights index := EuclideanSpace.single (0, place) (3 / 4 : ℂ) with hcenter
  have hopen : IsOpen {weights : RoleWeights index | ‖weights‖ < 1 ∧
      1 / 4 < |roleSquare weights 0 - roleSquare weights 1|} :=
    (isOpen_lt (f := fun weights : RoleWeights index => ‖weights‖) continuous_norm
      continuous_const).and (isOpen_lt (g := fun weights : RoleWeights index =>
        |roleSquare weights 0 - roleSquare weights 1|) continuous_const continuous_gap)
  have hsizes : roleSquare center 0 = 9 / 16 ∧ roleSquare center 1 = 0 := by
    constructor
    · unfold roleSquare
      rw [Finset.sum_eq_single place (fun other _ hother => by simp [hcenter, hother]) (by simp)]
      simp [hcenter]
      norm_num
    · exact (roleSquare_eq_zero_iff center 1).2 fun other => by simp [hcenter]
  have hinside : {weights : RoleWeights index | ‖weights‖ < 1 ∧
      1 / 4 < |roleSquare weights 0 - roleSquare weights 1|} ⊆ unevenBall :=
    fun weights hweights => ⟨hweights.1.le, hweights.2.le⟩
  refine fun hzero => (hopen.measure_pos volume ⟨center, ?_, ?_⟩).ne'
    (measure_mono_null hinside hzero)
  · refine lt_of_pow_lt_pow_left₀ 2 zero_le_one ?_
    have hthird : roleSquare center 2 = 0 :=
      (roleSquare_eq_zero_iff center 2).2 fun other => by simp [hcenter]
    rw [norm_sq_eq_roleSquare, hsizes.1, hsizes.2, hthird]
    norm_num
  · rw [hsizes.1, hsizes.2]
    norm_num

/-- **There is a law of the start that sees no phases**, has a density, lives in the unit ball and
keeps the first two sizes apart. -/
theorem exists_isotropic_law [Nonempty index] :
    ∃ law : Measure (RoleWeights index), IsProbabilityMeasure law ∧ law ≪ volume ∧
      (∀ᵐ start ∂law, ‖start‖ ≤ 1) ∧
      (∀ᵐ start ∂law, 1 / 4 ≤ |roleSquare start 0 - roleSquare start 1|) ∧
      ∀ (phase : Fin 3 × index → ℂ) (unit : ∀ place, ‖phase place‖ = 1),
        law.map (turnPhases phase unit) = law := by
  have hclosed : IsClosed (unevenBall : Set (RoleWeights index)) := by
    have hball : IsClosed {weights : RoleWeights index | ‖weights‖ ≤ 1} :=
      isClosed_le continuous_norm continuous_const
    have hgap : IsClosed {weights : RoleWeights index |
        1 / 4 ≤ |roleSquare weights 0 - roleSquare weights 1|} :=
      isClosed_le continuous_const continuous_gap
    have hsame : (unevenBall : Set (RoleWeights index)) = {weights | ‖weights‖ ≤ 1} ∩
        {weights | 1 / 4 ≤ |roleSquare weights 0 - roleSquare weights 1|} := by
      ext weights
      rfl
    rw [hsame]
    exact hball.inter hgap
  have hfinite : volume (unevenBall : Set (RoleWeights index)) ≠ ⊤ :=
    ((measure_mono fun weights hweights => by simpa using hweights.1).trans_lt
      (measure_closedBall_lt_top (x := (0 : RoleWeights index)) (r := 1))).ne
  have hinside : ∀ᵐ start ∂ProbabilityTheory.cond volume (unevenBall : Set (RoleWeights index)),
      start ∈ (unevenBall : Set (RoleWeights index)) :=
    ProbabilityTheory.ae_cond_mem hclosed.measurableSet
  refine ⟨ProbabilityTheory.cond volume unevenBall,
    ProbabilityTheory.cond_isProbabilityMeasure_of_finite volume_unevenBall_ne_zero hfinite,
    ProbabilityTheory.cond_absolutelyContinuous, hinside.mono fun _ h => h.1,
    hinside.mono fun _ h => h.2, fun phase unit => ?_⟩
  have hsame : turnPhases phase unit ⁻¹' unevenBall = (unevenBall : Set (RoleWeights index)) := by
    ext weights
    simp only [unevenBall, Set.mem_preimage, Set.mem_ofPred_eq, LinearIsometryEquiv.norm_map,
      roleSquare_turnPhases]
  have hmeasurable : Measurable (turnPhases phase unit) :=
    (turnPhases phase unit).continuous.measurable
  refine Measure.ext fun region hregion => ?_
  rw [Measure.map_apply hmeasurable hregion, ProbabilityTheory.cond_apply hclosed.measurableSet,
    ProbabilityTheory.cond_apply hclosed.measurableSet]
  congr 1
  rw [← (turnPhases phase unit).measurePreserving.measure_preimage
    (hclosed.measurableSet.inter hregion).nullMeasurableSet, Set.preimage_inter, hsame]

end Transformer.TwoBases.SelfFound
