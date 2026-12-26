module

public import Mathlib.Probability.Independence.InfinitePi
public import Transformer.TwoBases.Cooldown.Spread
public import Transformer.TwoBases.Cooldown.Tail

/-!
# The chance of a wrong answer, for normal draws

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`, *The chance of a wrong answer*. The
noise of an update is the sum of the draws of 2,048 windows, and a place is a sum over many updates. Here
the noise is taken to be normal, one pull and one kick hold throughout, and the start is normal too
(`IsNormalRun`). **The recorded margins have heavier tails**: after 400,000 updates 2.4 to
1100 times as many triples are wrong as there would be if all margins of a file had one normal law with
their mean and variance (the source). So these chances are those of the model, not of the networks.

* `IsNormalRun.law`: after every update the place is normal, with the variance `meanSquare`.
* `IsNormalRun.wrong_eq`: a triple with the margin `margin` at the minimum, whose margin moves with the
  place, is wrong with the probability `tail (margin / √meanSquare)`, exactly.
* `isNormalRun_normalPlace`: for all rates there is such a run.
-/

@[expose] public section

namespace Transformer.TwoBases.Cooldown

open MeasureTheory ProbabilityTheory

variable {Ω : Type*} {space : MeasurableSpace Ω}

/-- A place that every update pulls back by the share `rate * pull` and kicks by `rate * kick` times a
standard normal draw, which is independent of the place. The start is normal with the mean `0`, the
minimum, and the variance `start`. -/
structure IsNormalRun (μ : Measure Ω) (noise : ℕ → Ω → ℝ) (rate : ℕ → ℝ) (pull kick : ℝ)
    (start : NNReal) (place : ℕ → Ω → ℝ) : Prop where
  start_law : HasLaw (place 0) (gaussianReal 0 start) μ
  draw_law : ∀ time, HasLaw (noise time) (gaussianReal 0 1) μ
  fresh : ∀ time, IndepFun (place time) (noise time) μ
  step : ∀ time ω, place (time + 1) ω =
    place time ω - rate time * (pull * place time ω + kick * noise time ω)

variable {μ : Measure Ω} {noise place : ℕ → Ω → ℝ} {rate : ℕ → ℝ} {pull kick : ℝ} {start : NNReal}

/-- A normal draw times a factor. -/
lemma hasLaw_mul {draw : Ω → ℝ} {variance : NNReal} (law : HasLaw draw (gaussianReal 0 variance) μ)
    (factor : ℝ) : HasLaw (fun ω => factor * draw ω)
      (gaussianReal 0 (.mk (factor ^ 2) (sq_nonneg _) * variance)) μ where
  aemeasurable := law.aemeasurable.const_mul factor
  map_eq := by
    have moved := AEMeasurable.map_map_of_aemeasurable (μ := μ) (g := fun value : ℝ => factor * value)
      (f := draw) (by fun_prop) law.aemeasurable
    rw [law.map_eq, gaussianReal_map_const_mul, mul_zero] at moved
    exact moved.symm

namespace IsNormalRun

variable (run : IsNormalRun μ noise rate pull kick start place)

include run

/-- **After every update the place is normal**, with the variance `meanSquare`. -/
theorem law (time : ℕ) : HasLaw (place time)
    (gaussianReal 0 (.mk (meanSquare rate pull kick start time) (meanSquare_nonneg start.coe_nonneg time))) μ := by
  induction time with
  | zero => exact run.start_law
  | succ time before =>
    have pulled := hasLaw_mul before (1 - rate time * pull)
    have kicked := hasLaw_mul (run.draw_law time) (-(rate time * kick))
    have apart : IndepFun (fun ω => (1 - rate time * pull) * place time ω)
        (fun ω => -(rate time * kick) * noise time ω) μ :=
      (run.fresh time).comp (φ := fun value => (1 - rate time * pull) * value)
        (ψ := fun value => -(rate time * kick) * value) (by fun_prop) (by fun_prop)
    have form : place (time + 1) = (fun ω => (1 - rate time * pull) * place time ω) +
        fun ω => -(rate time * kick) * noise time ω := funext fun ω => by
      rw [run.step, Pi.add_apply]
      ring
    refine ⟨form ▸ pulled.aemeasurable.add kicked.aemeasurable, ?_⟩
    rw [form, gaussianReal_add_gaussianReal_of_indepFun apart pulled kicked, add_zero]
    congr 1
    apply NNReal.coe_injective
    simp only [NNReal.coe_add, NNReal.coe_mul, NNReal.coe_mk, NNReal.coe_one, meanSquare]
    ring

/-- **The chance of a wrong answer.** The margin of the triple is `margin` at the minimum and
`margin + place` after an update, and the answer is wrong when it is not positive. -/
theorem wrong_eq {time : ℕ} (positive : 0 < meanSquare rate pull kick start time) (margin : ℝ) :
    μ.real {ω | margin + place time ω ≤ 0} = tail (margin / √(meanSquare rate pull kick start time)) := by
  set variance := meanSquare rate pull kick start time
  have root_pos : 0 < √variance := Real.sqrt_pos.2 positive
  have measurable : MeasurableSet {value : ℝ | margin + value ≤ 0} :=
    measurableSet_le (by fun_prop) (by fun_prop)
  -- The place is `- √variance` times a standard normal draw.
  have scaled := gaussianReal_map_const_mul (μ := 0) (v := 1) (-√variance)
  have same : (NNReal.mk ((-√variance) ^ 2) (sq_nonneg _)) * 1 =
      .mk variance (meanSquare_nonneg start.coe_nonneg time) := by
    apply NNReal.coe_injective
    rw [mul_one, NNReal.coe_mk, NNReal.coe_mk, neg_sq, Real.sq_sqrt positive.le]
  rw [mul_zero, same] at scaled
  rw [Measure.real, (run.law time).measure_eq measurable, ← scaled,
    Measure.map_apply (by fun_prop) measurable, tail, Measure.real]
  congr 2
  ext value
  simp only [Set.mem_preimage, Set.mem_ofPred_eq, Set.mem_Ici, div_le_iff₀ root_pos]
  constructor <;> intro <;> linarith

end IsNormalRun

/-! ### Such runs exist -/

/-- Independent standard normal draws. -/
noncomputable def allDraws : Measure (ℕ → ℝ) := Measure.infinitePi fun _ => gaussianReal 0 1

instance : IsProbabilityMeasure allDraws := by
  unfold allDraws
  infer_instance

/-- A place with the noise `draws (time + 1)`. The draw `0` is left for the start. -/
noncomputable def normalPlace (rate : ℕ → ℝ) (pull kick start : ℝ) : ℕ → (ℕ → ℝ) → ℝ
  | 0 => fun draws => √start * draws 0
  | time + 1 => fun draws => normalPlace rate pull kick start time draws -
      rate time * (pull * normalPlace rate pull kick start time draws + kick * draws (time + 1))

/-- The place after an update hangs on the draws up to it only. -/
lemma normalPlace_eq_comp (rate : ℕ → ℝ) (pull kick start : ℝ) (time : ℕ) :
    ∃ function : (Finset.range (time + 1) → ℝ) → ℝ, Measurable function ∧
      normalPlace rate pull kick start time = fun draws => function fun index => draws index := by
  induction time with
  | zero => exact ⟨fun draws => √start * draws ⟨0, by simp⟩, by fun_prop, rfl⟩
  | succ time before =>
    obtain ⟨function, measurable, form⟩ := before
    have restricted : Measurable fun (draws : Finset.range (time + 1 + 1) → ℝ)
        (index : Finset.range (time + 1)) =>
          draws ⟨index, Finset.mem_range.2 ((Finset.mem_range.1 index.2).trans (Nat.lt_succ_self _))⟩ :=
      by fun_prop
    refine ⟨fun draws => function (fun index => draws ⟨index, Finset.mem_range.2
      ((Finset.mem_range.1 index.2).trans (Nat.lt_succ_self _))⟩) - rate time * (pull *
        function (fun index => draws ⟨index, Finset.mem_range.2
          ((Finset.mem_range.1 index.2).trans (Nat.lt_succ_self _))⟩) +
            kick * draws ⟨time + 1, by simp⟩), ?_, ?_⟩
    · have := measurable.comp restricted
      exact this.sub (((this.const_mul pull).add (by fun_prop)).const_mul (rate time))
    · funext draws
      rw [normalPlace, form]

/-- **For all rates, pulls, kicks and variances of the start there is a run with normal draws.** -/
theorem isNormalRun_normalPlace (rate : ℕ → ℝ) (pull kick : ℝ) (start : NNReal) :
    IsNormalRun allDraws (fun time draws => draws (time + 1)) rate pull kick start
      (normalPlace rate pull kick start) := by
  have law : ∀ index, HasLaw (fun draws : ℕ → ℝ => draws index) (gaussianReal 0 1) allDraws :=
    fun index => ⟨(measurable_pi_apply index).aemeasurable,
      (measurePreserving_eval_infinitePi (fun _ : ℕ => gaussianReal 0 1) index).map_eq⟩
  have independent : iIndepFun (fun index (draws : ℕ → ℝ) => draws index) allDraws :=
    iIndepFun_infinitePi (X := fun _ value => value) fun _ => measurable_id
  refine ⟨?_, fun time => law _, fun time => ?_, fun _ _ => rfl⟩
  · have scaled := hasLaw_mul (law 0) (√start)
    have same : NNReal.mk ((√start : ℝ) ^ 2) (sq_nonneg _) * 1 = start := by
      apply NNReal.coe_injective
      rw [mul_one, NNReal.coe_mk, Real.sq_sqrt start.coe_nonneg]
    rw [same] at scaled
    exact scaled
  · obtain ⟨function, measurable, form⟩ := normalPlace_eq_comp rate pull kick start time
    rw [form]
    have apart := independent.indepFun_finset (Finset.range (time + 1)) {time + 1} (by simp)
      fun index => measurable_pi_apply index
    exact apart.comp (φ := function)
      (ψ := fun draws : ({time + 1} : Finset ℕ) → ℝ => draws ⟨time + 1, by simp⟩) measurable
      (measurable_pi_apply _)

end Transformer.TwoBases.Cooldown
