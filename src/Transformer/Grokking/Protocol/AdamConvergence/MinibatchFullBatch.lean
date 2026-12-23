module

public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchDivergence
public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchSamples

/-!
# AdamW on independent samples and the equation of the full batch

Source: `partialAdamW_converges`, target T7; `experiments/capri_milli_v2/capri_milli_v2.cu`,
`triple_windows`.

T7 says that AdamW with the gradient of the full batch and a small constant rate converges, or an
undecayed coordinate leaves a bound, and that the limit solves
`decays i · limit i = -(g / (|g| + ε))` for the gradient `g` of the full batch. For batches of
independent samples `MinibatchSamples` leaves this of it, almost surely and for all starts at once:

* the statement about the limit holds: **if** the run converges, the limit solves the equation of
  the full batch (`ae_full_batch_balance`), because there every sample has the same gradient;
* the convergence fails: on the two parabolas `(x ∓ 1)² / 2`, drawn with any two positive
  probabilities in batches of any size, no run converges, whatever the constants, the rate `≠ 0`,
  the   decay and the start (`ae_not_tendsto_parabolas`). The limit equation of one sample gives
  `(x - 1) / (|x - 1| + ε)`, that of the other `(x + 1) / (|x + 1| + ε)`, and these differ.

`MinibatchDivergence` has the same for the two samples in turn, without probability.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology MeasureTheory

variable {ι sample : Type*} [Fintype ι] [Fintype sample] [MeasurableSpace sample]
  [MeasurableSingletonClass sample]

/-- **Independent samples: if the run converges, its limit solves the equation of the full batch**,
for almost every sequence of draws. The full batch is any nonempty set `seen` of possible samples,
for instance the training half from which they are drawn uniformly. -/
theorem ae_full_batch_balance (law : Measure sample) [IsProbabilityMeasure law]
    {seen : Finset sample}
    (nonempty : seen.Nonempty) (possible : ∀ question ∈ seen, law {question} ≠ 0) {size : ℕ}
    (size_pos : 0 < size) (offsets : ι → Bool) (slopes : sample → (ι → ℝ) → ι → ℝ) :
    ∀ᵐ draws ∂Measure.infinitePi fun _ : ℕ => Measure.pi fun _ : Fin size => law,
      ∀ (hyper : Hyper) (rates : ℕ → ℝ) (decays : ι → ℝ) (path : ℕ → ι → ℝ) (limit : ι → ℝ),
      hyper.Regular → Tendsto rates atTop (𝓝 hyper.rate) →
      (∀ coordinate, offsets coordinate → decays coordinate = 0) →
      IsMinibatchPath rates decays hyper.beta1 hyper.beta2 hyper.eps
        (fun update => batchField offsets slopes (draws update)) path →
      Tendsto path atTop (𝓝 limit) →
      (∀ question coordinate, ContinuousAt (fun point => slopes question point coordinate) limit) →
      ∀ coordinate,
        let slope := (∑ question ∈ seen, slopes question limit coordinate) / seen.card
        decays coordinate * limit coordinate = -(slope / (|slope| + hyper.eps)) := by
  obtain ⟨witness, member⟩ := nonempty
  filter_upwards [ae_sample_balance law size_pos offsets slopes,
    ae_sample_slopes_eq law size_pos offsets slopes] with draws balance same hyper rates decays path
    limit regular rates_tendsto undecayed run converges continuous coordinate
  have equal := (same hyper rates decays path limit regular rates_tendsto undecayed run converges
    continuous).1
  have card_ne : (seen.card : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Finset.card_pos.2 ⟨witness, member⟩).ne'
  have mean : (∑ question ∈ seen, slopes question limit coordinate) / seen.card =
      slopes witness limit coordinate := by
    rw [Finset.sum_congr rfl fun question inside => congrFun (equal question witness
      (possible question inside) (possible witness member)) coordinate, Finset.sum_const,
      nsmul_eq_mul, mul_div_cancel_left₀ _ card_ne]
  intro slope
  rw [show slope = slopes witness limit coordinate from mean]
  exact balance hyper rates decays path limit regular rates_tendsto undecayed run converges
    continuous witness (possible witness member) coordinate

/-- The gradients of the two parabolas `(x ∓ 1)² / 2`. -/
noncomputable def parabolaSlopes (question : Bool) : (Unit → ℝ) → Unit → ℝ :=
  lossField (shiftedSquare (if question then 1 else -1))

lemma continuous_parabolaSlopes (question : Bool) (coordinate : Unit) :
    Continuous fun point => parabolaSlopes question point coordinate := by
  simp only [parabolaSlopes, lossField_shiftedSquare]
  exact (continuous_apply ()).sub continuous_const

/-- **AdamW on independent samples of the two parabolas diverges almost surely**, for all constants
in the range of T7 at once, all rates with a limit other than `0`, every decay, every start and
every size of the batches. -/
theorem ae_not_tendsto_parabolas (law : Measure Bool) [IsProbabilityMeasure law]
    (first_possible : law {true} ≠ 0) (second_possible : law {false} ≠ 0) {size : ℕ}
    (size_pos : 0 < size) :
    ∀ᵐ draws ∂Measure.infinitePi fun _ : ℕ => Measure.pi fun _ : Fin size => law,
      ∀ (hyper : Hyper) (rates : ℕ → ℝ) (decays : Unit → ℝ) (path : ℕ → Unit → ℝ),
      hyper.Regular → Tendsto rates atTop (𝓝 hyper.rate) →
      IsMinibatchPath rates decays hyper.beta1 hyper.beta2 hyper.eps
        (fun update => batchField (fun _ => false) parabolaSlopes (draws update)) path →
      ∀ limit, ¬ Tendsto path atTop (𝓝 limit) := by
  filter_upwards [ae_sample_slopes_eq law size_pos (fun _ => false) parabolaSlopes] with draws same
    hyper rates decays path regular rates_tendsto run limit converges
  have equal := congrFun ((same hyper rates decays path limit regular rates_tendsto
    (fun _ offset => absurd offset Bool.false_ne_true) run converges fun question coordinate =>
      (continuous_parabolaSlopes question coordinate).continuousAt).1 true false first_possible
        second_possible) ()
  simp only [parabolaSlopes, lossField_shiftedSquare, ite_true, Bool.false_eq_true,
    ite_false] at equal
  linarith

/-! The witnesses: a fair coin, with the runs of the author's AdamW on batches of 2048 samples from
every start, and two questions with the gradients `x` and `2 x` of which the first coordinate is an
offset. -/

/-- The uniform draw from a nonempty finite set is a probability law. -/
lemma isProbabilityMeasure_uniformOfFinset {value : Type*} [MeasurableSpace value]
    [MeasurableSingletonClass value] {names : Finset value} (nonempty : names.Nonempty) :
    IsProbabilityMeasure (Measure.uniformOfFinset names) := ⟨by
  classical
  simp only [Measure.uniformOfFinset_apply, Set.mem_univ, Finset.filter_true]
  exact ENNReal.div_self (Nat.cast_ne_zero.2 nonempty.card_pos.ne') (ENNReal.natCast_ne_top _)⟩

/-- The uniform draw gives every element of the set a positive probability. -/
lemma uniformOfFinset_singleton_ne_zero {value : Type*} [MeasurableSpace value]
    [MeasurableSingletonClass value] {names : Finset value} {name : value} (member : name ∈ names) :
    Measure.uniformOfFinset names {name} ≠ 0 := by
  rw [Measure.uniformOfFinset_apply_singleton_of_mem member]
  exact ENNReal.inv_ne_zero.2 (ENNReal.natCast_ne_top _)

example : ∀ᵐ draws ∂Measure.infinitePi fun _ : ℕ => Measure.pi fun _ : Fin 2048 =>
    Measure.uniformOfFinset (Finset.univ : Finset Bool), ∀ start limit, ¬ Tendsto (fun step =>
      (adamRun (Hyper.source 1) (fun update => batchField (fun _ => false) parabolaSlopes
        (draws update)) start step).params) atTop (𝓝 limit) := by
  have := isProbabilityMeasure_uniformOfFinset (Finset.univ_nonempty (α := Bool))
  filter_upwards [ae_not_tendsto_parabolas (Measure.uniformOfFinset Finset.univ)
    (uniformOfFinset_singleton_ne_zero (Finset.mem_univ true))
    (uniformOfFinset_singleton_ne_zero (Finset.mem_univ false)) (size := 2048) (by norm_num)]
    with draws diverges start limit
  exact diverges (Hyper.source 1) _ _ _ (Hyper.source_regular 1) (tendsto_rateAt _)
    (isMinibatchPath_adamRun (by norm_num [Hyper.source]) (by norm_num [Hyper.source]) _
      start) limit

example := ae_full_batch_balance (uniformPerm 2) (seen := Finset.univ) Finset.univ_nonempty
  (fun shuffle _ => (uniformPerm_pos_of_mem (Set.mem_singleton shuffle)).ne')
  (size := 3) (by norm_num)
  (fun index : Fin 2 => index = 0) fun question point =>
    if question = 1 then point else (2 : ℝ) • point

end Transformer.Grokking.Protocol.AdamConvergence
