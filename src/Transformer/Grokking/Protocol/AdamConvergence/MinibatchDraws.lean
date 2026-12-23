module

public import Transformer.Grokking.Protocol.AbsentBatches
public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchLimit

/-!
# AdamW on independent batches: every possible batch is stationary at a limit

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `triple_windows`: the windows of every
update are drawn with replacement, by a hash of the seed and the update's counter. Here the draws
are independent with one law `μ` on finitely many batches, which is a model of that generator.

* Almost surely every batch of positive probability is drawn `length` times in a row, for every
  `length`, after every update (`ae_frequently_block`): cut the draws into blocks of this length;
  the blocks are independent with the law `μ ^ length`, and `ae_frequently_mem_infinitePi` applies
  to them.
* So almost surely, for all constants of T7, all decays and all starts at once: **if the run
  converges, its limit solves the limit equation of every single batch of positive probability**
  (`ae_decay_mul_eq_of_tendsto`),

      decays i · limit i = -(slope / (|slope| + ε))   for the gradient `slope` of the batch.

* The map `s ↦ s / (|s| + ε)` is injective (`eq_of_quotient_eq`), so all these batches have the same
  gradient at the limit (`ae_batches_eq_of_tendsto`). Where no such point exists the run diverges
  almost surely, at every constant rate; `MinibatchSamples` has the consequences for samples.

Nothing here says that a run converges.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology MeasureTheory

section Blocks

variable {batch : Type*} [MeasurableSpace batch]

/-- The blocks of a sequence of independent draws are independent, and every block has the product
law. -/
lemma map_blocks_infinitePi (μ : Measure batch) [IsProbabilityMeasure μ] (length : ℕ)
    [NeZero length] : (Measure.infinitePi fun _ : ℕ => μ).map
      (fun draws block (slot : Fin length) => draws (block * length + slot)) =
        Measure.infinitePi fun _ : ℕ => Measure.infinitePi fun _ : Fin length => μ := by
  rw [← Measure.infinitePi_map_curry (fun (_ : ℕ) (_ : Fin length) => μ),
    ← Measure.infinitePi_map_piCongrLeft (fun _ : ℕ × Fin length => μ) (Nat.divModEquiv length),
    Measure.map_map (by fun_prop) (by fun_prop)]
  refine congrArg (Measure.map · _) (funext fun draws => funext fun block => funext fun slot => ?_)
  have place : Nat.divModEquiv length (block * length + slot) = (block, slot) :=
    (Nat.divModEquiv length).apply_symm_apply (block, slot)
  change _ = Equiv.piCongrLeft (fun _ => batch) (Nat.divModEquiv length) draws (block, slot)
  rw [← place, Equiv.piCongrLeft_apply_apply]

/-- **Independent draws repeat a value of positive probability any number of times in a row, again
and again**, almost surely. -/
theorem ae_frequently_block [MeasurableSingletonClass batch] (μ : Measure batch)
    [IsProbabilityMeasure μ] {name : batch} (possible : μ {name} ≠ 0) :
    ∀ᵐ draws ∂Measure.infinitePi fun _ : ℕ => μ, ∀ length,
      ∃ᶠ step in atTop, ∀ past < length, draws (step + past) = name := by
  refine ae_all_iff.2 fun length => ?_
  rcases Nat.eq_zero_or_pos length with rfl | positive
  · exact ae_of_all _ fun draws => Eventually.frequently
      (Eventually.of_forall fun _ past before => absurd before (Nat.not_lt_zero past))
  have : NeZero length := ⟨positive.ne'⟩
  have grouped : Measurable fun (draws : ℕ → batch) block (slot : Fin length) =>
      draws (block * length + slot) :=
    Measurable.of_eval fun block => Measurable.of_eval fun slot => measurable_pi_apply _
  have block : (Measure.infinitePi fun _ : Fin length => μ)
      ({fun _ => name} : Set (Fin length → batch)) ≠ 0 := by
    rw [Measure.infinitePi_singleton_of_fintype]
    exact Finset.prod_ne_zero_iff.2 fun _ _ => possible
  have blocks := ae_frequently_mem_infinitePi _ (measurableSet_singleton _) block
  rw [← map_blocks_infinitePi] at blocks
  filter_upwards [ae_of_ae_map grouped.aemeasurable blocks] with draws often
  refine (tendsto_atTop_mono (fun block => Nat.le_mul_of_pos_right block positive)
    tendsto_id).frequently (often.mono fun block same past before => ?_)
  exact congrFun (Set.mem_singleton_iff.1 same) ⟨past, before⟩

end Blocks

/-- The normalized gradient determines the gradient. -/
lemma eq_of_quotient_eq {eps first second : ℝ} (eps_pos : 0 < eps)
    (equal : first / (|first| + eps) = second / (|second| + eps)) : first = second := by
  have first_pos : 0 < |first| + eps := add_pos_of_nonneg_of_pos (abs_nonneg _) eps_pos
  have second_pos : 0 < |second| + eps := add_pos_of_nonneg_of_pos (abs_nonneg _) eps_pos
  have absolute := congrArg abs equal
  rw [abs_div, abs_div, abs_of_pos first_pos, abs_of_pos second_pos,
    div_eq_div_iff first_pos.ne' second_pos.ne'] at absolute
  have same : |first| = |second| := mul_right_cancel₀ eps_pos.ne' (by linarith)
  rw [same] at equal
  exact (div_left_inj₀ second_pos.ne').1 equal

/-- The rate of the author's schedule is constant after warmup. -/
lemma tendsto_rateAt (hyper : Hyper) : Tendsto hyper.rateAt atTop (𝓝 hyper.rate) :=
  tendsto_const_nhds.congr' ((eventually_gt_atTop (hyper.warmup + 1)).mono fun update late =>
    (Hyper.rateAt_of_lt (by omega)).symm)

variable {ι batch : Type*}

/-- Along a convergent path the gradients of finitely many batches stay bounded. -/
lemma exists_bound_seenGradient [Finite batch] {batches : batch → (ι → ℝ) → ι → ℝ}
    {path : ℕ → ι → ℝ} {limit : ι → ℝ} (converges : Tendsto path atTop (𝓝 limit)) (coordinate : ι)
    (continuous : ∀ name, ContinuousAt (fun point => batches name point coordinate) limit)
    (order : ℕ → batch) : ∃ bound, ∀ past, |seenGradient (fun update => batches (order update)) path
      coordinate past| ≤ bound := by
  have each : ∀ name, ∃ bound, ∀ past, |batches name (path past) coordinate| ≤ bound :=
    fun name => by
    obtain ⟨bound, above⟩ := ((continuous name).tendsto.comp converges).abs.bddAbove_range
    exact ⟨bound, fun past => above (Set.mem_range_self past)⟩
  choose bounds bounded using each
  obtain ⟨bound, above⟩ := (Set.finite_range bounds).bddAbove
  exact ⟨bound, fun past => (bounded _ past).trans (above (Set.mem_range_self _))⟩

variable [Finite batch] [MeasurableSpace batch] [MeasurableSingletonClass batch]

/-- **Independent batches: a limit is stationary for every possible batch.** For almost every
sequence of draws and for all regular constants, rates that tend to `hyper.rate`, decays, starts and
limits at once: if the run converges to a point where the gradients of the batches are continuous,
the point solves the limit equation of AdamW for every batch of positive probability, in every
coordinate. -/
theorem ae_decay_mul_eq_of_tendsto (μ : Measure batch) [IsProbabilityMeasure μ]
    (batches : batch → (ι → ℝ) → ι → ℝ) :
    ∀ᵐ draws ∂Measure.infinitePi fun _ : ℕ => μ, ∀ (hyper : Hyper) (rates : ℕ → ℝ)
      (decays : ι → ℝ) (path : ℕ → ι → ℝ) (limit : ι → ℝ), hyper.Regular →
      Tendsto rates atTop (𝓝 hyper.rate) → IsMinibatchPath rates decays hyper.beta1 hyper.beta2
        hyper.eps (fun update => batches (draws update)) path → Tendsto path atTop (𝓝 limit) →
      (∀ name coordinate, ContinuousAt (fun point => batches name point coordinate) limit) →
      ∀ name, μ {name} ≠ 0 → ∀ coordinate, decays coordinate * limit coordinate =
        -(batches name limit coordinate / (|batches name limit coordinate| + hyper.eps)) := by
  have blocks : ∀ᵐ draws ∂Measure.infinitePi fun _ : ℕ => μ, ∀ name, μ {name} ≠ 0 → ∀ length,
      ∃ᶠ step in atTop, ∀ past < length, draws (step + past) = name :=
    ae_all_iff.2 fun name => by
      by_cases possible : μ {name} = 0
      · exact ae_of_all _ fun _ nonzero => absurd possible nonzero
      · exact (ae_frequently_block μ possible).mono fun _ often _ => often
  filter_upwards [blocks] with draws often hyper rates decays path limit regular rates_tendsto run
    converges continuous name possible coordinate
  obtain ⟨rate_ne, beta1_nonneg, beta1_lt, beta2_nonneg, beta2_lt, eps_pos⟩ := regular
  obtain ⟨bound, bounded⟩ := exists_bound_seenGradient converges coordinate
    (fun name => continuous name coordinate) draws
  refine decay_mul_eq_of_blocks beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos run rate_ne
    rates_tendsto converges bounded (continuous name coordinate) fun length => ?_
  refine frequently_atTop.2 fun late => ?_
  obtain ⟨step, after, same⟩ := frequently_atTop.1 (often name possible (length + 1)) late
  refine ⟨step, after, fun past before => ?_⟩
  rw [Nat.add_assoc, same (past + 1) (Nat.succ_lt_succ before)]

/-- **Independent batches: at a limit all possible batches have the same gradient**, almost
surely. -/
theorem ae_batches_eq_of_tendsto (μ : Measure batch) [IsProbabilityMeasure μ]
    (batches : batch → (ι → ℝ) → ι → ℝ) :
    ∀ᵐ draws ∂Measure.infinitePi fun _ : ℕ => μ, ∀ (hyper : Hyper) (rates : ℕ → ℝ)
      (decays : ι → ℝ) (path : ℕ → ι → ℝ) (limit : ι → ℝ), hyper.Regular →
      Tendsto rates atTop (𝓝 hyper.rate) → IsMinibatchPath rates decays hyper.beta1 hyper.beta2
        hyper.eps (fun update => batches (draws update)) path → Tendsto path atTop (𝓝 limit) →
      (∀ name coordinate, ContinuousAt (fun point => batches name point coordinate) limit) →
      ∀ first second, μ {first} ≠ 0 → μ {second} ≠ 0 →
        batches first limit = batches second limit := by
  filter_upwards [ae_decay_mul_eq_of_tendsto μ batches] with draws balance hyper rates decays path
    limit regular rates_tendsto run converges continuous first second first_possible second_possible
  have equations := balance hyper rates decays path limit regular rates_tendsto run converges
    continuous
  exact funext fun coordinate => eq_of_quotient_eq regular.2.2.2.2.2 (neg_injective
    ((equations first first_possible coordinate).symm.trans
      (equations second second_possible coordinate)))

/-! The witnesses: a coin with two sides and two batches, whose gradients are `x` and `2 x`; the run
from `0` is the constant one. -/

example := map_blocks_infinitePi (uniformPerm 2) 3

example := ae_frequently_block (uniformPerm 2) (name := 1)
  (uniformPerm_pos_of_mem (Set.mem_singleton _)).ne'

example := eq_of_quotient_eq (eps := 1) (first := 3) (second := 3) one_pos rfl

example := ae_decay_mul_eq_of_tendsto (uniformPerm 2)
  fun name (point : Fin 2 → ℝ) => if name = 1 then point else (2 : ℝ) • point

example := ae_batches_eq_of_tendsto (uniformPerm 2)
  fun name (point : Fin 2 → ℝ) => if name = 1 then point else (2 : ℝ) • point

end Transformer.Grokking.Protocol.AdamConvergence
