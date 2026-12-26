module

public import Transformer.TwoBases.Standstill.OneMode

/-!
# With the slope divided by its size a mode grows without a wait

Source: `experiments/capri_milli_convergence/task.md`, *The standstill* and hypothesis A, against
the times of `OneMode`. The recorded runs use AdamW, which divides each slope by a running size of
the slopes. Without noise that size is the size of the slope itself, and how flat the loss is falls
out of the step.

Here gradient flow is replaced by the flow that has the same direction and the speed `1`
(`IsUnitFlow`). AdamW divides coordinate by coordinate, remembers, and takes steps of a finite
length; this is the simplest rule that does not see the size of the slope.

* `unit_ray`: from a start on a mode, with the tables at rest, such a flow goes from `start` to
  `finish` in the time `√degree · (finish - start)`, whatever the order of the saddle is.
* `network_mode_grows_at_unit_speed`: for the two layers of `Network` this is
  `√6 · (finish - start)`, where gradient flow takes `1 / (4 · √97 · start ^ 4)`.

So for these starts the flatness of the loss alone makes no long wait. From other starts nothing is
said, and nothing of AdamW itself. What could hold AdamW there is a slope that is small beside its
own noise: then the running size is that of the noise, and the step is again in proportion to the
slope. Nothing here proves that. `TwoBases.AdaptiveStandstill` has the wait in a model of one mode.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Set InnerProductSpace
open Transformer.Grokking.FlatSpectrum.DivisionSum (fact97)

attribute [local instance] fact97

section Model

variable {Table Weight Score : Type*} [NormedAddCommGroup Table] [InnerProductSpace ℝ Table]
  [CompleteSpace Table] [NormedAddCommGroup Weight] [InnerProductSpace ℝ Weight]
  [CompleteSpace Weight] [NormedAddCommGroup Score] [InnerProductSpace ℝ Score]

/-- The size of the gradient in the tables and the weights together. -/
noncomputable def slopeSize (loss : Table → Weight → ℝ) (table : Table) (weight : Weight) : ℝ :=
  √(‖gradient (fun other => loss other weight) table‖ ^ 2 + ‖gradient (loss table) weight‖ ^ 2)

/-- **Descent at the speed `1`**: against the gradient, divided by its size, up to the time
`duration`. The slope must not be `0` on the way. -/
def IsUnitFlow (loss : Table → Weight → ℝ) (duration : ℝ) (table : ℝ → Table)
    (weight : ℝ → Weight) : Prop :=
  ∀ time ∈ Icc 0 duration, 0 < slopeSize loss (table time) (weight time) ∧
    HasDerivAt table (-(slopeSize loss (table time) (weight time))⁻¹ •
      gradient (fun other => loss other (weight time)) (table time)) time ∧
    HasDerivAt weight (-(slopeSize loss (table time) (weight time))⁻¹ •
      gradient (loss (table time)) (weight time)) time

variable {tables : Table →L[ℝ] Score} {units : Weight → Score} {rest : Score} {gain : ℝ}
  {degree : ℕ} {mode : Weight} {start finish : ℝ}

/-- **Along a mode the time at unit speed is the length of the way**, for a saddle of any order. The
start is on the mode and the tables are at rest. -/
theorem unit_ray (degree_pos : 0 < degree) (smooth : Differentiable ℝ units)
    (apart : ∀ table, ⟪rest, tables table⟫_ℝ = 0)
    (weak : ∀ weight, ⟪rest, units weight⟫_ℝ ≤ gain * partMean degree weight ^ degree)
    (short : ∀ weight, ‖units weight‖ ≤ partMean degree weight ^ degree)
    (products : ∀ (factor : ℝ) weight, units (factor • weight) = factor ^ degree • units weight)
    (long : ‖mode‖ ^ 2 = degree) (holds : ⟪rest, units mode⟫_ℝ = gain) (one : ‖units mode‖ = 1)
    (other : ∀ table, ⟪units mode, tables table⟫_ℝ = 0) (start_pos : 0 < start)
    (start_le : start ≤ finish) (below : finish ^ degree < gain) :
    0 ≤ √degree * (finish - start) ∧
      IsUnitFlow (restLoss tables units rest) (√degree * (finish - start)) (fun _ => 0)
        (fun time => (start + time / √degree) • mode) := by
  refine ⟨mul_nonneg (Real.sqrt_nonneg _) (sub_nonneg.2 start_le), fun time member => ?_⟩
  have root_pos : 0 < √(degree : ℝ) := Real.sqrt_pos.2 (Nat.cast_pos.2 degree_pos)
  have size_mode : ‖mode‖ = √degree := by rw [← long, Real.sqrt_sq (norm_nonneg _)]
  set size := start + time / √degree with size_eq
  have size_pos : 0 < size := add_pos_of_pos_of_nonneg start_pos (div_nonneg member.1 root_pos.le)
  have size_le : size ≤ finish := by
    have reached := (div_le_iff₀' root_pos).2 member.2
    linarith
  have pull_pos : 0 < gain * size ^ (degree - 1) - size ^ (2 * degree - 1) := by
    have lower := (pow_le_pow_left₀ size_pos.le size_le degree).trans_lt below
    have split : size ^ (2 * degree - 1) = size ^ degree * size ^ (degree - 1) := by
      rw [← pow_add]
      congr 1
      omega
    rw [split, ← sub_mul]
    exact mul_pos (sub_pos.2 lower) (pow_pos size_pos _)
  have pull := gradient_ray degree_pos smooth apart weak short products long holds one size_pos
  have still := gradient_tables_ray apart products other size
  have slope : slopeSize (restLoss tables units rest) 0 (size • mode) =
      (gain * size ^ (degree - 1) - size ^ (2 * degree - 1)) * √degree := by
    rw [slopeSize, still, pull, norm_zero, norm_smul, norm_neg, Real.norm_of_nonneg pull_pos.le,
      size_mode, zero_pow two_ne_zero, zero_add, Real.sqrt_sq (mul_pos pull_pos root_pos).le]
  refine ⟨slope ▸ mul_pos pull_pos root_pos, ?_, ?_⟩
  · rw [still, smul_zero]
    exact hasDerivAt_const _ _
  · rw [slope, pull, smul_smul]
    have speed : -((gain * size ^ (degree - 1) - size ^ (2 * degree - 1)) * √degree)⁻¹ *
        -(gain * size ^ (degree - 1) - size ^ (2 * degree - 1)) = 1 / √degree := by
      field_simp
    rw [speed]
    exact (((hasDerivAt_id time).div_const √degree).const_add start).smul_const mode

end Model

variable {k l : Type*} [Fintype k] [Fintype l] [DecidableEq k] [DecidableEq l]
  {character : ZMod 96} {wave : ZMod 97} {start finish : ℝ}

/-- **At unit speed a mode of the two layers grows from `start` to `finish` in the time
`√6 · (finish - start)`**, when the start is on the mode and the tables are at the standstill. This
stays below `√6 · finish` however small the start is, while gradient flow on the same loss needs a
time that grows as `1 / start ^ 4` (`network_time_ge`). -/
theorem network_mode_grows_at_unit_speed (character_ne : character ≠ 0) (wave_ne : wave ≠ 0)
    (first : k) (second : l) (start_pos : 0 < start) (start_le : start ≤ finish)
    (below : finish ^ 6 < √97) :
    (0 ≤ √6 * (finish - start) ∧ IsUnitFlow networkLoss (√6 * (finish - start))
        (fun _ => (0 : PairTables))
          (fun time => (start + time / √6) • outMode character wave first second)) ∧
      start + √6 * (finish - start) / √6 = finish := by
  refine ⟨?_, by field_simp; ring⟩
  rw [networkLoss_eq]
  exact_mod_cast unit_ray (degree := 6) (by norm_num) differentiable_unitTable
    inner_missedTable_pairScores inner_missedTable_unitTable_le norm_unitTable_le unitTable_smul
    (by rw [norm_sq_outMode character_ne wave_ne]; norm_num)
    (inner_missedTable_outMode character_ne wave_ne first second)
    (norm_unitTable_outMode character_ne wave_ne first second)
    (inner_unitTable_outMode_pairScores character_ne wave_ne first second) start_pos start_le below

example := network_mode_grows_at_unit_speed (character := 1) (wave := 1) (by decide) (by decide)
  (0 : Fin 2) (0 : Fin 3) (start := 1 / 1000) (finish := 1) (by norm_num)
  (by norm_num) (by rw [one_pow]; exact Real.lt_sqrt_of_sq_lt (by norm_num))

end Transformer.TwoBases.Standstill
