module

public import Transformer.TwoBases.SelfFound.TrainingStarts

/-!
# Training of finite length comes as near to the limits as wanted

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of `TrainingDefs`.

So far every unit was trained to its limit, and that takes for ever. Here unit `j` stops after
`stop j` rounds, so the units after it meet a residual with a small error, and so does the second
layer when the first one is not exact. `exists_stop` carries the error through: for every
neighbourhood of the units at their limits there are stopping times, as late as wanted, that bring
all units of the layer into it, and small errors in the features do no harm.

The times are chosen from the last unit to the first. The run of a unit for a fixed number of
rounds is continuous in the table that it meets, so once its length is fixed, the units before it
can be trained long enough. Whether one bound on all stopping times would do, whatever they are, is
not claimed.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate

variable {A B C D : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D] {N : ℕ}
  {step : (A → B → C → ℂ) → ProductUnit A B C → ProductUnit A B C}

/-- The unit adds something to the scores. -/
def Writes (features : D → A → ℂ) (unit : ProductUnit A B C) : Prop :=
  ∑ d, ∑ b, ∑ c, conj (contribution features unit d b c) * contribution features unit d b c ≠ 0

/-- The unit with its best scale is continuous in the features, the residual and the unit. -/
lemma continuousAt_scaled {features : D → A → ℂ} {residual : D → B → C → ℂ}
    {unit : ProductUnit A B C} (writes : Writes features unit) :
    ContinuousAt (fun input : (D → A → ℂ) × (D → B → C → ℂ) × ProductUnit A B C =>
      scaled input.1 input.2.1 input.2.2) (features, residual, unit) := by
  have top : Continuous fun input : (D → A → ℂ) × (D → B → C → ℂ) × ProductUnit A B C =>
      ∑ d, ∑ b, ∑ c, conj (contribution input.1 input.2.2 d b c) * input.2.1 d b c := by
    unfold contribution
    fun_prop
  have bottom : Continuous fun input : (D → A → ℂ) × (D → B → C → ℂ) × ProductUnit A B C =>
      ∑ d, ∑ b, ∑ c, conj (contribution input.1 input.2.2 d b c) *
        contribution input.1 input.2.2 d b c := by
    unfold contribution
    fun_prop
  have scale : ContinuousAt (fun input : (D → A → ℂ) × (D → B → C → ℂ) × ProductUnit A B C =>
      bestScale input.1 input.2.1 input.2.2) (features, residual, unit) :=
    top.continuousAt.div bottom.continuousAt writes
  have first : Continuous fun input : (D → A → ℂ) × (D → B → C → ℂ) × ProductUnit A B C =>
      input.2.2.1 := by fun_prop
  have second : Continuous fun input : (D → A → ℂ) × (D → B → C → ℂ) × ProductUnit A B C =>
      input.2.2.2.1 := by fun_prop
  have third : Continuous fun input : (D → A → ℂ) × (D → B → C → ℂ) × ProductUnit A B C =>
      input.2.2.2.2 := by fun_prop
  exact first.continuousAt.prodMk (second.continuousAt.prodMk (scale.smul third.continuousAt))

omit [Fintype B] [Fintype C] [Fintype D] in
lemma continuous_contribution : Continuous fun input : (D → A → ℂ) × ProductUnit A B C =>
    contribution input.1 input.2 := by
  unfold contribution
  fun_prop

/-- Every unit of the layer can be trained for a finite time instead of for ever: its run
converges, the limit adds something to the scores, and runs of a fixed length are continuous in the
table at the table that the unit meets. -/
structure CanStop (features : D → A → ℂ) (labels : D → B → C → ℂ)
    (step : (A → B → C → ℂ) → ProductUnit A B C → ProductUnit A B C)
    (start : Fin N → ProductUnit A B C) (j : Fin N) : Prop where
  /-- The run converges on the table that the unit meets. -/
  tends : let table := seen features (leftover features labels (findLimit step start) j.castSucc)
    Tendsto (fun round => (step table)^[round] (start j)) atTop
      (𝓝 (findLimit step start j table))
  /-- The limit adds something to the scores. -/
  writes : Writes features (findLimit step start j
    (seen features (leftover features labels (findLimit step start) j.castSucc)))
  /-- Runs of a fixed length are continuous in the table. -/
  continuous : ∀ round, ContinuousAt (fun table => (step table)^[round] (start j))
    (seen features (leftover features labels (findLimit step start) j.castSucc))

private lemma continuousAt_apply {X Y Z : Type*} [TopologicalSpace X] [TopologicalSpace Y]
    [TopologicalSpace Z] {outer : Y → Z} {inner : X → Y} {point : X}
    (continuous : ContinuousAt outer (inner point)) (continuousAt : ContinuousAt inner point) :
    ContinuousAt (fun other => outer (inner other)) point :=
  continuous.comp continuousAt

private lemma continuousAt_rest {features : D → A → ℂ} {residual : D → B → C → ℂ}
    {unit : ProductUnit A B C} (writes : Writes features unit) :
    ContinuousAt (fun input : (D → A → ℂ) × (D → B → C → ℂ) × ProductUnit A B C =>
      input.2.1 - contribution input.1 (scaled input.1 input.2.1 input.2.2))
      (features, residual, unit) := by
  have pair : ContinuousAt (fun input : (D → A → ℂ) × (D → B → C → ℂ) × ProductUnit A B C =>
      (input.1, scaled input.1 input.2.1 input.2.2)) (features, residual, unit) :=
    continuous_fst.continuousAt.prodMk (continuousAt_scaled writes)
  have taken := continuousAt_apply (outer := fun input : (D → A → ℂ) × ProductUnit A B C =>
    contribution input.1 input.2) continuous_contribution.continuousAt pair
  have kept : Continuous fun input : (D → A → ℂ) × (D → B → C → ℂ) × ProductUnit A B C =>
    input.2.1 := by fun_prop
  exact kept.continuousAt.sub taken

/-- One unit more: when the units before it can be brought near their limits, so can it. -/
private lemma exists_round {features : D → A → ℂ} {labels : D → B → C → ℂ}
    {start : Fin N → ProductUnit A B C} {j : Fin N} (canStop : CanStop features labels step start j)
    {near : Set (ProductUnit A B C)} {left : Set (D → B → C → ℂ)}
    (near_mem : near ∈ 𝓝 (trained features labels (findLimit step start) j))
    (left_mem : left ∈ 𝓝 (leftover features labels (findLimit step start) j.succ)) (floor : ℕ) :
    ∃ round ≥ floor, ∃ before ∈ 𝓝 (leftover features labels (findLimit step start) j.castSucc),
      ∀ᶠ other in 𝓝 features, ∀ residual ∈ before,
        let unit := scaled other residual ((step (seen other residual))^[round] (start j))
        unit ∈ near ∧ residual - contribution other unit ∈ left := by
  set residual := leftover features labels (findLimit step start) j.castSucc with hresidual
  set limit := findLimit step start j (seen features residual) with hlimit
  have unit := continuousAt_scaled (residual := residual) canStop.writes
  have rest := continuousAt_rest (residual := residual) canStop.writes
  have both := ((unit.eventually near_mem).and (rest.eventually left_mem)).eventually_nhds
  have run : Tendsto (fun round => (features, residual,
      (step (seen features residual))^[round] (start j))) atTop (𝓝 (features, residual, limit)) :=
    tendsto_const_nhds.prodMk_nhds (tendsto_const_nhds.prodMk_nhds canStop.tends)
  obtain ⟨round, late, good⟩ := ((run.eventually both).and (eventually_ge_atTop floor)).exists
  have table : Continuous fun input : (D → A → ℂ) × (D → B → C → ℂ) =>
      seen input.1 input.2 := by
    unfold seen
    fun_prop
  have run := continuousAt_apply (outer := fun table => (step table)^[round] (start j))
    (inner := fun input : (D → A → ℂ) × (D → B → C → ℂ) => seen input.1 input.2)
    (point := (features, residual)) (canStop.continuous round) table.continuousAt
  have input : ContinuousAt (fun input : (D → A → ℂ) × (D → B → C → ℂ) =>
      (input.1, input.2, (step (seen input.1 input.2))^[round] (start j))) (features, residual) :=
    continuous_fst.continuousAt.prodMk (continuous_snd.continuousAt.prodMk run)
  have near_input := input.eventually late
  rw [nhds_prod_eq] at near_input
  obtain ⟨first, first_mem, before, before_mem, all⟩ := mem_prod_iff.mp near_input
  refine ⟨round, good, before, before_mem, ?_⟩
  filter_upwards [first_mem] with other hother other_residual hresidual'
  exact all (Set.mk_mem_prod hother hresidual')

/-- The units before `i` are brought near their limits, and so is what they leave. -/
private lemma exists_stop_before {features : D → A → ℂ} {labels : D → B → C → ℂ}
    {start : Fin N → ProductUnit A B C} (canStop : ∀ j, CanStop features labels step start j)
    {near : Fin N → Set (ProductUnit A B C)}
    (near_mem : ∀ j, near j ∈ 𝓝 (trained features labels (findLimit step start) j)) (floor : ℕ)
    (i : Fin (N + 1)) :
    ∀ left ∈ 𝓝 (leftover features labels (findLimit step start) i),
      ∃ stop : Fin N → ℕ, (∀ j, floor ≤ stop j) ∧ ∀ᶠ other in 𝓝 features,
        (∀ j : Fin N, j.castSucc < i → trained other labels (findAfter step start stop) j ∈ near j) ∧
          leftover other labels (findAfter step start stop) i ∈ left := by
  induction i using Fin.induction with
  | zero =>
    intro left left_mem
    refine ⟨fun _ => floor, fun _ => le_rfl, Eventually.of_forall fun other =>
      ⟨fun j h => absurd h (Fin.not_lt_zero _), ?_⟩⟩
    exact mem_of_mem_nhds left_mem
  | succ j ih =>
    intro left left_mem
    obtain ⟨round, late, before, before_mem, good⟩ :=
      exists_round (canStop j) (near_mem j) left_mem floor
    obtain ⟨stop, stop_late, all⟩ := ih before before_mem
    have same (l : Fin N) (hl : l ≠ j) : findAfter step start (Function.update stop j round) l =
        findAfter step start stop l := by
      funext table
      rw [findAfter, findAfter, Function.update_of_ne hl]
    have same_left (other : D → A → ℂ) (i : Fin (N + 1)) (hi : i ≤ j.castSucc) :
        leftover other labels (findAfter step start (Function.update stop j round)) i =
          leftover other labels (findAfter step start stop) i :=
      leftover_congr fun l hl => same l fun h => absurd (h ▸ hl) (not_lt.mpr hi)
    refine ⟨Function.update stop j round, fun l => ?_, ?_⟩
    · obtain rfl | h := eq_or_ne l j
      · rwa [Function.update_self]
      · rw [Function.update_of_ne h]; exact stop_late l
    · filter_upwards [good, all] with other hgood hall
      have own := hgood _ hall.2
      have unit : trained other labels (findAfter step start (Function.update stop j round)) j =
          scaled other (leftover other labels (findAfter step start stop) j.castSucc)
            ((step (seen other (leftover other labels (findAfter step start stop) j.castSucc)))^[
              round] (start j)) := by
        rw [trained, same_left other _ le_rfl, findAfter, Function.update_self]
      refine ⟨fun l hl => ?_, ?_⟩
      · obtain rfl | h := eq_or_ne l j
        · rw [unit]; exact own.1
        · have hlj : l.castSucc < j.castSucc := by
            have : l < j := lt_of_le_of_ne (Fin.castSucc_lt_succ_iff.mp hl) h
            simpa using this
          rw [trained, same_left other _ hlj.le, same l h]
          exact hall.1 l hlj
      · rw [leftover_succ, unit, same_left other _ le_rfl]
        exact own.2

/-- **Finite training comes as near to the limits as wanted.** Let every unit be able to stop
(`CanStop`). For every neighbourhood of the layer whose units are trained for ever, and every
`floor`, there are stopping times, none below `floor`, with which the trained layer lies in the
neighbourhood, for all features near the exact ones. -/
theorem exists_stop {features : D → A → ℂ} {labels : D → B → C → ℂ}
    {start : Fin N → ProductUnit A B C} (canStop : ∀ j, CanStop features labels step start j)
    {near : Set (Fin N → ProductUnit A B C)}
    (near_mem : near ∈ 𝓝 (trained features labels (findLimit step start))) (floor : ℕ) :
    ∃ stop : Fin N → ℕ, (∀ j, floor ≤ stop j) ∧ ∀ᶠ other in 𝓝 features,
      trained other labels (findAfter step start stop) ∈ near := by
  rw [nhds_pi, Filter.mem_pi'] at near_mem
  obtain ⟨some, box, box_mem, inside⟩ := near_mem
  obtain ⟨stop, late, all⟩ := exists_stop_before canStop box_mem floor (Fin.last N) Set.univ
    univ_mem
  refine ⟨stop, late, all.mono fun other h => inside fun j _ => ?_⟩
  exact h.1 j (Fin.castSucc_lt_last j)

end Transformer.TwoBases.SelfFound
