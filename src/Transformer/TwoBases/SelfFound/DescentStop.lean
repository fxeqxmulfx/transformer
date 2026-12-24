module

public import Transformer.TwoBases.SelfFound.DescentLayer

/-!
# Finitely many steps on the data come as near to the limits as wanted

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of `DescentLayer`.

`exists_stop_on_data`: when the run of every unit converges, there are numbers of steps, as large as
wanted, with which all units of the layer come as near to their limits as wanted, and small errors
in the features do no harm.

The second layer of `a / b + c` needs this with errors in the features: it reads a first layer that
was trained for finitely many steps, so its features are only near the exact ones, and nothing says
that they are orthogonal. The steps are those of the squared error on the data with the features as
they are. Nothing is asked of the features near the exact ones, for a run of a fixed length is
continuous in the features and the residual (`continuous_iterate_dataDescend`).

The numbers of steps are chosen from the last unit to the first, as in `TrainingFinite`. That every
longer training comes as near is not claimed.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology

variable {A B C D : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D] {width : ℕ}
  {features : D → A → ℂ} {labels : D → B → C → ℂ} {number : Fin width → ℕ}
  {start : Fin width → ProductUnit A B C}

/-- The run of unit `j` in the training to the end, on the residual that the units before it leave.
-/
noncomputable def runOnData (features : D → A → ℂ) (labels : D → B → C → ℂ) (number : Fin width → ℕ)
    (start : Fin width → ProductUnit A B C) (j : Fin width) (step : ℕ) : ProductUnit A B C :=
  (dataDescend (1 / ((number j : ℝ) + 1)) features
    (leftOnData features labels (descendToTheEnd number start) j.castSucc))^[step] (start j)

omit [Fintype B] [Fintype C] [Fintype D] in
/-- One unit more: when the run of a unit converges and the residual that it gets is near the one in
question, so are the unit after some number of steps and what it leaves. -/
private lemma exists_step {run : ℕ → (D → A → ℂ) → (D → B → C → ℂ) → ProductUnit A B C}
    (continuous : ∀ step, Continuous fun input : (D → A → ℂ) × (D → B → C → ℂ) =>
      run step input.1 input.2) {residual : D → B → C → ℂ} {limit : ProductUnit A B C}
    (tends : Tendsto (fun step => run step features residual) atTop (𝓝 limit))
    {near : Set (ProductUnit A B C)} {left : Set (D → B → C → ℂ)} (near_mem : near ∈ 𝓝 limit)
    (left_mem : left ∈ 𝓝 (residual - contribution features limit)) (floor : ℕ) :
    ∃ step ≥ floor, ∃ before ∈ 𝓝 residual, ∀ᶠ other in 𝓝 features, ∀ rest ∈ before,
      run step other rest ∈ near ∧ rest - contribution other (run step other rest) ∈ left := by
  have unit : Continuous fun input : (D → A → ℂ) × (D → B → C → ℂ) × ProductUnit A B C =>
      input.2.2 := by fun_prop
  have remains : Continuous fun input : (D → A → ℂ) × (D → B → C → ℂ) × ProductUnit A B C =>
      input.2.1 - contribution input.1 input.2.2 := by
    unfold contribution
    fun_prop
  have both := ((unit.continuousAt (x := (features, residual, limit)).eventually near_mem).and
    (remains.continuousAt (x := (features, residual, limit)).eventually left_mem)).eventually_nhds
  have along : Tendsto (fun step => (features, residual, run step features residual)) atTop
      (𝓝 (features, residual, limit)) :=
    tendsto_const_nhds.prodMk_nhds (tendsto_const_nhds.prodMk_nhds tends)
  obtain ⟨step, close, late⟩ :=
    ((along.eventually both).and (eventually_ge_atTop floor)).exists
  have input : Continuous fun input : (D → A → ℂ) × (D → B → C → ℂ) =>
      (input.1, input.2, run step input.1 input.2) :=
    continuous_fst.prodMk (continuous_snd.prodMk (continuous step))
  have near_input := (input.continuousAt (x := (features, residual))).eventually close
  rw [nhds_prod_eq] at near_input
  obtain ⟨first, first_mem, before, before_mem, all⟩ := mem_prod_iff.mp near_input
  refine ⟨step, late, before, before_mem, ?_⟩
  filter_upwards [first_mem] with other hother rest hrest
  exact all (Set.mk_mem_prod hother hrest)

/-- The units before `i` are brought near their limits, and so is what they leave. -/
private lemma exists_stop_before
    (tends : ∀ j, Tendsto (runOnData features labels number start j) atTop
      (𝓝 (trainedOnData features labels (descendToTheEnd number start) j)))
    {near : Fin width → Set (ProductUnit A B C)}
    (near_mem : ∀ j, near j ∈ 𝓝 (trainedOnData features labels (descendToTheEnd number start) j))
    (floor : ℕ) (i : Fin (width + 1)) :
    ∀ left ∈ 𝓝 (leftOnData features labels (descendToTheEnd number start) i),
      ∃ stop : Fin width → ℕ, (∀ j, floor ≤ stop j) ∧ ∀ᶠ other in 𝓝 features,
        (∀ j : Fin width, j.castSucc < i →
          trainedOnData other labels (descendFor number stop start) j ∈ near j) ∧
          leftOnData other labels (descendFor number stop start) i ∈ left := by
  induction i using Fin.induction with
  | zero =>
    intro left left_mem
    refine ⟨fun _ => floor, fun _ => le_rfl, Eventually.of_forall fun other =>
      ⟨fun j h => absurd h (Fin.not_lt_zero _), ?_⟩⟩
    exact mem_of_mem_nhds left_mem
  | succ j ih =>
    intro left left_mem
    obtain ⟨step, late, before, before_mem, good⟩ :=
      exists_step (run := fun step features residual =>
          (dataDescend (1 / ((number j : ℝ) + 1)) features residual)^[step] (start j))
        (residual := leftOnData features labels (descendToTheEnd number start) j.castSucc)
        (continuous_iterate_dataDescend _ (start j)) (tends j) (near_mem j) left_mem floor
    obtain ⟨stop, stop_late, all⟩ := ih before before_mem
    have same (l : Fin width) (hl : l ≠ j) :
        descendFor (D := D) number (Function.update stop j step) start l =
          descendFor number stop start l := by
      funext features residual
      rw [descendFor, descendFor, Function.update_of_ne hl]
    have same_left (other : D → A → ℂ) (i : Fin (width + 1)) (hi : i ≤ j.castSucc) :
        leftOnData other labels (descendFor number (Function.update stop j step) start) i =
          leftOnData other labels (descendFor number stop start) i :=
      leftOnData_congr fun l hl => same l fun h => absurd (h ▸ hl) (not_lt.mpr hi)
    refine ⟨Function.update stop j step, fun l => ?_, ?_⟩
    · obtain rfl | h := eq_or_ne l j
      · rwa [Function.update_self]
      · rw [Function.update_of_ne h]; exact stop_late l
    · filter_upwards [good, all] with other hgood hall
      have own := hgood _ hall.2
      have unit : trainedOnData other labels (descendFor number (Function.update stop j step) start)
          j = (dataDescend (1 / ((number j : ℝ) + 1)) other (leftOnData other labels
            (descendFor number stop start) j.castSucc))^[step] (start j) := by
        rw [trainedOnData, same_left other _ le_rfl, descendFor, Function.update_self]
      refine ⟨fun l hl => ?_, ?_⟩
      · obtain rfl | h := eq_or_ne l j
        · rw [unit]; exact own.1
        · have hlj : l.castSucc < j.castSucc := by
            have : l < j := lt_of_le_of_ne (Fin.castSucc_lt_succ_iff.mp hl) h
            simpa using this
          rw [trainedOnData, same_left other _ hlj.le, same l h]
          exact hall.1 l hlj
      · rw [leftOnData_succ, unit, same_left other _ le_rfl]
        exact own.2

/-- **Finitely many steps come as near to the limits as wanted**, for all features near the exact
ones. -/
theorem exists_stop_on_data
    (tends : ∀ j, Tendsto (runOnData features labels number start j) atTop
      (𝓝 (trainedOnData features labels (descendToTheEnd number start) j)))
    {near : Set (Fin width → ProductUnit A B C)}
    (near_mem : near ∈ 𝓝 (trainedOnData features labels (descendToTheEnd number start)))
    (floor : ℕ) :
    ∃ stop : Fin width → ℕ, (∀ j, floor ≤ stop j) ∧ ∀ᶠ other in 𝓝 features,
      trainedOnData other labels (descendFor number stop start) ∈ near := by
  rw [nhds_pi, Filter.mem_pi'] at near_mem
  obtain ⟨some, box, box_mem, inside⟩ := near_mem
  obtain ⟨stop, late, all⟩ := exists_stop_before tends box_mem floor (Fin.last width) Set.univ
    univ_mem
  exact ⟨stop, late, all.mono fun other h => inside fun j _ => h.1 j (Fin.castSucc_lt_last j)⟩

/-- A unit without weights stays where it is, and so its run converges. -/
example :=
  let features : Fin 8 → Fin 1 → ℂ := fun _ _ => 1
  let labels : Fin 8 → Fin 1 → Fin 1 → ℂ := fun _ _ _ => 1
  exists_stop_on_data (width := 1) (features := features) (labels := labels) (number := fun _ => 0)
    (start := fun _ => 0)
    (fun j => by
      have rest (residual : Fin 8 → Fin 1 → Fin 1 → ℂ) (step : ℕ) :
          (dataDescend (1 / (((0 : ℕ) : ℝ) + 1)) features residual)^[step] 0 = 0 :=
        Function.iterate_fixed (by
          simp [dataDescend, dataGradient, unitGradient, gather, readThrough, pullLeft, pullRight,
            pullAnswer, funext_iff, Prod.ext_iff]) step
      have still :
          trainedOnData features labels (descendToTheEnd (fun _ => 0) fun _ => 0) j = 0 := by
        simp only [trainedOnData, descendToTheEnd, rest]
        exact tendsto_const_nhds.limUnder_eq
      rw [still]
      exact tendsto_const_nhds.congr fun step => (rest _ step).symm) univ_mem 5

end Transformer.TwoBases.SelfFound
