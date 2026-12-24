module

public import Transformer.TwoBases.SelfFound.TrainingMeasurable
public import Transformer.TwoBases.SelfFound.TrainingReady

/-!
# A run of a fixed length is continuous in the table

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
rule `alternation` of `TrainingDefs`.

A round of `alternate` is measurable everywhere (`measurable_alternation`), and continuous wherever
no function of the new unit is zero (`continuousAt_alternate`). From a ready start on a table of
`TrainingForm` this holds at every round, so the unit after any fixed number of rounds is
continuous in the table (`Ready.continuousAt_alternation`). That is what lets a training of finite
length replace the limits: a small error of the units before a unit makes a small error in it.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix MeasureTheory Filter Topology
open scoped ComplexConjugate

variable {A B C I : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype I] [DecidableEq I]

section Rounds

omit [Fintype I] [DecidableEq I]

omit [Fintype C] in
lemma continuous_pullAnswer : Continuous fun input : (A → B → C → ℂ) × (A → ℂ) × (B → ℂ) =>
    pullAnswer input.1 input.2.1 input.2.2 := by
  unfold pullAnswer
  fun_prop

omit [Fintype A] in
lemma continuous_pullLeft : Continuous fun input : (A → B → C → ℂ) × (B → ℂ) × (C → ℂ) =>
    pullLeft input.1 input.2.1 input.2.2 := by
  unfold pullLeft
  fun_prop

omit [Fintype B] in
lemma continuous_pullRight : Continuous fun input : (A → B → C → ℂ) × (A → ℂ) × (C → ℂ) =>
    pullRight input.1 input.2.1 input.2.2 := by
  unfold pullRight
  fun_prop

omit [Fintype B] [Fintype C] in
lemma measurable_normalized : Measurable (normalized : (A → ℂ) → A → ℂ) :=
  (Complex.measurable_ofReal.comp continuous_size.measurable).inv.smul measurable_id

section Measurable

variable {X : Type*} [MeasurableSpace X] {table : X → A → B → C → ℂ} {left : X → A → ℂ}
  {right : X → B → ℂ} {out : X → C → ℂ}

omit [Fintype B] [Fintype C] in
lemma _root_.Measurable.normalized (measurable : Measurable left) :
    Measurable fun input => SelfFound.normalized (left input) :=
  measurable_normalized.comp measurable

omit [Fintype C] in
lemma _root_.Measurable.pullAnswer (tables : Measurable table) (lefts : Measurable left)
    (rights : Measurable right) :
    Measurable fun input => SelfFound.pullAnswer (table input) (left input) (right input) := by
  unfold SelfFound.pullAnswer
  fun_prop

omit [Fintype A] in
lemma _root_.Measurable.pullLeft (tables : Measurable table) (rights : Measurable right)
    (outs : Measurable out) :
    Measurable fun input => SelfFound.pullLeft (table input) (right input) (out input) := by
  unfold SelfFound.pullLeft
  fun_prop

omit [Fintype B] in
lemma _root_.Measurable.pullRight (tables : Measurable table) (lefts : Measurable left)
    (outs : Measurable out) :
    Measurable fun input => SelfFound.pullRight (table input) (left input) (out input) := by
  unfold SelfFound.pullRight
  fun_prop

end Measurable

/-- A round is measurable in the table and the unit together. -/
theorem measurable_alternate :
    Measurable fun input : (A → B → C → ℂ) × ProductUnit A B C => alternate input.1 input.2 := by
  have table : Measurable fun input : (A → B → C → ℂ) × ProductUnit A B C => input.1 :=
    measurable_fst
  have right : Measurable fun input : (A → B → C → ℂ) × ProductUnit A B C => input.2.2.1 :=
    measurable_snd.snd.fst
  have out := (table.pullAnswer measurable_snd.fst right).normalized
  have left := (table.pullLeft right out).normalized
  exact left.prodMk ((table.pullRight left out).normalized.prodMk out)

omit [Fintype B] [Fintype C] in
lemma ne_zero_of_normalized {function : A → ℂ} (h : normalized function ≠ 0) : function ≠ 0 :=
  fun zero => h (by rw [zero, normalized, smul_zero])

omit [Fintype B] [Fintype C] in
lemma _root_.ContinuousAt.normalized {X : Type*} [TopologicalSpace X] {function : X → A → ℂ}
    {point : X} (continuous : ContinuousAt function point)
    (nonzero : SelfFound.normalized (function point) ≠ 0) :
    ContinuousAt (fun other => SelfFound.normalized (function other)) point :=
  ContinuousAt.comp (g := SelfFound.normalized)
    (continuousAt_normalized (ne_zero_of_normalized nonzero)) continuous

private lemma continuousAt_apply {X Y Z : Type*} [TopologicalSpace X] [TopologicalSpace Y]
    [TopologicalSpace Z] {outer : Y → Z} {inner : X → Y} {point : X} (continuous : Continuous outer)
    (continuousAt : ContinuousAt inner point) :
    ContinuousAt (fun other => outer (inner other)) point :=
  continuous.continuousAt.comp continuousAt

/-- A round is continuous where the functions of the new unit are not zero. -/
lemma continuousAt_alternate {table : A → B → C → ℂ} {unit : ProductUnit A B C}
    (left_ne : (alternate table unit).1 ≠ 0) (right_ne : (alternate table unit).2.1 ≠ 0)
    (out_ne : (alternate table unit).2.2 ≠ 0) :
    ContinuousAt (fun input : (A → B → C → ℂ) × ProductUnit A B C => alternate input.1 input.2)
      (table, unit) := by
  simp only [alternate] at left_ne right_ne out_ne ⊢
  have rawOut : Continuous fun input : (A → B → C → ℂ) × ProductUnit A B C =>
      pullAnswer input.1 input.2.1 input.2.2.1 := by
    unfold pullAnswer
    fun_prop
  have out : ContinuousAt (fun input : (A → B → C → ℂ) × ProductUnit A B C =>
      normalized (pullAnswer input.1 input.2.1 input.2.2.1)) (table, unit) :=
    rawOut.continuousAt.normalized out_ne
  have middle : Continuous fun input : (A → B → C → ℂ) × ProductUnit A B C => input.2.2.1 := by
    fun_prop
  have leftInput : ContinuousAt (fun input : (A → B → C → ℂ) × ProductUnit A B C =>
      (input.1, input.2.2.1, normalized (pullAnswer input.1 input.2.1 input.2.2.1)))
      (table, unit) :=
    continuous_fst.continuousAt.prodMk (middle.continuousAt.prodMk out)
  have left : ContinuousAt (fun input : (A → B → C → ℂ) × ProductUnit A B C =>
      normalized (pullLeft input.1 input.2.2.1
        (normalized (pullAnswer input.1 input.2.1 input.2.2.1)))) (table, unit) :=
    (continuousAt_apply continuous_pullLeft leftInput).normalized left_ne
  have rightInput : ContinuousAt (fun input : (A → B → C → ℂ) × ProductUnit A B C =>
      (input.1, normalized (pullLeft input.1 input.2.2.1
        (normalized (pullAnswer input.1 input.2.1 input.2.2.1))),
        normalized (pullAnswer input.1 input.2.1 input.2.2.1))) (table, unit) :=
    continuous_fst.continuousAt.prodMk (left.prodMk out)
  exact left.prodMk
    (((continuousAt_apply continuous_pullRight rightInput).normalized right_ne).prodMk out)

/-- The table with one place whose label is `1`, and the unit that is `1` there. -/
example := continuousAt_alternate (table := fun _ _ _ : Fin 1 => 1) (unit := (1, 1, 1))
  (by simp [funext_iff, alternate, pullAnswer, pullLeft, normalized, size])
  (by simp [funext_iff, alternate, pullAnswer, pullLeft, pullRight, normalized, size])
  (by simp [funext_iff, alternate, pullAnswer, normalized, size])

/-- A run of any fixed length is measurable in the table and the start together. -/
lemma measurable_alternation (round : ℕ) :
    Measurable fun input : (A → B → C → ℂ) × ProductUnit A B C =>
      alternation input.1 input.2 round :=
  measurable_iterate measurable_alternate round

end Rounds

variable {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {mass gain : ℝ}

private lemma continuousAt_next {X Y : Type*} [TopologicalSpace X] [TopologicalSpace Y]
    {step : X → Y → Y} {before : X → Y} {point : X}
    (now : ContinuousAt (fun input : X × Y => step input.1 input.2) (point, before point))
    (earlier : ContinuousAt before point) : ContinuousAt (fun x => step x (before x)) point :=
  now.comp (f := fun x => (x, before x)) (continuousAt_id.prodMk earlier)

/-- **From a ready start a run of any fixed length is continuous in the table.** -/
theorem Ready.continuousAt_alternation {start : ProductUnit A B A}
    (ready : Ready wave ((gain : ℂ) • formTable wave part) start) (parts : IsParts part)
    (waves : IsOrthogonal wave mass) (gain_pos : 0 < gain) (round : ℕ) :
    ContinuousAt (fun table => alternation table start round)
      ((gain : ℂ) • formTable wave part) := by
  obtain ⟨leader, left_ne, right_ne, -⟩ := (ready_form_iff waves gain_pos start).mp ready
  induction round with
  | zero => exact continuousAt_const
  | succ round ih =>
    unfold alternation at ih ⊢
    obtain ⟨step, first, second, third⟩ :=
      iterate_alternate parts waves gain_pos left_ne right_ne round
    simp only [Function.iterate_succ_apply'] at step ⊢
    have now : ContinuousAt (fun input : (A → B → A → ℂ) × ProductUnit A B A =>
        alternate input.1 input.2) ((gain : ℂ) • formTable wave part,
          (alternate ((gain : ℂ) • formTable wave part))^[round] start) :=
      continuousAt_alternate (by rw [step]; exact normalized_ne_zero first)
        (by rw [step]; exact normalized_ne_zero second)
        (by rw [step]; exact normalized_ne_zero third)
    exact continuousAt_next (before := fun table => (alternate table)^[round] start) now ih

example := (ready_diagonal (0 : Fin 2)).continuousAt_alternation isParts_diagonal
  isOrthogonal_diagonal one_pos 5

end Transformer.TwoBases.SelfFound
