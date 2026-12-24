module

public import Transformer.TwoBases.SelfFound.DescentRest

/-!
# A layer whose units descend the error on the data one after another

Source: the question whether product units find the two bases of `a / b + c` by themselves. The
training of `TrainingDefs` is repeated here for gradient descent on the data.

The units are trained one after another. Unit `j` gets the residual that the units before it leave
(`leftOnData`), and every step moves its three functions against the gradient of half the squared
error on the data. This is the error of the whole layer built so far, on all data
(`dataError_leftOnData`), with the units before `j` held fixed and those after it not there yet.
No unit is rescaled when its training ends, and there is no weight decay.

* `descendToTheEnd` trains each unit to the limit of its run and `descendFor` for finitely many
  steps, both with one constant rate `1 / (number j + 1)` for each unit.
* `trainedOnData_eq`: when the units end at rest, this training leaves what `leftover` and `trained`
  of `TrainingDefs` describe, for the rescaling there does nothing to a unit at rest
  (`scaled_eq_self`). So the theorems on layers there apply.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate

variable {A B C D : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D] {width : ℕ}

/-- What the units before `j` leave of the labels, when unit `j` is trained by `find j` on the
features and the residual that it gets. -/
noncomputable def leftOnData (features : D → A → ℂ) (labels : D → B → C → ℂ)
    (find : Fin width → (D → A → ℂ) → (D → B → C → ℂ) → ProductUnit A B C) :
    Fin (width + 1) → D → B → C → ℂ :=
  Fin.induction labels fun j residual => residual - contribution features (find j features residual)

/-- The units of a layer that is trained one unit after another on the data. -/
noncomputable def trainedOnData (features : D → A → ℂ) (labels : D → B → C → ℂ)
    (find : Fin width → (D → A → ℂ) → (D → B → C → ℂ) → ProductUnit A B C) (j : Fin width) :
    ProductUnit A B C :=
  find j features (leftOnData features labels find j.castSucc)

/-- Unit `j` starts at `start j` and is trained by gradient descent on the data with the constant
rate `1 / (number j + 1)` to the end: the limit of its run. -/
noncomputable def descendToTheEnd (number : Fin width → ℕ) (start : Fin width → ProductUnit A B C)
    (j : Fin width) (features : D → A → ℂ) (residual : D → B → C → ℂ) : ProductUnit A B C :=
  limUnder atTop fun step =>
    (dataDescend (1 / ((number j : ℝ) + 1)) features residual)^[step] (start j)

/-- Unit `j` starts at `start j` and is trained by `stop j` steps of gradient descent on the data
with the constant rate `1 / (number j + 1)`. -/
noncomputable def descendFor (number stop : Fin width → ℕ) (start : Fin width → ProductUnit A B C)
    (j : Fin width) (features : D → A → ℂ) (residual : D → B → C → ℂ) : ProductUnit A B C :=
  (dataDescend (1 / ((number j : ℝ) + 1)) features residual)^[stop j] (start j)

variable {features : D → A → ℂ} {labels : D → B → C → ℂ}
  {find other : Fin width → (D → A → ℂ) → (D → B → C → ℂ) → ProductUnit A B C}

omit [Fintype B] [Fintype C] [Fintype D] in
lemma leftOnData_succ (features : D → A → ℂ) (labels : D → B → C → ℂ)
    (find : Fin width → (D → A → ℂ) → (D → B → C → ℂ) → ProductUnit A B C) (j : Fin width) :
    leftOnData features labels find j.succ = leftOnData features labels find j.castSucc -
      contribution features (trainedOnData features labels find j) := rfl

omit [Fintype B] [Fintype C] [Fintype D] in
/-- What is left before a unit depends on the units before it alone. -/
lemma leftOnData_congr {i : Fin (width + 1)}
    (same : ∀ l : Fin width, l.castSucc < i → find l = other l) :
    leftOnData features labels find i = leftOnData features labels other i := by
  induction i using Fin.induction with
  | zero => rfl
  | succ j ih =>
    have before := ih fun l hl => same l (hl.trans Fin.castSucc_lt_succ)
    rw [leftOnData_succ, leftOnData_succ, trainedOnData, trainedOnData, before,
      same j Fin.castSucc_lt_succ]

omit [Fintype B] [Fintype C] [Fintype D] in
/-- The residual is the labels less what the units before add to the scores. -/
lemma leftOnData_eq (features : D → A → ℂ) (labels : D → B → C → ℂ)
    (find : Fin width → (D → A → ℂ) → (D → B → C → ℂ) → ProductUnit A B C) (i : Fin (width + 1)) :
    leftOnData features labels find i = labels - ∑ l : Fin width with l.castSucc < i,
      contribution features (trainedOnData features labels find l) := by
  induction i using Fin.induction with
  | zero => simp [leftOnData]
  | succ j ih =>
    have split : (univ.filter fun l : Fin width => l.castSucc < j.succ) =
        insert j (univ.filter fun l : Fin width => l.castSucc < j.castSucc) := by
      ext l
      simp only [mem_filter, mem_univ, true_and, mem_insert, Fin.lt_def, Fin.ext_iff,
        Fin.val_succ, Fin.val_castSucc]
      omega
    rw [split, sum_insert (by simp), leftOnData_succ, ih]
    abel

/-- **What a unit descends is the squared error of the layer built so far, on all data**: half the
sum of the squared distances between the labels and the scores of the units before it and of the
unit itself. -/
theorem dataError_leftOnData (features : D → A → ℂ) (labels : D → B → C → ℂ)
    (find : Fin width → (D → A → ℂ) → (D → B → C → ℂ) → ProductUnit A B C) (j : Fin width)
    (unit : ProductUnit A B C) :
    dataError features (leftOnData features labels find j.castSucc) unit =
      1 / 2 * ∑ d, ∑ b, ∑ c, ‖labels d b c -
        (∑ l : Fin width with l < j, contribution features (trainedOnData features labels find l)
          d b c + contribution features unit d b c)‖ ^ 2 := by
  simp only [dataError, leftOnData_eq, Fin.castSucc_lt_castSucc_iff, Pi.sub_apply, Finset.sum_apply,
    sub_sub]

/-- **When the units end at rest, no rescaling is missed.** Let every unit end where `rule` ends on
the table that it sees, at a point where the gradient on the data is zero. Then the training on the
data leaves the residuals and the units of `leftover` and `trained`. -/
theorem trainedOnData_eq {rule : Fin width → (A → B → C → ℂ) → ProductUnit A B C}
    (same : ∀ j residual, find j features residual = rule j (seen features residual))
    (rest : ∀ j, dataGradient features (leftover features labels rule j.castSucc)
      (rule j (seen features (leftover features labels rule j.castSucc))) = 0)
    (writes : ∀ j, Writes features
      (rule j (seen features (leftover features labels rule j.castSucc)))) :
    leftOnData features labels find = leftover features labels rule ∧
      trainedOnData features labels find = trained features labels rule := by
  have own (j : Fin width) : trained features labels rule j =
      rule j (seen features (leftover features labels rule j.castSucc)) :=
    scaled_eq_self (rest j) (writes j)
  have left (i : Fin (width + 1)) :
      leftOnData features labels find i = leftover features labels rule i := by
    induction i using Fin.induction with
    | zero => rfl
    | succ j ih => rw [leftOnData_succ, leftover_succ, trainedOnData, same, own, ih]
  exact ⟨funext left, funext fun j => by rw [trainedOnData, same, own, left]⟩

/-- One unit that reproduces eight equal labels, whose data share one channel. -/
example := trainedOnData_eq (width := 1) (features := fun (_ : Fin 8) (_ : Fin 1) => 1)
  (labels := fun _ (_ _ : Fin 1) => 1) (find := fun _ _ _ => (1, 1, 1))
  (rule := fun _ _ => (1, 1, 1)) (fun _ _ => rfl)
  (fun j => by
    simp [Subsingleton.elim j 0, leftover, dataGradient, unitGradient, gather, readThrough,
      pullLeft, pullRight, pullAnswer, size, funext_iff, Prod.ext_iff])
  (fun _ => by simp [Writes, contribution])

end Transformer.TwoBases.SelfFound
