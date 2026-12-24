module

public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.MeasureTheory.Constructions.Pi
public import Transformer.TwoBases.SelfFound.Defs

/-!
# Product units trained one after another on what is left of the labels

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the model of `Defs`. This file says what the training does. Nothing here names a
character, a wave or a power.

A layer sees a table of labels: a number for each datum, each second input and each answer. The
first input of a unit is read through `features`: in the first layer they are the numerator, one
channel for each remainder, in the second layer they are the outputs of the frozen first layer.

* `contribution` is what one product unit adds to the scores.
* `seen` is the table left to learn, gathered in the channels of the first input. The pairing of a
  unit with it, `correlation`, is the correlation of the unit with the residual.
* A round of `alternate` sets the function of the answer, the function of the first input and the
  function of the second input, in this order, each to the function of size `1` with the largest
  correlation while the other two are held; the rule `alternation` repeats it.
* `scaled` gives a unit its best scale, the one that leaves the least squares
  (`scaled_leaves_least_squares` in `TrainingScale`).
* `leftover` and `trained` are the residual and the units of a layer whose units are trained one
  after another, unit `j` by the rule `find j` on what the units before it left.
* `findAfter` stops the training of unit `j` after `stop j` rounds, `findLimit` trains it to the
  end.

What is chosen by hand: complex weights, units that multiply, one unit after another, and that
every label of the table is seen. What is not chosen: which functions the units compute.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate

variable {A B C D : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D]

/-- A product unit: a function of the first input, one of the second and one of the answer. -/
abbrev ProductUnit (A B C : Type*) := (A → ℂ) × (B → ℂ) × (C → ℂ)

/-- A rule that trains one unit: from the table that the unit sees and its start, the unit after
each number of rounds. -/
abbrev Rule (A B C : Type*) :=
  (A → B → C → ℂ) → ProductUnit A B C → ℕ → ProductUnit A B C

/-- What one unit adds to the scores. The first input is read through the features. -/
def contribution (features : D → A → ℂ) (unit : ProductUnit A B C) (datum : D) (second : B)
    (answer : C) : ℂ :=
  (∑ i, unit.1 i * features datum i) * unit.2.1 second * unit.2.2 answer

/-- The residual, gathered in the channels of the first input. -/
def seen (features : D → A → ℂ) (residual : D → B → C → ℂ) (channel : A) (second : B)
    (answer : C) : ℂ :=
  ∑ datum, conj (features datum channel) * residual datum second answer

/-- The correlation of a unit with a table. -/
def correlation (table : A → B → C → ℂ) (unit : ProductUnit A B C) : ℝ :=
  (∑ i, ∑ b, ∑ c, conj (table i b c) * (unit.1 i * unit.2.1 b * unit.2.2 c)).re

/-- The function scaled to size `1`; the zero function stays. -/
noncomputable def normalized (function : A → ℂ) : A → ℂ :=
  ((size function)⁻¹ : ℂ) • function

/-- The correlation as a function of the answer, before it is scaled to size `1`. -/
def pullAnswer (table : A → B → C → ℂ) (left : A → ℂ) (right : B → ℂ) (answer : C) : ℂ :=
  ∑ i, ∑ b, table i b answer * (conj (left i) * conj (right b))

/-- The correlation as a function of the first input, before it is scaled to size `1`. -/
def pullLeft (table : A → B → C → ℂ) (right : B → ℂ) (out : C → ℂ) (channel : A) : ℂ :=
  ∑ b, ∑ c, table channel b c * (conj (right b) * conj (out c))

/-- The correlation as a function of the second input, before it is scaled to size `1`. -/
def pullRight (table : A → B → C → ℂ) (left : A → ℂ) (out : C → ℂ) (second : B) : ℂ :=
  ∑ i, ∑ c, table i second c * (conj (left i) * conj (out c))

/-- One round of training of one unit: the function of the answer, that of the first input and that
of the second input are set in turn to the best function of size `1` for the other two. -/
noncomputable def alternate (table : A → B → C → ℂ) (unit : ProductUnit A B C) :
    ProductUnit A B C :=
  let out := normalized (pullAnswer table unit.1 unit.2.1)
  let left := normalized (pullLeft table unit.2.1 out)
  (left, normalized (pullRight table left out), out)

/-- The rule that repeats the round `alternate`. -/
noncomputable def alternation : Rule A B C :=
  fun table start round => (alternate table)^[round] start

/-- The scale of a unit that leaves the least squares of the residual
(`scaled_leaves_least_squares`). -/
noncomputable def bestScale (features : D → A → ℂ) (residual : D → B → C → ℂ)
    (unit : ProductUnit A B C) : ℂ :=
  (∑ d, ∑ b, ∑ c, conj (contribution features unit d b c) * residual d b c) /
    ∑ d, ∑ b, ∑ c, conj (contribution features unit d b c) * contribution features unit d b c

/-- The unit with its best scale, written into the function of the answer. -/
noncomputable def scaled (features : D → A → ℂ) (residual : D → B → C → ℂ)
    (unit : ProductUnit A B C) : ProductUnit A B C :=
  (unit.1, unit.2.1, bestScale features residual unit • unit.2.2)

variable {width : ℕ}

/-- What the units before `j` left of the labels, when unit `j` is found by the rule `find j` from
the table that it sees. -/
noncomputable def leftover (features : D → A → ℂ) (labels : D → B → C → ℂ)
    (find : Fin width → (A → B → C → ℂ) → ProductUnit A B C) : Fin (width + 1) → D → B → C → ℂ :=
  Fin.induction labels fun j residual =>
    residual - contribution features (scaled features residual (find j (seen features residual)))

/-- The units of a layer that is trained one unit after another. -/
noncomputable def trained (features : D → A → ℂ) (labels : D → B → C → ℂ)
    (find : Fin width → (A → B → C → ℂ) → ProductUnit A B C) (j : Fin width) : ProductUnit A B C :=
  scaled features (leftover features labels find j.castSucc)
    (find j (seen features (leftover features labels find j.castSucc)))

/-- Unit `j` starts at `start j` and is trained for `stop j` rounds of the rule. -/
def findAfter (rule : Rule A B C) (start : Fin width → ProductUnit A B C) (stop : Fin width → ℕ)
    (j : Fin width) (table : A → B → C → ℂ) : ProductUnit A B C :=
  rule table (start j) (stop j)

/-- Unit `j` starts at `start j` and is trained to the end: the limit of its run. -/
noncomputable def findLimit (rule : Rule A B C) (start : Fin width → ProductUnit A B C)
    (j : Fin width) (table : A → B → C → ℂ) : ProductUnit A B C :=
  limUnder atTop (rule table (start j))

lemma leftover_succ (features : D → A → ℂ) (labels : D → B → C → ℂ)
    (find : Fin width → (A → B → C → ℂ) → ProductUnit A B C) (j : Fin width) :
    leftover features labels find j.succ = leftover features labels find j.castSucc -
      contribution features (trained features labels find j) := rfl

/-- What is left before a unit depends on the units before it alone. -/
lemma leftover_congr {features : D → A → ℂ} {labels : D → B → C → ℂ}
    {find other : Fin width → (A → B → C → ℂ) → ProductUnit A B C} {i : Fin (width + 1)}
    (same : ∀ l : Fin width, l.castSucc < i → find l = other l) :
    leftover features labels find i = leftover features labels other i := by
  induction i using Fin.induction with
  | zero => rfl
  | succ j ih =>
    have before := ih fun l hl => same l (hl.trans Fin.castSucc_lt_succ)
    rw [leftover_succ, leftover_succ, trained, trained, before, same j Fin.castSucc_lt_succ]

/-- The labels are what the trained units reproduce and what they leave. -/
theorem sum_contribution_add_leftover (features : D → A → ℂ) (labels : D → B → C → ℂ)
    (find : Fin width → (A → B → C → ℂ) → ProductUnit A B C) :
    ∑ j, contribution features (trained features labels find j) +
      leftover features labels find (Fin.last width) = labels := by
  have h (i : Fin (width + 1)) : ∑ j : Fin width with j.castSucc < i,
      contribution features (trained features labels find j) + leftover features labels find i =
        labels := by
    induction i using Fin.induction with
    | zero => simp [leftover]
    | succ i ih =>
      have split : (univ.filter fun j : Fin width => j.castSucc < i.succ) =
          insert i (univ.filter fun j : Fin width => j.castSucc < i.castSucc) := by
        ext j
        simp only [mem_filter, mem_univ, true_and, mem_insert, Fin.lt_def, Fin.ext_iff,
          Fin.val_succ, Fin.val_castSucc]
        omega
      rw [split, sum_insert (by simp), leftover_succ]
      refine Eq.trans ?_ ih
      abel
  simpa [Fin.castSucc_lt_last] using h (Fin.last width)

end Transformer.TwoBases.SelfFound
