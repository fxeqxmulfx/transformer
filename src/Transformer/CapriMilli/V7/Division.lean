module

public import Mathlib.Tactic

/-!
# The paired division experiment

Field Notes, *Capri-Milli v7. Leave out one seed and the winner changes*,
“Which run decides the winner?”. The observations are data transcribed
from the pass sweep in `experiments/capri_milli_v7/README.md`. The sweep
uses 160,000 updates and decay 0.1. The proofs check arithmetic on those
observations. They do not verify GPU execution or predict a new seed.

Each split contains 500 hidden quotient/shift pairs and 96 realizations
of each pair, making all denominators equal. Comparing counts is therefore
equivalent to comparing the corresponding equally weighted accuracies.
-/

@[expose] public section

namespace Transformer.CapriMilli.V7.Division

/-- Each count is bounded above by the size of the hidden split. -/
abbrev Count := Fin (500 * 96 + 1)

structure Counts where
  direct : Count
  normalized : Count

/-- Rows are paired by seed, in the order 100, 101 and 102. -/
structure Trials where
  first : Counts
  middle : Counts
  last : Counts

/-- Pass counts for which the complete frozen-checkpoint sweep was recorded. -/
inductive Depth where
  | one
  | three
  | five
  | seven
  | ten

/-- The complete count table from “Paired division results at update
160,000”. Within each pair B3 is first, Norm-E second. -/
def observed : Depth → Trials
  | .one => ⟨⟨47971, 47913⟩, ⟨47417, 541⟩, ⟨5013, 44990⟩⟩
  | .three => ⟨⟨47999, 47967⟩, ⟨47668, 562⟩, ⟨21419, 47173⟩⟩
  | .five => ⟨⟨48000, 47971⟩, ⟨47666, 561⟩, ⟨22108, 47174⟩⟩
  | .seven => ⟨⟨48000, 47970⟩, ⟨47666, 561⟩, ⟨22278, 47179⟩⟩
  | .ten => ⟨⟨48000, 47970⟩, ⟨47665, 561⟩, ⟨22252, 47180⟩⟩

def Counts.margin (counts : Counts) : ℤ :=
  (counts.direct.val : ℤ) - counts.normalized.val

def Trials.margin (trials : Trials) : ℤ :=
  trials.first.margin + trials.middle.margin + trials.last.margin

/-- Retain one pair per seed other than the excluded index. -/
def Trials.excluding (trials : Trials) (excluded : Fin 3) : ℤ :=
  match excluded with
  | 0 => trials.middle.margin + trials.last.margin
  | 1 => trials.first.margin + trials.last.margin
  | 2 => trials.first.margin + trials.middle.margin

def Trials.pair (trials : Trials) (index : Fin 3) : Counts :=
  match index with
  | 0 => trials.first
  | 1 => trials.middle
  | 2 => trials.last

/-- Field Notes, “Which run decides the winner?”. For a positive pooled
lead, removing a seed reverses the winner exactly when that seed's own
signed lead exceeds the pooled one. This applies to arbitrary counts. -/
theorem reversal_criterion (trials : Trials) (excluded : Fin 3) :
    (0 < trials.margin ∧ trials.excluding excluded < 0) ↔
      (0 < trials.margin ∧ trials.margin < (trials.pair excluded).margin) := by
  fin_cases excluded <;> simp only [Trials.margin, Trials.excluding, Trials.pair] <;> omega

/-- Field Notes, “Which run decides the winner?”. Net leads in the full
comparison and all three two-seed comparisons at the primary depth. -/
theorem five_pass_margins :
    (observed .five).margin = 22068 ∧
    (observed .five).excluding 0 = 22039 ∧
    (observed .five).excluding 1 = -25037 ∧
    (observed .five).excluding 2 = 47134 := by
  decide

/-- Field Notes, interactive pass sweep. At each measured depth the full
table favors B3. Only removing seed 101 gives Norm-E a strict lead.
The domain consists of all five measured budgets, including extrapolation. -/
theorem unique_reversal (depth : Depth) (excluded : Fin 3) :
    0 < (observed depth).margin ∧
      ((observed depth).excluding excluded < 0 ↔ excluded = 1) := by
  cases depth <;> fin_cases excluded <;> decide

/-- Field Notes, “Should we give the model more time to think or more time
to learn?”. Compare the largest improvement over five frozen passes on
B3 seed 102 with the improvement at 240,000 updates (33,351 correct).
This is a count comparison at different costs. -/
theorem continued_training (depth : Depth) :
    let baseline := (observed .five).last.direct.val
    (observed depth).last.direct.val ≤ baseline + 170 ∧
    (observed .seven).last.direct.val = baseline + 170 ∧
    33351 = baseline + 11243 := by
  cases depth <;> decide

/-- Field Notes, “Did weight decay hold Norm-E back?”. On the only
completed pair at decay 0.01, the change in training count is positive
and the change in hidden count is negative. -/
theorem decay_counts :
    108650 = 68622 + 40028 ∧ (observed .five).middle.normalized.val = 459 + 102 := by
  decide

end Transformer.CapriMilli.V7.Division
