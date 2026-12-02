module

public import Transformer.Rotate90.CapriMini.ProjectedTraining

/-!
# Held-out evaluation for projected capri-mini

Sources are “Inner FFN width at depth 256” and “Projected FFN at depth
three on modular division” in `experiments/rotate90_analytic/README.md`,
and `src/sweep/{depth,report}.rs` in that experiment at `d4daf6c0`.
The exact-real model uses the same score cadence, holdout, argmax tie
rule and perfect-score stopping rule as the projected GPU runs.
The `Reference` namespace supplies shared division data from an earlier
benchmark. The network here uses the projected ReLU block.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Projected

open Grokking.Protocol Landscape.Neural
open scoped BigOperators

variable {cfg : RunConfig}

/-- The held-out half uses the same modular quotient as the training loss,
including the equations with zero numerator. -/
noncomputable def heldoutLogits (s : RunState cfg) (i : Fin 4656) : Token → ℝ :=
  let row := Reference.heldoutRow s.table i
  fun q => logit s.weights row.1 row.2 q cfg.middlePasses

/-- Score the winning class, with equal logits resolved by the smallest token. -/
def heldoutRowCorrect (s : RunState cfg) (i : Fin 4656) : Prop :=
  predict (heldoutLogits s i) = Reference.quotient (Reference.heldoutRow s.table i)

open scoped Classical in
/-- The exact number of correct held-out divisions. -/
noncomputable def heldoutCorrect (s : RunState cfg) : ℕ :=
  (Finset.univ.filter (heldoutRowCorrect s)).card

/-- The native 100% stopping threshold requires every held-out row. -/
theorem heldoutCorrect_eq_full_iff (s : RunState cfg) :
    heldoutCorrect s = 4656 ↔ ∀ i, heldoutRowCorrect s i := by
  classical
  simpa [heldoutCorrect] using Finset.card_filter_eq_iff (s := .univ) (p := heldoutRowCorrect s)

/-- A projected sweep records the full held-out mean cross-entropy. -/
noncomputable def heldoutLoss (s : RunState cfg) : ℝ :=
  (∑ i : Fin 4656,
    crossEntropy (heldoutLogits s i) (Reference.quotient (Reference.heldoutRow s.table i))) / 4656

structure Score where
  correct : ℕ
  loss : ℝ

/-- The initial state, every tenth update and the cap are scheduled.
The schedule describes candidate evaluations before early stopping. -/
def ScheduledAt (cap stepIndex : ℕ) : Prop :=
  stepIndex ≤ cap ∧ (stepIndex % 10 = 0 ∨ stepIndex = cap)

instance (cap stepIndex : ℕ) : Decidable (ScheduledAt cap stepIndex) := by
  unfold ScheduledAt
  infer_instance

/-- The score of an exact-real candidate evaluation, if its state exists. -/
noncomputable def scoreAt (cfg : RunConfig) (stepIndex : ℕ) : Option Score :=
  if ScheduledAt cfg.budget stepIndex then
    (run cfg stepIndex).map fun s => ⟨heldoutCorrect s, heldoutLoss s⟩
  else none

/-- Every available evaluation obeys the cadence and cap in `train_dense`. -/
theorem scheduledAt_of_scoreAt {stepIndex : ℕ} {score : Score}
    (h : scoreAt cfg stepIndex = some score) :
    ScheduledAt cfg.budget stepIndex := by
  by_contra hskip
  simp [scoreAt, hskip] at h

/-- The short and extended Fast sweeps have the same exact-real scores at
all evaluations that are scheduled in both, before early stopping. -/
theorem scoreAt_withBudget_fast (cfg : RunConfig) (h : cfg.schedule = .fast)
    (budget : ℕ+) (stepIndex : ℕ) (h₁ : ScheduledAt cfg.budget stepIndex)
    (h₂ : ScheduledAt budget stepIndex) :
    scoreAt (cfg.withBudget budget) stepIndex = scoreAt cfg stepIndex := by
  have h₂' : ScheduledAt (cfg.withBudget budget).budget stepIndex := h₂
  unfold scoreAt
  rw [ite_eq_left h₂', ite_eq_left h₁, run_withBudget_fast cfg h]
  cases run cfg stepIndex <;> rfl

/-- `Stats::observe` compares integer counts against 99 percent of the
full held-out set. -/
theorem atLeast99_iff (correct : ℕ) : 99 * 4656 ≤ 100 * correct ↔ 4610 ≤ correct := by
  omega

/-- Attain a count threshold at a scheduled evaluation. Use 4,610 for
99% or 4,656 for 100%. -/
def HitsAt (cfg : RunConfig) (target stepIndex : ℕ) : Prop :=
  ∃ score, scoreAt cfg stepIndex = some score ∧ target ≤ score.correct

/-- The first scheduled evaluation reaching the target. -/
def FirstHit (cfg : RunConfig) (target stepIndex : ℕ) : Prop :=
  HitsAt cfg target stepIndex ∧ ∀ earlier < stepIndex, ¬ HitsAt cfg target earlier

/-- The score at the cap or the first perfect score ends the run, as in
`train_dense`. Exact-real loss is finite. -/
def StopsAt (cfg : RunConfig) (stepIndex : ℕ) : Prop :=
  (∃ score, scoreAt cfg stepIndex = some score) ∧
    (stepIndex = (cfg.budget : ℕ) ∨ HitsAt cfg 4656 stepIndex) ∧
    ∀ earlier < stepIndex, ¬ HitsAt cfg 4656 earlier

/-- A native best checkpoint keeps the earliest maximizer among the
evaluations up to the stopping step. -/
def FirstPeak (cfg : RunConfig) (stop best : ℕ) : Prop :=
  best ≤ stop ∧ ∃ score, scoreAt cfg best = some score ∧
    ∀ t ≤ stop, ∀ other, scoreAt cfg t = some other →
      other.correct ≤ score.correct ∧ (other.correct = score.correct → best ≤ t)

/-- There is at most one last evaluation under the projected sweep rule. -/
theorem stopsAt_unique {t₁ t₂ : ℕ} (h₁ : StopsAt cfg t₁) (h₂ : StopsAt cfg t₂) : t₁ = t₂ := by
  have notEarlier {a b : ℕ} (ha : StopsAt cfg a) (hb : StopsAt cfg b) : ¬ a < b := by
    intro hab
    rcases ha.2.1 with hcap | hhit
    · obtain ⟨_, hscore⟩ := hb.1
      have hbound := (scheduledAt_of_scoreAt hscore).1
      omega
    · exact hb.2.2 a hab hhit
  have h₁₂ := notEarlier h₁ h₂
  have h₂₁ := notEarlier h₂ h₁
  omega

example : ScheduledAt 8000 0 ∧ ScheduledAt 32000 28490 := by decide

example : ¬ ScheduledAt 8000 7999 ∧ ¬ ScheduledAt 8000 8010 := by decide

example : ScheduledAt 7999 7999 := by decide

example : scoreAt (fast 256 3 11 32000) 8000 = scoreAt (fast 256 3 11 8000) 8000 :=
  scoreAt_withBudget_fast (fast 256 3 11 8000) rfl 32000 8000 (by decide) (by decide)

example {t : ℕ} (h : StopsAt cfg 680) (h' : StopsAt cfg t) : t = 680 :=
  stopsAt_unique h' h

end Transformer.Rotate90.CapriMini.Projected
