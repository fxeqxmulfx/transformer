module

public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Tactic

/-!
# Capri-RL: the definitions

Source: Field Notes, *Capri-RL: a push on the logits that does not fade*
(`experiments/rotate90_analytic/blog/src/capri-rl.ts`). Capri-RL is an attempt to reconstruct
StableReinforce: REINFORCE with a centered score.

A policy over a finite set of actions is the softmax of its logits `z`. An action `a` was drawn
from a distribution `q`, the policy when the action was drawn. Later the action earned the return
`G`, against the value `V` expected before it. The policy term of the loss is

  `−A · (log p(a) − Σ_b q(b) · log p(b))`,  with the advantage `A = 2 · (G − V)`,

where `p` is the softmax of the logits being trained. The return is the λ-return of the value
estimates that followed the action, ending in the outcome `z ∈ [0, 1]`:

  `G(last) = outcome`,  `G(t) = (1 − λ) · V(t + 1) + λ · G(t + 1)`.

The value is trained towards `(outcome + G) / 2`.
-/

@[expose] public section

namespace Transformer.CapriRL

open Finset

variable {Action : Type*}

/-- The partition function `Σ_b exp z(b)` of the logits. -/
noncomputable def partitionFunction [Fintype Action] (logits : Action → ℝ) : ℝ :=
  ∑ other, Real.exp (logits other)

/-- The softmax policy `p(a) = exp z(a) / Σ_b exp z(b)`. -/
noncomputable def softmax [Fintype Action] (logits : Action → ℝ) (action : Action) : ℝ :=
  Real.exp (logits action) / partitionFunction logits

/-- The log-probability `log p(a) = z(a) − log Σ_b exp z(b)`. -/
noncomputable def logSoftmax [Fintype Action] (logits : Action → ℝ) (action : Action) : ℝ :=
  logits action - Real.log (partitionFunction logits)

/-- The centered score `log p(a) − Σ_b q(b) · log p(b)` of the drawn action `a`, centered on the
distribution `q` that drew it. -/
noncomputable def centeredScore [Fintype Action] (logits sampling : Action → ℝ) (action : Action) : ℝ :=
  logSoftmax logits action - ∑ other, sampling other * logSoftmax logits other

/-- The policy term of the loss, `−A · (log p(a) − Σ_b q(b) · log p(b))`. -/
noncomputable def policyLoss [Fintype Action] (advantage : ℝ) (logits sampling : Action → ℝ) (action : Action) : ℝ :=
  -(advantage * centeredScore logits sampling action)

/-- The logits moved by `step` along one coordinate: `z + step · e_coordinate`. -/
def moveLogit [DecidableEq Action] (logits : Action → ℝ) (coordinate : Action) (step : ℝ) :
    Action → ℝ :=
  fun other => logits other + if other = coordinate then step else 0

/-- The indicator `[a = c]`, the coordinate `c` of the one-hot vector `e_a`. -/
def indicator [DecidableEq Action] (action coordinate : Action) : ℝ :=
  if action = coordinate then 1 else 0

/-- The λ-return of a decision with `remaining` later decisions. `estimates k` is the value expected
`k + 1` decisions later, and the last return is the outcome:
`G(last) = outcome`, `G(t) = (1 − λ) · V(t + 1) + λ · G(t + 1)`. -/
def lambdaReturn (decay outcome : ℝ) : (ℕ → ℝ) → ℕ → ℝ
  | _, 0 => outcome
  | estimates, remaining + 1 =>
      (1 - decay) * estimates 0 + decay * lambdaReturn decay outcome (fun k => estimates (k + 1)) remaining

/-- The advantage `A = 2 · (G − V)`. -/
def advantage (returnValue value : ℝ) : ℝ :=
  2 * (returnValue - value)

/-- The target of the value, `(outcome + G) / 2`. -/
noncomputable def valueTarget (outcome returnValue : ℝ) : ℝ :=
  (outcome + returnValue) / 2

theorem lambdaReturn_zero (decay outcome : ℝ) (estimates : ℕ → ℝ) :
    lambdaReturn decay outcome estimates 0 = outcome := rfl

theorem lambdaReturn_succ (decay outcome : ℝ) (estimates : ℕ → ℝ) (remaining : ℕ) :
    lambdaReturn decay outcome estimates (remaining + 1) =
      (1 - decay) * estimates 0 + decay * lambdaReturn decay outcome (fun k => estimates (k + 1)) remaining :=
  rfl

theorem moveLogit_apply [DecidableEq Action] (logits : Action → ℝ) (coordinate other : Action)
    (step : ℝ) :
    moveLogit logits coordinate step other = logits other + if other = coordinate then step else 0 :=
  rfl

theorem moveLogit_zero [DecidableEq Action] (logits : Action → ℝ) (coordinate : Action) :
    moveLogit logits coordinate 0 = logits := by
  funext other
  simp [moveLogit]

end Transformer.CapriRL
