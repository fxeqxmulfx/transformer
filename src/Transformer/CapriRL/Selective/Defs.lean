module

public import Transformer.CapriRL.Mismatch

/-!
# Capri-RL v2 — one group, two branches

Source: Field Notes, *Capri-RL v2*, § *Four answers, two branches*
(`experiments/rotate90_analytic/blog/src/selective-centering.ts`).
Each sample index names one trajectory, even when several answers coincide.
The set of visits changes with the prefix. The denominator stays the size
of the original group. The frozen policy is represented by its sampling
logits to ensure strict positivity and unit mass.
-/

@[expose] public section

namespace Transformer.CapriRL.Selective

open Finset

variable {size : ℕ} {Action : Type*}

/-- Twice the reward minus twice the average of the other rewards. -/
noncomputable def leaveOneOut (rewards : Fin size → ℝ) (sample : Fin size) : ℝ :=
  2 * (rewards sample - (∑ other ∈ univ.erase sample, rewards other) / (size - 1 : ℝ))

/-- Total signed weight of each next token at the current prefix. -/
noncomputable def prefixWeights [DecidableEq Action] (rewards : Fin size → ℝ)
    (visits : Finset (Fin size)) (token : Fin size → Action) (action : Action) : ℝ :=
  (∑ sample ∈ visits, if token sample = action then leaveOneOut rewards sample else 0) / size

variable [Fintype Action]

/-- Signed mass of the prefix. -/
noncomputable def mass (weights : Action → ℝ) : ℝ := ∑ action, weights action

/-- Ordinary weighted log probabilities, for ascent. -/
noncomputable def ordinary (weights logits : Action → ℝ) : ℝ :=
  ∑ action, weights action * logSoftmax logits action

/-- Full score centering on the frozen rollout distribution. -/
noncomputable def centered (weights sampling logits : Action → ℝ) : ℝ :=
  ∑ action, weights action * centeredScore logits (softmax sampling) action

/-- The v2 objective chooses a score once for the whole prefix. -/
noncomputable def selective (weights sampling logits : Action → ℝ) : ℝ :=
  if mass weights < 0 then centered weights sampling logits else ordinary weights logits

/-- The distribution subtracted from the token indicator on this replay pass. -/
noncomputable def reference (weights sampling logits : Action → ℝ) : Action → ℝ :=
  if mass weights < 0 then softmax sampling else softmax logits

/-- The proposed first derivative at one token coordinate. -/
noncomputable def push (weights sampling logits : Action → ℝ) (coordinate : Action) : ℝ :=
  weights coordinate - mass weights * reference weights sampling logits coordinate

end Transformer.CapriRL.Selective
