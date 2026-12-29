module

public import Transformer.CapriRL.Selective.Basic
public import Mathlib.Analysis.Convex.Function

/-!
# The KL cost of replacing a curve by its tangent

Source: Field Notes, *Capri-RL v2*, § *Where the KL penalty comes from*
and *How much curvature remains?*. We compare objective changes relative
to the sampling logits. This removes the additive constant in the raw
centered score without differentiating it away.
-/

@[expose] public section

namespace Transformer.CapriRL.Selective

open Finset

variable {Action : Type*} [Fintype Action]

/-- Capri-RL v2, § Where the KL penalty comes from. After summing the
centered scores the correction has a single coefficient, the signed mass. -/
theorem centered_eq_ordinary (weights sampling logits : Action → ℝ) :
    centered weights sampling logits = ordinary weights logits -
      mass weights * ordinary (softmax sampling) logits := by
  unfold centered centeredScore ordinary mass
  simp only [mul_sub, sum_sub_distrib, ← sum_mul]

variable [Nonempty Action]

/-- Capri-RL v2, § Where the KL penalty comes from. Expected log scores
under the frozen sampler differ by the forward divergence. -/
theorem divergence_eq_difference (sampling logits : Action → ℝ) :
    klDivergence (softmax sampling) (softmax logits) =
      ordinary (softmax sampling) sampling - ordinary (softmax sampling) logits := by
  unfold klDivergence ordinary
  rw [← sum_sub_distrib]
  refine sum_congr rfl fun action _ => ?_
  rw [Real.log_div (softmax_pos sampling action).ne' (softmax_pos logits action).ne',
    logSoftmax_eq_log_softmax, logSoftmax_eq_log_softmax, mul_sub]

/-- Capri-RL v2, § Where the KL penalty comes from. On every frozen
prefix v2 is ordinary ascent minus a forward KL cost of weight max(−M,0),
up to a constant independent of the current logits. -/
theorem selective_change (weights sampling logits : Action → ℝ) :
    selective weights sampling logits - selective weights sampling sampling =
      ordinary weights logits - ordinary weights sampling -
        max (-(mass weights)) 0 * klDivergence (softmax sampling) (softmax logits) := by
  unfold selective
  by_cases negative : mass weights < 0
  · simp only [negative, ↓reduceIte]
    rw [centered_eq_ordinary, centered_eq_ordinary,
      max_eq_left (by linarith : 0 ≤ -(mass weights)), divergence_eq_difference]
    ring
  · simp only [negative, ↓reduceIte]
    rw [max_eq_right (by linarith : -(mass weights) ≤ 0)]
    ring

/-- Capri-RL v2, § Where the KL penalty comes from. All prefix corrections
add with their own signs and anchors, even for different local policies. -/
theorem replay_change {Prefix : Type*} [Fintype Prefix]
    (weights sampling logits : Prefix → Action → ℝ) :
    (∑ context, selective (weights context) (sampling context) (logits context)) -
      (∑ context, selective (weights context) (sampling context) (sampling context)) =
    (∑ context, ordinary (weights context) (logits context)) -
      (∑ context, ordinary (weights context) (sampling context)) -
      ∑ context, max (-(mass (weights context))) 0 *
        klDivergence (softmax (sampling context)) (softmax (logits context)) := by
  simp only [← sum_sub_distrib]
  exact sum_congr rfl fun context _ => selective_change _ _ _

/-- Capri-RL v2, § How much curvature remains? The frozen centered
objective is linear along any combination of logit vectors. -/
theorem centered_linear (weights sampling left right : Action → ℝ) (first second : ℝ) :
    centered weights sampling (first • left + second • right) =
      first * centered weights sampling left + second * centered weights sampling right := by
  unfold centered
  rw [mul_sum, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun action _ => ?_
  simp only [centeredScore_eq _ _ _ (sum_softmax sampling), Pi.add_apply, Pi.smul_apply,
    smul_eq_mul, mul_add, sum_add_distrib]
  have distribute (scalar : ℝ) (values : Action → ℝ) :
      ∑ other, softmax sampling other * (scalar * values other) =
        scalar * ∑ other, softmax sampling other * values other := by
    rw [mul_sum]
    exact sum_congr rfl fun other _ => by ring
  rw [distribute, distribute]
  ring

/-- Capri-RL v2, § How much curvature remains? A tangent to the
ordinary objective at a third distribution has an exact signed gap. -/
theorem ordinary_gap (weights anchor logits : Action → ℝ) :
    ordinary weights logits = centered weights anchor logits +
      mass weights * ordinary (softmax anchor) anchor -
      mass weights * klDivergence (softmax anchor) (softmax logits) := by
  rw [centered_eq_ordinary, divergence_eq_difference]
  ring

/-- Capri-RL v2, § How much curvature remains? Global concavity in the
whole vector of independent logits for each fixed group and sampler. -/
theorem selective_concave (weights sampling : Action → ℝ) :
    ConcaveOn ℝ Set.univ (selective weights sampling) := by
  refine ⟨convex_univ, ?_⟩
  intro left _ right _ first second firstNonnegative secondNonnegative normalized
  simp only [smul_eq_mul, selective]
  by_cases negative : mass weights < 0
  · simp only [negative, ↓reduceIte, centered_linear, le_refl]
  simp only [negative, ↓reduceIte]
  let anchor := first • left + second • right
  have cost (logits : Action → ℝ) :
      ordinary weights logits ≤ centered weights anchor logits +
        mass weights * ordinary (softmax anchor) anchor := by
    have divergence := klDivergence_nonneg (softmax_pos anchor) (softmax_pos logits)
      (sum_softmax anchor) (sum_softmax logits)
    rw [ordinary_gap weights anchor logits]
    linarith [mul_nonneg (not_lt.mp negative) divergence]
  have support := add_le_add (mul_le_mul_of_nonneg_left (cost left) firstNonnegative)
    (mul_le_mul_of_nonneg_left (cost right) secondNonnegative)
  apply support.trans
  have linear : centered weights anchor anchor = first * centered weights anchor left +
      second * centered weights anchor right := centered_linear _ _ _ _ _ _
  change _ ≤ ordinary weights anchor
  rw [ordinary_gap weights anchor anchor, klDivergence_self, linear]
  nlinarith [congrArg (fun scalar : ℝ => scalar * (mass weights * ordinary (softmax anchor) anchor))
    normalized]

end Transformer.CapriRL.Selective
