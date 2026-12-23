module

public import Transformer.CapriMilli.Wide.JointMemoryRun
public import Transformer.Grokking.Protocol.AdamConvergence.PartialDefs

/-!
# A much wider Capri-Milli, all weights trained together: AdamW in the basin

`MomentRun` holds for the runs of AdamW with a decoupled decay of some weights: the first moment is
a running mean of the field, and the update divides its corrected value by the corrected root of
the second moment plus `ε`. Nothing is asked of the second moment, because the root is only ever
used as a number that is not negative: near a flat point the update is at most the first moment
divided by `(1 - β₁) ε` (`MomentRun.update_eq`, `norm_quotient_le`).

`JointMomentBasin.lean` draws the conclusion for whole runs.

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`; the estimate is made here.
-/

@[expose] public section

open Filter Topology
open Transformer.Grokking.Protocol (AdamState)
open Transformer.Grokking.Protocol.AdamConvergence (coordinateDecay)

namespace Transformer.CapriMilli.Wide

variable {index : Type*} {decayed : index → Bool}

/-- The corrected first moment over the corrected root of the second moment plus `ε`, after update
`step + 1`. -/
noncomputable def momentQuotient (beta1 beta2 eps : ℝ) (state : ℕ → AdamState index) (step : ℕ)
    (coordinate : index) : ℝ :=
  (state (step + 1)).first coordinate / (1 - beta1 ^ (step + 1)) /
    (√((state (step + 1)).second coordinate) / √(1 - beta2 ^ (step + 1)) + eps)

/-- **A run of AdamW** on a field, with the rate `rates step` at update `step + 1`. -/
structure MomentRun (decayed : index → Bool) (beta1 beta2 eps decay : ℝ)
    (field : (index → ℝ) → index → ℝ) (rates : ℕ → ℝ) (state : ℕ → AdamState index) : Prop where
  /-- The first moment starts at `0`. -/
  first_zero : (state 0).first = 0
  /-- The first moment is a running mean of the field. -/
  first_succ : ∀ step coordinate, (state (step + 1)).first coordinate =
    beta1 * (state step).first coordinate + (1 - beta1) * field (state step).params coordinate
  /-- The decayed weights shrink and all weights move against the quotient of the moments. -/
  params_succ : ∀ step coordinate, (state (step + 1)).params coordinate =
    (state step).params coordinate - rates step *
      (coordinateDecay decay decayed coordinate * (state step).params coordinate +
        momentQuotient beta1 beta2 eps state step coordinate)

variable [Fintype index]

theorem norm_le_of_abs_le {factor : ℝ} (factor_nonneg : 0 ≤ factor)
    {left right : EuclideanSpace ℝ index} (each : ∀ entry, |left entry| ≤ factor * |right entry|) :
    ‖left‖ ≤ factor * ‖right‖ := by
  refine le_of_sq_le_sq ?_ (by positivity)
  rw [mul_pow, EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq, Finset.mul_sum]
  refine Finset.sum_le_sum fun entry _ => ?_
  rw [Real.norm_eq_abs, Real.norm_eq_abs, ← mul_pow]
  exact pow_le_pow_left₀ (abs_nonneg _) (each entry) 2

/-- **The quotient of the moments is at most the first moment divided by `(1 - β₁) ε`.** -/
theorem norm_quotient_le {beta1 beta2 eps : ℝ} (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (eps_pos : 0 < eps) (state : ℕ → AdamState index) (step : ℕ) :
    ‖(WithLp.toLp 2 (momentQuotient beta1 beta2 eps state step) : EuclideanSpace ℝ index)‖ ≤
      1 / ((1 - beta1) * eps) *
        ‖(WithLp.toLp 2 (state (step + 1)).first : EuclideanSpace ℝ index)‖ := by
  have gap := sub_pos.2 beta1_lt
  refine norm_le_of_abs_le (by positivity) fun coordinate => ?_
  change |(state (step + 1)).first coordinate / (1 - beta1 ^ (step + 1)) /
    (√((state (step + 1)).second coordinate) / √(1 - beta2 ^ (step + 1)) + eps)| ≤
      1 / ((1 - beta1) * eps) * |(state (step + 1)).first coordinate|
  have correction : 1 - beta1 ≤ 1 - beta1 ^ (step + 1) := by
    exact sub_le_sub_left (pow_le_of_le_one beta1_nonneg beta1_lt.le (Nat.succ_ne_zero step)) 1
  have denominator : eps ≤ √((state (step + 1)).second coordinate) / √(1 - beta2 ^ (step + 1)) +
      eps := le_add_of_nonneg_left (by positivity)
  rw [abs_div, abs_div, abs_of_pos (gap.trans_le correction),
    abs_of_pos (eps_pos.trans_le denominator), div_div, one_div_mul_eq_div]
  exact div_le_div_of_nonneg_left (abs_nonneg _) (by positivity)
    (mul_le_mul correction denominator eps_pos.le (gap.le.trans correction))

variable {beta1 beta2 eps decay : ℝ} {field : (index → ℝ) → index → ℝ} {rates : ℕ → ℝ}
  {state : ℕ → AdamState index}

/-- The update as one of points of Euclidean space. -/
theorem MomentRun.update_eq (run : MomentRun decayed beta1 beta2 eps decay field rates state)
    (step : ℕ) : (WithLp.toLp 2 (state (step + 1)).params : EuclideanSpace ℝ index) =
      WithLp.toLp 2 (state step).params - rates step •
        (decay • decayedPart decayed (WithLp.toLp 2 (state step).params) +
          WithLp.toLp 2 (momentQuotient beta1 beta2 eps state step)) := by
  ext coordinate
  change (state (step + 1)).params coordinate = (state step).params coordinate - rates step *
    (decay * (if decayed coordinate then (state step).params coordinate else 0) +
      momentQuotient beta1 beta2 eps state step coordinate)
  rw [run.params_succ, coordinateDecay]
  split_ifs <;> ring

/-- The first moment as a point of Euclidean space. -/
theorem MomentRun.first_le (run : MomentRun decayed beta1 beta2 eps decay field rates state)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (step : ℕ) :
    ‖(WithLp.toLp 2 (state (step + 1)).first : EuclideanSpace ℝ index)‖ ≤
      beta1 * ‖(WithLp.toLp 2 (state step).first : EuclideanSpace ℝ index)‖ +
        ‖(WithLp.toLp 2 (field (state step).params) : EuclideanSpace ℝ index)‖ := by
  have mean : (WithLp.toLp 2 (state (step + 1)).first : EuclideanSpace ℝ index) =
      beta1 • WithLp.toLp 2 (state step).first +
        (1 - beta1) • WithLp.toLp 2 (field (state step).params) := by
    ext coordinate
    exact run.first_succ step coordinate
  rw [mean]
  refine (norm_add_le _ _).trans ?_
  rw [norm_smul, norm_smul, Real.norm_of_nonneg beta1_nonneg,
    Real.norm_of_nonneg (sub_pos.2 beta1_lt).le]
  gcongr
  exact mul_le_of_le_one_left (norm_nonneg _) (by linarith)

/-! The witnesses, among them one weight at rest. -/

example := norm_le_of_abs_le (factor := 1) zero_le_one
  (left := (0 : EuclideanSpace ℝ (Fin 2))) (right := 0) fun _ => by simp

example := norm_quotient_le (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1) (by norm_num)
  (by norm_num) one_pos (fun _ => (⟨0, 1, 1⟩ : AdamState (Fin 2))) 3

private theorem momentRun_rest : MomentRun (fun _ : Fin 1 => true) 0 0 1 1 (fun _ => 0)
    (fun _ => 1) fun _ => ⟨0, 0, 0⟩ :=
  ⟨rfl, fun _ _ => by simp, fun _ _ => by simp [momentQuotient]⟩

example := momentRun_rest.update_eq 0

example := momentRun_rest.first_le le_rfl one_pos 0

end Transformer.CapriMilli.Wide
