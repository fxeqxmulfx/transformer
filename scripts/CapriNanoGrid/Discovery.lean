import CapriNanoGrid.Config
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
# Finite-time discovery of quotient features

Align the centered class logits by the true quotient. The average aligned
row is the quotient-dependent component. Its squared norm is the energy
in the coherent multiplicative modes, with the constant mode removed.

The comparison theorem uses bounds on the actual scheduled AdamW step on
an invariant region. The lower bound on coherent energy only needs the
linear part of its increment. Rates can vary with time and allow an
initial period of contraction.
-/

namespace Transformer.Grokking.FiniteRecovery.CapriNano

open Transformer.Rotate90.CapriMini
open scoped BigOperators

noncomputable section

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

abbrev Units97 := (ZMod 97)ˣ

private def token (u : Units97) : Fin 97 :=
  ⟨(u : ZMod 97).val, ZMod.val_lt _⟩

/-- Align the centered nonzero-class logits by the quotient of the operands. -/
def alignedLogits (s : RunState config) (ab : Units97 × Units97) (relative : Units97) : ℝ :=
  let logits := Paired.logit s.weights (token ab.1) (token ab.2)
  logits (token ((ab.1 / ab.2) * relative)) - (∑ c : Units97, logits (token c)) / 96

section Energy

variable {X C : Type*} [Fintype X] [Fintype C]

/-- Position-wise mean over the operand rows. -/
def quotientMean (z : X → C → ℝ) (c : C) : ℝ :=
  (∑ x : X, z x c) / Fintype.card X

def coherentEnergy (z : X → C → ℝ) : ℝ :=
  ∑ c : C, quotientMean z c ^ 2

def residualEnergy (z : X → C → ℝ) : ℝ :=
  (∑ x : X, ∑ c : C, (z x c - quotientMean z c) ^ 2) / Fintype.card X

/-- The squared norm splits exactly into the mean and the residual. -/
theorem aligned_energy_eq [Nonempty X] (z : X → C → ℝ) :
    (∑ x : X, ∑ c : C, z x c ^ 2) / Fintype.card X =
      coherentEnergy z + residualEnergy z := by
  let n : ℝ := Fintype.card X
  have hn : n ≠ 0 := by
    dsimp [n]
    exact_mod_cast (ne_of_gt (Fintype.card_pos (α := X)))
  have hmean (c : C) : (∑ x : X, z x c) = quotientMean z c * n := by
    unfold quotientMean
    change _ = _ / n * n
    field_simp
  have hcolumn (c : C) : (∑ x : X, z x c ^ 2) =
      (∑ x : X, (z x c - quotientMean z c) ^ 2) + n * quotientMean z c ^ 2 := by
    calc
      _ = ∑ x : X, ((z x c - quotientMean z c) ^ 2 +
          (2 * quotientMean z c * z x c - quotientMean z c ^ 2)) := by
        apply Finset.sum_congr rfl
        intro x _
        ring
      _ = _ := by
        rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_const,
          Finset.card_univ, nsmul_eq_mul, hmean]
        change (_ : ℝ) + (2 * quotientMean z c * (quotientMean z c * n) - n * quotientMean z c ^ 2) = _
        ring
  have htotal : (∑ x : X, ∑ c : C, z x c ^ 2) =
      (∑ x : X, ∑ c : C, (z x c - quotientMean z c) ^ 2) + n * coherentEnergy z := by
    calc
      _ = ∑ c : C, ∑ x : X, z x c ^ 2 := Finset.sum_comm
      _ = _ := by
        simp_rw [hcolumn]
        rw [Finset.sum_add_distrib, Finset.sum_comm, ← Finset.mul_sum]
        rfl
  unfold residualEnergy
  rw [htotal]
  change (_ + n * coherentEnergy z) / n = coherentEnergy z + _ / n
  field_simp
  ring

example := aligned_energy_eq (fun x c : Fin 2 => ((x.val + c.val) : ℝ))

/-- The nonzero coherent component accounts for at least half the energy. -/
def Discovered (z : X → C → ℝ) : Prop :=
  0 < coherentEnergy z ∧ residualEnergy z ≤ coherentEnergy z

/-- The signed linear part of the coherent energy change along an update. -/
def coherentTransfer (z z' : X → C → ℝ) : ℝ :=
  ∑ c : C, 2 * quotientMean z c * (quotientMean z' c - quotientMean z c)

/-- The exact coherent gain is the signed linear transfer plus the squared
change in the aligned mean. -/
theorem coherentEnergy_add_transfer_eq (z z' : X → C → ℝ) :
    coherentEnergy z + coherentTransfer z z' +
      (∑ c : C, (quotientMean z' c - quotientMean z c) ^ 2) = coherentEnergy z' := by
  unfold coherentEnergy coherentTransfer
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun c _ => by ring

theorem coherentEnergy_add_transfer_le (z z' : X → C → ℝ) :
    coherentEnergy z + coherentTransfer z z' ≤ coherentEnergy z' := by
  rw [← coherentEnergy_add_transfer_eq z z']
  exact le_add_of_nonneg_right (Finset.sum_nonneg fun c _ => sq_nonneg _)

example := coherentEnergy_add_transfer_le (fun _ _ : Fin 2 => (1 : ℝ))
  (fun _ _ : Fin 2 => (2 : ℝ))

/-- A forecast for the mean-logit increment gives a coherent-energy bound
once its nonlinear remainder is bounded coordinatewise. -/
theorem coherentEnergy_step_of_forecast (z z' : X → C → ℝ) (direction error : C → ℝ)
    (herror : ∀ c, |quotientMean z' c - quotientMean z c - direction c| ≤ error c) :
    coherentEnergy z +
        (∑ c : C, (2 * quotientMean z c * direction c - 2 * |quotientMean z c| * error c)) ≤
      coherentEnergy z' := by
  refine le_trans (add_le_add le_rfl ?_) (coherentEnergy_add_transfer_le z z')
  unfold coherentTransfer
  apply Finset.sum_le_sum
  intro c _
  have h := mul_le_mul_of_nonneg_left (herror c) (abs_nonneg (quotientMean z c))
  have hneg := neg_abs_le (quotientMean z c * (quotientMean z' c - quotientMean z c - direction c))
  rw [abs_mul] at hneg
  nlinarith only [h, hneg]

example := coherentEnergy_step_of_forecast (fun _ _ : Fin 2 => (1 : ℝ))
  (fun _ _ : Fin 2 => (2 : ℝ)) (fun _ => 1) (fun _ => 0)
  (by intro c; norm_num [quotientMean])

end Energy

section Trajectory

variable {X C : Type*} [Fintype X] [Fintype C] {cfg : RunConfig}

/-- The exact AdamW run inherits the products of one-step comparison
multipliers from an invariant of the scheduled updates. -/
theorem seeded_energy_bounds (profile : RunState cfg → X → C → ℝ)
    (region : ℕ → RunState cfg → Prop) (lower upper : ℕ → ℝ) (horizon : ℕ)
    {s₀ : RunState cfg} (hinit : initial cfg = some s₀) (hregion : region 0 s₀)
    (hpositive : ∀ t < horizon, 0 ≤ lower t ∧ 0 ≤ upper t)
    (hstep : ∀ t < horizon, ∀ s, region t s →
      ∃ s', step t s = some s' ∧ region (t + 1) s' ∧
        (lower t - 1) * coherentEnergy (profile s) ≤ coherentTransfer (profile s) (profile s') ∧
        residualEnergy (profile s') ≤ upper t * residualEnergy (profile s)) :
    ∀ t ≤ horizon, ∃ s, run cfg t = some s ∧ region t s ∧
      coherentEnergy (profile s₀) * (∏ i ∈ Finset.range t, lower i) ≤ coherentEnergy (profile s) ∧
      residualEnergy (profile s) ≤ residualEnergy (profile s₀) * (∏ i ∈ Finset.range t, upper i) := by
  intro t
  induction t with
  | zero => intro _; exact ⟨s₀, hinit, hregion, by simp, by simp⟩
  | succ t ih =>
    intro ht
    have hlt : t < horizon := by omega
    obtain ⟨s, hrun, hv, hc, hr⟩ := ih (by omega)
    obtain ⟨s', hs, hv', hc', hr'⟩ := hstep t hlt s hv
    obtain ⟨hl, hu⟩ := hpositive t hlt
    refine ⟨s', ?_, hv', ?_, ?_⟩
    · change (run cfg t).bind (step t) = some s'
      rw [hrun, Option.bind_some, hs]
    · have h := coherentEnergy_add_transfer_le (profile s) (profile s')
      rw [Finset.prod_range_succ, ← mul_assoc]
      exact (mul_le_mul_of_nonneg_right hc hl).trans (by linarith)
    · rw [Finset.prod_range_succ, ← mul_assoc]
      exact hr'.trans (by simpa only [mul_comm] using mul_le_mul_of_nonneg_left hr hu)

/-- A finite deadline for discovery when the invariant supplies cumulative
signal and residual bounds starting at initialization. -/
theorem seeded_discovery_by (profile : RunState cfg → X → C → ℝ)
    (region : ℕ → RunState cfg → Prop) (lower upper : ℕ → ℝ) (horizon : ℕ)
    {s₀ : RunState cfg} (hinit : initial cfg = some s₀) (hregion : region 0 s₀)
    (hpositive : ∀ t < horizon, 0 ≤ lower t ∧ 0 ≤ upper t)
    (hstep : ∀ t < horizon, ∀ s, region t s →
      ∃ s', step t s = some s' ∧ region (t + 1) s' ∧
        (lower t - 1) * coherentEnergy (profile s) ≤ coherentTransfer (profile s) (profile s') ∧
        residualEnergy (profile s') ≤ upper t * residualEnergy (profile s))
    (hfloor : 0 < coherentEnergy (profile s₀) * (∏ i ∈ Finset.range horizon, lower i))
    (hcross : residualEnergy (profile s₀) * (∏ i ∈ Finset.range horizon, upper i) ≤
      coherentEnergy (profile s₀) * (∏ i ∈ Finset.range horizon, lower i)) :
    ∃ s, run cfg horizon = some s ∧ Discovered (profile s) := by
  obtain ⟨s, hs, -, hl, hu⟩ :=
    seeded_energy_bounds profile region lower upper horizon hinit hregion hpositive hstep horizon le_rfl
  exact ⟨s, hs, hfloor.trans_le hl, hu.trans (hcross.trans hl)⟩

end Trajectory

open Transformer.Grokking.AdamW

/-- Split the native adaptive step into retained momentum, the current
uniform-minus-label gradient, and the remaining current gradient.
All three use the actual second-moment denominator. -/
theorem scalar_adamw_pressure (b₁ b₂ eps decay rate : ℝ) (s : ScalarState)
    (gradient uniformLabel : ℝ) :
    let next := scalarNativeStep b₁ b₂ eps decay rate s gradient
    let scale := -rate / ((1 - b₁ ^ (s.clock + 1)) *
      (Real.sqrt (next.variance / (1 - b₂ ^ (s.clock + 1))) + eps))
    next.parameter - s.parameter =
      -(rate * decay * s.parameter) +
        scale * (b₁ * s.moment) + scale * ((1 - b₁) * uniformLabel) +
        scale * ((1 - b₁) * (gradient - uniformLabel)) := by
  dsimp [scalarNativeStep, nextBufferDirection]
  simp only [div_eq_mul_inv, mul_inv_rev]
  ring

#print axioms aligned_energy_eq
#print axioms coherentEnergy_step_of_forecast
#print axioms seeded_discovery_by
#print axioms scalar_adamw_pressure

end

end Transformer.Grokking.FiniteRecovery.CapriNano
