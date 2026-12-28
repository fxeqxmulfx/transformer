module

public import Transformer.InklingMini.Replay
public import Transformer.CapriMilli.V3.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp

/-!
# What normalization changes in Inkling 2 Mini

Sources: `read_states` and `Gate::forward` in `experiments/inkling_stress/src/text.rs`,
and the `attn_res_normalize_values` setting of the released text model.
The mean-square bound concerns each depth read before gating or learned gains.
We use the general RMSNorm inequality already proved for Capri-Milli v3.

The one-channel example supplies a controlled input to the first layer.
It compares the input before any attention projection with and without
the message from the second block of the previous pass.
The other branch functions may be arbitrary.
-/

@[expose] public section

namespace Transformer.InklingMini

open AttentionResiduals (attend attentionResidual attend_const depthWeight depthWeight_pos
  depthWeight_sum)
open Landscape.Neural (meanSquare rmsNorm rmsNorm_radicand_pos)

variable {width rank sliding : ℕ} {Source : Type} [Fintype Source] [Nonempty Source]

/-- Jensen's inequality for the actual depth coefficients, applied to each
channel before averaging over channels. This permits arbitrary signed rows. -/
theorem meanSquare_attend_le (scores : Source → ℝ) (values : Source → Row width) :
    meanSquare (attend scores values) ≤
      ∑ source, depthWeight scores source * meanSquare (values source) := by
  have channelBound (channel : Fin width) :
      (attend scores values channel) ^ 2 ≤
        ∑ source, depthWeight scores source * values source channel ^ 2 := by
    simp only [attend, Residual.weightedSum, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    exact Real.pow_arith_mean_le_arith_mean_pow_of_even Finset.univ (depthWeight scores)
      (fun source => values source channel) (fun source _ => (depthWeight_pos scores source).le)
      (depthWeight_sum scores) even_two
  unfold meanSquare
  simp only [← mul_div_assoc, ← Finset.sum_div, Finset.mul_sum]
  rw [Finset.sum_comm (s := (Finset.univ : Finset Source))]
  exact div_le_div_of_nonneg_right (Finset.sum_le_sum (fun channel _ => channelBound channel))
    (Nat.cast_nonneg _)

/-- Unlike a sum of raw writes, every learned depth read in Inkling has
mean square strictly below one, regardless of the magnitudes of its sources. -/
theorem meanSquare_read_lt (query : Row width) (states : Source → Row width) :
    meanSquare (read query states) < 1 := by
  let scores := fun source => score query (states source)
  have bound (source : Source) : meanSquare (normalize (states source)) < 1 :=
    CapriMilli.V3.meanSquare_rmsNorm_lt (epsilon := 1 / 1000000) (by norm_num) _
  apply lt_of_le_of_lt (meanSquare_attend_le scores (fun source => normalize (states source)))
  calc
    _ < ∑ source, depthWeight scores source :=
      Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty
        (fun source _ => mul_lt_of_lt_one_right (depthWeight_pos scores source) (bound source))
    _ = 1 := depthWeight_sum scores

/-- The bound applies independently at all four ports on every replay,
even for unbounded residual outputs of the preceding pass. -/
theorem Model.message_bound (model : Model width rank sliding) (previous : ℕ → Pair width)
    (position : ℕ) (middle : Middle) (address : LayerAddress sliding) (role : Role) :
    meanSquare (model.messages previous position middle address role) < 1 := by
  exact meanSquare_read_lt (model.controllers middle address role).query
    ![(previous position).1, (previous position).2]

/-- A concrete distinction from the raw-value Attention Residuals of
Kimi Team, §3.1. Two unit sources stay unit under that read, for
any query and gain, but the Inkling read has strictly smaller mean square. -/
theorem normalized_ne_raw (query gain : Row 1) :
    read query (fun _ : Fin 2 => (1 : Row 1)) ≠
      attentionResidual (1 / 1000000) gain query (fun _ : Fin 2 => (1 : Row 1)) := by
  intro equal
  have bound := meanSquare_read_lt query (fun _ : Fin 2 => (1 : Row 1))
  rw [equal, attentionResidual, attend_const] at bound
  norm_num [meanSquare, Fin.sum_univ_one] at bound

private theorem normalize_positive {state : Row 1} (positive : 0 < state 0) :
    0 < normalize state 0 := by
  exact div_pos positive (Real.sqrt_pos_of_pos (rmsNorm_radicand_pos
    (eps := 1 / 1000000) (by norm_num) state))

example : 0 < (1 : Row 1) 0 := by norm_num

/-- A rank-one controller that uses only the message half of the bottleneck. -/
noncomputable def transmitting : Controller 1 1 where
  query := 0
  narrow := fun _ => Sum.elim 0 1
  forget := 0
  admit := 1

/-- A nonzero gate can actually transmit the second block's output. The
first block and the current read are zero, so there is no other signal.
This is a local witness for a role, with no assumption on learned weights. -/
theorem open_message_positive :
    0 < transmitting.mix 0 (read transmitting.query ![(0 : Row 1), 1]) 0 := by
  let message := read transmitting.query ![(0 : Row 1), 1]
  have positive : 0 < message 0 := by
    have normalized := normalize_positive (state := 1) (by norm_num)
    have zero : normalize (0 : Row 1) 0 = 0 := by simp [normalize, rmsNorm]
    change 0 < read 0 ![(0 : Row 1), 1] 0
    rw [read_zero_query, Fin.sum_univ_two]
    simp only [Pi.smul_apply, smul_eq_mul, Pi.add_apply, Matrix.cons_val_zero,
      Matrix.cons_val_one, zero, zero_add, Fintype.card_fin]
    positivity
  have hidden : transmitting.bottleneck 0 message 0 = normalize message 0 := by
    simp [Controller.bottleneck, transmitting, Fintype.sum_sum_type]
  change 0 < transmitting.mix 0 message 0
  simp only [Controller.mix, InklingLoop.gate, Pi.zero_apply, mul_zero, zero_add,
    response, Fin.sum_univ_one, hidden]
  apply mul_pos _ positive
  rw [Real.tanh_eq_sinh_div_cosh]
  apply div_pos _ (Real.cosh_pos _)
  apply Real.sinh_pos_iff.mpr
  simpa only [transmitting, Pi.one_apply, one_mul] using normalize_positive positive

/-- The same witness embedded into the actual first core input. The
saved pair is zero, the previous pass's pair is (zero, one), and every
controller uses the rank-one weights above. The role receives a strictly
positive signal even after its final input normalization. This checks the
wiring in isolation, without assuming that training reaches those states. -/
theorem open_input_positive (model : Model 1 1 1) (port : Port) :
    let network := { model with controllers := fun _ _ _ => transmitting }
    let previous := fun _ : ℕ => ((0, 1) : Pair 1)
    let incoming := fun position => some (network.messages previous position)
    let reader : Reader 1 := ⟨0, 1⟩
    let current := fun _ : Fin 2 => (0 : Row 1)
    0 < reader.prepare current none (network.mixing incoming .first (some 0) 0)
      (.attention port) 0 := by
  let message := read transmitting.query ![(0 : Row 1), 1]
  change 0 < (1 : ℝ) * normalize
    (transmitting.mix (read 0 (fun _ : Fin 2 => (0 : Row 1))) message) 0
  rw [read_zero_states, one_mul]
  exact normalize_positive open_message_positive

/-- The gate-free first visit cannot extract any signal from that history. -/
example (model : Model 1 1 1) (port : Port) :
    let reader : Reader 1 := ⟨0, 1⟩
    reader.prepare (fun _ : Fin 2 => 0) none
      (model.mixing (fun _ => none) .first (some 0) 0) (.attention port) = 0 := by
  change scaleNormalized 1 (read 0 (fun _ : Fin 2 => (0 : Row 1))) = 0
  rw [read_zero_states]
  funext channel
  simp [scaleNormalized, normalize, rmsNorm]

end Transformer.InklingMini
