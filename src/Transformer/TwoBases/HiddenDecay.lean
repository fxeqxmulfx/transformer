module

public import Transformer.Grokking.AdamW.DecayCoordinates
public import Transformer.TwoBases.HiddenScale

/-!
# Weight decay on weights whose scale the scores do not see is a growing rate

Source: `experiments/capri_milli_mixed/README.md`, § *How the decay does it: by the size of the
steps*. An RMSNorm follows the table, Q, K, V, Out and Down of Capri-Milli, so the scores are the
same when all of these, the `hidden` weights, are multiplied by one `c > 0`. The scores do see the
scale of the others: Up, the gains and the offsets. What does AdamW's decay of the hidden weights
do, in a network that has both kinds?

* `coordinateRun_eq_grownRun`: at every update `t` the run with the decay is the run without the
  decay of the hidden weights, whose rate on them grows by `1 / (1 − rate · decay)` an update, with
  its hidden weights multiplied by `(1 − rate · decay)^t`. The other weights are the same in both,
  each with its own decay, or none.
* `score_coordinateRun`: so the two have the same scores at every update.

What the decay does is then two things apart: on the hidden weights it sets the size of the steps
against them, and on Up it is a decay. Li and Arora, arXiv 1910.07454, have the growing rate for SGD
with momentum. For AdamW it is exact once the two moments and `ε` of the hidden weights, which are
in the units of a gradient, follow the scale: `grownRun` multiplies the moments that it carries over
by `1 − rate · decay` and its square, and `ε` by `(1 − rate · decay)^t`. The run
`--then-decay rate` of the experiment leaves them alone; there `1 − rate · decay = 0.9999`, and the
moments forget a batch in 10 and 50 updates. It also takes the decay off Up.
-/

@[expose] public section

namespace Transformer.TwoBases

open Grokking.AdamW

variable {ι : Type*} {hidden : ι → Prop} [DecidablePred hidden]

variable (hidden) in
/-- AdamW without decay of the hidden weights, whose rate on them grows by `1 / shrink` an update.
The moments that it carries over, and `ε`, follow there the units of the gradient. The others decay
by `decay`. -/
noncomputable def grownRun (gradient : ℕ → (ι → ℝ) → ι → ℝ) (b1 b2 eps rate shrink : ℝ)
    (decay start : ι → ℝ) : ℕ → ι → ScalarState
  | 0 => fun i => seededScalarState (start i)
  | t + 1 => fun i =>
      let state := grownRun gradient b1 b2 eps rate shrink decay start t
      let gradient := gradient t (fun j => (state j).parameter) i
      if hidden i then
        (scalarNativeStep b1 b2 (shrink ^ t * eps) 0 (rate / shrink ^ (t + 1)) (state i)
          gradient).scaleMoments shrink
      else scalarNativeStep b1 b2 eps (decay i) rate (state i) gradient

/-- **On the hidden weights AdamW's decay is a growing rate**: the run with the decay `hiddenDecay`
there is the one without it whose rate grows, its hidden weights multiplied by
`(1 − rate · hiddenDecay)^t`. The others are the same in both. -/
theorem coordinateRun_eq_grownRun {gradient : ℕ → (ι → ℝ) → ι → ℝ}
    (hgradient : ∀ t (c : ℝ), 0 < c → ∀ w i, gradient t (scaled hidden c w) i =
      if hidden i then gradient t w i / c else gradient t w i)
    (b1 b2 eps : ℝ) {hiddenDecay rate : ℝ} (hshrink : rate * hiddenDecay < 1) (decay start : ι → ℝ)
    (t : ℕ) (i : ι) :
    coordinateRun gradient b1 b2 (fun _ => eps) (fun i => if hidden i then hiddenDecay else decay i)
        (fun _ _ => rate) start t i =
      if hidden i then (grownRun hidden gradient b1 b2 eps rate (1 - rate * hiddenDecay) decay start
        t i).rescale ((1 - rate * hiddenDecay) ^ t)
      else grownRun hidden gradient b1 b2 eps rate (1 - rate * hiddenDecay) decay start t i := by
  have hpos : 0 < 1 - rate * hiddenDecay := by linarith
  induction t generalizing i with
  | zero => by_cases hi : hidden i <;> simp [coordinateRun, grownRun, ScalarState.rescale, hi]
  | succ t ih =>
    have hc := pow_pos hpos t
    have hparameter : (fun j => (coordinateRun gradient b1 b2 (fun _ => eps)
        (fun i => if hidden i then hiddenDecay else decay i) (fun _ _ => rate) start t
          j).parameter) =
          scaled hidden ((1 - rate * hiddenDecay) ^ t) fun j => (grownRun hidden gradient b1 b2 eps
            rate (1 - rate * hiddenDecay) decay start t j).parameter := by
      funext j
      rw [ih j]
      by_cases hj : hidden j <;> simp [scaled, hj, ScalarState.rescale]
    simp only [coordinateRun, grownRun]
    rw [hparameter, hgradient t _ hc, ih i]
    by_cases hi : hidden i
    · simp only [hi, ite_true]
      rw [scalarNativeStep_decay_coordinates hc (pow_pos hpos (t + 1)) b1 b2 eps hiddenDecay rate
        (rate / (1 - rate * hiddenDecay) ^ (t + 1)) _ _ (by field_simp) (pow_succ _ _), pow_succ,
        mul_div_cancel_left₀ _ hc.ne']
    · simp only [hi, ite_false]

/-- **So the scores of the two runs are the same**, at every update. -/
theorem score_coordinateRun [Fintype ι] [DecidableEq ι] {α : Type*} {score : (ι → ℝ) → α}
    (hscore : HidesScale hidden score) {loss : ℕ → (ι → ℝ) → ℝ}
    (hloss : ∀ t, HidesScale hidden (loss t)) (b1 b2 eps : ℝ) {hiddenDecay rate : ℝ}
    (hshrink : rate * hiddenDecay < 1) (decay start : ι → ℝ) (t : ℕ) :
    score (fun i => (coordinateRun (fun t => coordinateGradient (loss t)) b1 b2 (fun _ => eps)
        (fun i => if hidden i then hiddenDecay else decay i) (fun _ _ => rate) start t
          i).parameter) =
      score (fun i => (grownRun hidden (fun t => coordinateGradient (loss t)) b1 b2 eps rate
        (1 - rate * hiddenDecay) decay start t i).parameter) := by
  rw [← hscore ((1 - rate * hiddenDecay) ^ t) (pow_pos (by linarith) t)
    fun i => (grownRun _ _ _ _ _ _ _ _ _ _ i).parameter]
  congr 1
  funext i
  rw [coordinateRun_eq_grownRun (fun t c hc => coordinateGradient_scaled (hloss t) hc) b1 b2 eps
    hshrink]
  by_cases hi : hidden i <;> simp [scaled, hi, ScalarState.rescale]

/-- At Capri-Milli's betas, `ε`, rate and decay, with no decay of the gain. -/
example (start : Fin 3 → ℝ) (t : ℕ) :=
  score_coordinateRun hidesScale_gain (fun _ => hidesScale_gain) (9 / 10) (98 / 100) (1 / 10 ^ 8)
    (hiddenDecay := 1 / 100) (rate := 1 / 100) (by norm_num) (fun _ => 0) start t

end Transformer.TwoBases
