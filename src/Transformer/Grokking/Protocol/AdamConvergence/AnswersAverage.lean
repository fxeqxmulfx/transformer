module

public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Algebra.Order.Field.GeomSum
public import Transformer.Grokking.Protocol.AdamLimit

/-!
# The moments of AdamW as weighted averages of the gradients seen

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`;
`experiments/grok_division/PROTOCOL.md`, *The optimizer*. With the bias correction the first
moment after update `step + 1` is the average of the gradients of the updates so far with the
weights `(1 - β) β ^ age / (1 - β ^ (step + 1))` (`averageWeight`), and the root of the corrected
second moment is the root of the same average of their squares (`rootAverage`). So with
`a past` the gradient seen by update `past + 1` in one coordinate, the update is

`x ← (1 - rate · decay) x - rate · average a / (rootAverage a + ε)`  (`adamRun_params_succ`).

The weights sum to one (`sum_averageWeight`) and decrease like `β ^ age` (`averageWeight_le_pow`).
The root is a norm of the sequence, so it changes by at most the root of the average of the
squared changes (`abs_rootAverage_sub_le`), although it is not differentiable where the gradients
vanish.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Finset

variable {beta : ℝ} {step : ℕ}

/-- The weight of the gradient of update `past + 1` in a bias-corrected moment after update
`step + 1`. -/
noncomputable def averageWeight (beta : ℝ) (step past : ℕ) : ℝ :=
  (1 - beta) * beta ^ (step - past) / (1 - beta ^ (step + 1))

/-- The average of the values at the updates `0, …, step` with the weights of a moment. -/
noncomputable def weightedAverage (beta : ℝ) (step : ℕ) (value : ℕ → ℝ) : ℝ :=
  ∑ past ∈ range (step + 1), averageWeight beta step past * value past

/-- The root of the average of the squares. -/
noncomputable def rootAverage (beta : ℝ) (step : ℕ) (value : ℕ → ℝ) : ℝ :=
  √(weightedAverage beta step fun past => value past ^ 2)

lemma averageWeight_nonneg (nonneg : 0 ≤ beta) (less : beta < 1) (past : ℕ) :
    0 ≤ averageWeight beta step past :=
  div_nonneg (mul_nonneg (sub_nonneg.2 less.le) (pow_nonneg nonneg _))
    (one_sub_pow_pos nonneg less (Nat.succ_pos step)).le

/-- The weights are at most `β ^ age`. -/
lemma averageWeight_le_pow (nonneg : 0 ≤ beta) (less : beta < 1) (past : ℕ) :
    averageWeight beta step past ≤ beta ^ (step - past) := by
  have positive := one_sub_pow_pos nonneg less (Nat.succ_pos step)
  rw [averageWeight, div_le_iff₀ positive, mul_comm]
  refine mul_le_mul_of_nonneg_left ?_ (pow_nonneg nonneg _)
  have := pow_le_of_le_one nonneg less.le (Nat.succ_ne_zero step)
  linarith

/-- **The weights sum to one.** -/
theorem sum_averageWeight (nonneg : 0 ≤ beta) (less : beta < 1) :
    ∑ past ∈ range (step + 1), averageWeight beta step past = 1 := by
  have positive := one_sub_pow_pos nonneg less (Nat.succ_pos step)
  have reflect := sum_range_reflect (fun age => beta ^ age) (step + 1)
  simp only [averageWeight, ← sum_div, ← mul_sum]
  rw [div_eq_one_iff_eq positive.ne', ← mul_neg_geom_sum beta (step + 1), ← reflect]
  refine congrArg _ (sum_congr rfl fun past member => ?_)
  congr 1

lemma weightedAverage_sub (first second : ℕ → ℝ) :
    weightedAverage beta step first - weightedAverage beta step second =
      weightedAverage beta step fun past => first past - second past := by
  simp only [weightedAverage, ← sum_sub_distrib, mul_sub]

lemma weightedAverage_const (nonneg : 0 ≤ beta) (less : beta < 1) (value : ℝ) :
    weightedAverage beta step (fun _ => value) = value := by
  rw [weightedAverage, ← sum_mul, sum_averageWeight nonneg less, one_mul]

lemma weightedAverage_nonneg (nonneg : 0 ≤ beta) (less : beta < 1) {value : ℕ → ℝ}
    (values : ∀ past, 0 ≤ value past) : 0 ≤ weightedAverage beta step value :=
  sum_nonneg fun past _ => mul_nonneg (averageWeight_nonneg nonneg less past) (values past)

/-- An average is monotone in the values it averages. -/
lemma weightedAverage_le (nonneg : 0 ≤ beta) (less : beta < 1) {first second : ℕ → ℝ}
    (below : ∀ past ≤ step, first past ≤ second past) :
    weightedAverage beta step first ≤ weightedAverage beta step second :=
  sum_le_sum fun past member => mul_le_mul_of_nonneg_left
    (below past (Nat.lt_succ_iff.1 (mem_range.1 member))) (averageWeight_nonneg nonneg less past)

/-- The absolute value of an average is at most the average of bounds of the absolute values. -/
lemma abs_weightedAverage_le (nonneg : 0 ≤ beta) (less : beta < 1) {value bound : ℕ → ℝ}
    (below : ∀ past ≤ step, |value past| ≤ bound past) :
    |weightedAverage beta step value| ≤ weightedAverage beta step bound :=
  abs_le.2 ⟨by
    have := weightedAverage_le nonneg less (first := fun past => -bound past) (second := value)
      fun past member => (abs_le.1 (below past member)).1
    simpa [weightedAverage] using this,
    weightedAverage_le nonneg less fun past member => (abs_le.1 (below past member)).2⟩

/-- The root of an average as a Euclidean norm. -/
lemma rootAverage_eq_norm (nonneg : 0 ≤ beta) (less : beta < 1) (value : ℕ → ℝ) :
    rootAverage beta step value = ‖(WithLp.toLp 2 fun past : Fin (step + 1) =>
      √(averageWeight beta step past) * value past : EuclideanSpace ℝ (Fin (step + 1)))‖ := by
  rw [EuclideanSpace.norm_eq, rootAverage, weightedAverage, sum_range]
  refine congrArg _ (sum_congr rfl fun past _ => ?_)
  rw [Real.norm_eq_abs, sq_abs, mul_pow, Real.sq_sqrt (averageWeight_nonneg nonneg less _)]

/-- **The root of the average of the squares is a norm**: it changes by at most the root of the
average of the squared changes. -/
theorem abs_rootAverage_sub_le (nonneg : 0 ≤ beta) (less : beta < 1) (first second : ℕ → ℝ) :
    |rootAverage beta step first - rootAverage beta step second| ≤
      rootAverage beta step fun past => first past - second past := by
  simp only [rootAverage_eq_norm nonneg less]
  refine (abs_norm_sub_norm_le _ _).trans (le_of_eq (congrArg _ ?_))
  ext past
  simp only [PiLp.sub_apply]
  ring

lemma rootAverage_const (nonneg : 0 ≤ beta) (less : beta < 1) (value : ℝ) :
    rootAverage beta step (fun _ => value) = |value| := by
  rw [rootAverage, weightedAverage_const nonneg less, Real.sqrt_sq_eq_abs]

lemma rootAverage_nonneg (value : ℕ → ℝ) : 0 ≤ rootAverage beta step value := Real.sqrt_nonneg _

/-- A moving average started at zero is `(1 - β ^ (step + 1))` times the weighted average. -/
lemma movingAverage_eq {moment value : ℕ → ℝ}
    (zero : moment 0 = 0)
    (update : ∀ time, moment (time + 1) = beta * moment time + (1 - beta) * value time)
    (step : ℕ) :
    moment (step + 1) / (1 - beta ^ (step + 1)) = weightedAverage beta step value := by
  have closed (time : ℕ) : moment time =
      ∑ past ∈ range time, (1 - beta) * beta ^ (time - 1 - past) * value past := by
    induction time with
    | zero => simpa using zero
    | succ time previous =>
      rw [update, previous, sum_range_succ, mul_sum, Nat.add_sub_cancel, Nat.sub_self, pow_zero,
        mul_one]
      refine congrArg (· + _) (sum_congr rfl fun past member => ?_)
      have order : time - past = time - 1 - past + 1 := by
        have := mem_range.1 member
        omega
      rw [order, pow_succ]
      ring
  rw [closed, weightedAverage, sum_div]
  refine sum_congr rfl fun past _ => ?_
  rw [averageWeight, Nat.add_sub_cancel]
  ring

variable {ι : Type*} {hyper : Hyper} {field : (ι → ℝ) → ι → ℝ} {start : ι → ℝ}

/-- **The update of AdamW through the averages** of the gradients it has seen. -/
theorem adamRun_params_succ (beta2_nonneg : 0 ≤ hyper.beta2) (beta2_lt : hyper.beta2 < 1)
    (step : ℕ) (coordinate : ι) :
    (adamRun hyper (fun _ => field) start (step + 1)).params coordinate =
      (1 - hyper.rateAt (step + 1) * hyper.decay) *
        (adamRun hyper (fun _ => field) start step).params coordinate -
      hyper.rateAt (step + 1) *
        (weightedAverage hyper.beta1 step (fun past =>
            field (adamRun hyper (fun _ => field) start past).params coordinate) /
          (rootAverage hyper.beta2 step (fun past =>
            field (adamRun hyper (fun _ => field) start past).params coordinate) + hyper.eps)) := by
  rw [adamRun_succ_params, ← movingAverage_eq
      (moment := fun time => (adamRun hyper (fun _ => field) start time).first coordinate) rfl
      (fun _ => rfl), rootAverage, ← movingAverage_eq
      (moment := fun time => (adamRun hyper (fun _ => field) start time).second coordinate) rfl
      (fun _ => rfl), Real.sqrt_div' _ (one_sub_pow_pos beta2_nonneg beta2_lt (Nat.succ_pos step)).le]
  ring

/-! The witnesses: `β = 1/2`, and the source's AdamW on the constant gradient `1`. -/

example := sum_averageWeight (beta := 1 / 2) (step := 3) (by norm_num) (by norm_num)

example := averageWeight_le_pow (beta := 1 / 2) (step := 3) (by norm_num) (by norm_num) 1

example := abs_rootAverage_sub_le (beta := 1 / 2) (step := 3) (by norm_num) (by norm_num)
  (fun past => past) fun _ => 1

example := weightedAverage_le (beta := 1 / 2) (step := 3) (first := fun _ => 0)
  (second := fun past => past) (by norm_num) (by norm_num) fun past _ => Nat.cast_nonneg past

example := weightedAverage_nonneg (beta := 1 / 2) (step := 3) (value := fun past => past)
  (by norm_num) (by norm_num) fun past => Nat.cast_nonneg past

example := abs_weightedAverage_le (beta := 1 / 2) (step := 3) (value := fun past => -(past : ℝ))
  (bound := fun past => past) (by norm_num) (by norm_num) fun past _ => by simp

example := adamRun_params_succ (hyper := Hyper.source 1) (field := fun _ (_ : Unit) => 1)
  (start := 0) (by norm_num [Hyper.source]) (by norm_num [Hyper.source]) 5 ()


end Transformer.Grokking.Protocol.AdamConvergence
