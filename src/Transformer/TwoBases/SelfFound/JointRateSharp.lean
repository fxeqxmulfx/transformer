module

public import Transformer.TwoBases.SelfFound.JointRate
public import Transformer.TwoBases.SelfFound.JointRateProbe

/-!
# Layers of any width: no formula in the loss and the weight decay allows much larger rates

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

`largestRate` is very small. This file says that the loss at the start tells too little about the
weights for a much larger one. The weight decay is here at most `1`.

* `exists_rise`: for every `level` from `451632 + 10 * decay` on there is a start with this loss at
  which a step with any rate from `4 * (5 * decay / (2 * (level - 451632))) ^ 5` to
  `1 / (256 * decay)` raises the loss.
* `largestRate_nearly_sharp`: from the loss `903264 = 2 * 451632` on, any rate from
  `160 * largestRate` to `1 / (256 * decay)` does this.
* `exists_rise_at_usual_loss`: at the weight decay `1 / 100` some start with the loss `451640`,
  about that of a random start in
  `experiments/capri_milli_convergence/tracks/joint-certificate.md`, has its loss raised by every
  rate from `2 * 10 ^ (-12)` to `1 / 10`. The runs there begin with the rate `10 ^ (-3)`.

The start has five weights of one large size in a row, and the sixth weight of the row is `0`
(`probe`). So all its scores are `0`. The gradient at the sixth weight is the fifth power of this
size, and with too large a rate the first step makes one score far larger than its label.

**What this does not say**: that a random start of a run is such a network. Its weights are spread
over many units, and rates far above `largestRate` do not raise the loss there. A formula for them
has to use more of the start than its loss. The start here has the error of the network without
weights, so at losses near `451632` little is left for its weights, and the bound is weak: between
`largestRate`, about `4 * 10 ^ (-37)`, and `2 * 10 ^ (-12)` it says nothing. `JointRateSharpest`
closes this gap for layers of at least `97` and `98` units.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Transformer.Landscape.SaddleAvoidance

variable {k l : Type*} [Fintype k] [Fintype l]

/-- A step with a rate from `4 / height ^ 10` to `1 / (256 * decay)` raises the loss at
`probe 0 height`. -/
lemma rises_at_probe [DecidableEq k] [DecidableEq l] (first : k) (second : l)
    {decay height rate : ℝ} (decay_pos : 0 < decay) (decay_le : decay ≤ 1) (height_ge : 2 ≤ height)
    (rate_ge : 4 / height ^ 10 ≤ rate) (rate_le : rate ≤ 1 / (256 * decay)) :
    jointLoss decay (probe first second 0 height) < jointLoss decay
      (gradientStep (jointLoss decay) rate (probe first second 0 height)) := by
  have height_pos : 0 < height := by linarith
  have rate_pos : 0 < rate := lt_of_lt_of_le (by positivity) rate_ge
  rw [div_le_iff₀ (by positivity)] at rate_ge
  rw [le_div_iff₀ (by positivity)] at rate_le
  set full := rate * height ^ 10 with full_eq
  set part := rate * decay with part_eq
  have part_pos : 0 < part := by positivity
  have next : gradientStep (jointLoss decay) rate (probe first second 0 height) =
      probe first second (rate * height ^ 5) ((1 - part) * height) := by
    rw [gradientStep, gradient_probe, sub_eq_add_neg, ← neg_smul, probe_add]
    congr 1
    · ring
    · rw [part_eq]; ring
  have share : 1 - 5 * part ≤ (1 - part) ^ 5 := by
    have h := one_add_mul_le_pow (show (-2 : ℝ) ≤ -part by linarith) 5
    calc _ = 1 + (5 : ℕ) * -part := by push_cast; ring
      _ ≤ (1 + -part) ^ 5 := h
      _ = _ := by ring
  have score : 98 / 100 * full ≤ rate * height ^ 5 * ((1 - part) * height) ^ 5 := by
    calc 98 / 100 * full ≤ full * (1 - part) ^ 5 := by nlinarith
      _ = _ := by rw [full_eq]; ring
  have shrunk : 5 * decay * height ^ 2 * part ≤ 5 / 256 * full := by
    have eighth : (256 : ℝ) ≤ height ^ 8 := by
      calc (256 : ℝ) = 2 ^ 8 := by norm_num
        _ ≤ height ^ 8 := by gcongr
    have small : 256 * (height ^ 2 * rate) ≤ full := by
      calc _ ≤ height ^ 8 * (height ^ 2 * rate) := by gcongr
        _ = full := by rw [full_eq]; ring
    calc 5 * decay * height ^ 2 * part = 5 * (decay * decay) * (height ^ 2 * rate) := by
          rw [part_eq]; ring
      _ ≤ 5 * (1 * 1) * (height ^ 2 * rate) := by gcongr
      _ ≤ _ := by linarith
  rw [next, jointLoss, jointLoss, jointError_probe, jointError_probe, norm_sq_probe, norm_sq_probe]
  generalize rate * height ^ 5 * ((1 - part) * height) ^ 5 = value at score
  have gained : full ≤ (value - 1) ^ 2 - 1 := by nlinarith
  have weighed : 0 ≤ decay / 2 * (rate * height ^ 5) ^ 2 := by positivity
  have kept : decay / 2 * (5 * height ^ 2) - 5 * decay * height ^ 2 * part ≤
      decay / 2 * (5 * ((1 - part) * height) ^ 2) := by
    have : 0 ≤ 5 / 2 * decay * height ^ 2 * part ^ 2 := by positivity
    nlinarith
  rw [zero_mul, zero_pow two_ne_zero, zero_add, mul_add]
  linarith

/-- **A start for every loss at which all rates of a wide range raise the loss.** The range is never
empty: at these losses the least rate is at most `1 / 256`. -/
theorem exists_rise [Nonempty k] [Nonempty l] {decay level : ℝ} (decay_pos : 0 < decay)
    (decay_le : decay ≤ 1) (level_ge : 451632 + 10 * decay ≤ level) :
    ∃ start : AllWeights k l, jointLoss decay start = level ∧
      ∀ rate, 4 * (5 * decay / (2 * (level - 451632))) ^ 5 ≤ rate → rate ≤ 1 / (256 * decay) →
        jointLoss decay start < jointLoss decay (gradientStep (jointLoss decay) rate start) := by
  classical
  obtain ⟨first⟩ := ‹Nonempty k›
  obtain ⟨second⟩ := ‹Nonempty l›
  have above : 0 < level - 451632 := by linarith
  set square := 2 * (level - 451632) / (5 * decay) with square_eq
  have square_ge : 4 ≤ square := by
    rw [square_eq, le_div_iff₀ (by positivity)]
    linarith
  have height_sq : √square ^ 2 = square := Real.sq_sqrt (by linarith)
  have rate_eq : 4 * (5 * decay / (2 * (level - 451632))) ^ 5 = 4 / √square ^ 10 := by
    rw [show √square ^ 10 = (√square ^ 2) ^ 5 by ring, height_sq, square_eq, div_pow, div_pow]
    field_simp
  refine ⟨probe first second 0 √square, ?_, fun rate rate_ge rate_le => ?_⟩
  · rw [jointLoss, jointError_probe, norm_sq_probe, height_sq, square_eq]
    field_simp
    ring
  · exact rises_at_probe first second decay_pos decay_le (Real.le_sqrt_of_sq_le (by linarith))
      (rate_eq ▸ rate_ge) rate_le

/-- **At the loss of a random start there is a start whose loss every usual rate raises**: at the
weight decay `1 / 100` every rate from `2 * 10 ^ (-12)` to `1 / 10` raises the loss at some start
with the loss `451640`, the same start for all these rates. So no formula that knows only the loss
and the weight decay can give a rate of this range and be safe for all starts.

**What it does not say**: that a random start is like this one. -/
theorem exists_rise_at_usual_loss [Nonempty k] [Nonempty l] :
    ∃ start : AllWeights k l, jointLoss (1 / 100) start = 451640 ∧
      ∀ rate, 2 / 10 ^ 12 ≤ rate → rate ≤ 1 / 10 → jointLoss (1 / 100) start <
        jointLoss (1 / 100) (gradientStep (jointLoss (1 / 100)) rate start) := by
  obtain ⟨start, value, rises⟩ := exists_rise (k := k) (l := l) (decay := 1 / 100)
    (level := 451640) (by norm_num) (by norm_num) (by norm_num)
  exact ⟨start, value, fun rate low high =>
    rises rate (le_trans (by norm_num) low) (high.trans (by norm_num))⟩

example := exists_rise_at_usual_loss (k := Fin 97) (l := Fin 97)

/-- **`largestRate` cannot be raised by more than a factor `160`** at losses from `903264` on, twice
the loss without weights, as long as it depends on the loss at the start and on the weight decay
only. For every weight decay up to `1` and every such `level` some start with exactly this loss has
its loss raised by the first step, at any rate from `160 * largestRate decay level` to
`1 / (256 * decay)`.

**What it does not say**: that the usual random starts are like this one, or that the bound is this
close at losses below `903264`. Random starts have about half of this loss. -/
theorem largestRate_nearly_sharp [Nonempty k] [Nonempty l] {decay level : ℝ} (decay_pos : 0 < decay)
    (decay_le : decay ≤ 1) (level_ge : 903264 ≤ level) :
    ∃ start : AllWeights k l, jointLoss decay start = level ∧
      ∀ rate, 160 * largestRate decay level ≤ rate → rate ≤ 1 / (256 * decay) →
        jointLoss decay start < jointLoss decay (gradientStep (jointLoss decay) rate start) := by
  obtain ⟨start, value, rises⟩ := exists_rise (k := k) (l := l) decay_pos decay_le
    (show 451632 + 10 * decay ≤ level by linarith)
  have above : 0 < level - 451632 := by linarith
  refine ⟨start, value, fun rate low => rises rate (le_trans ?_ low)⟩
  set mean := level / (3 * decay) with mean_eq
  have level_eq : level = 3 * decay * mean := by rw [mean_eq]; field_simp
  have mean_ge : 100000 ≤ mean := by
    rw [mean_eq, le_div_iff₀ (by positivity)]
    linarith
  have part : 5 * decay / (2 * (level - 451632)) ≤ 5 / (3 * mean) := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith
  have root : √(2 * level) ≤ 6 * mean := by
    refine Real.sqrt_le_iff.mpr ⟨by linarith, ?_⟩
    rw [level_eq]
    nlinarith [mul_le_mul_of_nonneg_right decay_le (show 0 ≤ mean by linarith)]
  have bend : startBend decay level ≤ 31 / 5 * mean ^ 5 := by
    have cube : 0 < mean ^ 3 := by positivity
    have fifth : 10000000000 * mean ^ 3 ≤ mean ^ 5 := by
      calc _ = 100000 ^ 2 * mean ^ 3 := by norm_num
        _ ≤ mean ^ 2 * mean ^ 3 := by gcongr
        _ = mean ^ 5 := by ring
    have one : 1 ≤ mean ^ 3 := one_le_pow₀ (by linarith)
    unfold startBend bendOf
    rw [← mean_eq]
    calc _ ≤ 6 * mean ^ 5 + 5 * (6 * mean) * mean ^ 2 + 1 := by gcongr
      _ ≤ _ := by nlinarith
  have fifth_pos : 0 < mean ^ 5 := by positivity
  have bend_pos := startBend_pos decay_pos (show 0 ≤ level by linarith)
  calc 4 * (5 * decay / (2 * (level - 451632))) ^ 5 ≤ 4 * (5 / (3 * mean)) ^ 5 := by gcongr
    _ = 4 * (5 / 3) ^ 5 / mean ^ 5 := by rw [div_pow, mul_pow]; field_simp
    _ ≤ 160 * largestRate decay level := by
        rw [largestRate, mul_div_assoc', div_le_div_iff₀ fifth_pos bend_pos]
        nlinarith

/-- The weight decay `1 / 100`, and twice the loss without weights. -/
example := largestRate_nearly_sharp (k := Fin 97) (l := Fin 97) (decay := 1 / 100)
  (level := 903264) (by norm_num) (by norm_num) le_rfl

end Transformer.TwoBases.SelfFound
