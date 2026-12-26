module

public import Transformer.TwoBases.SelfFound.JointRate
public import Transformer.TwoBases.SelfFound.JointRateProbe

/-!
# No formula in the loss and the weight decay allows much larger rates

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

`largestRate` is very small. `largestRate_nearly_sharp` says that this is so because the loss at the
start says little about the weights: for every weight decay up to `1` and every loss from
`903264 = 2 * 451632` on there is a start with this loss at which one step with a rate of at most
`160 * largestRate` raises the loss.

The start has no right answers and five weights of one large size in a row, and the sixth weight of
the row is `0` (`probe`). The gradient at the sixth weight is the fifth power of this size, so with
too large a rate the first step makes one score far larger than its label.

**What this does not say**: that a random start of a run is such a network. Its weights are spread
over many units, and rates far above `largestRate` do not raise the loss there. A formula for them
has to use more of the start than its loss. Nor does it say anything about losses below `903264`,
where the usual starts lie, at about `451640`. There `largestRate` could be further from the truth.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Transformer.Landscape.SaddleAvoidance

variable {k l : Type*} [Fintype k] [Fintype l]

/-- A step with the rate `4 / height ^ 10` raises the loss at `probe 0 height`. -/
lemma rises_at_probe [DecidableEq k] [DecidableEq l] (first : k) (second : l) {decay height : ℝ}
    (decay_pos : 0 < decay) (decay_le : decay ≤ 1) (height_ge : 2 ≤ height) :
    jointLoss decay (probe first second 0 height) < jointLoss decay
      (gradientStep (jointLoss decay) (4 / height ^ 10) (probe first second 0 height)) := by
  have height_pos : 0 < height := by linarith
  have power : (1024 : ℝ) ≤ height ^ 10 := by
    calc (1024 : ℝ) = 2 ^ 10 := by norm_num
      _ ≤ height ^ 10 := by gcongr
  set rate := 4 / height ^ 10 with rate_eq
  have rate_pos : 0 < rate := by positivity
  have full : rate * height ^ 10 = 4 := by rw [rate_eq]; field_simp
  set part := rate * decay with part_eq
  have part_pos : 0 < part := by positivity
  have part_le : part ≤ 1 / 256 := by
    have : rate ≤ 1 / 256 := by
      rw [rate_eq, div_le_iff₀ (by positivity)]
      linarith
    calc part ≤ 1 / 256 * 1 := by rw [part_eq]; gcongr
      _ = 1 / 256 := mul_one _
  have next : gradientStep (jointLoss decay) rate (probe first second 0 height) =
      probe first second (rate * height ^ 5) ((1 - part) * height) := by
    rw [gradientStep, gradient_probe, sub_eq_add_neg, ← neg_smul, probe_add]
    congr 1
    · ring
    · rw [part_eq]; ring
  have share : 1 - 5 * part ≤ (1 - part) ^ 5 := by
    have h := one_add_mul_le_pow (show (-2 : ℝ) ≤ -part by linarith) 5
    norm_num at h
    calc _ = 1 + 5 * -part := by ring
      _ ≤ (1 + -part) ^ 5 := by simpa using h
      _ = _ := by ring
  have score : 3 ≤ rate * height ^ 5 * ((1 - part) * height) ^ 5 := by
    calc (3 : ℝ) ≤ 4 * (1 - part) ^ 5 := by linarith
      _ = rate * height ^ 10 * (1 - part) ^ 5 := by rw [full]
      _ = _ := by ring
  have shrunk : 5 * decay * height ^ 2 * part ≤ 1 := by
    have small : height ^ 2 * rate ≤ 1 / 64 := by
      have eighth : (256 : ℝ) ≤ height ^ 8 := by
        calc (256 : ℝ) = 2 ^ 8 := by norm_num
          _ ≤ height ^ 8 := by gcongr
      have : height ^ 2 * rate = 4 / height ^ 8 := by rw [rate_eq]; field_simp
      rw [this, div_le_div_iff₀ (by positivity) (by norm_num)]
      linarith
    calc 5 * decay * height ^ 2 * part = 5 * (decay * decay) * (height ^ 2 * rate) := by
          rw [part_eq]; ring
      _ ≤ 5 * (1 * 1) * (1 / 64) := by gcongr
      _ ≤ 1 := by norm_num
  rw [next, jointLoss, jointLoss, jointError_probe, jointError_probe, norm_sq_probe, norm_sq_probe]
  generalize rate * height ^ 5 * ((1 - part) * height) ^ 5 = value at score
  have gained : 3 ≤ (value - 1) ^ 2 - 1 := by nlinarith
  have weighed : 0 ≤ decay / 2 * (rate * height ^ 5) ^ 2 := by positivity
  have kept : decay / 2 * (5 * height ^ 2) - 5 * decay * height ^ 2 * part ≤
      decay / 2 * (5 * ((1 - part) * height) ^ 2) := by
    have : 0 ≤ 5 / 2 * decay * height ^ 2 * part ^ 2 := by positivity
    nlinarith
  rw [zero_mul, zero_pow two_ne_zero, zero_add, mul_add]
  linarith

/-- **`largestRate` cannot be raised by more than a factor `160`** as long as it depends on the loss
at the start and on the weight decay only: for every weight decay up to `1` and every `level` of at
least `903264`, twice the loss without weights, there are a start with exactly this loss and a rate
of at most `160 * largestRate decay level` whose first step raises the loss.

**What it does not say**: that the usual random starts are like this one, or that the bound is this
close at losses below `903264`. -/
theorem largestRate_nearly_sharp [Nonempty k] [Nonempty l] {decay level : ℝ} (decay_pos : 0 < decay)
    (decay_le : decay ≤ 1) (level_ge : 903264 ≤ level) :
    ∃ (start : AllWeights k l) (rate : ℝ), 0 < rate ∧ rate ≤ 160 * largestRate decay level ∧
      jointLoss decay start = level ∧
      jointLoss decay start < jointLoss decay (gradientStep (jointLoss decay) rate start) := by
  classical
  obtain ⟨first⟩ := ‹Nonempty k›
  obtain ⟨second⟩ := ‹Nonempty l›
  set square := 2 * (level - 451632) / (5 * decay) with square_eq
  have mean_ge : level / (5 * decay) ≤ square := by
    rw [square_eq]
    gcongr
    linarith
  have mean_large : 100000 ≤ level / (5 * decay) := by
    rw [le_div_iff₀ (by positivity)]
    linarith
  set height := √square with height_eq
  have height_sq : height ^ 2 = square := Real.sq_sqrt (by linarith)
  have height_ge : 2 ≤ height := Real.le_sqrt_of_sq_le (by linarith)
  refine ⟨probe first second 0 height, 4 / height ^ 10, by positivity, ?_, ?_,
    rises_at_probe first second decay_pos decay_le height_ge⟩
  · set mean := level / (3 * decay) with mean_eq
    have mean_part : level / (5 * decay) = 3 / 5 * mean := by rw [mean_eq]; field_simp
    rw [mean_part] at mean_ge mean_large
    have mean_ge' : 100000 ≤ mean := by linarith
    have power : (3 / 5 * mean) ^ 5 ≤ height ^ 10 := by
      calc (3 / 5 * mean) ^ 5 ≤ square ^ 5 := by gcongr
        _ = height ^ 10 := by rw [← height_sq]; ring
    have level_eq : level = 3 * decay * mean := by rw [mean_eq]; field_simp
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
    rw [largestRate, mul_div_assoc', div_le_div_iff₀ (by positivity)
      (startBend_pos decay_pos (by linarith))]
    calc 4 * startBend decay level ≤ 4 * (31 / 5 * mean ^ 5) := by gcongr
      _ ≤ 160 * 2 * (3 / 5 * mean) ^ 5 := by
          have : 0 < mean ^ 5 := by positivity
          rw [mul_pow]
          linarith
      _ ≤ 160 * 2 * height ^ 10 := by gcongr
  · rw [jointLoss, jointError_probe, norm_sq_probe, height_sq, square_eq]
    field_simp
    ring

/-- The weight decay `1 / 100`, and twice the loss without weights. -/
example := largestRate_nearly_sharp (k := Fin 97) (l := Fin 97) (decay := 1 / 100)
  (level := 903264) (by norm_num) (by norm_num) le_rfl

end Transformer.TwoBases.SelfFound
