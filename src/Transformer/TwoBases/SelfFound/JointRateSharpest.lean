module

public import Transformer.TwoBases.SelfFound.JointRate
public import Transformer.TwoBases.SelfFound.JointRateLoadedNetwork
public import Mathlib.NumberTheory.DirichletCharacter.Bounds

/-!
# At the loss of a random start `largestRate` is within a factor `4` of the best formula

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

`largestRate_sharp`: for a weight decay of at most `1`, at least `97` and `98` units in the two
layers and every `level` from `451632` on, the loss without weights, there is a start with this loss
that every rate from `4 * largestRate decay level` to `1 / (256 * decay)` raises at the first step.
So a formula that knows the loss at the start and the weight decay only, and whose rates are safe
for all starts, is below four times `largestRate` or above `1 / (256 * decay)`.

The start is `loadedNetwork`. It answers all questions with `a ≠ 0` exactly, so its error is `4656`,
and nearly all that is left of the loss is in five large weights. `JointRateSharp` has a weaker
statement for narrower layers.

**What this does not say**: that a random start is like this one. Random starts have the same loss,
but almost all of it is error, and rates far above `largestRate` do not raise it there.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l]

section Weigh

variable (first : Option (MulChar (ZMod 97) ℂ) ↪ k) (second : Option (AddChar (ZMod 97) ℂ) ↪ l)
  (height : ℝ)

lemma norm_sq_mulChar (character : MulChar (ZMod 97) ℂ) (a : ZMod 97) :
    ‖character a‖ ^ 2 = if a = 0 then 0 else 1 := by
  split_ifs with zero
  · simp [zero, MulChar.map_zero]
  · have h := DirichletCharacter.unit_norm_eq_one character (Units.mk0 a zero)
    rw [Units.val_mk0] at h
    rw [h, one_pow]

/-- **The squares of all weights of the loaded network.** -/
theorem norm_sq_loadedNetwork :
    ‖loadedNetwork first second height‖ ^ 2 = 37155 + 5 * height ^ 2 := by
  have zeros (count : ZMod 97 → ℝ) (each : ∀ a, count a = if a = 0 then 0 else 1) :
      ∑ a, count a = 96 := by
    simp only [each, sum_ite, sum_const_zero, zero_add, sum_const, nsmul_eq_mul, mul_one]
    rw [show #{a : ZMod 97 | ¬ a = 0} = 96 by decide]
    norm_num
  have characters : Fintype.card (MulChar (ZMod 97) ℂ) = 96 := by
    have h := card_quotientLayer
    rw [Fintype.card_option] at h
    exact Nat.succ_injective h
  have left := sum_extend first (loadedFirst height) (fun table => ∑ place, ‖table place‖ ^ 2)
    (by simp)
  have right := sum_extend second (loadedSecond height) (fun table => ∑ place, ‖table place‖ ^ 2)
    (by simp)
  rw [EuclideanSpace.norm_sq_eq, Fintype.sum_sum_type, Fintype.sum_prod_type,
    Fintype.sum_prod_type]
  refine (congrArg₂ (· + ·) left right).trans ?_
  have one (character : MulChar (ZMod 97) ℂ) :
      ∑ place, ‖loadedFirst height (some character) place‖ ^ 2 = 192 + 1 / 96 := by
    simp only [Fintype.sum_sum_type, loadedFirst, norm_div, RCLike.norm_conj, div_pow,
      ← sum_div, zeros _ (norm_sq_mulChar character),
      DirichletCharacter.unit_norm_eq_one character, one_pow, sum_const, card_univ,
      ZMod.card_units_eq_totient, Nat.totient_prime (Fact.out : Nat.Prime 97), nsmul_eq_mul]
    norm_num
  have two (wave : AddChar (ZMod 97) ℂ) :
      ∑ place, ‖loadedSecond height (some wave) place‖ ^ 2 = 193 + 1 / 97 := by
    simp only [Fintype.sum_sum_type, loadedSecond, norm_div, div_pow, AddChar.norm_apply, one_pow,
      sum_const, card_univ, ZMod.card, nsmul_eq_mul]
    rw [zeros (fun i => ‖if i = 0 then (0 : ℂ) else wave i‖ ^ 2) fun i => by split_ifs <;> simp]
    norm_num
  rw [Fintype.sum_option, Fintype.sum_option]
  simp only [one, two, sum_const, card_univ, characters, AddChar.card_eq, ZMod.card, nsmul_eq_mul]
  simp only [Fintype.sum_sum_type, loadedFirst, loadedSecond, apply_ite norm, ite_pow, norm_zero,
    Complex.norm_real, Real.norm_eq_abs, sq_abs, sum_ite_eq', mem_univ, ite_true,
    zero_pow two_ne_zero, sum_const_zero]
  norm_num
  ring

open Classical in
/-- `IsLoaded.rises` at the smallest such network with the weights `10` in the units that wait: at
the weight decay `1 / 100` the rate `1 / 10` raises its loss. -/
example : jointLoss (1 / 100) (loadedNetwork (.refl _) (.refl _) 10) < jointLoss (1 / 100)
    (gradientStep (jointLoss (1 / 100)) (1 / 10) (loadedNetwork (.refl _) (.refl _) 10)) :=
  (isLoaded_loadedNetwork _ _ _).rises (by norm_num) (by norm_num) (by norm_num)
    (by rw [norm_sq_loadedNetwork]; norm_num) (by norm_num) (by norm_num)

end Weigh

/-- **`largestRate` cannot be raised by a factor `4`** as long as it depends on the loss at the
start and on the weight decay only, at the losses from `451632` on, for a weight decay of at most
`1` and at least `97` and `98` units in the two layers. Some start with exactly this loss has it
raised by the first step at every rate from `4 * largestRate decay level` to `1 / (256 * decay)`.

**What it does not say**: that the usual random starts are like this one. -/
theorem largestRate_sharp (firstWidth : 97 ≤ Fintype.card k) (secondWidth : 98 ≤ Fintype.card l)
    {decay level : ℝ} (decay_pos : 0 < decay) (decay_le : decay ≤ 1) (level_ge : 451632 ≤ level) :
    ∃ start : AllWeights k l, jointLoss decay start = level ∧
      ∀ rate, 4 * largestRate decay level ≤ rate → rate ≤ 1 / (256 * decay) →
        jointLoss decay start < jointLoss decay (gradientStep (jointLoss decay) rate start) := by
  classical
  obtain ⟨first⟩ := Function.Embedding.nonempty_of_card_le (α := Option (MulChar (ZMod 97) ℂ))
    (β := k) (card_quotientLayer.trans_le firstWidth)
  obtain ⟨second⟩ := Function.Embedding.nonempty_of_card_le (α := Option (AddChar (ZMod 97) ℂ))
    (β := l) (by rwa [Fintype.card_option, AddChar.card_eq, ZMod.card])
  set mean := level / (3 * decay) with mean_eq
  have level_eq : level = 3 * decay * mean := by rw [mean_eq]; field_simp
  have mean_ge : 100000 ≤ mean := by
    rw [mean_eq, le_div_iff₀ (by positivity)]
    linarith
  set square := 2 * (level - 4656 - decay / 2 * 37155) / (5 * decay) with square_eq
  have square_ge : 1138 / 1000 * mean ≤ square := by
    rw [square_eq, le_div_iff₀ (by positivity)]
    nlinarith
  have square_pos : 0 < square := by linarith
  have height_sq : √square ^ 2 = square := Real.sq_sqrt square_pos.le
  have height_pow : √square ^ 10 = square ^ 5 := by
    rw [show √square ^ 10 = (√square ^ 2) ^ 5 by ring, height_sq]
  have loaded := isLoaded_loadedNetwork first second √square
  have size := norm_sq_loadedNetwork first second √square
  rw [height_sq] at size
  refine ⟨loadedNetwork first second √square, ?_, fun rate low high =>
    loaded.rises decay_pos decay_le (Real.sqrt_pos.mpr square_pos) ?_ ?_ high⟩
  · rw [jointLoss, loaded.error_eq, size, square_eq]
    field_simp
    ring
  · rw [size, height_pow]
    have large : 100000 ≤ square := by linarith
    calc 10 * (37155 + 5 * square) ≤ 100000 ^ 4 * square := by linarith
      _ ≤ square ^ 4 * square := by gcongr
      _ = square ^ 5 := by ring
  · have root : √(2 * level) ≤ 6 * mean := by
      refine Real.sqrt_le_iff.mpr ⟨by linarith, ?_⟩
      rw [level_eq]
      nlinarith [mul_le_mul_of_nonneg_right decay_le (show 0 ≤ mean by linarith)]
    have bend : startBend decay level ≤ 31 / 5 * mean ^ 5 := by
      have fifth : 10000000000 * mean ^ 3 ≤ mean ^ 5 := by
        calc _ = 100000 ^ 2 * mean ^ 3 := by norm_num
          _ ≤ mean ^ 2 * mean ^ 3 := by gcongr
          _ = mean ^ 5 := by ring
      have one : 1 ≤ mean ^ 3 := one_le_pow₀ (by linarith)
      unfold startBend bendOf
      rw [← mean_eq]
      calc _ ≤ 6 * mean ^ 5 + 5 * (6 * mean) * mean ^ 2 + 1 := by gcongr
        _ ≤ _ := by nlinarith
    have bend_pos := startBend_pos decay_pos (show 0 ≤ level by linarith)
    have fifth_pos : 0 < mean ^ 5 := by positivity
    refine le_trans ?_ low
    rw [height_pow, largestRate, mul_div_assoc', div_le_div_iff₀ (by positivity) bend_pos]
    calc 9 / 4 * startBend decay level ≤ 9 / 4 * (31 / 5 * mean ^ 5) := by gcongr
      _ ≤ 4 * 2 * (1138 / 1000 * mean) ^ 5 := by
          rw [mul_pow]
          nlinarith
      _ ≤ 4 * 2 * square ^ 5 := by gcongr

/-- The widths of the runs and the loss of a random start, at the weight decay `1 / 100`. -/
example := largestRate_sharp (k := Fin 128) (l := Fin 128) (decay := 1 / 100) (level := 451640)
  (by simp) (by simp) (by norm_num) (by norm_num) (by norm_num)

end Transformer.TwoBases.SelfFound
