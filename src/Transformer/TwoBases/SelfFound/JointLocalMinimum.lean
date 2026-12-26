module

public import Transformer.TwoBases.SelfFound.JointNearTable

/-!
# One wave with a table of the denominators is a local minimum: the theorem

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `eventually_jointLoss_le_of_atRest`: a network with one wave at rest (`OneWaveAtRest`) is a local
  minimum of the loss of all weights of both layers. Which functions of the denominators its units
  hold does not matter, as long as they are orthogonal and of one size.
* `eventually_jointLoss_table_le`: so the network `tableNetwork`, with the scales at which it rests,
  is a local minimum, for any set of denominators in the table and any widths that have room for it.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l] {living : Finset (ZMod 97)ˣ} (place : living ↪ k)
  (unit : l) {wave : AddChar (ZMod 97) ℂ}

/-- What the units cost and win when a network with one wave rests. -/
lemma rest_value [Nonempty living] {radius height decay : ℝ}
    (height_eq : height = √living.card * radius)
    (decay_eq : decay = √living.card * ((radius * height) ^ 2 * (√97 - (radius * height) ^ 3))) :
    living.card * (1 / 2 * ((radius * height) ^ 3) ^ 2 - √97 * (radius * height) ^ 3) +
      decay / 2 * (living.card * (radius ^ 2 + radius ^ 2 + radius ^ 2) +
        (height ^ 2 + height ^ 2 + height ^ 2)) =
      living.card * well √97 (radius * height) (radius * height) := by
  have root_sq : √(living.card : ℝ) ^ 2 = living.card := Real.sq_sqrt (Nat.cast_nonneg _)
  have share : decay / 2 * (living.card * (radius ^ 2 + radius ^ 2 + radius ^ 2) +
      (height ^ 2 + height ^ 2 + height ^ 2)) = living.card *
        (3 * ((radius * height) ^ 2 * (√97 - (radius * height) ^ 3)) * (radius * height)) := by
    rw [decay_eq]
    generalize (radius * height) ^ 2 * (√97 - (radius * height) ^ 3) = pull
    rw [height_eq]
    linear_combination (3 / 2 * √(living.card : ℝ) * pull * radius ^ 2) * root_sq
  rw [share, well]
  ring

/-- **A network with one wave at rest is a local minimum of the loss of both layers.** Near it the
loss is at least its value there, plus a quarter of the weight decay of the units that are not
chosen. -/
theorem eventually_jointLoss_le_of_atRest [Nonempty living] (wave_ne : wave ≠ 1)
    {point : AllWeights k l} {radius height decay : ℝ} (radius_pos : 0 < radius)
    (height_eq : height = √living.card * radius)
    (rest : OneWaveAtRest place unit wave radius height point)
    (quiet : restSquares place unit point = 0)
    (value : jointLoss decay point =
      903264 / 2 + living.card * well √97 (radius * height) (radius * height))
    (shallow : (radius * height) ^ 3 < √97) (deep : 2 * √97 < 5 * (radius * height) ^ 3)
    (decay_eq : decay = √living.card * ((radius * height) ^ 2 * (√97 - (radius * height) ^ 3))) :
    ∀ᶠ weights in 𝓝 point,
      jointLoss decay point + decay / 4 * restSquares place unit weights ≤
        jointLoss decay weights := by
  have root_pos : 0 < √(living.card : ℝ) := by
    rw [Real.sqrt_pos, Nat.cast_pos, ← Fintype.card_coe]
    exact Fintype.card_pos
  have height_pos : 0 < height := by rw [height_eq]; positivity
  have decay_pos : 0 < decay := by
    rw [decay_eq]
    exact mul_pos root_pos (mul_pos (by positivity) (sub_pos.mpr shallow))
  filter_upwards [eventually_nearTable place unit radius_pos height_pos rest shallow deep,
    eventually_livingLoss_le place unit quiet decay_pos] with weights near calm
  have := near.le_livingLoss place unit wave_ne decay_eq decay_pos.le
  rw [value]
  linarith

omit [Fintype k] [Fintype l] in
/-- One wave with a table of the denominators is at rest in this sense. -/
lemma oneWaveAtRest_table [Nonempty living] (wave_ne : wave ≠ 1) {first second : Fin 3 → ℂ}
    {radius height : ℝ} (radius_pos : 0 < radius) (height_pos : 0 < height)
    (first_norm : ∀ i, ‖first i‖ = radius) (second_norm : ∀ i, ‖second i‖ = height) :
    OneWaveAtRest place unit wave radius height
      (tableNetwork wave place unit first second) where
  bond b := by rw [bond_table, norm_mul, second_norm, first_norm]
  numerators i j := by rw [inner_numeratorVector_table place unit wave_ne, first_norm]
  partners i j := by rw [inner_partnerVector_table place unit wave_ne, first_norm]
  single other differs := by rw [sum_livingRead_table_conj, ite_eq_right differs]
  amount := by
    have card_ne : (living.card : ℂ) ≠ 0 := by
      rw [Nat.cast_ne_zero, ← Fintype.card_coe]
      exact Fintype.card_ne_zero
    have nonzero {z : ℂ} {size : ℝ} (norm : ‖z‖ = size) (pos : 0 < size) : z ≠ 0 :=
      norm_pos_iff.mp (norm ▸ pos)
    rw [sum_livingRead_table_conj, ite_eq_left rfl]
    exact mul_ne_zero card_ne (mul_ne_zero sqrt_ninety_seven_ne (mul_ne_zero (mul_ne_zero
      (mul_ne_zero (nonzero (second_norm 0) height_pos) (nonzero (first_norm 2) radius_pos))
        (nonzero (first_norm 0) radius_pos)) (nonzero (first_norm 1) radius_pos)))
  summands := by
    rw [← sq_eq_sq₀ (zero_le_size _) height_pos.le, size_summands_table, second_norm]
  outs := by rw [← sq_eq_sq₀ (zero_le_size _) height_pos.le, size_outs_table, second_norm]
  first b := by simp only [firstSquares_table, first_norm]; ring
  second := by simp only [secondSquares_table, second_norm]; ring

/-- **One wave with a table of the denominators is a local minimum of the loss of both layers.** The
table holds any set `living` of denominators, and the widths are any that have room for it. The
scales are those at which the network rests: `radius` for the units of the first layer, `height` for
the unit of the second, with a real product. Near this network the loss is at least its value there,
plus a quarter of the weight decay of the units that the table does not use. -/
theorem eventually_jointLoss_table_le [Nonempty living] (wave_ne : wave ≠ 1)
    {first second : Fin 3 → ℂ} {radius height decay : ℝ} (radius_pos : 0 < radius)
    (height_eq : height = √living.card * radius) (first_norm : ∀ i, ‖first i‖ = radius)
    (second_norm : ∀ i, ‖second i‖ = height)
    (strength_eq : strength first second = (((radius * height) ^ 3 : ℝ) : ℂ))
    (shallow : (radius * height) ^ 3 < √97) (deep : 2 * √97 < 5 * (radius * height) ^ 3)
    (decay_eq : decay = √living.card * ((radius * height) ^ 2 * (√97 - (radius * height) ^ 3))) :
    ∀ᶠ weights in 𝓝 (tableNetwork wave place unit first second),
      jointLoss decay (tableNetwork wave place unit first second) +
        decay / 4 * restSquares place unit weights ≤ jointLoss decay weights := by
  have height_pos : 0 < height := by
    rw [height_eq]
    refine mul_pos ?_ radius_pos
    rw [Real.sqrt_pos, Nat.cast_pos, ← Fintype.card_coe]
    exact Fintype.card_pos
  refine eventually_jointLoss_le_of_atRest place unit wave_ne radius_pos height_eq
    (oneWaveAtRest_table place unit wave_ne radius_pos height_pos first_norm second_norm)
    (restSquares_table wave place unit first second) ?_ shallow deep decay_eq
  rw [jointLoss_tableNetwork place unit first second, strength_eq]
  simp only [first_norm, second_norm, Complex.ofReal_re, Complex.norm_real, Real.norm_eq_abs,
    sq_abs]
  rw [add_assoc, rest_value height_eq decay_eq]

end Transformer.TwoBases.SelfFound
