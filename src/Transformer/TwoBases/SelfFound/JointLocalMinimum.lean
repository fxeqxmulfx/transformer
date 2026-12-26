module

public import Transformer.TwoBases.SelfFound.JointNearTable

/-!
# One wave with a table of the denominators is a local minimum: the theorem

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `eventually_jointLoss_table_le`: the network `tableNetwork`, with the scales at which it rests, is
  a local minimum of the loss of all weights of both layers, for any set of denominators in the
  table and any widths that have room for it.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

local notation "⟪" x ", " y "⟫" => inner ℂ x y

variable {k l : Type*} [Fintype k] [Fintype l] {living : Finset (ZMod 97)ˣ} (place : living ↪ k)
  (unit : l) {wave : AddChar (ZMod 97) ℂ}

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
  have card_pos : (0 : ℝ) < living.card := by
    rw [Nat.cast_pos, ← Fintype.card_coe]
    exact Fintype.card_pos
  have root_pos : 0 < √(living.card : ℝ) := Real.sqrt_pos.mpr card_pos
  have root_sq : √(living.card : ℝ) ^ 2 = living.card := Real.sq_sqrt card_pos.le
  have height_pos : 0 < height := by rw [height_eq]; positivity
  have decay_pos : 0 < decay := by
    rw [decay_eq]
    exact mul_pos root_pos (mul_pos (by positivity) (sub_pos.mpr shallow))
  have value : jointLoss decay (tableNetwork wave place unit first second) =
      903264 / 2 + living.card * well √97 (radius * height) (radius * height) := by
    rw [jointLoss_tableNetwork place unit first second, strength_eq]
    simp only [first_norm, second_norm, Complex.ofReal_re, Complex.norm_real, Real.norm_eq_abs,
      sq_abs, well]
    have share : decay / 2 * (living.card * (radius ^ 2 + radius ^ 2 + radius ^ 2) +
        (height ^ 2 + height ^ 2 + height ^ 2)) = living.card *
          (3 * ((radius * height) ^ 2 * (√97 - (radius * height) ^ 3)) * (radius * height)) := by
      rw [decay_eq]
      generalize (radius * height) ^ 2 * (√97 - (radius * height) ^ 3) = pull
      rw [height_eq]
      linear_combination (3 / 2 * √(living.card : ℝ) * pull * radius ^ 2) * root_sq
    rw [share]
    ring
  filter_upwards [eventually_nearTable place unit wave_ne radius_pos height_pos first_norm
    second_norm shallow deep, eventually_livingLoss_le place unit
      (restSquares_table wave place unit first second) decay_pos] with weights near quiet
  have := near.le_livingLoss place unit wave_ne decay_eq decay_pos.le
  rw [value]
  linarith

end Transformer.TwoBases.SelfFound
