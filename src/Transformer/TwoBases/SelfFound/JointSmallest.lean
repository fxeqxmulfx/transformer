module

public import Transformer.TwoBases.SelfFound.JointScales

/-!
# The smallest table, with numbers

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

One unit in each layer, a table of the denominator `1` alone, and all six scales equal to `√2`, so
their product is `8`. With the weight decay `4 * (√97 - 8)`, about `7.4`, this network is at rest.

* `smallest_table_loss`: its loss is `903264 / 2 + 16 * √97 - 160`, below that of the network
  without weights by about `2.4`.
* `smallest_table_isLocalMin`: it is a local minimum of the loss of all weights.

So the hypotheses of `eventually_jointLoss_table_le`, `scales_of_critical` and
`eventually_le_of_critical` can be met.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology

/-- The network with one unit in each layer that knows the denominator `1`. -/
noncomputable def smallestTable : AllWeights ({1} : Finset (ZMod 97)ˣ) Unit :=
  tableNetwork ZMod.stdAddChar (Function.Embedding.refl _) () (fun _ => ((√2 : ℝ) : ℂ))
    fun _ => ((√2 : ℝ) : ℂ)

lemma sqrt_ninety_seven_between : 98 / 10 < √(97 : ℝ) ∧ √(97 : ℝ) < 99 / 10 := by
  constructor
  · rw [Real.lt_sqrt (by norm_num)]; norm_num
  · rw [Real.sqrt_lt' (by norm_num)]; norm_num

lemma smallest_scale (i : Fin 3) : ‖(fun _ : Fin 3 => ((√2 : ℝ) : ℂ)) i‖ = √2 := by
  rw [Complex.norm_real, Real.norm_of_nonneg (Real.sqrt_nonneg _)]

lemma smallest_strength : strength (fun _ => ((√2 : ℝ) : ℂ)) (fun _ => ((√2 : ℝ) : ℂ)) = 8 := by
  have square : ((√2 : ℝ) : ℂ) ^ 2 = 2 := by
    rw [← Complex.ofReal_pow, Real.sq_sqrt (by norm_num)]
    norm_num
  calc _ = (((√2 : ℝ) : ℂ) ^ 2) ^ 3 := by rw [strength]; ring
    _ = 8 := by rw [square]; norm_num

/-- The loss of the smallest table. -/
theorem smallest_table_loss : jointLoss (4 * (√97 - 8)) smallestTable =
    903264 / 2 + 16 * √97 - 160 := by
  have square : √(2 : ℝ) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  rw [smallestTable, jointLoss_tableNetwork, smallest_strength]
  simp only [Complex.norm_real, Real.norm_of_nonneg (Real.sqrt_nonneg _), square, card_singleton,
    Nat.cast_one, Complex.norm_ofNat, Complex.re_ofNat]
  ring

/-- **The smallest table is a local minimum of the loss of all weights.** -/
theorem smallest_table_isLocalMin : IsLocalMin (jointLoss (4 * (√97 - 8))) smallestTable := by
  obtain ⟨low, high⟩ := sqrt_ninety_seven_between
  have square : √(2 : ℝ) * √2 = 2 := Real.mul_self_sqrt (by norm_num)
  have : Nonempty ({1} : Finset (ZMod 97)ˣ) := ⟨⟨1, mem_singleton_self _⟩⟩
  have near := eventually_jointLoss_table_le (k := ({1} : Finset (ZMod 97)ˣ)) (l := Unit)
    (living := {1}) (Function.Embedding.refl _) () stdAddChar_ne (radius := √2) (height := √2)
    (decay := 4 * (√97 - 8)) (by positivity) (by simp) smallest_scale smallest_scale
    (by rw [smallest_strength, square]; norm_num) (by rw [square]; linarith)
    (by rw [square]; linarith) (by rw [square]; norm_num)
  filter_upwards [near] with weights h
  have nonneg := mul_nonneg (by linarith : 0 ≤ 4 * (√97 - 8) / 4)
    (restSquares_nonneg (Function.Embedding.refl _) () weights)
  exact (le_add_of_nonneg_right nonneg).trans h

/-- The gradient at the smallest table is zero and its loss is low, so its scales are bound by
`scales_of_critical`. -/
example : ∃ radius > 0, (∀ _ : Fin 3, ‖((√2 : ℝ) : ℂ)‖ = radius) ∧
    (radius * radius) ^ 3 < √97 ∧ 4 * √97 < 5 * (radius * radius) ^ 3 := by
  obtain ⟨low, high⟩ := sqrt_ninety_seven_between
  have : Nonempty ({1} : Finset (ZMod 97)ˣ) := ⟨⟨1, mem_singleton_self _⟩⟩
  have critical : gradient (jointLoss (4 * (√97 - 8))) smallestTable = 0 := by
    rw [gradient, smallest_table_isLocalMin.fderiv_eq_zero, map_zero]
  have below : jointLoss (4 * (√97 - 8)) smallestTable < 903264 / 2 := by
    rw [smallest_table_loss]; linarith
  obtain ⟨radius, positive, norm, -, -, shallow, deep, -⟩ :=
    scales_of_critical (by linarith) critical below
  simp only [card_singleton, Nat.cast_one, Real.sqrt_one, one_mul] at shallow deep
  exact ⟨radius, positive, norm, shallow, deep⟩

/-- The smallest table is a network with one wave at rest in the sense of `OneWaveAtRest`. -/
example : OneWaveAtRest (Function.Embedding.refl _) () ZMod.stdAddChar √2 √2 smallestTable :=
  have : Nonempty ({1} : Finset (ZMod 97)ˣ) := ⟨⟨1, mem_singleton_self _⟩⟩
  oneWaveAtRest_table _ _ stdAddChar_ne (by positivity) (by positivity) smallest_scale
    smallest_scale

end Transformer.TwoBases.SelfFound
