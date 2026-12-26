module

public import Transformer.TwoBases.SelfFound.JointMinimum
public import Transformer.TwoBases.SelfFound.JointBessel

/-!
# Near a network with one wave and a table

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `eventually_nearTable`: near the network `tableNetwork` the hypotheses of the inequality of
  `JointMinimum` (`NearTable`) hold, by continuity.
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

omit [Fintype k] [Fintype l] in
lemma continuous_livingRead (pair : Pair) :
    Continuous fun weights : AllWeights k l => livingRead place unit weights pair := by
  unfold livingRead bond reads writes numerators denominators
  fun_prop

omit [Fintype k] [Fintype l] in
lemma continuous_size_summands :
    Continuous fun weights : AllWeights k l => size (summands weights unit) := by
  unfold size summands
  fun_prop

omit [Fintype k] [Fintype l] in
lemma continuous_size_outs :
    Continuous fun weights : AllWeights k l => size (outs weights unit) := by
  unfold size outs
  fun_prop

omit [Fintype k] [Fintype l] in
/-- **Near the table the hypotheses of the inequality hold.** -/
lemma eventually_nearTable [Nonempty living] (wave_ne : wave ≠ 1) {first second : Fin 3 → ℂ}
    {radius height : ℝ} (radius_pos : 0 < radius) (height_pos : 0 < height)
    (first_norm : ∀ i, ‖first i‖ = radius) (second_norm : ∀ i, ‖second i‖ = height)
    (shallow : (radius * height) ^ 3 < √97) (deep : 2 * √97 < 5 * (radius * height) ^ 3) :
    ∀ᶠ weights in 𝓝 (tableNetwork wave place unit first second),
      NearTable place unit wave (radius * height) weights := by
  set point := tableNetwork wave place unit first second with hpoint
  have nonzero {z : ℂ} {size : ℝ} (norm : ‖z‖ = size) (pos : 0 < size) : z ≠ 0 :=
    norm_pos_iff.mp (norm ▸ pos)
  have bondNorm (b : living) : ‖bond place unit point b‖ = height * radius := by
    rw [hpoint, bond_table, norm_mul, second_norm, first_norm]
  have numeratorNorm (b : living) : ‖numeratorVector place point b‖ = radius := by
    rw [norm_numeratorVector, ← sq_eq_sq₀ (zero_le_size _) radius_pos.le, hpoint,
      size_numerators_table, first_norm]
  have partnerNorm (b : living) : ‖partnerVector place wave point b‖ = radius := by
    rw [norm_partnerVector place wave_ne, ← sq_eq_sq₀ (zero_le_size _) radius_pos.le, hpoint,
      size_denominators_table, first_norm]
  have numeratorContinuous (b : living) := (continuous_numeratorVector (k := k) (l := l)
    place b).continuousAt (x := point)
  have partnerContinuous (b : living) := (continuous_partnerVector (k := k) (l := l)
    place wave b).continuousAt (x := point)
  have bondContinuous (b : living) := (continuous_bond place unit b).continuousAt (x := point)
  have numerator_ne (b : living) : numeratorVector place point b ≠ 0 :=
    norm_pos_iff.mp (numeratorNorm b ▸ radius_pos)
  have partner_ne (b : living) : partnerVector place wave point b ≠ 0 :=
    norm_pos_iff.mp (partnerNorm b ▸ radius_pos)
  have alive : ∀ᶠ weights in 𝓝 point, ∀ b, bond place unit weights b ≠ 0 ∧
      numeratorVector place weights b ≠ 0 ∧ partnerVector place wave weights b ≠ 0 :=
    eventually_all.mpr fun b => ((bondContinuous b).eventually_ne
      (norm_pos_iff.mp (by rw [bondNorm]; positivity))).and
        (((numeratorContinuous b).eventually_ne (numerator_ne b)).and
          ((partnerContinuous b).eventually_ne (partner_ne b)))
  have leads : ∀ᶠ weights in 𝓝 point, ∀ other : AddChar (ZMod 97) ℂ,
      ‖∑ pair : Pair, livingRead place unit weights pair *
        conj (other (pair.1 / (pair.2 : ZMod 97)))‖ ≤
      ‖∑ pair : Pair, livingRead place unit weights pair *
        conj (wave (pair.1 / (pair.2 : ZMod 97)))‖ := by
    have amountContinuous (other : AddChar (ZMod 97) ℂ) : Continuous fun weights =>
        ‖∑ pair : Pair, livingRead place unit weights pair *
          conj (other (pair.1 / (pair.2 : ZMod 97)))‖ :=
      (continuous_finsetSum _ fun pair _ =>
        (continuous_livingRead place unit pair).mul continuous_const).norm
    refine eventually_all.mpr fun other => ?_
    rcases eq_or_ne other wave with rfl | differs
    · exact Eventually.of_forall fun _ => le_rfl
    · refine (((amountContinuous other).tendsto point).eventually_lt
        ((amountContinuous wave).tendsto point) ?_).mono fun _ h => h.le
      rw [hpoint, sum_livingRead_table_conj, sum_livingRead_table_conj, ite_eq_right differs,
        ite_eq_left rfl, norm_zero, norm_pos_iff]
      have card_ne : (living.card : ℂ) ≠ 0 := by
        rw [Nat.cast_ne_zero, ← Fintype.card_coe]
        exact Fintype.card_ne_zero
      exact mul_ne_zero card_ne (mul_ne_zero sqrt_ninety_seven_ne (mul_ne_zero (mul_ne_zero
        (mul_ne_zero (nonzero (second_norm 0) height_pos) (nonzero (first_norm 2) radius_pos))
          (nonzero (first_norm 0) radius_pos)) (nonzero (first_norm 1) radius_pos)))
  set bound := (height * radius ^ 3 + √97 / height ^ 2) / 2 with hbound
  have room : height * radius ^ 3 < √97 / height ^ 2 := by
    rw [lt_div_iff₀ (by positivity)]
    calc _ = (radius * height) ^ 3 := by ring
      _ < _ := shallow
  have bessel : ∀ᶠ weights in 𝓝 point,
      size (summands weights unit) * size (outs weights unit) * bound ≤ √97 := by
    have h := (((continuous_size_summands (k := k) (l := l) unit).mul
      (continuous_size_outs unit)).mul (continuous_const (y := bound))).tendsto point
    refine (h.eventually_lt_const ?_).mono fun _ h => h.le
    have summandSize : size (summands point unit) = height := by
      rw [← sq_eq_sq₀ (zero_le_size _) height_pos.le, hpoint, size_summands_table, second_norm]
    have outSize : size (outs point unit) = height := by
      rw [← sq_eq_sq₀ (zero_le_size _) height_pos.le, hpoint, size_outs_table, second_norm]
    change size (summands point unit) * size (outs point unit) * bound < √97
    rw [summandSize, outSize]
    have below : bound < √97 / height ^ 2 := by rw [hbound]; linarith
    calc _ = bound * height ^ 2 := by ring
      _ < √97 / height ^ 2 * height ^ 2 := mul_lt_mul_of_pos_right below (by positivity)
      _ = _ := div_mul_cancel₀ _ (by positivity)
  have ratio : height * radius * radius / radius = height * radius := by field_simp
  have numeratorBessel := eventually_weighted_bessel (point := point)
    (share := fun weights b => ‖bond place unit weights b‖ * ‖partnerVector place wave weights b‖ /
      ‖numeratorVector place weights b‖) (family := fun weights => numeratorVector place weights)
    (fun _ _ => by positivity)
    (fun b => ((bondContinuous b).norm.mul (partnerContinuous b).norm).div
      (numeratorContinuous b).norm (norm_ne_zero_iff.mpr (numerator_ne b)))
    numeratorContinuous (square := height * radius ^ 3) (bound := bound) (by positivity)
    (by rw [hbound]; linarith)
    (fun i j => by
      rw [bondNorm, partnerNorm, numeratorNorm, ratio, hpoint,
        inner_numeratorVector_table place unit wave_ne, first_norm]
      split_ifs
      · push_cast; ring
      · rw [mul_zero])
    (fun i j => by simp only [bondNorm, partnerNorm, numeratorNorm])
  have partnerBessel := eventually_weighted_bessel (point := point)
    (share := fun weights b => ‖bond place unit weights b‖ * ‖numeratorVector place weights b‖ /
      ‖partnerVector place wave weights b‖)
    (family := fun weights => partnerVector place wave weights)
    (fun _ _ => by positivity)
    (fun b => ((bondContinuous b).norm.mul (numeratorContinuous b).norm).div
      (partnerContinuous b).norm (norm_ne_zero_iff.mpr (partner_ne b)))
    partnerContinuous (square := height * radius ^ 3) (bound := bound) (by positivity)
    (by rw [hbound]; linarith)
    (fun i j => by
      rw [bondNorm, partnerNorm, numeratorNorm, ratio, hpoint,
        inner_partnerVector_table place unit wave_ne, first_norm]
      split_ifs
      · push_cast; ring
      · rw [mul_zero])
    (fun i j => by simp only [bondNorm, partnerNorm, numeratorNorm])
  have levelContinuous (b : living) : Continuous fun weights : AllWeights k l =>
      √(firstSquares weights (place b) / 3) * √(secondSquares weights unit / 3) :=
    ((continuous_firstSquares _).div_const _).sqrt.mul
      ((continuous_secondSquares _).div_const _).sqrt
  have levelAt (b : living) : √(firstSquares point (place b) / 3) *
      √(secondSquares point unit / 3) = radius * height := by
    rw [hpoint, firstSquares_table, secondSquares_table]
    simp only [first_norm, second_norm]
    rw [show (radius ^ 2 + radius ^ 2 + radius ^ 2) / 3 = radius ^ 2 by ring,
      show (height ^ 2 + height ^ 2 + height ^ 2) / 3 = height ^ 2 by ring,
      Real.sqrt_sq radius_pos.le, Real.sqrt_sq height_pos.le]
  have shallows : ∀ᶠ weights in 𝓝 point, ∀ b, (√(firstSquares weights (place b) / 3) *
      √(secondSquares weights unit / 3)) ^ 3 ≤ √97 := eventually_all.mpr fun b =>
    ((((levelContinuous b).pow 3).tendsto point).eventually_lt_const (by
      change (√(firstSquares point (place b) / 3) * √(secondSquares point unit / 3)) ^ 3 < √97
      rw [levelAt]; exact shallow)).mono fun _ h => h.le
  have deeps : ∀ᶠ weights in 𝓝 point, ∀ b, well √97 (radius * height) (radius * height) ≤
      well √97 (radius * height) (√(firstSquares weights (place b) / 3) *
        √(secondSquares weights unit / 3)) := eventually_all.mpr fun b => by
    have h := (levelContinuous b).tendsto point
    rw [levelAt] at h
    exact h.eventually (eventually_well_le (mul_pos radius_pos height_pos) deep)
  filter_upwards [alive, leads, bessel, numeratorBessel, partnerBessel, shallows, deeps] with
    weights h₁ h₂ h₃ h₄ h₅ h₆ h₇
  exact ⟨h₁, h₂, ⟨bound, h₃, h₄, h₅⟩, h₆, h₇⟩

end Transformer.TwoBases.SelfFound
