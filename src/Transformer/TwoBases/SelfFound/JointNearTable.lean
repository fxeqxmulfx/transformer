module

public import Transformer.TwoBases.SelfFound.JointMinimum
public import Transformer.TwoBases.SelfFound.JointBessel

/-!
# Near a network with one wave at rest

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `OneWaveAtRest`: what is used of the network at rest. It has one wave, and the units of its first
  layer have orthogonal numerators of one size and orthogonal denominators of one size. A table of
  the denominators is one such network (`oneWaveAtRest_table` in `JointLocalMinimum`), and so are
  the units with one Dirichlet character each (`JointBasis`).
* `eventually_nearTable`: near such a network the hypotheses of the inequality of
  `JointMinimum` (`NearTable`) hold, by continuity.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

local notation "⟪" x ", " y "⟫" => inner ℂ x y

variable {k l : Type*} {living : Finset (ZMod 97)ˣ} (place : living ↪ k)
  (unit : l) {wave : AddChar (ZMod 97) ℂ}

lemma continuous_livingRead (pair : Pair) :
    Continuous fun weights : AllWeights k l => livingRead place unit weights pair := by
  unfold livingRead bond reads writes numerators denominators
  fun_prop

lemma continuous_size_summands :
    Continuous fun weights : AllWeights k l => size (summands weights unit) := by
  unfold size summands
  fun_prop

lemma continuous_size_outs :
    Continuous fun weights : AllWeights k l => size (outs weights unit) := by
  unfold size outs
  fun_prop

/-- **A network with one wave at rest.** The unit of the second layer reads all chosen units of the
first equally strongly. These have orthogonal numerators of the size `radius`, and denominators
whose best numerators for the wave (`partner`) are orthogonal and of the size `radius` too. What is
read has the amount of one wave of the quotient only. -/
structure OneWaveAtRest (wave : AddChar (ZMod 97) ℂ) (radius height : ℝ) (point : AllWeights k l) :
    Prop where
  bond : ∀ b, ‖bond place unit point b‖ = height * radius
  numerators : ∀ i j, ⟪numeratorVector place point i, numeratorVector place point j⟫ =
    if i = j then ((radius ^ 2 : ℝ) : ℂ) else 0
  partners : ∀ i j, ⟪partnerVector place wave point i, partnerVector place wave point j⟫ =
    if i = j then ((radius ^ 2 : ℝ) : ℂ) else 0
  single : ∀ other ≠ wave, ∑ pair : Pair, livingRead place unit point pair *
    conj (other (pair.1 / (pair.2 : ZMod 97))) = 0
  amount : ∑ pair : Pair, livingRead place unit point pair *
    conj (wave (pair.1 / (pair.2 : ZMod 97))) ≠ 0
  summands : size (summands point unit) = height
  outs : size (outs point unit) = height
  first : ∀ b, firstSquares point (place b) = 3 * radius ^ 2
  second : secondSquares point unit = 3 * height ^ 2

/-- **Near a network at rest the hypotheses of the inequality hold.** -/
lemma eventually_nearTable {radius height : ℝ} (radius_pos : 0 < radius)
    (height_pos : 0 < height) {point : AllWeights k l}
    (rests : OneWaveAtRest place unit wave radius height point)
    (shallow : (radius * height) ^ 3 < √97) (deep : 2 * √97 < 5 * (radius * height) ^ 3) :
    ∀ᶠ weights in 𝓝 point, NearTable place unit wave (radius * height) weights := by
  have norm_of_square {v : EuclideanSpace ℂ (ZMod 97)}
      (square : ⟪v, v⟫ = ((radius ^ 2 : ℝ) : ℂ)) : ‖v‖ = radius := by
    rw [← sq_eq_sq₀ (norm_nonneg _) radius_pos.le]
    rw [inner_self_eq_norm_sq_to_K] at square
    exact Complex.ofReal_injective (by rw [Complex.ofReal_pow]; exact square)
  have bondNorm := rests.bond
  have numeratorNorm (b : living) : ‖numeratorVector place point b‖ = radius :=
    norm_of_square (by rw [rests.numerators, ite_eq_left rfl])
  have partnerNorm (b : living) : ‖partnerVector place wave point b‖ = radius :=
    norm_of_square (by rw [rests.partners, ite_eq_left rfl])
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
      rw [rests.single other differs, norm_zero, norm_pos_iff]
      exact rests.amount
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
    change size (summands point unit) * size (outs point unit) * bound < √97
    rw [rests.summands, rests.outs]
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
      rw [bondNorm, partnerNorm, numeratorNorm, ratio, rests.numerators]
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
      rw [bondNorm, partnerNorm, numeratorNorm, ratio, rests.partners]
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
    rw [rests.first, rests.second, mul_div_cancel_left₀ _ three_ne_zero,
      mul_div_cancel_left₀ _ three_ne_zero, Real.sqrt_sq radius_pos.le, Real.sqrt_sq height_pos.le]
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
