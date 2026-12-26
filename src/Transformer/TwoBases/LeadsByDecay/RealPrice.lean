module

public import Transformer.TwoBases.LeadsByDecay.LeastClock
public import Transformer.TwoBases.LeadsByDecay.ThreeUnitsSum
public import Transformer.TwoBases.TablePrice.RealClock

/-!
# What a clock costs with real weights

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*; the networks of the
runs have real weights. By `sum_volumes_le_decay` every layer pays `3 |G| ∑ |volume| ^ (2/3)` for the volumes
of its waves.

* `one_le_sum_volumes`: what leads of `1` ask of these volumes.
* `sum_volumes_real_le_decay`: **a clock with real weights pays at least `3 ^ (1/3)` times as much**, for the waves
  that are not constant, if the order of the group is odd. `RealClocks` has one that pays no more. `ThreeUnits` has
  the reason: a real unit writes three waves more, which a clock must not have.

**What it does not say.** The bound is for clocks. A layer with real weights that leads, and is not a clock,
may keep some of the three waves, and pay less. Modulo 7, with one pair hidden, one does (`SevenWrong`). And of
the clocks with real weights it does not say which has the least weight decay; modulo 7 `Seven` does.
-/

@[expose] public section

namespace Transformer.TwoBases.LeadsByDecay

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- **What leads ask of the volumes of the waves**, by the mean over a distance and its opposite. -/
lemma one_le_sum_volumes [DecidableEq G] {layer : Layer G}
    (leads : layer.Leads univ) {distance : G} (other : distance ≠ 0) :
    1 ≤ ∑ character : AddChar G ℂ, (volumeOf layer character).re * (1 - (character distance).re) := by
  have at_distance (distance : G) (other : distance ≠ 0) :
      (∑ character : AddChar G ℂ, volumeOf layer character * character distance).re + 1 ≤
        (∑ character : AddChar G ℂ, volumeOf layer character).re := by
    have h := leads_iff_scoresByDistance.mp (leads_byWaves leads) (0, 0) (mem_univ _) distance other
    simpa only [scoresByDistance, scores_byWaves_eq_volumes, add_zero, sub_zero, AddChar.map_zero_eq_one,
      mul_one] using h
  have here := at_distance distance other
  have opposite := at_distance (-distance) (neg_ne_zero.mpr other)
  simp only [AddChar.map_neg_eq_conj, Complex.re_sum, Complex.mul_re, Complex.conj_re, Complex.conj_im,
    sum_sub_distrib, mul_neg, sum_neg_distrib] at here opposite
  simp only [mul_sub, mul_one, sum_sub_distrib]
  linarith

/-- For real weights the volumes of opposite waves are conjugate. -/
lemma volumeOf_neg_of_real {layer : Layer G} (real : layer.IsReal) (character : AddChar G ℂ) :
    volumeOf layer (-character) = conj (volumeOf layer character) := by
  rw [volumeOf, volumeOf, map_sum]
  refine sum_congr rfl fun unit _ => ?_
  simp only [unitVolume, map_mul, map_inv₀, map_natCast,
    ← transform_neg_of_real (fun x => (real unit x).1), ← transform_neg_of_real (fun x => (real unit x).2.1),
    ← transform_neg_of_real (fun x => (real unit x).2.2)]

/-- What the units have together at three characters is read off the scores. -/
lemma sum_transforms (layer : Layer G) (first second third : AddChar G ℂ) :
    ∑ unit, transform (layer.left unit) first * transform (layer.right unit) second *
      transform (layer.out unit) third =
      ∑ x, ∑ c, ∑ q, layer.scores x c q * (first x * second c * third q) := by
  have spread (unit : Fin layer.width) : transform (layer.left unit) first *
      transform (layer.right unit) second * transform (layer.out unit) third =
      ∑ x, ∑ c, ∑ q, layer.left unit x * layer.right unit c * layer.out unit q *
        (first x * second c * third q) := by
    rw [transform, transform, transform, sum_mul_sum, sum_mul]
    refine sum_congr rfl fun x _ => ?_
    rw [sum_mul]
    refine sum_congr rfl fun c _ => ?_
    rw [mul_sum]
    exact sum_congr rfl fun q _ => by ring
  rw [sum_congr rfl fun unit _ => spread unit, sum_comm]
  refine sum_congr rfl fun x _ => ?_
  rw [sum_comm]
  refine sum_congr rfl fun c _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun q _ => by rw [Layer.scores, unitScores, sum_mul]

/-- **A function of `q - x - c` holds only waves of `q - x - c`**: it has nothing at three characters whose
first and third do not cancel. -/
lemma sum_clock_eq_zero (clock : G → ℂ) {first second third : AddChar G ℂ} (other : first + third ≠ 0) :
    ∑ x, ∑ c, ∑ q, clock (q - x - c) * (first x * second c * third q) = 0 := by
  rw [sum_comm]
  refine sum_eq_zero fun c _ => ?_
  have along (x : G) : ∑ q, clock (q - x - c) * (first x * second c * third q) =
      (first + third) x * (second c * third c * ∑ distance, clock distance * third distance) := by
    rw [← Equiv.sum_comp (Equiv.addRight (c + x)), mul_sum, mul_sum]
    refine sum_congr rfl fun distance _ => ?_
    rw [Equiv.coe_addRight, show distance + (c + x) - x - c = distance by abel, AddChar.map_add_eq_mul,
      AddChar.map_add_eq_mul, AddChar.add_apply]
    ring
  rw [sum_congr rfl fun x _ => along x, ← sum_mul, AddChar.sum_eq_zero_iff_ne_zero.mpr other, zero_mul]

/-- The same for the second and the third. -/
lemma sum_clock_eq_zero' (clock : G → ℂ) {first second third : AddChar G ℂ} (other : second + third ≠ 0) :
    ∑ x, ∑ c, ∑ q, clock (q - x - c) * (first x * second c * third q) = 0 := by
  rw [sum_comm, ← sum_clock_eq_zero clock (second := first) other]
  exact sum_congr rfl fun c _ => sum_congr rfl fun x _ => sum_congr rfl fun q _ => by
    rw [sub_right_comm, mul_comm (first x)]

/-- **A clock with real weights pays at least `3 ^ (1/3)` times as much for its waves.** The order of the group is odd,
the scores are any function of `q - x - c`, the width is any. For layers that are not clocks it does not hold. -/
theorem sum_volumes_real_le_decay (odd : Odd (Fintype.card G)) {layer : Layer G} (clock : layer.IsClock)
    (real : layer.IsReal) : 3 * (Fintype.card G * ((3 : ℝ) ^ (1 / 3 : ℝ) *
      ∑ character : AddChar G ℂ with character ≠ 0, ‖volumeOf layer character‖ ^ (2 / 3 : ℝ))) ≤
        layer.decay := by
  obtain ⟨function, value⟩ := clock
  have double_ne {character : AddChar G ℂ} (some_wave : character ≠ 0) : character + character ≠ 0 :=
    fun zero => neg_ne_of_odd odd some_wave (neg_eq_of_add_eq_zero_left zero)
  have vanish {first second third : AddChar G ℂ} (other : first + third ≠ 0 ∨ second + third ≠ 0) :
      ∑ unit, transform (layer.left unit) first * transform (layer.right unit) second *
        transform (layer.out unit) third = 0 := by
    rw [sum_transforms]
    simp only [value]
    exact other.elim (sum_clock_eq_zero function) (sum_clock_eq_zero' function)
  have conj_left (unit : Fin layer.width) (character : AddChar G ℂ) :=
    transform_neg_of_real (fun x => (real unit x).1) character
  have conj_right (unit : Fin layer.width) (character : AddChar G ℂ) :=
    transform_neg_of_real (fun x => (real unit x).2.1) character
  have conj_out (unit : Fin layer.width) (character : AddChar G ℂ) :=
    transform_neg_of_real (fun x => (real unit x).2.2) character
  have scaled {left right out : Fin layer.width → ℂ} (zero : ∑ unit, left unit * right unit * out unit = 0) :
      ∑ unit, (Fintype.card G : ℂ)⁻¹ * left unit * ((Fintype.card G : ℂ)⁻¹ * right unit) *
        ((Fintype.card G : ℂ)⁻¹ * out unit) = 0 := by
    rw [← mul_zero ((Fintype.card G : ℂ)⁻¹ ^ 3), ← zero, mul_sum]
    exact sum_congr rfl fun unit _ => by ring
  refine le_trans ?_ ((byWaves layer).rootSum_le_decay.trans_eq (decay_byWaves layer))
  rw [rootSum_byWaves]
  refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _)) (by norm_num)
  rw [mul_sum]
  refine le_trans (sum_le_sum fun character member => ?_)
    (sum_le_univ_sum_of_nonneg fun character => sum_nonneg fun unit _ => by positivity)
  have some_wave : character ≠ 0 := (mem_filter.mp member).2
  have negative : -character ≠ 0 := neg_ne_zero.mpr some_wave
  refine three_units_le (first := fun unit => (Fintype.card G : ℂ)⁻¹ * transform (layer.left unit) character)
    (second := fun unit => (Fintype.card G : ℂ)⁻¹ * transform (layer.right unit) character)
    (third := fun unit => (Fintype.card G : ℂ)⁻¹ * transform (layer.out unit) (-character)) ?_ ?_ ?_
  · simp only [map_mul, map_inv₀, map_natCast, ← conj_left]
    exact scaled (vanish (.inl (double_ne negative)))
  · simp only [map_mul, map_inv₀, map_natCast, ← conj_right]
    exact scaled (vanish (.inr (double_ne negative)))
  · simp only [map_mul, map_inv₀, map_natCast, ← conj_out, neg_neg]
    exact scaled (vanish (.inl (double_ne some_wave)))

/-- The clock of `TablePrice.RealClock` is one: three real units for each wave. -/
example := sum_volumes_real_le_decay (by rw [ZMod.card]; decide) (isClock_realClockLayer (G := ZMod 97))
  isReal_realClockLayer

end Transformer.TwoBases.LeadsByDecay
