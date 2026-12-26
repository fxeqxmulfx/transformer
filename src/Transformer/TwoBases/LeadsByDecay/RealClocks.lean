module

public import Transformer.TwoBases.LeadsByDecay.RealPrice

/-!
# With real weights a clock is at most `3 ^ (1/3)` from the least

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*; the networks of the
runs have real weights. With every pair seen `AllSeen` settles the layers with complex weights: none is better
than a clock. With real weights one factor stays open.

* `exists_real_clock_decay`: three real units for each pair of opposite waves write any real clock, at exactly
  the price of `sum_volumes_real_le_decay`. So that bound is the price of a real clock.
* `exists_real_clock_le`: **beside each layer with real weights that leads by `1` at every pair there is a clock
  with real weights that does too, for at most `3 ^ (1/3) = 1.44` times its weight decay.**

**What it does not say.** Whether the factor is needed. For the orders 3, 5, 7, 11, 13, 17, 19 and 23 the search
of `experiments/capri_milli_convergence` found no real layer cheaper than the clocks when every pair is seen; for
the order 8 its cheapest layer is not a clock. That is no proof.
-/

@[expose] public section

namespace Transformer.TwoBases.LeadsByDecay

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- **One of each two opposite waves.** -/
lemma exists_half (odd : Odd (Fintype.card G)) : ∃ half : Finset (AddChar G ℂ), (∀ wave ∈ half, wave ≠ 0) ∧
    ∀ value : AddChar G ℂ → ℝ, ∑ character with character ≠ 0, value character =
      ∑ character ∈ half, (value character + value (-character)) := by
  set name := Fintype.equivFin (AddChar G ℂ)
  refine ⟨({character | character ≠ 0 ∧ name character < name (-character)} : Finset (AddChar G ℂ)),
    fun wave member => (mem_filter.mp member).2.1, fun value => ?_⟩
  rw [← sum_filter_add_sum_filter_not _ fun character => name character < name (-character), sum_add_distrib,
    filter_filter, filter_filter]
  congr 1
  refine sum_nbij' (- ·) (- ·) (fun character member => ?_) (fun character member => ?_)
    (fun _ _ => neg_neg _) (fun _ _ => neg_neg _) fun _ _ => by rw [neg_neg]
  · obtain ⟨-, some_wave, less⟩ := mem_filter.mp member
    refine mem_filter.mpr ⟨mem_univ _, neg_ne_zero.mpr some_wave, ?_⟩
    rw [neg_neg]
    exact lt_of_le_of_ne (not_lt.mp less) (name.injective.ne (neg_ne_of_odd odd some_wave))
  · obtain ⟨-, some_wave, less⟩ := mem_filter.mp member
    refine mem_filter.mpr ⟨mem_univ _, neg_ne_zero.mpr some_wave, ?_⟩
    rw [neg_neg]
    exact not_lt.mpr less.le

/-- **What a clock with real weights costs.** Any volumes of the waves, opposite ones conjugate, are those of a
clock with real weights whose weight decay is the bound of `sum_volumes_real_le_decay`. -/
theorem exists_real_clock_decay (odd : Odd (Fintype.card G)) {volumes : AddChar G ℂ → ℂ}
    (opposite : ∀ character, volumes (-character) = conj (volumes character)) :
    ∃ clock : Layer G, clock.IsClock ∧ clock.IsReal ∧
      (∀ x c q, (clock.scores x c q).re =
        ∑ character with character ≠ 0, (volumes character * character (q - x - c)).re) ∧
      clock.decay = 3 * (Fintype.card G * ((3 : ℝ) ^ (1 / 3 : ℝ) *
        ∑ character with character ≠ 0, ‖volumes character‖ ^ (2 / 3 : ℝ))) := by
  obtain ⟨half, half_ne, in_half⟩ := exists_half odd
  have phase (volume : ℂ) : ∃ factor : ℂ, ‖factor‖ = 1 ∧ volume = ‖volume‖ * factor := by
    refine ⟨Complex.exp (volume.arg * Complex.I), Complex.norm_exp_ofReal_mul_I _,
      (Complex.norm_mul_exp_arg_mul_I volume).symm⟩
  choose factor factor_one factor_eq using fun character => phase (volumes character)
  set start : Layer G := .ofUnits (k := half × Fin 3)
    (fun unit x => ((1 * (thirdRoot unit.2 * (-unit.1.1) x).re : ℝ) : ℂ))
    (fun unit c => ((1 * (thirdRoot unit.2 * (-unit.1.1) c).re : ℝ) : ℂ))
    fun unit q => ((8 / 3 * ‖volumes unit.1.1‖ * (thirdRoot unit.2 * factor unit.1.1 * unit.1.1 q).re : ℝ) : ℂ)
    with start_def
  have value (x c q : G) : start.scores x c q =
      ((∑ character with character ≠ 0, (volumes character * character (q - x - c)).re : ℝ) : ℂ) := by
    rw [in_half, ← sum_coe_sort half, start_def, Layer.scores_ofUnits, Fintype.sum_prod_type,
      Complex.ofReal_sum]
    refine sum_congr rfl fun wave _ => ?_
    have move : volumes wave * wave.1 (q - x - c) =
        ‖volumes wave‖ * ((-wave.1) x * (-wave.1) c * (factor wave * wave.1 q)) := by
      nth_rw 1 [factor_eq wave]
      rw [sub_eq_add_neg, sub_eq_add_neg, AddChar.map_add_eq_mul, AddChar.map_add_eq_mul,
        AddChar.neg_apply, AddChar.neg_apply]
      ring
    have mirrored : (volumes (-wave.1) * (-wave.1) (q - x - c)).re = (volumes wave * wave.1 (q - x - c)).re := by
      rw [opposite, AddChar.neg_apply, AddChar.map_neg_eq_conj, ← map_mul, Complex.conj_re]
    have h := sum_turned ((-wave.1) x) ((-wave.1) c) (factor wave * wave.1 q)
    rw [mirrored, ← two_mul, move, Complex.re_ofReal_mul,
      show ((-wave.1) x * (-wave.1) c * (factor wave * wave.1 q)).re = 4 / 3 *
        ∑ turn, (thirdRoot turn * (-wave.1) x).re * (thirdRoot turn * (-wave.1) c).re *
          (thirdRoot turn * (factor wave * wave.1 q)).re by rw [h]; ring, mul_sum, mul_sum, mul_sum,
      Complex.ofReal_sum]
    refine sum_congr rfl fun turn _ => ?_
    rw [← mul_assoc (thirdRoot turn) (factor wave)]
    push_cast
    ring
  obtain ⟨clock, same, -, real, decay⟩ := start.exists_balanced
  refine ⟨clock, ⟨fun distance => ((∑ character with character ≠ 0,
    (volumes character * character distance).re : ℝ) : ℂ), fun x c q => (same x c q).trans (value x c q)⟩,
    real fun j x => ⟨Complex.ofReal_im _, Complex.ofReal_im _, Complex.ofReal_im _⟩,
    fun x c q => by rw [same, value, Complex.ofReal_re],
    decay.trans ?_⟩
  have unit (unit : half × Fin 3) :
      (size (fun x => ((1 * (thirdRoot unit.2 * (-unit.1.1) x).re : ℝ) : ℂ)) *
        size (fun c => ((1 * (thirdRoot unit.2 * (-unit.1.1) c).re : ℝ) : ℂ)) *
        size (fun q => ((8 / 3 * ‖volumes unit.1.1‖ *
          (thirdRoot unit.2 * factor unit.1.1 * unit.1.1 q).re : ℝ) : ℂ))) ^ (2 / 3 : ℝ) =
      2 / 3 * (3 : ℝ) ^ (1 / 3 : ℝ) * Fintype.card G * ‖volumes unit.1.1‖ ^ (2 / 3 : ℝ) := by
    have some_wave := half_ne unit.1.1 unit.1.2
    have turned_one : ‖thirdRoot unit.2 * factor unit.1.1‖ = 1 := by
      rw [norm_mul, norm_thirdRoot, factor_one, one_mul]
    rw [size_turned odd (neg_ne_zero.mpr some_wave) (norm_thirdRoot _) zero_le_one,
      size_turned odd some_wave turned_one (by positivity)]
    refine (pow_left_inj₀ (by positivity) (by positivity) three_ne_zero).mp ?_
    have square : √(Fintype.card G / 2 : ℝ) ^ 2 = Fintype.card G / 2 := Real.sq_sqrt (by positivity)
    rw [mul_pow, mul_pow, mul_pow, rpow_two_thirds_cube (by positivity), rpow_two_thirds_cube (by positivity),
      rpow_third_cube (by norm_num)]
    linear_combination (64 / 9 * ‖volumes unit.1.1‖ ^ 2 * (√(Fintype.card G / 2 : ℝ) ^ 4 +
      √(Fintype.card G / 2 : ℝ) ^ 2 * (Fintype.card G / 2) + (Fintype.card G / 2 : ℝ) ^ 2)) * square
  rw [start_def, Layer.rootSum_ofUnits, sum_congr rfl fun i _ => unit i, in_half, ← sum_coe_sort half,
    Fintype.sum_prod_type]
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, opposite, RCLike.norm_conj, mul_sum]
  refine sum_congr rfl fun wave _ => ?_
  push_cast
  ring

/-- **With real weights and every pair seen a clock is at most `3 ^ (1/3)` from the least.** The order of the
group is odd. It is not said that the factor is needed, nor that the layer itself is near a clock. -/
theorem exists_real_clock_le [DecidableEq G] (odd : Odd (Fintype.card G)) {layer : Layer G}
    (real : layer.IsReal) (leads : layer.Leads univ) : ∃ clock : Layer G, clock.IsClock ∧ clock.IsReal ∧
      clock.Leads univ ∧ clock.decay ≤ (3 : ℝ) ^ (1 / 3 : ℝ) * layer.decay := by
  have opposite (character : AddChar G ℂ) :
      volumeOf layer (-character) = conj (volumeOf layer character) := by
    rw [volumeOf, volumeOf, map_sum]
    refine sum_congr rfl fun unit _ => ?_
    simp only [unitVolume, map_mul, map_inv₀, map_natCast,
      ← transform_neg_of_real (fun x => (real unit x).1), ← transform_neg_of_real (fun x => (real unit x).2.1),
      ← transform_neg_of_real (fun x => (real unit x).2.2)]
  obtain ⟨clock, is_clock, clock_real, scores, decay⟩ := exists_real_clock_decay odd opposite
  refine ⟨clock, is_clock, clock_real, fun pair _ answer wrong => ?_, ?_⟩
  · have h := leads_byWaves leads pair (mem_univ _) answer wrong
    have constant (x c q : G) : ((byWaves layer).scores x c q).re =
        (volumeOf layer 0).re + (clock.scores x c q).re := by
      rw [scores_byWaves_eq_volumes, Complex.re_sum, scores,
        ← add_sum_erase univ _ (mem_univ (0 : AddChar G ℂ)), filter_ne', AddChar.zero_apply, mul_one]
    rw [constant, constant] at h
    linarith
  · have below := sum_volumes_le_decay layer
    have fewer : ∑ character with character ≠ 0, ‖volumeOf layer character‖ ^ (2 / 3 : ℝ) ≤
        ∑ character, ‖volumeOf layer character‖ ^ (2 / 3 : ℝ) :=
      sum_le_univ_sum_of_nonneg fun _ => by positivity
    have root : (0 : ℝ) ≤ 3 ^ (1 / 3 : ℝ) := by positivity
    have card : (0 : ℝ) ≤ Fintype.card G := Nat.cast_nonneg _
    rw [decay]
    calc _ = (3 : ℝ) ^ (1 / 3 : ℝ) * (3 * (Fintype.card G * ∑ character with character ≠ 0,
          ‖volumeOf layer character‖ ^ (2 / 3 : ℝ))) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (le_trans (by gcongr) below) root

/-- For the table of all pairs modulo 97, which is no clock. -/
example := exists_real_clock_le (by rw [ZMod.card]; decide) (isReal_tableLayer (univ : Finset (ZMod 97 × ZMod 97)))
  (leads_tableLayer univ)

end Transformer.TwoBases.LeadsByDecay
