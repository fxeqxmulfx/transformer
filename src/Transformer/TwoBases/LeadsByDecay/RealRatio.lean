module

public import Transformer.TwoBases.LeadsByDecay.RealClocks

/-!
# The least clock with real weights costs `6 ^ (1/3)` times the least one

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*; the networks of the
runs have real weights. Every pair is seen, and the order of the group is odd, as `97` is.

`exists_least_real_clock`: **among the clocks with real weights that lead by `1` one has the least weight decay,
and it is exactly `6 ^ (1/3) = 1.817` times the least of all layers with complex weights.** Both can have the same
volumes for each pair of opposite waves. The factor is `2 ^ (1/3)`, for a real function has to hold both waves of
a pair, times `3 ^ (1/3)`, for the three waves that real units have to cancel.

**What it does not say.** That a clock is the least of all layers with real weights. And as soon as pairs are
hidden no such clock need be the least of the layers that lead at the seen ones (`SevenWrong`).
-/

@[expose] public section

namespace Transformer.TwoBases.LeadsByDecay

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- **A clock with real weights for each layer that leads at every pair**, at `6 ^ (1/3)` times its price. The
weights of the layer are complex. -/
theorem exists_real_clock_of_leads (odd : Odd (Fintype.card G)) {layer : Layer G} (leads : layer.Leads univ) :
    ∃ clock : Layer G, clock.IsClock ∧ clock.IsReal ∧ clock.Leads univ ∧
      clock.decay ≤ (6 : ℝ) ^ (1 / 3 : ℝ) * layer.decay := by
  set both : AddChar G ℂ → ℝ := fun character =>
    ((volumeOf layer character).re + (volumeOf layer (-character)).re) / 2 with both_def
  have both_neg (character : AddChar G ℂ) : both (-character) = both character := by
    rw [both_def]
    simp only [neg_neg, add_comm]
  obtain ⟨clock, is_clock, real, scores, decay⟩ := exists_real_clock_decay odd
    (volumes := fun character => (both character : ℂ)) fun character => by rw [both_neg, Complex.conj_ofReal]
  refine ⟨clock, is_clock, real, fun pair _ answer wrong => ?_, ?_⟩
  · have other : answer - pair.1 - pair.2 ≠ 0 := fun zero => wrong (sub_sub_eq_zero.mp zero)
    have needed := one_le_sum_volumes leads other
    have mirrored : ∑ character : AddChar G ℂ, (volumeOf layer character).re *
        (1 - (character (answer - pair.1 - pair.2)).re) = ∑ character : AddChar G ℂ,
          (volumeOf layer (-character)).re * (1 - (character (answer - pair.1 - pair.2)).re) := by
      rw [← Equiv.sum_comp (Equiv.neg (AddChar G ℂ))]
      refine sum_congr rfl fun character _ => ?_
      rw [Equiv.neg_apply, AddChar.neg_apply, AddChar.map_neg_eq_conj, Complex.conj_re]
    have total : ∑ character : AddChar G ℂ, both character * (1 - (character (answer - pair.1 - pair.2)).re) =
        ∑ character : AddChar G ℂ, (volumeOf layer character).re *
          (1 - (character (answer - pair.1 - pair.2)).re) := by
      have halves (character : AddChar G ℂ) : both character *
          (1 - (character (answer - pair.1 - pair.2)).re) = 1 / 2 * ((volumeOf layer character).re *
            (1 - (character (answer - pair.1 - pair.2)).re)) + 1 / 2 * ((volumeOf layer (-character)).re *
              (1 - (character (answer - pair.1 - pair.2)).re)) := by rw [both_def]; ring
      rw [sum_congr rfl fun character _ => halves character, sum_add_distrib, ← mul_sum, ← mul_sum, ← mirrored]
      ring
    rw [← total, ← add_sum_erase univ _ (mem_univ (0 : AddChar G ℂ)), ← filter_ne'] at needed
    simp only [AddChar.zero_apply, Complex.one_re, sub_self, mul_zero, zero_add, mul_sub, mul_one,
      sum_sub_distrib] at needed
    simp only [scores, Complex.re_ofReal_mul, show pair.1 + pair.2 - pair.1 - pair.2 = 0 by abel,
      AddChar.map_zero_eq_one, mul_one, Complex.ofReal_re]
    linarith
  · obtain ⟨half, half_ne, in_half⟩ := exists_half odd
    have below := sum_volumes_le_decay layer
    have fewer : ∑ character with character ≠ 0, ‖volumeOf layer character‖ ^ (2 / 3 : ℝ) ≤
        ∑ character, ‖volumeOf layer character‖ ^ (2 / 3 : ℝ) :=
      sum_le_univ_sum_of_nonneg fun _ => by positivity
    have root : (2 : ℝ) * (1 / 2 : ℝ) ^ (2 / 3 : ℝ) = 2 ^ (1 / 3 : ℝ) := by
      refine (pow_left_inj₀ (by positivity) (by positivity) three_ne_zero).mp ?_
      rw [mul_pow, rpow_two_thirds_cube (by norm_num), rpow_third_cube (by norm_num)]
      norm_num
    have pair (character : AddChar G ℂ) : ‖(both character : ℂ)‖ ^ (2 / 3 : ℝ) +
        ‖(both (-character) : ℂ)‖ ^ (2 / 3 : ℝ) ≤ (2 : ℝ) ^ (1 / 3 : ℝ) *
          (‖volumeOf layer character‖ ^ (2 / 3 : ℝ) + ‖volumeOf layer (-character)‖ ^ (2 / 3 : ℝ)) := by
      have size : ‖(both character : ℂ)‖ ≤
          1 / 2 * (‖volumeOf layer character‖ + ‖volumeOf layer (-character)‖) := by
        rw [Complex.norm_real, Real.norm_eq_abs, both_def, abs_div, abs_two, div_eq_inv_mul, one_div]
        gcongr
        exact (abs_add_le _ _).trans (add_le_add (Complex.abs_re_le_norm _) (Complex.abs_re_le_norm _))
      rw [both_neg, ← two_mul, ← root, mul_assoc]
      refine mul_le_mul_of_nonneg_left ((Real.rpow_le_rpow (norm_nonneg _) size (by norm_num)).trans ?_)
        zero_le_two
      rw [Real.mul_rpow (by norm_num) (by positivity)]
      exact mul_le_mul_of_nonneg_left (Real.rpow_add_le_add_rpow (norm_nonneg _) (norm_nonneg _)
        (by norm_num) (by norm_num)) (by positivity)
    have sum : ∑ character with character ≠ 0, ‖(both character : ℂ)‖ ^ (2 / 3 : ℝ) ≤
        (2 : ℝ) ^ (1 / 3 : ℝ) * ∑ character with character ≠ 0, ‖volumeOf layer character‖ ^ (2 / 3 : ℝ) := by
      rw [in_half, in_half, mul_sum]
      exact sum_le_sum fun character _ => pair character
    rw [decay, show (6 : ℝ) = 3 * 2 by norm_num, Real.mul_rpow (by norm_num) (by norm_num)]
    calc _ ≤ 3 * (Fintype.card G * ((3 : ℝ) ^ (1 / 3 : ℝ) * ((2 : ℝ) ^ (1 / 3 : ℝ) *
          ∑ character, ‖volumeOf layer character‖ ^ (2 / 3 : ℝ)))) := by
          gcongr
          exact sum.trans (by gcongr)
      _ = (3 : ℝ) ^ (1 / 3 : ℝ) * 2 ^ (1 / 3 : ℝ) * (3 * (Fintype.card G *
          ∑ character, ‖volumeOf layer character‖ ^ (2 / 3 : ℝ))) := by ring
      _ ≤ _ := by gcongr

omit [DecidableEq G] in
/-- **And a clock with complex weights for each with real ones**, at `6 ^ (-1/3)` times its price: one wave of
each pair, twice as loud. -/
theorem exists_clock_of_real_clock (odd : Odd (Fintype.card G)) {clock : Layer G} (is_clock : clock.IsClock)
    (real : clock.IsReal) (leads : clock.Leads univ) :
    ∃ other : Layer G, other.IsClock ∧ other.Leads univ ∧ (6 : ℝ) ^ (1 / 3 : ℝ) * other.decay ≤ clock.decay := by
  classical
  obtain ⟨half, half_ne, in_half⟩ := exists_half odd
  obtain ⟨other, other_clock, scores, decay⟩ := exists_waveClock_decay (G := G) fun character =>
    if character ∈ half then 2 * volumeOf clock character else 0
  have value (x c q : G) : (other.scores x c q).re + (volumeOf clock 0).re = ((byWaves clock).scores x c q).re := by
    rw [scores, scores_byWaves_eq_volumes, Complex.re_sum, Complex.re_sum,
      ← add_sum_erase univ (fun character => (volumeOf clock character * character (q - x - c)).re)
        (mem_univ (0 : AddChar G ℂ)), ← filter_ne', in_half, AddChar.zero_apply, mul_one, add_comm]
    simp only [ite_mul, zero_mul, apply_ite Complex.re, Complex.zero_re, sum_ite_mem, univ_inter]
    refine congrArg _ (sum_congr rfl fun character _ => ?_)
    rw [volumeOf_neg_of_real real, AddChar.neg_apply, AddChar.map_neg_eq_conj, ← map_mul, Complex.conj_re, mul_assoc]
    simp only [Complex.mul_re, Complex.re_ofNat, Complex.im_ofNat, zero_mul, sub_zero]
    ring
  refine ⟨other, other_clock, fun pair _ answer wrong => ?_, ?_⟩
  · have h := leads_byWaves leads pair (mem_univ _) answer wrong
    rw [← value, ← value] at h
    linarith
  · refine le_trans (le_of_eq ?_) (sum_volumes_real_le_decay odd is_clock real)
    have powers : (6 : ℝ) ^ (1 / 3 : ℝ) * (2 : ℝ) ^ (2 / 3 : ℝ) = (3 : ℝ) ^ (1 / 3 : ℝ) * 2 := by
      refine (pow_left_inj₀ (by positivity) (by positivity) three_ne_zero).mp ?_
      rw [mul_pow, mul_pow, rpow_two_thirds_cube (by norm_num), rpow_third_cube (by norm_num),
        rpow_third_cube (by norm_num)]
      norm_num
    have total : ∑ character : AddChar G ℂ, ‖if character ∈ half then 2 * volumeOf clock character else 0‖ ^
        (2 / 3 : ℝ) = (2 : ℝ) ^ (2 / 3 : ℝ) * ∑ character ∈ half, ‖volumeOf clock character‖ ^ (2 / 3 : ℝ) := by
      rw [mul_sum, ← sum_subset (subset_univ half) fun character _ outside => by
        rw [ite_eq_right outside, norm_zero, Real.zero_rpow (by norm_num)]]
      refine sum_congr rfl fun character member => ?_
      rw [ite_eq_left member, norm_mul, Complex.norm_two, Real.mul_rpow zero_le_two (norm_nonneg _)]
    rw [decay, total, in_half]
    simp only [volumeOf_neg_of_real real, RCLike.norm_conj, ← two_mul, ← mul_sum]
    linear_combination (3 * Fintype.card G * ∑ character ∈ half, ‖volumeOf clock character‖ ^ (2 / 3 : ℝ)) * powers

/-- **The price of real weights for a clock is a factor of exactly `6 ^ (1/3)`.** With every pair seen and an odd
order some clock has the least weight decay of all layers with complex weights, some clock with real weights
the least of its kind, and the second number is `6 ^ (1/3)` times the first. Layers with real weights that are
not clocks are not in the second comparison. -/
theorem exists_least_real_clock (odd : Odd (Fintype.card G)) : ∃ least realLeast : Layer G,
    (least.IsClock ∧ least.Leads univ ∧ ∀ layer : Layer G, layer.Leads univ → least.decay ≤ layer.decay) ∧
    (realLeast.IsClock ∧ realLeast.IsReal ∧ realLeast.Leads univ ∧
      ∀ clock : Layer G, clock.IsClock → clock.IsReal → clock.Leads univ → realLeast.decay ≤ clock.decay) ∧
    realLeast.decay = (6 : ℝ) ^ (1 / 3 : ℝ) * least.decay := by
  obtain ⟨least, is_clock, leads, least_le⟩ := exists_least_clock G
  obtain ⟨realLeast, real_clock, real, real_leads, above⟩ := exists_real_clock_of_leads odd leads
  have below {clock : Layer G} (clock_is_clock : clock.IsClock) (clock_real : clock.IsReal)
      (clock_leads : clock.Leads univ) : (6 : ℝ) ^ (1 / 3 : ℝ) * least.decay ≤ clock.decay := by
    obtain ⟨other, -, other_leads, other_le⟩ := exists_clock_of_real_clock odd clock_is_clock clock_real clock_leads
    exact (mul_le_mul_of_nonneg_left (least_le other other_leads) (by positivity)).trans other_le
  exact ⟨least, realLeast, ⟨is_clock, leads, least_le⟩, ⟨real_clock, real, real_leads,
    fun clock first second third => above.trans (below first second third)⟩,
    above.antisymm (below real_clock real real_leads)⟩

/-- For a layer that is no clock (`not_isClock_loudRow`). -/
example := exists_real_clock_of_leads (by rw [ZMod.card]; decide) (leads_loudRow (G := ZMod 97))

example := exists_clock_of_real_clock (by rw [ZMod.card]; decide) (isClock_realClockLayer (G := ZMod 97))
  isReal_realClockLayer (leads_realClockLayer univ)

example := exists_least_real_clock (G := ZMod 97) (by rw [ZMod.card]; decide)

end Transformer.TwoBases.LeadsByDecay
