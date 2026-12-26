module

public import Transformer.TwoBases.LeadsByDecay.AllSeen

/-!
# The layer of least weight decay that leads at every pair is a clock

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*. This file has the
least weight decay of a layer that leads by `1` when every pair is seen, as a least value over the *volumes* of
the waves of a clock, one complex number for each character.

* `sum_volumes_le_decay`: a layer pays at least `3 |G| ∑ |volume| ^ (2/3)` for the volumes that the waves have
  in its mean over all pairs.
* `exists_waveClock_decay`: and a clock with one unit for each wave pays no more. The power `2/3` favours few
  loud waves over many faint ones.
* `exists_least_clock`: **among all layers that lead by `1` at every pair, of any width, there is one of least
  weight decay, and it is a clock.**

**What it does not say.** Which waves the least clock has. Modulo 7 one with all three pairs of them is least (`Seven`).
Modulo 97 the eight waves of `TablePrice.EightWaves` give a bound from above, and the least is not known. Nor
is it said that every layer of least weight decay is a clock. The weights are complex, and no pair is hidden.
-/

@[expose] public section

namespace Transformer.TwoBases.LeadsByDecay

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- What a unit has of one wave: the product of the three parts at this wave. -/
noncomputable def unitVolume (layer : Layer G) (unit : Fin layer.width) (character : AddChar G ℂ) : ℂ :=
  (Fintype.card G : ℂ)⁻¹ * transform (layer.left unit) character *
    ((Fintype.card G : ℂ)⁻¹ * transform (layer.right unit) character) *
    ((Fintype.card G : ℂ)⁻¹ * transform (layer.out unit) (-character))

/-- **The volume of a wave in the clock beside a layer.** -/
noncomputable def volumeOf (layer : Layer G) (character : AddChar G ℂ) : ℂ :=
  ∑ unit, unitVolume layer unit character

/-- The clock beside a layer has the waves at these volumes. -/
lemma scores_byWaves_eq_volumes (layer : Layer G) (x c q : G) :
    (byWaves layer).scores x c q =
      ∑ character : AddChar G ℂ, volumeOf layer character * character (q - x - c) := by
  rw [byWaves, Layer.scores_ofUnits, Fintype.sum_prod_type, sum_comm]
  refine sum_congr rfl fun character _ => ?_
  rw [volumeOf, sum_mul]
  refine sum_congr rfl fun unit _ => ?_
  rw [unitVolume, sub_eq_add_neg, sub_eq_add_neg, AddChar.map_add_eq_mul, AddChar.map_add_eq_mul,
    AddChar.map_neg_eq_conj, AddChar.map_neg_eq_conj]
  ring

omit [AddCommGroup G] in
/-- The size of a multiple of a wave. -/
lemma size_of_norm_one {wave : G → ℂ} (one : ∀ x, ‖wave x‖ = 1) (factor : ℂ) :
    size (fun x => factor * wave x) = √(Fintype.card G : ℝ) * ‖factor‖ := by
  rw [← Real.sqrt_sq (zero_le_size _), size_sq_of_norm_one one, Real.sqrt_mul (Nat.cast_nonneg _),
    Real.sqrt_sq (norm_nonneg _)]

omit [AddCommGroup G] in
/-- What a unit of three waves costs. -/
lemma rpow_wave_unit (volume : ℝ) (nonneg : 0 ≤ volume) :
    (√(Fintype.card G : ℝ) ^ 3 * volume) ^ (2 / 3 : ℝ) = Fintype.card G * volume ^ (2 / 3 : ℝ) := by
  have card_nonneg : (0 : ℝ) ≤ Fintype.card G := Nat.cast_nonneg _
  rw [Real.mul_rpow (by positivity) nonneg, ← Real.rpow_natCast, ← Real.rpow_mul (Real.sqrt_nonneg _),
    show ((3 : ℕ) : ℝ) * (2 / 3) = (2 : ℕ) by norm_num, Real.rpow_natCast, Real.sq_sqrt card_nonneg]

/-- **What the parts of the units cost**, at equal sizes in each. -/
lemma rootSum_byWaves (layer : Layer G) : (byWaves layer).rootSum =
    Fintype.card G * ∑ character : AddChar G ℂ, ∑ unit, ‖unitVolume layer unit character‖ ^ (2 / 3 : ℝ) := by
  rw [byWaves, Layer.rootSum_ofUnits, Fintype.sum_prod_type, sum_comm, mul_sum]
  refine sum_congr rfl fun character _ => ?_
  rw [mul_sum]
  refine sum_congr rfl fun unit _ => ?_
  have parts (first second third : ℂ) : ‖first * second * third‖ = ‖first‖ * ‖second‖ * ‖third‖ := by
    rw [norm_mul, norm_mul]
  rw [size_of_norm_one (fun x => (RCLike.norm_conj _).trans (AddChar.norm_apply _ x)),
    size_of_norm_one (fun x => (RCLike.norm_conj _).trans (AddChar.norm_apply _ x)),
    size_of_norm_one (AddChar.norm_apply _), ← rpow_wave_unit _ (norm_nonneg _), unitVolume, parts]
  congr 1
  ring

/-- **What a layer pays for the volumes of its waves**, whatever else it does. -/
theorem sum_volumes_le_decay (layer : Layer G) :
    3 * (Fintype.card G * ∑ character : AddChar G ℂ, ‖volumeOf layer character‖ ^ (2 / 3 : ℝ)) ≤
      layer.decay := by
  refine le_trans ?_ ((byWaves layer).rootSum_le_decay.trans_eq (decay_byWaves layer))
  rw [rootSum_byWaves]
  gcongr with character
  exact (Real.rpow_le_rpow (norm_nonneg _) (norm_sum_le _ _) (by norm_num)).trans
    (Real.rpow_sum_le_sum_rpow _ (fun _ _ => norm_nonneg _) (by norm_num) (by norm_num))

/-- **A clock with one unit for each wave pays no more.** The volumes may be any. -/
theorem exists_waveClock_decay (volumes : AddChar G ℂ → ℂ) : ∃ clock : Layer G, clock.IsClock ∧
    (∀ x c q, clock.scores x c q = ∑ character, volumes character * character (q - x - c)) ∧
    clock.decay = 3 * (Fintype.card G * ∑ character, ‖volumes character‖ ^ (2 / 3 : ℝ)) := by
  set start : Layer G := .ofUnits (k := AddChar G ℂ) (fun character x => 1 * conj (character x))
    (fun character c => 1 * conj (character c)) fun character q => volumes character * character q
    with start_def
  have value (x c q : G) :
      start.scores x c q = ∑ character, volumes character * character (q - x - c) := by
    rw [start_def, Layer.scores_ofUnits]
    refine sum_congr rfl fun character _ => ?_
    rw [sub_eq_add_neg, sub_eq_add_neg, AddChar.map_add_eq_mul, AddChar.map_add_eq_mul,
      AddChar.map_neg_eq_conj, AddChar.map_neg_eq_conj]
    ring
  obtain ⟨clock, same, -, -, decay⟩ := start.exists_balanced
  refine ⟨clock, ⟨fun distance => ∑ character, volumes character * character distance,
    fun x c q => (same x c q).trans (value x c q)⟩, fun x c q => (same x c q).trans (value x c q), ?_⟩
  rw [decay, start_def, Layer.rootSum_ofUnits]
  refine congrArg (3 * ·) (Eq.trans ?_ (mul_sum _ _ _).symm)
  refine sum_congr rfl fun character _ => ?_
  rw [size_of_norm_one (fun x => (RCLike.norm_conj _).trans (AddChar.norm_apply _ x)),
    size_of_norm_one (AddChar.norm_apply _), ← rpow_wave_unit _ (norm_nonneg _), norm_one]
  congr 1
  ring

/-- **With every pair seen the least weight decay for leads is that of a clock.** Some clock leads by `1` at
every pair, and no layer of product units that does, with complex weights and of any width, has less weight
decay. It is not said which clock this is, and with a hidden pair the statement is not proved. -/
theorem exists_least_clock (G : Type*) [AddCommGroup G] [Fintype G] [DecidableEq G] :
    ∃ clock : Layer G, clock.IsClock ∧ clock.Leads univ ∧
      ∀ layer : Layer G, layer.Leads univ → clock.decay ≤ layer.decay := by
  set value : (AddChar G ℂ → ℂ) → G → ℝ :=
    fun volumes distance => (∑ character, volumes character * character distance).re with value_def
  set price : (AddChar G ℂ → ℂ) → ℝ := fun volumes => ∑ character, ‖volumes character‖ ^ (2 / 3 : ℝ)
  set leading : Set (AddChar G ℂ → ℂ) :=
    {volumes | ∀ distance, distance ≠ 0 → value volumes distance + 1 ≤ value volumes 0} with leading_def
  have value_continuous (distance : G) : Continuous fun volumes => value volumes distance :=
    Complex.continuous_re.comp (continuous_finsetSum _ fun character _ =>
      (continuous_apply character).mul continuous_const)
  have price_continuous : Continuous price := continuous_finsetSum _ fun character _ =>
    (continuous_apply character).norm.rpow_const fun _ => .inr (by norm_num)
  have leading_closed : IsClosed leading := by
    simp only [leading_def, Set.ofPred_forall]
    exact isClosed_iInter fun distance => isClosed_iInter fun _ =>
      isClosed_le ((value_continuous distance).add continuous_const) (value_continuous 0)
  have leading_volumeOf {layer : Layer G} (leads : layer.Leads univ) : volumeOf layer ∈ leading := by
    intro distance other
    have h := leads_iff_scoresByDistance.mp (leads_byWaves leads) (0, 0) (mem_univ _) distance other
    simpa only [scoresByDistance, scores_byWaves_eq_volumes, add_zero, sub_zero] using h
  set first := volumeOf (clockLayer (univ : Finset G))
  have first_leading : first ∈ leading :=
    leading_volumeOf fun pair _ => leads_clockLayer univ pair (by simp)
  have part_le (volumes : AddChar G ℂ → ℂ) (character : AddChar G ℂ) :
      ‖volumes character‖ ^ (2 / 3 : ℝ) ≤ price volumes :=
    single_le_sum (f := fun character => ‖volumes character‖ ^ (2 / 3 : ℝ))
      (fun _ _ => Real.rpow_nonneg (norm_nonneg _) _) (mem_univ character)
  have bounded {volumes : AddChar G ℂ → ℂ} (less : price volumes ≤ price first) :
      volumes ∈ Metric.closedBall 0 (price first ^ (3 / 2 : ℝ)) := by
    have price_nonneg : 0 ≤ price first := sum_nonneg fun _ _ => Real.rpow_nonneg (norm_nonneg _) _
    rw [mem_closedBall_zero_iff, pi_norm_le_iff_of_nonneg (Real.rpow_nonneg price_nonneg _)]
    intro character
    have h := Real.rpow_le_rpow (Real.rpow_nonneg (norm_nonneg _) _)
      ((part_le volumes character).trans less) (show (0 : ℝ) ≤ 3 / 2 by norm_num)
    rwa [← Real.rpow_mul (norm_nonneg _), show (2 / 3 : ℝ) * (3 / 2) = 1 by norm_num, Real.rpow_one] at h
  obtain ⟨least, ⟨least_leading, -⟩, least_le⟩ :=
    ((isCompact_closedBall (0 : AddChar G ℂ → ℂ) (price first ^ (3 / 2 : ℝ))).inter_left
      leading_closed).exists_isMinOn ⟨first, first_leading, bounded le_rfl⟩ price_continuous.continuousOn
  have least_price {volumes : AddChar G ℂ → ℂ} (member : volumes ∈ leading) :
      price least ≤ price volumes := by
    rcases le_total (price volumes) (price first) with less | more
    · exact least_le ⟨member, bounded less⟩
    · exact (least_le ⟨first_leading, bounded le_rfl⟩).trans more
  obtain ⟨clock, is_clock, scores, decay⟩ := exists_waveClock_decay least
  refine ⟨clock, is_clock, leads_iff_scoresByDistance.mpr fun pair _ distance other => ?_,
    fun layer leads => ?_⟩
  · have away (distance : G) : distance + pair.1 + pair.2 - pair.1 - pair.2 = distance := by abel
    simpa only [scoresByDistance, scores, away] using least_leading distance other
  · rw [decay]
    refine le_trans ?_ (sum_volumes_le_decay layer)
    exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (least_price (leading_volumeOf leads))
      (Nat.cast_nonneg _)) (by norm_num)

example := sum_volumes_le_decay (tableLayer ({(1, 3)} : Finset (ZMod 5 × ZMod 5)))

example := exists_least_clock (ZMod 97)

end Transformer.TwoBases.LeadsByDecay
