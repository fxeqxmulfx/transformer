module

public import Transformer.CapriMilli.Wide.JointRateCount
public import Transformer.CapriMilli.Wide.JointRateNumbers

/-!
# A much wider Capri-Milli at one learning rate: good groups make a good network

A wide feed-forward layer is a row of groups of `903264` units, one unit for each question. Each
group makes a network of its own (`groupNetwork`), with the table and the attention of the wide one.
If at least half of these networks are good, in the sense of `JointRateGood.lean`, then all weights
near the start have nearly orthogonal class rows, and the features have a gap whose square grows
like the number of units (`near_of_groups`), because the gaps of the groups add up.

The groups are a tool of the proof: the training knows nothing of them.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Wide

variable {heads bands units : ℕ+}

/-- One unit for each question, the size of a group. -/
abbrev groupSize : ℕ+ := 903264

/-- The network of one group of units of a wide one. -/
def groupNetwork (each : Fin ((units : ℕ) / groupSize))
    (weights : Weights (divisionShape (widened heads bands units))) :
    Weights (divisionShape (widened heads bands groupSize)) := thinned (groupOf each) weights

theorem groupOf_injective_right {few count : ℕ} (each : Fin (count / few)) :
    Function.Injective (groupOf (units := count) each) := fun _ _ same =>
  (Prod.ext_iff.1 (groupOf_injective (a₁ := (each, _)) (a₂ := (each, _)) same)).2

/-- **Good groups make a good network**: the condition `near` of `RateStart`. -/
theorem near_of_groups (enough : (groupSize : ℕ) ≤ units) {activationBound level radius gap : ℝ}
    (level_pos : 0 < level) (level_le : level ≤ 1 / 8) (radius_nonneg : 0 ≤ radius)
    (gap_nonneg : 0 ≤ gap) {weights other : Weights (divisionShape (widened heads bands units))}
    {chosen : Finset (Fin ((units : ℕ) / groupSize))}
    (most : Fintype.card (Fin ((units : ℕ) / groupSize)) ≤ 2 * chosen.card)
    (good : ∀ each ∈ chosen, ∀ near : Weights (divisionShape (widened heads bands groupSize)),
      (∀ coordinate, |near coordinate - groupNetwork each weights coordinate| ≤ radius) →
        Fit (shape := widened heads bands groupSize) level near ∧
          HasGap gap (lastFeatures (shape := widened heads bands groupSize) activationBound near))
    (close : ∀ coordinate, |other coordinate - weights coordinate| ≤ radius) :
    EvenNetwork (shape := widened heads bands units) (rowSize level (channelsOf heads bands))
        activationBound other ∧
      HasGap √(gap ^ 2 / (4 * 903264) * (units : ℕ))
        (lastFeatures (shape := widened heads bands units) activationBound other) := by
  have holds (each : Fin ((units : ℕ) / groupSize)) (inside : each ∈ chosen) :=
    good each inside (groupNetwork each other) (abs_thinned_sub_le _ radius_nonneg close)
  rw [Fintype.card_fin] at most
  have quarter := units_le_of_most_good (few := groupSize) (PNat.pos _) enough most
  have some_group : chosen.Nonempty := by
    refine Finset.card_pos.1 (Nat.pos_of_ne_zero fun none => ?_)
    rw [none, mul_zero] at quarter
    exact absurd quarter (not_le.2 units.pos)
  constructor
  · obtain ⟨each, inside⟩ := some_group
    have even := (holds each inside).1.evenNetwork rfl rfl level_pos level_le activationBound
    exact ⟨even.rows, fun question row => by
      have lead := even.lead question row
      rwa [groupNetwork, lastStream_thinned] at lead⟩
  · have total := hasGap_of_groups (features :=
      lastFeatures (shape := widened heads bands units) activationBound other)
      (place := fun (each : Fin ((units : ℕ) / groupSize)) (member : Fin (groupSize : ℕ)) =>
        (groupOf each member : Fin units)) groupOf_injective gap_nonneg chosen
      fun each inside => by
        have has := (holds each inside).2
        have same : lastFeatures (shape := widened heads bands groupSize) activationBound
            (groupNetwork each other) = fun question member =>
              lastFeatures (shape := widened heads bands units) activationBound other question
                (groupOf each member) :=
          funext fun question => funext fun member => lastFeatures_thinned _ _ _ _ _
        rwa [same] at has
    intro item coefficients one
    refine le_trans (Real.sqrt_le_sqrt ?_) (total item coefficients one)
    have quarter_real : ((units : ℕ) : ℝ) ≤ 4 * 903264 * chosen.card := by exact_mod_cast quarter
    rw [div_mul_eq_mul_div, div_le_iff₀ (by norm_num)]
    nlinarith [sq_nonneg gap]

/-! `JointRateStartFit.lean` applies `near_of_groups` to weights taken from their law. -/

end Transformer.CapriMilli.Wide
