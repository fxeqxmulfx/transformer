module

public import Transformer.TwoBases.AdaptiveStandstill.Potential

/-!
# The mean rise of the potential at an update

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. The four
parts of `Potential` at the mean `0` of the draw, the mean `1` of its square and a mean of at most
`flatness` of its fourth power.

* `rise_ge`: they add up to at least `7 / 8` of the excess `growth ^ 2 - 1`, wherever the place is.

Without the errors of higher order the factor would be `1`.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

/-- What is left of `rise_ge` in shares: a polynomial in `near` that is linear in `share`. -/
lemma rise_polynomial {near share : ℝ} (near_nonneg : 0 ≤ near) (near_le : near ≤ 1)
    (share_ge : 1 / 2 ≤ share) (share_le : share ≤ 1) :
    0 ≤ 897 / 1000 * ((1 + 9 * near) * (1 - near)) + share * ((1 + 9 * near) *
      (near / 5 - near ^ 2 / 160) - 3 / 5 * ((1 + 18 * near) * (1 - near) * near) -
        83 / 100 * ((1 - near) ^ 3 * (near * (1 + 9 * near)))) - 7 / 8 := by
  have far_nonneg : 0 ≤ 1 - near := by linarith
  have basis : ∀ first second : ℕ, 0 ≤ near ^ first * (1 - near) ^ second := fun _ _ => by positivity
  have whole : 0 ≤ 897 / 1000 * ((1 + 9 * near) * (1 - near)) + 1 * ((1 + 9 * near) *
      (near / 5 - near ^ 2 / 160) - 3 / 5 * ((1 + 18 * near) * (1 - near) * near) -
        83 / 100 * ((1 - near) ^ 3 * (near * (1 + 9 * near)))) - 7 / 8 := by
    linarith [basis 0 6, basis 1 5, basis 2 4, basis 3 3, basis 4 2, basis 5 1, basis 6 0]
  have half : 0 ≤ 897 / 1000 * ((1 + 9 * near) * (1 - near)) + 1 / 2 * ((1 + 9 * near) *
      (near / 5 - near ^ 2 / 160) - 3 / 5 * ((1 + 18 * near) * (1 - near) * near) -
        83 / 100 * ((1 - near) ^ 3 * (near * (1 + 9 * near)))) - 7 / 8 := by
    linarith [basis 0 6, basis 1 5, basis 2 4, basis 3 3, basis 4 2, basis 5 1, basis 6 0]
  linear_combination mul_nonneg (by linarith : 0 ≤ 2 * share - 1) whole +
    mul_nonneg (by linarith : 0 ≤ 2 - 2 * share) half

/-- `rise_ge` in shares: `near` is that of `seed` in the square of the place, `share` that of the kick
in the largest one, and `over` the growth. -/
lemma rise_core {near share over excess flatness : ℝ} (near_pos : 0 < near) (near_le : near ≤ 1)
    (excess_pos : 0 < excess) (excess_le : excess ≤ over) (over_le : over ≤ 1 / 200)
    (share_ge : 1 / 2 ≤ share) (share_le : share ≤ 1) (flatness_nonneg : 0 ≤ flatness)
    (calm : excess * flatness ≤ 1 / 200) :
    7 / 8 * excess ≤ (1 + 9 * near) * (over * (1 - near)) -
        2 / 3 * (1 + 18 * near) * (22 * (over * (1 - near)) ^ 2) +
      ((1 + 9 * near) * (share * near * excess / 5) - 2 / 3 * (1 + 18 * near) *
        (22 / 5 * ((1 + over) * (1 - near) * (share * near * excess / 5)))) -
      (2 / 3 * (1 + 18 * near) * (22 * (share * near * excess / 5) ^ 2) +
        4096 * ((1 - near) * (1 / near + 9)) *
          ((1 + over) * (1 - near) * (share * near * excess / 5)) ^ 2) * flatness := by
  have far_nonneg : 0 ≤ 1 - near := by linarith
  have over_pos : 0 < over := excess_pos.trans_le excess_le
  have share_pos : 0 < share := by linarith
  have first : 2 / 3 * (1 + 18 * near) * (22 * (over * (1 - near)) ^ 2) ≤
      103 / 1000 * ((1 + 9 * near) * (over * (1 - near))) := by
    have shape : (1 + 18 * near) * (1 - near) ≤ 7 / 5 * (1 + 9 * near) := by
      nlinarith [sq_nonneg (near - 11 / 90)]
    calc 2 / 3 * (1 + 18 * near) * (22 * (over * (1 - near)) ^ 2)
        = 44 / 3 * (over * (over * (1 - near))) * ((1 + 18 * near) * (1 - near)) := by ring
      _ ≤ 44 / 3 * (1 / 200 * (over * (1 - near))) * (7 / 5 * (1 + 9 * near)) := by gcongr
      _ ≤ _ := by
        have : 0 ≤ (1 + 9 * near) * (over * (1 - near)) := by positivity
        linarith
  have second : 2 / 3 * (1 + 18 * near) * (22 / 5 *
        ((1 + over) * (1 - near) * (share * near * excess / 5))) ≤
      3 / 5 * ((1 + 18 * near) * (1 - near) * (share * near * excess)) := by
    calc 2 / 3 * (1 + 18 * near) * (22 / 5 *
          ((1 + over) * (1 - near) * (share * near * excess / 5)))
        = 44 / 75 * (1 + over) * ((1 + 18 * near) * (1 - near) * (share * near * excess)) := by ring
      _ ≤ 44 / 75 * (1 + 1 / 200) * ((1 + 18 * near) * (1 - near) * (share * near * excess)) := by
        gcongr
      _ ≤ _ := by
        have : 0 ≤ (1 + 18 * near) * (1 - near) * (share * near * excess) := by positivity
        linarith
  have third : 2 / 3 * (1 + 18 * near) * (22 * (share * near * excess / 5) ^ 2) * flatness ≤
      1 / 160 * ((1 + 9 * near) * (share * near ^ 2 * excess)) := by
    calc 2 / 3 * (1 + 18 * near) * (22 * (share * near * excess / 5) ^ 2) * flatness
        = 44 / 75 * (1 + 18 * near) * (excess * flatness) *
            (share * (share * near ^ 2 * excess)) := by ring
      _ ≤ 44 / 75 * (2 * (1 + 9 * near)) * (1 / 200) * (1 * (share * near ^ 2 * excess)) := by
        gcongr
        linarith
      _ ≤ _ := by
        have : 0 ≤ (1 + 9 * near) * (share * near ^ 2 * excess) := by positivity
        linarith
  have fourth : 4096 * ((1 - near) * (1 / near + 9)) *
        ((1 + over) * (1 - near) * (share * near * excess / 5)) ^ 2 * flatness ≤
      83 / 100 * ((1 - near) ^ 3 * (near * (1 + 9 * near)) * (share * excess)) := by
    calc 4096 * ((1 - near) * (1 / near + 9)) *
          ((1 + over) * (1 - near) * (share * near * excess / 5)) ^ 2 * flatness
        = 4096 / 25 * (1 + over) ^ 2 * (excess * flatness) * ((1 - near) ^ 3 *
            (near * (1 + 9 * near)) * (share * (share * excess))) := by
          field_simp
          ring
      _ ≤ 4096 / 25 * (1 + 1 / 200) ^ 2 * (1 / 200) * ((1 - near) ^ 3 *
            (near * (1 + 9 * near)) * (1 * (share * excess))) := by gcongr
      _ ≤ _ := by
        have : 0 ≤ (1 - near) ^ 3 * (near * (1 + 9 * near)) * (share * excess) := by positivity
        linarith
  have fifth : (1 + 9 * near) * (excess * (1 - near)) ≤ (1 + 9 * near) * (over * (1 - near)) := by
    gcongr
  have between := mul_nonneg excess_pos.le (rise_polynomial near_pos.le near_le share_ge share_le)
  linear_combination first + second + third + fourth + 897 / 1000 * fifth + between

/-- **The mean rise is at least `7 / 8` of the excess**, wherever the place is, when `seed` is five
times the square of the largest kick over the excess, and the square of the kick is at least half of
the largest. The excess has to be small, also beside the mean fourth power of the draw. -/
lemma rise_ge {flatness growth kick largest place excess : ℝ} (excess_pos : 0 < excess)
    (largest_pos : 0 < largest) (flatness_nonneg : 0 ≤ flatness)
    (excess_le : excess ≤ growth ^ 2 - 1) (growth_le : growth ^ 2 - 1 ≤ 1 / 200)
    (kick_le : kick ^ 2 ≤ largest ^ 2) (le_kick : largest ^ 2 ≤ 2 * kick ^ 2)
    (calm : excess * flatness ≤ 1 / 200) :
    7 / 8 * excess ≤ stillPart (5 * largest ^ 2 / excess) growth place +
      squarePart (5 * largest ^ 2 / excess) growth kick place -
        fourthPart (5 * largest ^ 2 / excess) growth kick place * flatness := by
  set seed := 5 * largest ^ 2 / excess with seed_eq
  have seed_pos : 0 < seed := by positivity
  have old_pos : 0 < seed + place ^ 2 := by positivity
  set near := seed / (seed + place ^ 2) with near_eq
  have near_pos : 0 < near := by positivity
  have near_le : near ≤ 1 := (div_le_one old_pos).2 (by linarith [sq_nonneg place])
  have far : place ^ 2 / (seed + place ^ 2) = 1 - near := by
    rw [near_eq]
    field_simp
    ring
  -- The part of the kick, in units of the excess.
  set share := kick ^ 2 / largest ^ 2 with share_eq
  have share_ge : 1 / 2 ≤ share := by
    rw [share_eq, le_div_iff₀ (by positivity)]
    linarith
  have share_le : share ≤ 1 := (div_le_one (by positivity)).2 kick_le
  have kicked : kick ^ 2 / (seed + place ^ 2) = share * near * excess / 5 := by
    rw [share_eq, near_eq, seed_eq]
    field_simp
  set over := growth ^ 2 - 1 with over_eq
  have moved : over * place ^ 2 / (seed + place ^ 2) = over * (1 - near) := by
    rw [mul_div_assoc, far]
  have crossed : growth ^ 2 * place ^ 2 * kick ^ 2 / (seed + place ^ 2) ^ 2 =
      (1 + over) * (1 - near) * (share * near * excess / 5) := by
    rw [← far, ← kicked, over_eq]
    field_simp
    ring
  have ratio : (seed + place ^ 2) / seed = 1 / near := by rw [near_eq, one_div_div]
  rw [stillPart, squarePart, fourthPart, ratio, ← near_eq, ← over_eq, moved, crossed, kicked, far]
  exact rise_core near_pos near_le excess_pos excess_le growth_le share_ge share_le flatness_nonneg
    calm

end Transformer.TwoBases.AdaptiveStandstill
