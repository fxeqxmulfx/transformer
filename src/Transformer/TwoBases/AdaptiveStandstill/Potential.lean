module

public import Transformer.TwoBases.AdaptiveStandstill.LeastRise

/-!
# A potential for a noisy place that grows

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. An update
turns `place` into `growth * place + kick * draw`. The logarithm of the square of the place rises by
the excess `growth ^ 2 - 1` on the mean where the place is large. Near `0` the noise lifts it.
`potential seed place` joins the two: it is `log (seed + place ^ 2)`, less a term that is at most
`9` and vanishes far out.

* `potential_next_ge`: an update raises it by a polynomial of the fourth degree in the draw of the
  noise at least, however large the draw is. Its mean is in `Rise`.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

/-- The potential of a place: the logarithm of its square, softened near `0`. -/
noncomputable def potential (seed place : ℝ) : ℝ :=
  Real.log (seed + place ^ 2) - 9 * (seed / (seed + place ^ 2))

/-- What an update adds to the potential without the noise. -/
noncomputable def stillPart (seed growth place : ℝ) : ℝ :=
  (1 + 9 * (seed / (seed + place ^ 2))) * ((growth ^ 2 - 1) * place ^ 2 / (seed + place ^ 2)) -
    2 / 3 * (1 + 18 * (seed / (seed + place ^ 2))) *
      (22 * ((growth ^ 2 - 1) * place ^ 2 / (seed + place ^ 2)) ^ 2)

/-- What it adds for the draw of the noise. -/
noncomputable def drawPart (seed growth kick place : ℝ) : ℝ :=
  (1 + 9 * (seed / (seed + place ^ 2))) * (2 * growth * place * kick / (seed + place ^ 2))

/-- What it adds for the square of the draw. -/
noncomputable def squarePart (seed growth kick place : ℝ) : ℝ :=
  (1 + 9 * (seed / (seed + place ^ 2))) * (kick ^ 2 / (seed + place ^ 2)) -
    2 / 3 * (1 + 18 * (seed / (seed + place ^ 2))) *
      (22 / 5 * (growth ^ 2 * place ^ 2 * kick ^ 2 / (seed + place ^ 2) ^ 2))

/-- What it takes away for the fourth power of the draw. The second term is for the draws that take
more than a quarter from the square of the place. -/
noncomputable def fourthPart (seed growth kick place : ℝ) : ℝ :=
  2 / 3 * (1 + 18 * (seed / (seed + place ^ 2))) * (22 * (kick ^ 2 / (seed + place ^ 2)) ^ 2) +
    4096 * (place ^ 2 / (seed + place ^ 2) * ((seed + place ^ 2) / seed + 9)) *
      (growth ^ 2 * place ^ 2 * kick ^ 2 / (seed + place ^ 2) ^ 2) ^ 2

/-- **An update raises the potential** by at least these four parts, whatever the draw is. -/
lemma potential_next_ge {seed growth kick place draw : ℝ} (seed_pos : 0 < seed)
    (grows : 1 ≤ growth ^ 2) :
    potential seed place + stillPart seed growth place + drawPart seed growth kick place * draw +
        squarePart seed growth kick place * draw ^ 2 -
          fourthPart seed growth kick place * draw ^ 4 ≤
      potential seed (growth * place + kick * draw) := by
  have old_pos : 0 < seed + place ^ 2 := by positivity
  have new_pos : 0 < seed + (growth * place + kick * draw) ^ 2 := by positivity
  have seed_le : seed ≤ seed + place ^ 2 := by linarith [sq_nonneg place]
  have seed_le_new : seed ≤ seed + (growth * place + kick * draw) ^ 2 := by
    linarith [sq_nonneg (growth * place + kick * draw)]
  have far_eq : place ^ 2 / (seed + place ^ 2) = 1 - seed / (seed + place ^ 2) := by
    field_simp
    ring
  set old := seed + place ^ 2 with old_eq
  set near := seed / old with near_eq
  have near_pos : 0 < near := by positivity
  have near_le : near ≤ 1 := (div_le_one old_pos).2 seed_le
  set moved := growth ^ 2 * place ^ 2 * kick ^ 2 / old ^ 2 with moved_eq
  have moved_nonneg : 0 ≤ moved := by positivity
  set cross := 2 * growth * place * kick / old * draw with cross_eq
  set first := (growth ^ 2 - 1) * place ^ 2 / old with first_eq
  set second := kick ^ 2 / old with second_eq
  have first_nonneg : 0 ≤ first :=
    div_nonneg (mul_nonneg (by linarith) (sq_nonneg _)) old_pos.le
  have second_nonneg : 0 ≤ second := by positivity
  set change := cross + (first + second * draw ^ 2) with change_eq
  have new_eq : seed + (growth * place + kick * draw) ^ 2 = old * (1 + change) := by
    rw [change_eq, cross_eq, first_eq, second_eq]
    field_simp
    rw [old_eq]
    ring
  have positive : 0 < 1 + change := by
    rw [new_eq] at new_pos
    exact (mul_pos_iff_of_pos_left old_pos).1 new_pos
  have cross_sq : cross ^ 2 = 4 * moved * draw ^ 2 := by
    rw [cross_eq, moved_eq]
    field_simp
    ring
  have draw_part : drawPart seed growth kick place * draw = (1 + 9 * near) * cross := by
    rw [drawPart, cross_eq]
    ring
  have new_share : seed / (old * (1 + change)) = near * (1 / (1 + change)) := by
    rw [near_eq]
    field_simp
  have goal_eq : potential seed (growth * place + kick * draw) - potential seed place =
      Real.log (1 + change) + 9 * near * (1 - 1 / (1 + change)) := by
    rw [potential, potential, ← old_eq, new_eq, Real.log_mul old_pos.ne' positive.ne', new_share]
    ring
  suffices main : stillPart seed growth place + (1 + 9 * near) * cross +
      squarePart seed growth kick place * draw ^ 2 - fourthPart seed growth kick place * draw ^ 4 ≤
        Real.log (1 + change) + 9 * near * (1 - 1 / (1 + change)) by
    rw [draw_part]
    linarith
  rw [stillPart, squarePart, fourthPart, ← old_eq, ← near_eq, ← moved_eq, ← first_eq, ← second_eq,
    far_eq]
  have ratio : old / seed = 1 / near := by rw [near_eq, one_div_div]
  rw [ratio]
  have core : leastRise near first second moved cross draw ≤
      Real.log (1 + change) + 9 * near * (1 - 1 / (1 + change)) := by
    rcases le_or_gt (-(1 / 4)) change with small | large
    · exact leastRise_le_of_small near_pos near_le cross_sq small
    · refine leastRise_le_of_large near_pos first_nonneg second_nonneg moved_nonneg cross_sq
        ?_ large
      rw [near_eq, div_le_iff₀ old_pos, mul_comm, ← new_eq]
      exact seed_le_new
  exact core

end Transformer.TwoBases.AdaptiveStandstill
