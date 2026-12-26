module

public import Transformer.TwoBases.SelfFound.SpeedBounded

/-!
# A run of gradient descent stays within an explicit distance

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast, for the forms of `SpeedForm`. `DescentRegion` has the same without numbers: there the largest
rate comes from compactness.

The error bounds the product of the three lengths (`product_le`), and a run hardly moves the
differences of their squares. So with a rate that is small for the start the three vectors stay
at most `reach` long (`IsDescent.stays`), where `reach` is given by the start:

* `spread` is how far apart the three squared lengths are at the start,
* `room` is so large that `room ^ 3` is at least the square of the product that the error allows,
* `fall` is twice the most that the error can fall.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open scoped RealInnerProductSpace

variable {X Y Z H : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X] [NormedAddCommGroup Y]
  [InnerProductSpace ℝ Y] [NormedAddCommGroup Z] [InnerProductSpace ℝ Z] [NormedAddCommGroup H]
  [InnerProductSpace ℝ H] {form : X → Y → Z → H} {target : H} {point start : X × Y × Z}
  {bound low strength reach rate : ℝ}

/-- A run of gradient descent, with its gradients. -/
structure IsDescent (form : X → Y → Z → H) (target : H) (rate : ℝ) (run slope : ℕ → X × Y × Z) :
    Prop where
  /-- The gradients. -/
  slopes : ∀ step, IsSlope form target (run step) (slope step)
  /-- The steps. -/
  moves : ∀ step, run (step + 1) = run step - rate • slope step

/-- **A run with a small rate stays within `reach`.** At every step the error falls by half the rate
times the squared length of the gradient, and the differences of the squared lengths have moved by
at most twice the rate times the fall of the error so far. -/
lemma IsDescent.stays {run slope : ℕ → X × Y × Z} (descent : IsDescent form target rate run slope)
    (bounded : IsBounded form target low bound strength) (rate_pos : 0 < rate)
    (rate_small : rate * bend bound strength reach ≤ 1) (reach_nonneg : 0 ≤ reach)
    {spread room fall : ℝ}
    (spread_le : ∀ role other, |lengths (run 0) role - lengths (run 0) other| ≤ spread)
    (room_nonneg : 0 ≤ room)
    (room_large : (bound * low * volumeOf (run 0) + 2 * strength) ^ 2 ≤ low ^ 4 * room ^ 3)
    (fall_large : (bound * volumeOf (run 0) + strength / low) ^ 2 ≤ fall)
    (reach_large : spread + rate * fall + room ≤ reach ^ 2) (step : ℕ) :
    Within reach (run step) ∧ tripleError form target (run (step + 1)) ≤
        tripleError form target (run step) - rate / 2 * lengthSq (slope step) ∧
      ∀ role other, |lengths (run step) role - lengths (run step) other -
          (lengths (run 0) role - lengths (run 0) other)| ≤
        2 * rate * (tripleError form target (run 0) - tripleError form target (run step)) := by
  have near {point : X × Y × Z}
      (lower : tripleError form target point ≤ tripleError form target (run 0))
      (moved : ∀ role other, |lengths point role - lengths point other -
        (lengths (run 0) role - lengths (run 0) other)| ≤
          2 * rate * (tripleError form target (run 0) - tripleError form target point)) :
      Within reach point := by
    refine (within_iff_lengths reach_nonneg).mpr fun role => ?_
    by_contra large
    push Not at large
    have all (other : Fin 3) : room < lengths point other := by
      have one := (abs_le.mp (moved role other)).2
      have two := (abs_le.mp (spread_le role other)).2
      have three := mul_le_mul_of_nonneg_left ((bounded.fall_le (run 0) point).trans fall_large)
        rate_pos.le
      linarith
    have product := bounded.product_le lower
    have product_sq := (pow_le_pow_left₀ (mul_nonneg (sq_nonneg low) (volumeOf_nonneg point))
      product 2).trans room_large
    rw [mul_pow, ← pow_mul, volumeOf_sq] at product_sq
    have cube := le_of_mul_le_mul_left product_sq (pow_pos bounded.low_pos 4)
    have two : room * room ≤ lengths point 0 * lengths point 1 :=
      mul_le_mul (all 0).le (all 1).le room_nonneg (lengths_nonneg _ _)
    have positive : 0 < lengths point 0 * lengths point 1 :=
      mul_pos (room_nonneg.trans_lt (all 0)) (room_nonneg.trans_lt (all 1))
    have three := mul_lt_mul_of_pos_left (all 2) positive
    nlinarith [mul_le_mul_of_nonneg_right two room_nonneg]
  have fallen (step : ℕ) (inside : Within reach (run step)) := descent.moves step ▸
    tripleError_step_le (descent.slopes step) bounded.triple bounded.strength_nonneg bounded.strong
      inside rate_pos rate_small
  induction step with
  | zero =>
    have inside := near (point := run 0) le_rfl fun _ _ => by simp
    exact ⟨inside, fallen 0 inside, fun _ _ => by simp⟩
  | succ step ih =>
    obtain ⟨inside, falls, moved⟩ := ih
    have moved_next (role other : Fin 3) :
        |lengths (run (step + 1)) role - lengths (run (step + 1)) other -
          (lengths (run 0) role - lengths (run 0) other)| ≤ 2 * rate *
            (tripleError form target (run 0) - tripleError form target (run (step + 1))) := by
      have own : lengths (run (step + 1)) role - lengths (run (step + 1)) other -
          (lengths (run 0) role - lengths (run 0) other) =
            (lengths (run step) role - lengths (run step) other -
              (lengths (run 0) role - lengths (run 0) other)) +
                rate ^ 2 * (lengths (slope step) role - lengths (slope step) other) := by
        rw [descent.moves, lengths_step (descent.slopes step), lengths_step (descent.slopes step)]
        ring
      have small : |lengths (slope step) role - lengths (slope step) other| ≤
          lengthSq (slope step) := by
        rw [abs_le]
        constructor <;> linarith [lengths_nonneg (slope step) role,
          lengths_nonneg (slope step) other,
          lengths_le_lengthSq (slope step) role, lengths_le_lengthSq (slope step) other]
      rw [own]
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul, abs_of_nonneg (sq_nonneg rate)]
      have one := mul_le_mul_of_nonneg_left small (sq_nonneg rate)
      have two := mul_le_mul_of_nonneg_left falls rate_pos.le
      linarith [moved role other]
    have lower : tripleError form target (run (step + 1)) ≤ tripleError form target (run 0) := by
      have := (abs_nonneg _).trans (moved_next 0 0)
      by_contra larger
      push Not at larger
      have := mul_pos (mul_pos two_pos rate_pos) (sub_pos.mpr larger)
      linarith
    exact ⟨near lower moved_next, fallen (step + 1) (near lower moved_next), moved_next⟩

end Transformer.TwoBases.SelfFound
