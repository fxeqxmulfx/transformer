module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.AdamWPopulationBalance
import Transformer.GRH

/-!
# GRH controls the bias of the AdamW population balance

The scalar quotient curvature is 96 times its probability. A finite
population limit of the scheduled native recurrence must equal the
unique balance. The GRH frequency estimate controls its deviation
from the balance for a uniform quotient.
-/

@[expose] public section

open Filter

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ

/-- A unique population balance exists for all classes at sufficiently large
cutoffs. Its distance from the uniform balance is O(log^2 X / sqrt X).
This is a statement about the balance, with convergence handled by
primeDivisionAdamWPopulation97_limit_balance when a trajectory has a limit. -/
theorem eventually_primeDivisionAdamWBalance97_uniform_rate_of_grh
    (grh : DirichletLZerosOnLine) {eps decay target : ℝ}
    (he : 0 < eps) (hd : 0 < decay) (ht : 0 < target) :
    ∃ w₀, primeDivisionAdamWBalance97 eps decay 1 target w₀ = 0 ∧
      ∃ C > 0, ∀ᶠ x : ℝ in atTop, ∀ b q : Units97,
        let a := 96 * primeDivisionFrequency97 b q x
        (∃! w, primeDivisionAdamWBalance97 eps decay a target w = 0) ∧
          ∀ w, primeDivisionAdamWBalance97 eps decay a target w = 0 →
            |w - w₀| ≤ C * (Real.log x ^ 2 / Real.sqrt x) := by
  obtain ⟨w₀, hw₀, _⟩ := existsUnique_primeDivisionAdamWBalance97 he hd (by norm_num : (0 : ℝ) < 1) ht
  obtain ⟨C, hC, h⟩ := eventually_primeDivisionRelativeError97_le_of_grh grh
  refine ⟨w₀, hw₀, C * target / (eps * decay), by positivity, ?_⟩
  filter_upwards [h, eventually_primeDivisionRelativeError97_lt_of_grh grh (show (0 : ℝ) < 1 by norm_num)]
    with x hx hε b q
  dsimp only
  let a := 96 * primeDivisionFrequency97 b q x
  have ha : 0 < a := by
    have hl := (abs_lt.mp ((abs_primeDivisionFrequency97_le b q x).trans_lt (hε b))).1
    dsimp [a]
    linarith only [hl]
  refine ⟨existsUnique_primeDivisionAdamWBalance97 he hd ha ht, fun w hw => ?_⟩
  calc
    _ ≤ |a - 1| * target / (eps * decay) :=
      primeDivisionAdamWBalance97_lipschitz he hd ha (by norm_num) ht hw hw₀
    _ ≤ (C * (Real.log x ^ 2 / Real.sqrt x)) * target / (eps * decay) :=
      div_le_div_of_nonneg_right
        (mul_le_mul_of_nonneg_right ((abs_primeDivisionFrequency97_le b q x).trans (hx b)) ht.le)
        (mul_nonneg he.le hd.le)
    _ = _ := by ring

example := eventually_primeDivisionAdamWBalance97_uniform_rate_of_grh
  Transformer.GRH.LFunction_eq_zero_re (eps := 1 / 100000000) (decay := 1 / 10000)
  (target := 1) (by norm_num) (by norm_num) (by norm_num)

end Transformer.Grokking.FiniteRecovery
