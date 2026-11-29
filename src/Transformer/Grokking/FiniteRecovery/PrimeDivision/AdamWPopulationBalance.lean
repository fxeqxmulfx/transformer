module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.AdamWReadout
import Mathlib.Topology.Order.IntermediateValue

/-!
# The biased population balance of native AdamW

At the positive-rate limit, the scalar native direction divides the
population gradient by its absolute value plus epsilon. Positive
decay moves the unique balance below a positive target. Multiplying
out the denominator makes the balance stable under changes of the
population curvature.
-/

@[expose] public section

open Filter Set
open scoped Topology

namespace Transformer.Grokking.FiniteRecovery

/-- The native AdamW decay term plus the limiting adaptive direction. -/
noncomputable def primeDivisionAdamWBalance97 (eps decay curvature target w : ℝ) : ℝ :=
  decay * w + curvature * (w - target) / (|curvature * (w - target)| + eps)

private theorem adamW_balance_location {eps decay curvature target w : ℝ}
    (he : 0 < eps) (hd : 0 < decay) (ha : 0 < curvature) (ht : 0 < target)
    (h : primeDivisionAdamWBalance97 eps decay curvature target w = 0) :
    0 < w ∧ w < target ∧ decay * w < 1 ∧
      curvature * ((target - w) * (1 - decay * w)) = eps * decay * w := by
  unfold primeDivisionAdamWBalance97 at h
  have hpos : 0 < |curvature * (w - target)| + eps :=
    add_pos_of_nonneg_of_pos (abs_nonneg _) he
  have hw : 0 < w := by
    by_contra! hw
    have hg := mul_neg_of_pos_of_neg ha (show w - target < 0 by linarith)
    have hi := div_neg_of_neg_of_pos hg hpos
    have hv := mul_nonpos_of_nonneg_of_nonpos hd.le hw
    linarith only [hi, hv, h]
  have hwt : w < target := by
    by_contra! hw'
    have hg := mul_nonneg ha.le (sub_nonneg.mpr hw')
    have hi := div_nonneg hg hpos.le
    have hv := mul_pos hd hw
    linarith only [hi, hv, h]
  let g := curvature * (target - w)
  have hg : 0 < g := mul_pos ha (sub_pos.mpr hwt)
  have hgw : curvature * (w - target) = -g := by dsimp [g]; ring
  rw [hgw, abs_neg, abs_of_pos hg, neg_div] at h
  have hb : decay * w = g / (g + eps) := by linarith only [h]
  have hlt : decay * w < 1 := hb.trans_lt ((div_lt_one (add_pos hg he)).mpr (by linarith))
  have heq := (eq_div_iff (add_pos hg he).ne').mp hb
  refine ⟨hw, hwt, hlt, ?_⟩
  dsimp [g] at heq
  nlinarith only [heq]

private theorem adamW_balance_diff_le {eps decay target a b x y : ℝ}
    (he : 0 < eps) (hd : 0 < decay) (ha : 0 < a) (hb : 0 < b) (ht : 0 < target)
    (hx : primeDivisionAdamWBalance97 eps decay a target x = 0)
    (hy : primeDivisionAdamWBalance97 eps decay b target y = 0) (hyx : y ≤ x) :
    x - y ≤ |a - b| * target / (eps * decay) := by
  obtain ⟨hxp, hxt, hxd, hxe⟩ := adamW_balance_location he hd ha ht hx
  obtain ⟨hyp, hyt, hyd, hye⟩ := adamW_balance_location he hd hb ht hy
  let J (w : ℝ) := (target - w) * (1 - decay * w)
  have hJp : 0 ≤ J y := mul_nonneg (sub_nonneg.mpr hyt.le) (sub_nonneg.mpr hyd.le)
  have hJt : J y ≤ target := by
    calc
      _ ≤ target - y := mul_le_of_le_one_right (sub_nonneg.mpr hyt.le)
        (by simpa using sub_le_self 1 (mul_nonneg hd.le hyp.le))
      _ ≤ _ := sub_le_self _ hyp.le
  have hJxy : J x ≤ J y := by
    exact mul_le_mul (by linarith) (sub_le_sub_left (mul_le_mul_of_nonneg_left hyx hd.le) _)
      (sub_nonneg.mpr hxd.le) (sub_nonneg.mpr hyt.le)
  apply (le_div_iff₀ (mul_pos he hd)).mpr
  have hEq : (x - y) * (eps * decay) = a * J x - b * J y := by
    change a * J x = eps * decay * x at hxe
    change b * J y = eps * decay * y at hye
    rw [hxe, hye]
    ring
  calc
    _ = a * J x - b * J y := hEq
    _ ≤ a * J y - b * J y := sub_le_sub_right (mul_le_mul_of_nonneg_left hJxy ha.le) _
    _ = (a - b) * J y := by ring
    _ ≤ |a - b| * J y := mul_le_mul_of_nonneg_right (le_abs_self _) hJp
    _ ≤ _ := mul_le_mul_of_nonneg_left hJt (abs_nonneg _)

/-- Moving the population curvature moves the native AdamW balance by at most
the curvature change times target/(epsilon times decay). -/
theorem primeDivisionAdamWBalance97_lipschitz {eps decay target a b x y : ℝ}
    (he : 0 < eps) (hd : 0 < decay) (ha : 0 < a) (hb : 0 < b) (ht : 0 < target)
    (hx : primeDivisionAdamWBalance97 eps decay a target x = 0)
    (hy : primeDivisionAdamWBalance97 eps decay b target y = 0) :
    |x - y| ≤ |a - b| * target / (eps * decay) := by
  rcases le_total y x with h | h
  · rw [abs_of_nonneg (sub_nonneg.mpr h)]
    exact adamW_balance_diff_le he hd ha hb ht hx hy h
  · rw [abs_sub_comm x y, abs_of_nonneg (sub_nonneg.mpr h), abs_sub_comm a b]
    exact adamW_balance_diff_le he hd hb ha ht hy hx h

/-- A positive target and positive curvature have exactly one native AdamW population balance. -/
theorem existsUnique_primeDivisionAdamWBalance97 {eps decay a target : ℝ}
    (he : 0 < eps) (hd : 0 < decay) (ha : 0 < a) (ht : 0 < target) :
    ∃! w, primeDivisionAdamWBalance97 eps decay a target w = 0 := by
  let f := primeDivisionAdamWBalance97 eps decay a target
  let g (w : ℝ) := a * (w - target)
  have hg : Continuous g := by dsimp [g]; fun_prop
  have hf : Continuous f := by
    change Continuous (fun w => decay * w + g w / (|g w| + eps))
    exact (continuous_const.mul continuous_id).add
      (hg.div (hg.abs.add continuous_const) (fun w =>
        (add_pos_of_nonneg_of_pos (abs_nonneg _) he).ne'))
  have h₀ : f 0 ≤ 0 := by
    change decay * 0 + g 0 / (|g 0| + eps) ≤ 0
    rw [mul_zero, zero_add]
    exact div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos ha.le (by linarith))
      (add_nonneg (abs_nonneg _) he.le)
  have ht' : 0 ≤ f target := by
    simp only [f, primeDivisionAdamWBalance97, sub_self, mul_zero, zero_div, add_zero]
    exact mul_nonneg hd.le ht.le
  obtain ⟨w, _, hw⟩ := intermediate_value_Icc (f := f) ht.le hf.continuousOn
    (show (0 : ℝ) ∈ Set.Icc (f 0) (f target) from ⟨h₀, ht'⟩)
  refine ⟨w, hw, fun z hz => ?_⟩
  have heq := primeDivisionAdamWBalance97_lipschitz he hd ha ha ht hz hw
  simp only [sub_self, abs_zero, zero_mul, zero_div] at heq
  exact sub_eq_zero.mp (abs_eq_zero.mp (le_antisymm heq (abs_nonneg _)))

example := existsUnique_primeDivisionAdamWBalance97 (eps := 1) (decay := 1 / 2)
  (a := 1) (target := 2) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

end Transformer.Grokking.FiniteRecovery
