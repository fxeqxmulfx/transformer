import CapriNanoGrid.Config
import Mathlib.Algebra.Order.BigOperators.Group.List
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Transformer.Perspective.Softmax

/-!
# Errors in the cross-entropy pullback

CAPRI Nano's scheduled gradient uses the logit tangent and the softmax
cotangent of each training row. Bound the score error after an arbitrary
common shift per row, and the tangent error after subtracting the target
class. For ReLU masks the squared error is exactly supported on switches.
-/

namespace Transformer.Grokking.FiniteRecovery.CapriNano

open Transformer.Rotate90 Transformer.Rotate90.CapriMini
open scoped BigOperators

noncomputable section

/-- Cross-entropy pulled back along one logit tangent. -/
def lossPullback {n : ℕ} (z tangent : Fin n → ℝ) (label : Fin n) : ℝ :=
  (∑ c, Perspective.softmaxWeight z c * tangent c) - tangent label

private theorem softmax_shift {n : ℕ} (z : Fin n → ℝ) (shift : ℝ) (c : Fin n) :
    Perspective.softmaxWeight (fun j => z j + shift) c = Perspective.softmaxWeight z c := by
  simp only [Perspective.softmaxWeight, Real.exp_add, ← Finset.sum_mul]
  exact mul_div_mul_right _ _ (Real.exp_ne_zero shift)

private theorem lossPullback_centered {n : ℕ} (hn : 0 < n) (z t : Fin n → ℝ) (y : Fin n) :
    lossPullback z t y = ∑ c, Perspective.softmaxWeight z c * (t c - t y) := by
  unfold lossPullback
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, Perspective.sum_softmaxWeight hn, one_mul]

/-- With the same label, the cotangent error acts on the actual
target-centered tangent. The tangent error acts on the reference
probabilities. The constant offset in the tangent term cancels. -/
theorem lossPullback_sub_eq {n : ℕ} (hn : 0 < n) (z zref t tref : Fin n → ℝ)
    (y : Fin n) (center : ℝ) :
    lossPullback z t y - lossPullback zref tref y =
      (∑ c, (Perspective.softmaxWeight z c - Perspective.softmaxWeight zref c) *
        (t c - t y - center)) +
      ∑ c, Perspective.softmaxWeight zref c * ((t c - t y) - (tref c - tref y)) := by
  have hcenter :
      (∑ c, (Perspective.softmaxWeight z c - Perspective.softmaxWeight zref c) * (t c - t y - center)) =
      ∑ c, (Perspective.softmaxWeight z c - Perspective.softmaxWeight zref c) * (t c - t y) := by
    simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, Perspective.sum_softmaxWeight hn,
      sub_self, zero_mul, sub_zero]
  rw [lossPullback_centered hn, lossPullback_centered hn, hcenter,
    ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun c _ => by ring

example := lossPullback_sub_eq (n := 2) (by decide)
  (fun c => (c.val : ℝ)) (fun _ => 0) (fun c => (c.val : ℝ)) (fun _ => 1) 0 (1 / 2)

/-- Bound the two sources of error in the loss pullback. The softmax
term uses the Lipschitz estimate from arXiv:2312.10794v5, Appendix D,
after shifting the scores by a common amount. The other term retains
the reference class probabilities as weights. -/
theorem lossPullback_error {n : ℕ} (hn : 0 < n) (z zref t tref : Fin n → ℝ)
    (y : Fin n) {shift center ε M : ℝ}
    (hε : 0 ≤ ε) (hM : 0 ≤ M)
    (hz : ∀ c, |z c - (zref c + shift)| ≤ ε)
    (ht : ∀ c, |t c - t y - center| ≤ M) :
    |lossPullback z t y - lossPullback zref tref y| ≤
      4 * ε * M + ∑ c, Perspective.softmaxWeight zref c * |(t c - t y) - (tref c - tref y)| := by
  have hp := Perspective.sum_abs_softmaxWeight_sub_le hn z (fun c => zref c + shift) ε hε hz
  simp_rw [softmax_shift] at hp
  rw [lossPullback_sub_eq hn z zref t tref y center]
  refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
  · refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc
      _ ≤ ∑ c, |Perspective.softmaxWeight z c - Perspective.softmaxWeight zref c| * M := by
        refine Finset.sum_le_sum fun c _ => ?_
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_left (ht c) (abs_nonneg _)
      _ ≤ _ := by
        rw [← Finset.sum_mul]
        exact mul_le_mul_of_nonneg_right hp hM
  · refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    exact Finset.sum_le_sum fun c _ => by
      rw [abs_mul, abs_of_nonneg (Perspective.softmaxWeight_nonneg zref c)]

example := lossPullback_error (n := 2) (by decide)
  (fun _ => 2) (fun _ => 1) (fun _ => 1) (fun c => (c.val : ℝ)) 0
  (shift := 1) (center := 0) (ε := 0) (M := 1) (by norm_num) (by norm_num)
  (by intro c; norm_num)
  (by intro c; norm_num)

private theorem abs_list_sum_sub_le {S : Type*} (rows : List S) (f g budget : S → ℝ)
    (h : ∀ x ∈ rows, |f x - g x| ≤ budget x) :
    |(rows.map f).sum - (rows.map g).sum| ≤ (rows.map budget).sum := by
  induction rows with
  | nil => simp
  | cons x rows ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [show f x + (rows.map f).sum - (g x + (rows.map g).sum) =
        (f x - g x) + ((rows.map f).sum - (rows.map g).sum) by ring]
    exact (abs_add_le _ _).trans (add_le_add (h x List.mem_cons_self)
      (ih fun y hy => h y (List.mem_cons_of_mem x hy)))

/-- Row forecasts combine into an error budget for one actual training
coordinate, with the same averaging and targets as the scheduled batch. -/
theorem batchGradient_forecast_error {pairs depth : ℕ+}
    (rows : List (Fin 9312)) (w : Paired.Weights pairs depth) (k : Paired.Coordinate pairs depth)
    (score tangent : Fin 9312 → Token → ℝ) (budget : Fin 9312 → ℝ)
    (h : ∀ slot ∈ rows,
      let ab := Reference.operands slot
      let unit : Paired.Weights pairs depth := fun j => if j = k then 1 else 0
      |lossPullback (Paired.logit w ab.1 ab.2) (Paired.logitTangent w unit ab.1 ab.2) (Reference.quotient ab) -
        lossPullback (score slot) (tangent slot) (Reference.quotient ab)| ≤ budget slot) :
    |Paired.batchGradient rows w k -
      (rows.map (fun slot => lossPullback (score slot) (tangent slot) (Reference.quotient (Reference.operands slot)))).sum /
        rows.length| ≤ (rows.map budget).sum / rows.length := by
  have hn : (0 : ℝ) ≤ rows.length := Nat.cast_nonneg _
  unfold Paired.batchGradient
  rw [← sub_div, abs_div, abs_of_nonneg hn]
  exact div_le_div_of_nonneg_right (abs_list_sum_sub_le rows _ _ budget h) hn

example (w : Paired.Weights 1 1) (k : Paired.Coordinate 1 1) :=
  batchGradient_forecast_error [0] w k
    (fun slot => Paired.logit w (Reference.operands slot).1 (Reference.operands slot).2)
    (fun slot => Paired.logitTangent w (fun j => if j = k then 1 else 0)
      (Reference.operands slot).1 (Reference.operands slot).2)
    (fun _ => 0) (by intro slot _; simp)

/-- Only coordinates whose ReLU masks differ contribute to the
squared change in the masked tangent. -/
theorem reluMask_error_eq {C : Type*} [Fintype C] (y anchor u : C → ℝ) :
    (∑ j, (Paired.reluTangent (y j) (u j) - Paired.reluTangent (anchor j) (u j)) ^ 2) =
      ∑ j, if (0 < y j ↔ 0 < anchor j) then 0 else u j ^ 2 := by
  apply Finset.sum_congr rfl
  intro j _
  by_cases hy : 0 < y j <;> by_cases ha : 0 < anchor j <;> simp [Paired.reluTangent, hy, ha]

/-- If a preactivation moves by at most its radius, only gates whose
anchor interval reaches zero contribute to the squared mask error.
Weight each possible switch by its incoming tangent or cotangent. -/
theorem reluMask_error_energy {C : Type*} [Fintype C]
    (y anchor u radius : C → ℝ) (h : ∀ j, |y j - anchor j| ≤ radius j) :
    (∑ j, (Paired.reluTangent (y j) (u j) - Paired.reluTangent (anchor j) (u j)) ^ 2) ≤
      ∑ j, if |anchor j| ≤ radius j then u j ^ 2 else 0 := by
  rw [reluMask_error_eq]
  apply Finset.sum_le_sum
  intro j _
  by_cases hy : 0 < y j <;> by_cases ha : 0 < anchor j
  · simp [hy, ha]
    split <;> positivity
  · have hswitch : |anchor j| ≤ radius j := by
      rw [abs_of_nonpos (le_of_not_gt ha)]
      linarith [(le_abs_self _).trans (h j)]
    simp [hy, ha, hswitch]
  · have hswitch : |anchor j| ≤ radius j := by
      rw [abs_of_pos ha]
      linarith [(neg_le_of_abs_le (h j)), (le_of_not_gt hy : y j ≤ 0)]
    simp [hy, ha, hswitch]
  · simp [hy, ha]
    split <;> positivity

example := reluMask_error_energy (fun _ : Fin 1 => (1 : ℝ)) (fun _ => -1) (fun _ => 2) (fun _ => 2)
  (by intro j; norm_num)

end

end Transformer.Grokking.FiniteRecovery.CapriNano
