module

public import Transformer.Rotate90.CapriMicro.RightTangent

/-!
# Finite right Taylor bounds for scalar forward operations

Source: the mask-675 forward pass in `review/flat_spectrum.md`,
*Minibatch AdamW on the same split*. A bound stores the value at zero,
its right tangent, and an absolute quadratic remainder coefficient.
A ReLU can retain a quadratic bound even if its affine input changes sign.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm

/-- A first-order approximation with an absolute quadratic error bound. -/
structure RateExpansion where
  value : ℝ
  slope : ℝ
  error : ℝ

namespace RateExpansion

open Filter Set
open scoped Topology

/-- The approximation contains the actual value at rate `t`. -/
def Contains (x : RateExpansion) (t actual : ℝ) : Prop :=
  0 ≤ x.error ∧ |actual - (x.value + t * x.slope)| ≤ t ^ 2 * x.error

theorem value_eq_of_contains_zero {x : RateExpansion} {u : ℝ} (h : x.Contains 0 u) :
    u = x.value := by
  have hh := h.2
  simp only [zero_mul, add_zero, zero_pow (by decide : 2 ≠ 0), abs_nonpos_iff] at hh
  exact sub_eq_zero.mp hh

/-- The slope is the right derivative whenever the bound holds on a positive interval. -/
theorem hasDerivWithinAt_of_contains {x : RateExpansion} {f : ℝ → ℝ} {stop : ℝ}
    (hstop : 0 < stop) (h : ∀ t ∈ Icc 0 stop, x.Contains t (f t)) :
    HasDerivWithinAt f x.slope (Ioi 0) 0 := by
  have hz := value_eq_of_contains_zero (h 0 ⟨le_rfl, hstop.le⟩)
  have hcont : ContinuousAt (fun t : ℝ => t * x.error) 0 := by fun_prop
  have hg : Tendsto (fun t => t * x.error) (𝓝[Ioi 0] 0) (𝓝 0) := by
    simpa only [zero_mul] using hcont.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))
  rw [hasDerivWithinAt_iff_tendsto_slope' (lt_irrefl _), tendsto_iff_norm_sub_tendsto_zero]
  refine squeeze_zero' (.of_forall fun _ => norm_nonneg _) ?_ hg
  filter_upwards [self_mem_nhdsWithin, nhdsWithin_le_nhds (Iio_mem_nhds hstop)] with t ht hb
  have ht' : 0 < t := ht
  rw [Real.norm_eq_abs, slope_def_field, sub_zero, hz,
    show (f t - x.value) / t - x.slope = (f t - (x.value + t * x.slope)) / t by
      field_simp [ht'.ne']; ring, abs_div, abs_of_pos ht', div_le_iff₀ ht']
  exact (h t ⟨ht'.le, hb.le⟩).2.trans_eq (by ring)

/-- The exact affine approximation. -/
def affine (x dx : ℝ) : RateExpansion := ⟨x, dx, 0⟩

theorem contains_affine (x dx t : ℝ) :
    (affine x dx).Contains t (x + t * dx) := by
  simp [Contains, affine]

def add (x y : RateExpansion) : RateExpansion :=
  ⟨x.value + y.value, x.slope + y.slope, x.error + y.error⟩

def scale (a : ℝ) (x : RateExpansion) : RateExpansion :=
  ⟨a * x.value, a * x.slope, |a| * x.error⟩

theorem contains_add {x y : RateExpansion} {t u v : ℝ}
    (hx : x.Contains t u) (hy : y.Contains t v) : (add x y).Contains t (u + v) := by
  refine ⟨add_nonneg hx.1 hy.1, ?_⟩
  change |u + v - (x.value + y.value + t * (x.slope + y.slope))| ≤ _
  rw [show u + v - (x.value + y.value + t * (x.slope + y.slope)) =
    (u - (x.value + t * x.slope)) + (v - (y.value + t * y.slope)) by ring]
  exact (abs_add_le ..).trans (by convert add_le_add hx.2 hy.2 using 1; simp [add, mul_add])

theorem contains_scale (a : ℝ) {x : RateExpansion} {t u : ℝ} (hx : x.Contains t u) :
    (scale a x).Contains t (a * u) := by
  refine ⟨mul_nonneg (abs_nonneg _) hx.1, ?_⟩
  change |a * u - (a * x.value + t * (a * x.slope))| ≤ t ^ 2 * (|a| * x.error)
  rw [show a * u - (a * x.value + t * (a * x.slope)) =
    a * (u - (x.value + t * x.slope)) by ring, abs_mul, mul_left_comm]
  exact mul_le_mul_of_nonneg_left hx.2 (abs_nonneg _)

/-- Bound on the absolute value of the affine part up to rate `stop`. -/
def affineBound (stop : ℝ) (x : RateExpansion) : ℝ := |x.value| + stop * |x.slope|

/-- Bound on the absolute value of the actual scalar up to rate `stop`. -/
def valueBound (stop : ℝ) (x : RateExpansion) : ℝ := affineBound stop x + stop ^ 2 * x.error

theorem abs_affine_le {t stop : ℝ} (ht : 0 ≤ t) (hle : t ≤ stop) (x : RateExpansion) :
    |x.value + t * x.slope| ≤ affineBound stop x := by
  refine (abs_add_le ..).trans ?_
  rw [abs_mul, abs_of_nonneg ht]
  exact add_le_add_right (mul_le_mul_of_nonneg_right hle (abs_nonneg _)) _

theorem abs_actual_le {t stop u : ℝ} {x : RateExpansion}
    (ht : 0 ≤ t) (hle : t ≤ stop) (hx : x.Contains t u) : |u| ≤ valueBound stop x := by
  rw [show u = (u - (x.value + t * x.slope)) + (x.value + t * x.slope) by ring]
  have he := hx.2.trans (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ ht hle 2) hx.1)
  exact (abs_add_le ..).trans ((add_le_add he (abs_affine_le ht hle x)).trans_eq (add_comm ..))

/-- Use the affine bound for the left factor and the full value bound for the right. -/
def mul (stop : ℝ) (x y : RateExpansion) : RateExpansion :=
  ⟨x.value * y.value, x.slope * y.value + x.value * y.slope,
    |x.slope * y.slope| + valueBound stop y * x.error + affineBound stop x * y.error⟩

theorem contains_mul {t stop u v : ℝ} {x y : RateExpansion}
    (ht : 0 ≤ t) (hle : t ≤ stop) (hx : x.Contains t u) (hy : y.Contains t v) :
    (mul stop x y).Contains t (u * v) := by
  have hA : 0 ≤ affineBound stop x := (abs_nonneg _).trans (abs_affine_le ht hle x)
  have hV : 0 ≤ valueBound stop y := (abs_nonneg _).trans (abs_actual_le ht hle hy)
  refine ⟨add_nonneg (add_nonneg (abs_nonneg _) (mul_nonneg hV hx.1)) (mul_nonneg hA hy.1), ?_⟩
  let a := x.value + t * x.slope
  let b := y.value + t * y.slope
  change |u * v - (x.value * y.value + t * (x.slope * y.value + x.value * y.slope))| ≤ _
  rw [show u * v - (x.value * y.value + t * (x.slope * y.value + x.value * y.slope)) =
    t ^ 2 * (x.slope * y.slope) + (v * (u - a) + a * (v - b)) by dsimp [a, b]; ring]
  have hx' := mul_le_mul (abs_actual_le ht hle hy) hx.2 (abs_nonneg _) hV
  have hy' := mul_le_mul (abs_affine_le ht hle x) hy.2 (abs_nonneg _) hA
  refine (abs_add_le ..).trans (add_le_add_right (abs_add_le ..) _ |>.trans ?_)
  rw [abs_mul, abs_of_nonneg (sq_nonneg t), abs_mul v, abs_mul a]
  exact (add_le_add_right (add_le_add hx' hy') _).trans_eq (by simp only [mul]; ring)

def sum {I : Type*} [Fintype I] (x : I → RateExpansion) : RateExpansion :=
  ⟨∑ i, (x i).value, ∑ i, (x i).slope, ∑ i, (x i).error⟩

theorem contains_sum {I : Type*} [Fintype I] {x : I → RateExpansion} {t : ℝ} {f : I → ℝ}
    (h : ∀ i, (x i).Contains t (f i)) : (sum x).Contains t (∑ i, f i) := by
  refine ⟨Finset.sum_nonneg fun i _ => (h i).1, ?_⟩
  simp only [sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => (h i).2)

noncomputable def reluError (stop p d : ℝ) : ℝ :=
  if 0 < p ∧ p + stop * d < 0 then d ^ 2 / (4 * p)
  else if p < 0 ∧ 0 < p + stop * d then d ^ 2 / (-4 * p)
  else 0

private theorem reluError_nonneg (stop p d : ℝ) : 0 ≤ reluError stop p d := by
  unfold reluError
  split_ifs with hp hn
  · exact div_nonneg (sq_nonneg d) (by linarith [hp.1])
  · exact div_nonneg (sq_nonneg d) (by linarith [hn.1])
  · exact le_rfl

private theorem affine_relu_error {t stop : ℝ} (ht : 0 ≤ t) (hle : t ≤ stop) (p d : ℝ) :
    |max 0 (p + t * d) - (max 0 p + t * reluRightTangent p d)| ≤
      t ^ 2 * reluError stop p d := by
  have stable : ∀ a b : ℝ, 0 ≤ a → 0 ≤ a + stop * b → 0 ≤ a + t * b := by
    intro a b ha hh
    by_cases hb : 0 ≤ b
    · exact add_nonneg ha (mul_nonneg ht hb)
    · linarith only [hh, mul_le_mul_of_nonpos_right hle (le_of_not_ge hb)]
  rcases lt_trichotomy 0 p with hp | hp | hp
  · simp only [reluRightTangent, ite_eq_left hp, max_eq_right hp.le]
    by_cases he : 0 ≤ p + t * d
    · rw [max_eq_right he, sub_self, abs_zero]
      exact mul_nonneg (sq_nonneg _) (reluError_nonneg ..)
    · have hh : p + stop * d < 0 := lt_of_not_ge (fun h => he (stable p d hp.le h))
      rw [reluError, ite_eq_left ⟨hp, hh⟩, max_eq_left (le_of_not_ge he), zero_sub, abs_neg,
        abs_of_nonpos (le_of_not_ge he), ← mul_div_assoc, le_div_iff₀ (by positivity : 0 < 4 * p)]
      nlinarith only [sq_nonneg (2 * p + t * d)]
  · subst p
    have he := mul_max_of_nonneg (0 : ℝ) d ht
    rw [mul_zero] at he
    simp [reluRightTangent, reluError, he]
  · simp only [reluRightTangent, ite_eq_right (not_lt_of_ge hp.le), ite_eq_left hp, max_eq_left hp.le,
      mul_zero, add_zero, sub_zero, abs_of_nonneg (le_max_left (0 : ℝ) (p + t * d))]
    by_cases he : p + t * d ≤ 0
    · rw [max_eq_left he]
      exact mul_nonneg (sq_nonneg _) (reluError_nonneg ..)
    · have hh : 0 < p + stop * d := lt_of_not_ge fun h =>
        he (by linarith only [stable (-p) (-d) (by linarith) (by linarith)])
      rw [reluError, ite_eq_right (fun h => (not_lt_of_ge hp.le) h.1), ite_eq_left ⟨hp, hh⟩,
        max_eq_right (le_of_not_ge he), ← mul_div_assoc, le_div_iff₀ (by linarith : 0 < -4 * p)]
      nlinarith only [sq_nonneg (2 * p + t * d)]

/-- Charge a gate-switch error only if the affine preactivation can cross zero.
The input's own approximation error is propagated by the Lipschitz bound. -/
noncomputable def relu (stop : ℝ) (x : RateExpansion) : RateExpansion :=
  ⟨max 0 x.value, reluRightTangent x.value x.slope, x.error + reluError stop x.value x.slope⟩

theorem contains_relu {t stop u : ℝ} {x : RateExpansion} (ht : 0 ≤ t) (hle : t ≤ stop)
    (hx : x.Contains t u) : (relu stop x).Contains t (max 0 u) := by
  refine ⟨add_nonneg hx.1 (reluError_nonneg ..), ?_⟩
  have hgate : |max 0 u - max 0 (x.value + t * x.slope)| ≤
      |u - (x.value + t * x.slope)| := by
    simpa only [max_comm u 0, max_comm (x.value + t * x.slope) 0] using abs_max_sub_max_le_abs u (x.value + t * x.slope) 0
  exact (abs_sub_le ..).trans (((add_le_add (hgate.trans hx.2)
    (affine_relu_error ht hle x.value x.slope))).trans_eq (by simp only [relu, mul_add]))

example (t : ℝ) (ht : 0 ≤ t) :
    (relu t (affine (-1) 2)).Contains t (max 0 (-1 + t * 2)) :=
  contains_relu ht le_rfl (contains_affine ..)

end RateExpansion

end Transformer.Rotate90.CapriMicro.CapriNorm
