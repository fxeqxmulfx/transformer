module

public import Transformer.TwoBases.SelfFound.DynamicsEmpty
public import Transformer.TwoBases.SelfFound.DynamicsMeanSize

/-!
# The minima of the loss of one unit

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of one unit; the loss is `modeLoss` of `DynamicsModes`.

* `SettledOn.modeLoss_eq`: the loss of a settled unit is `amount · (gain - 2 · amount) / 2`.
* `SettledOn.isMinOn`: without decay a settled unit is a global minimum.
* `SettledOn.isLocalMin`: with decay it is a local minimum. The minima of one place form a torus,
  since the phases of the three functions are free as long as their product stays positive.
* `isLocalMin_zero`, `not_isLocalMin_zero`: the empty unit is a local minimum exactly with decay.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset InnerProductSpace Filter
open scoped Topology
open Transformer.Landscape.SaddleAvoidance

variable {mode : Type*} [Fintype mode] {gain decay : ℝ} {weights : RoleWeights mode}

section Settled

variable {place : mode} {amount : ℝ}

/-- The squared size of each function of a settled unit. -/
lemma SettledOn.roleSquare_eq (settled : SettledOn gain decay weights place amount) (role : Fin 3) :
    roleSquare weights role = ‖weights (role, place)‖ ^ 2 :=
  Finset.sum_eq_single place (fun other _ hother => by simp [settled.elsewhere role other hother])
    (by simp)

/-- The product of the three squared sizes of a settled unit. -/
lemma SettledOn.square_product (settled : SettledOn gain decay weights place amount) :
    roleSquare weights 0 * roleSquare weights 1 * roleSquare weights 2 = amount ^ 2 := by
  rw [settled.roleSquare_eq, settled.roleSquare_eq, settled.roleSquare_eq, ← norm_sq_modeProduct,
    settled.product, Complex.norm_real, Real.norm_eq_abs, sq_abs]

/-- The loss of a settled unit. -/
theorem SettledOn.modeLoss_eq (settled : SettledOn gain decay weights place amount) :
    modeLoss gain decay weights = amount * (gain - 2 * amount) / 2 := by
  have hsum : ∑ other, weights (0, other) * weights (1, other) * weights (2, other) = amount := by
    rw [← settled.product]
    exact Finset.sum_eq_single place
      (fun other _ hother => by simp [settled.elsewhere _ other hother]) (by simp)
  rw [modeLoss, hsum, settled.square_product, Complex.ofReal_re, settled.roleSquare_eq,
    settled.roleSquare_eq, settled.roleSquare_eq]
  linear_combination (settled.balance 0 + settled.balance 1 + settled.balance 2) / 2

omit [Fintype mode] in
/-- The amount of a settled unit is positive. -/
lemma SettledOn.amount_pos (gain_pos : 0 < gain)
    (settled : SettledOn gain decay weights place amount) : 0 < amount := by
  linarith [settled.large]

example : modeLoss 1 0 (WithLp.toLp 2 fun place => if place.2 = 0 then 1 else 0 :
    RoleWeights (Fin 2)) = -1 / 2 := by
  rw [settledOn_first.modeLoss_eq]
  norm_num

/-- **Without decay a settled unit is a global minimum.** -/
theorem SettledOn.isMinOn (gain_pos : 0 < gain) (settled : SettledOn gain 0 weights place amount) :
    IsMinOn (modeLoss gain 0) Set.univ weights := by
  have hamount : amount = gain := by
    have h := settled.balance 0
    rw [zero_mul, add_zero, sq] at h
    exact mul_right_cancel₀ (settled.amount_pos gain_pos).ne' h
  refine isMinOn_univ_iff.2 fun other => ?_
  rw [settled.modeLoss_eq, hamount]
  refine le_trans ?_ (meanSize_le_modeLoss gain_pos.le le_rfl other)
  nlinarith [sq_nonneg (meanSize other ^ 3 - gain)]

example := settledOn_first.isMinOn one_pos

/-- **A settled unit is a local minimum**, with or without decay. Near the size `s` of the settled
unit, the bound of `meanSize_le_modeLoss` exceeds the loss at `s` by `(t - s)²` times a function
that is positive at `t = s` when `4 s³ > gain`. -/
theorem SettledOn.isLocalMin (gain_pos : 0 < gain) (decay_nonneg : 0 ≤ decay)
    (settled : SettledOn gain decay weights place amount) :
    IsLocalMin (modeLoss gain decay) weights := by
  rcases decay_nonneg.eq_or_lt with h | decay_pos
  · subst h
    exact (settled.isMinOn gain_pos).isLocalMin univ_mem
  have hamount := settled.amount_pos gain_pos
  set size := meanSize weights with hsize
  have hsize0 : 0 ≤ size := meanSize_nonneg weights
  have hsix : size ^ 6 = amount ^ 2 := (meanSize_pow weights).trans settled.square_product
  have hthree : size ^ 3 = amount :=
    (pow_left_inj₀ (by positivity) hamount.le two_ne_zero).1 (by rw [← hsix]; ring)
  have hsizepos : 0 < size := by
    refine lt_of_le_of_ne hsize0 fun h => ?_
    rw [← h] at hthree
    norm_num at hthree
    exact hamount.ne hthree
  have hequal : ∀ role, roleSquare weights role = (gain * amount - amount ^ 2) / decay :=
    fun role => by
      rw [settled.roleSquare_eq, eq_div_iff decay_pos.ne']
      linarith [settled.balance role]
  have hsquare : roleSquare weights 0 = size ^ 2 := by
    refine (pow_left_inj₀ (roleSquare_nonneg _ _) (by positivity) three_ne_zero).1 ?_
    calc roleSquare weights 0 ^ 3 =
        roleSquare weights 0 * roleSquare weights 1 * roleSquare weights 2 := by
          rw [hequal 0, hequal 1, hequal 2]
          ring
      _ = (size ^ 2) ^ 3 := by rw [settled.square_product, ← hsix]; ring
  have hdecay : decay = gain * size - size ^ 4 := by
    have h := settled.balance 0
    rw [← settled.roleSquare_eq, hsquare, ← hthree] at h
    refine mul_right_cancel₀ (pow_ne_zero 2 hsizepos.ne') ?_
    linear_combination h
  have hlarge := settled.large
  rw [← hthree] at hlarge
  have hcurve : Tendsto (fun other : RoleWeights mode =>
      1 / 2 * (meanSize other + size) ^ 2 * (meanSize other ^ 2 + 2 * size ^ 2) -
        gain * (meanSize other + size / 2)) (𝓝 weights)
      (𝓝 (1 / 2 * (size + size) ^ 2 * (size ^ 2 + 2 * size ^ 2) - gain * (size + size / 2))) := by
    have h : Tendsto (meanSize (mode := mode)) (𝓝 weights) (𝓝 size) :=
      continuous_meanSize.tendsto weights
    exact (((h.add_const size).pow 2).const_mul _ |>.mul ((h.pow 2).add_const _)).sub
      ((h.add_const _).const_mul _)
  have hpositive : 0 <
      1 / 2 * (size + size) ^ 2 * (size ^ 2 + 2 * size ^ 2) - gain * (size + size / 2) := by
    nlinarith [mul_pos hsizepos (sub_pos.2 hlarge)]
  filter_upwards [hcurve.eventually (lt_mem_nhds hpositive)] with other hother
  rw [settled.modeLoss_eq, ← hthree]
  refine le_trans ?_ (meanSize_le_modeLoss gain_pos.le decay_nonneg other)
  rw [hdecay]
  nlinarith [mul_nonneg (sq_nonneg (meanSize other - size)) hother.le]

example := settledOn_first.isLocalMin one_pos le_rfl

end Settled

/-- With decay the empty unit is a local minimum. -/
theorem isLocalMin_zero (gain_pos : 0 < gain) (decay_pos : 0 < decay) :
    IsLocalMin (modeLoss gain decay) (0 : RoleWeights mode) := by
  have hzero : meanSize (0 : RoleWeights mode) = 0 := by simp [meanSize, roleSquare]
  have h : Tendsto (meanSize (mode := mode)) (𝓝 0) (𝓝 0) := by
    simpa [hzero] using (continuous_meanSize (mode := mode)).tendsto 0
  filter_upwards [h.eventually (gt_mem_nhds (show 0 < decay / gain by positivity))]
    with other hother
  rw [modeLoss_zero]
  refine le_trans ?_ (meanSize_le_modeLoss gain_pos.le decay_pos.le other)
  rw [lt_div_iff₀ gain_pos] at hother
  nlinarith [mul_nonneg (sq_nonneg (meanSize other)) (sub_pos.2 hother).le,
    pow_nonneg (meanSize_nonneg other) 6, mul_nonneg (sq_nonneg (meanSize other)) decay_pos.le]

example := isLocalMin_zero (mode := Fin 2) one_pos one_pos

/-- Without decay the empty unit is no local minimum: every place can start to grow. -/
theorem not_isLocalMin_zero [Nonempty mode] (gain_pos : 0 < gain) :
    ¬ IsLocalMin (modeLoss gain 0) (0 : RoleWeights mode) := by
  classical
  intro h
  obtain ⟨chosen⟩ := ‹Nonempty mode›
  set ray : ℝ → RoleWeights mode := fun time =>
    WithLp.toLp 2 fun place => if place.2 = chosen then (time : ℂ) else 0 with hray
  have hvalue : ∀ time, modeLoss gain 0 (ray time) = 1 / 2 * time ^ 6 - gain * time ^ 3 := by
    intro time
    have hsquare : ∀ role, roleSquare (ray time) role = time ^ 2 := fun role => by
      unfold roleSquare
      rw [Finset.sum_eq_single chosen (fun other _ hother => by simp [hray, hother]) (by simp)]
      simp [hray]
    have hsum : (∑ other, ray time (0, other) * ray time (1, other) * ray time (2, other)).re =
        time ^ 3 := by
      rw [Finset.sum_eq_single chosen (fun other _ hother => by simp [hray, hother]) (by simp)]
      simp only [hray, ite_true]
      norm_cast
      ring
    rw [modeLoss, hsquare, hsquare, hsquare, hsum]
    ring
  have hcontinuous : Tendsto ray (𝓝[>] 0) (𝓝 0) := by
    have h0 : ray 0 = 0 := by
      ext place
      simp [hray]
    rw [← h0]
    refine (Continuous.tendsto ?_ 0).mono_left nhdsWithin_le_nhds
    refine (PiLp.continuous_toLp 2 _).comp (continuous_pi fun place => ?_)
    by_cases hplace : place.2 = chosen <;> simp only [hplace, ite_true, ite_false] <;> fun_prop
  have hsmall : ∀ᶠ time : ℝ in 𝓝[>] 0, time < min 1 gain :=
    nhdsWithin_le_nhds (gt_mem_nhds (by positivity))
  obtain ⟨time, ⟨hle, hlt⟩, hpos⟩ := ((hcontinuous.eventually h).and hsmall |>.and
    self_mem_nhdsWithin).exists
  have hpos' : 0 < time := hpos
  rw [modeLoss_zero, hvalue] at hle
  have h1 := hlt.trans_le (min_le_left _ _)
  have h2 := hlt.trans_le (min_le_right _ _)
  have h3 : time ^ 3 < gain := by
    nlinarith [mul_pos hpos' hpos', mul_pos (mul_pos hpos' hpos') hpos']
  nlinarith [mul_pos (pow_pos hpos' 3) (sub_pos.2 h3)]

example := not_isLocalMin_zero (mode := Fin 2) one_pos

end Transformer.TwoBases.SelfFound
