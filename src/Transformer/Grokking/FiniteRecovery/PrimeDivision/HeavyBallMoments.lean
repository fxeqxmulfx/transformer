module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.BatchMoments
import Mathlib.Topology.Algebra.InfiniteSum.Real

/-!
# Second moments of a stochastic heavy-ball coordinate

For the update (a x - β y, x), the independent coefficient a has
mean c and variance v. The covariance determinant and a quadratic
energy give a sharp mean-square criterion without a spectral estimate.
-/

@[expose] public section

open Filter Finset
open scoped Topology

namespace Transformer.Grokking.FiniteRecovery

/-- Second moments of the current error and its predecessor. -/
structure HeavyBallMoments where
  current : ℝ
  cross : ℝ
  previous : ℝ

/-- The two-by-two matrix of moments is positive semidefinite. -/
def HeavyBallMoments.Valid (M : HeavyBallMoments) : Prop :=
  0 ≤ M.current ∧ 0 ≤ M.previous ∧ M.cross ^ 2 ≤ M.current * M.previous

/-- The exact second-moment update of the independent scalar heavy-ball recurrence. -/
noncomputable def heavyBallMomentStep (β c v : ℝ) (M : HeavyBallMoments) : HeavyBallMoments :=
  ⟨(c ^ 2 + v) * M.current - 2 * β * c * M.cross + β ^ 2 * M.previous,
    c * M.current - β * M.cross, M.current⟩

/-- Starting from deterministic errors initializes the corresponding second moments. -/
noncomputable def heavyBallMomentRun (β c v x y : ℝ) : ℕ → HeavyBallMoments
  | 0 => ⟨x ^ 2, x * y, y ^ 2⟩
  | n + 1 => heavyBallMomentStep β c v (heavyBallMomentRun β c v x y n)

theorem heavyBallMomentStep_valid {β c v : ℝ} {M : HeavyBallMoments}
    (hv : 0 ≤ v) (h : M.Valid) : (heavyBallMomentStep β c v M).Valid := by
  obtain ⟨hs, hu, hr⟩ := h
  let P := heavyBallMomentStep β c v M
  have hdet : P.current * M.current - P.cross ^ 2 =
      v * M.current ^ 2 + β ^ 2 * (M.current * M.previous - M.cross ^ 2) := by
    dsimp [P, heavyBallMomentStep]
    ring
  have hCS : P.cross ^ 2 ≤ P.current * M.current := by
    apply sub_nonneg.mp
    rw [hdet]
    exact add_nonneg (mul_nonneg hv (sq_nonneg _))
      (mul_nonneg (sq_nonneg _) (sub_nonneg.mpr hr))
  change 0 ≤ P.current ∧ 0 ≤ M.current ∧ P.cross ^ 2 ≤ P.current * M.current
  refine ⟨?_, hs, hCS⟩
  rcases eq_or_lt_of_le hs with hzero | hpos
  · have hr₀ : M.cross = 0 := by
      apply sq_eq_zero_iff.mp
      rw [← hzero, zero_mul] at hr
      exact le_antisymm hr (sq_nonneg _)
    dsimp [P, heavyBallMomentStep]
    rw [← hzero, hr₀]
    simpa only [mul_zero, sub_zero, zero_add] using mul_nonneg (sq_nonneg β) hu
  · by_contra! hneg
    exact (not_lt_of_ge ((sq_nonneg _).trans hCS)) (mul_neg_of_neg_of_pos hneg hpos)

theorem heavyBallMomentRun_valid (β c x y : ℝ) {v : ℝ} (hv : 0 ≤ v) (n : ℕ) :
    (heavyBallMomentRun β c v x y n).Valid := by
  induction n with
  | zero =>
    refine ⟨sq_nonneg _, sq_nonneg _, ?_⟩
    dsimp [heavyBallMomentRun]
    rw [mul_pow]
  | succ n ih => exact heavyBallMomentStep_valid hv ih

/-- The maximal coefficient variance for decay of the quadratic energy. -/
noncomputable def heavyBallVarianceMargin (β c : ℝ) : ℝ :=
  1 - β ^ 2 - (1 - β) * c ^ 2 / (1 + β)

private noncomputable def momentEnergy (β c : ℝ) (M : HeavyBallMoments) : ℝ :=
  M.current - 2 * (β * c / (1 + β)) * M.cross + β ^ 2 * M.previous

private theorem momentEnergy_step {β c v : ℝ} (hβ : 0 ≤ β) (M : HeavyBallMoments) :
    momentEnergy β c (heavyBallMomentStep β c v M) =
      momentEnergy β c M - (heavyBallVarianceMargin β c - v) * M.current := by
  dsimp [momentEnergy, heavyBallMomentStep, heavyBallVarianceMargin]
  have he : 1 + β ≠ 0 := (show 0 < 1 + β by linarith).ne'
  field_simp
  ring

private theorem momentEnergy_nonneg {β c : ℝ} (hβ : 0 ≤ β) (hc : |c| < 1 + β)
    {M : HeavyBallMoments} (h : M.Valid) : 0 ≤ momentEnergy β c M := by
  obtain ⟨hs, hu, hr⟩ := h
  let g := β * c / (1 + β)
  have hg : |g| ≤ β := by
    dsimp [g]
    rw [abs_div, abs_mul, abs_of_nonneg hβ, abs_of_pos (show 0 < 1 + β by linarith)]
    exact (div_le_iff₀ (show 0 < 1 + β by linarith)).mpr
      (mul_le_mul_of_nonneg_left hc.le hβ)
  have hg₂ : g ^ 2 ≤ β ^ 2 := by
    rw [← sq_abs g]
    exact (sq_le_sq₀ (abs_nonneg _) hβ).mpr hg
  rcases eq_or_lt_of_le hu with hu₀ | hu₀
  · have hr₀ : M.cross = 0 := by
      apply sq_eq_zero_iff.mp
      rw [← hu₀, mul_zero] at hr
      exact le_antisymm hr (sq_nonneg _)
    change 0 ≤ M.current - 2 * g * M.cross + β ^ 2 * M.previous
    rw [← hu₀, hr₀]
    simpa using hs
  · change 0 ≤ M.current - 2 * g * M.cross + β ^ 2 * M.previous
    have he : (M.current - 2 * g * M.cross + β ^ 2 * M.previous) * M.previous =
        (M.cross - g * M.previous) ^ 2 + (M.current * M.previous - M.cross ^ 2) +
          (β ^ 2 - g ^ 2) * M.previous ^ 2 := by ring
    by_contra! hneg
    have hpos := add_nonneg (add_nonneg (sq_nonneg (M.cross - g * M.previous)) (sub_nonneg.mpr hr))
      (mul_nonneg (sub_nonneg.mpr hg₂) (sq_nonneg M.previous))
    rw [← he] at hpos
    exact (not_lt_of_ge hpos) (mul_neg_of_neg_of_pos hneg hu₀)

private theorem momentEnergy_le {β c : ℝ} {M : HeavyBallMoments} (h : M.Valid) :
    momentEnergy β c M ≤ (1 + |β * c / (1 + β)| + β ^ 2) * (M.current + M.previous) := by
  obtain ⟨hs, hu, hr⟩ := h
  let g := β * c / (1 + β)
  have hsum : 0 ≤ (M.current + M.previous) / 2 := by positivity
  have hsq : |M.cross| ^ 2 ≤ ((M.current + M.previous) / 2) ^ 2 := by
    rw [sq_abs]
    nlinarith only [sq_nonneg (M.current - M.previous), hr]
  have habs := (sq_le_sq₀ (abs_nonneg _) hsum).mp hsq
  have hCross : -2 * g * M.cross ≤ |g| * (M.current + M.previous) := by
    calc
      _ ≤ 2 * |g * M.cross| := by linarith only [neg_abs_le (g * M.cross)]
      _ = 2 * |g| * |M.cross| := by rw [abs_mul]; ring
      _ ≤ 2 * |g| * ((M.current + M.previous) / 2) :=
        mul_le_mul_of_nonneg_left habs (by positivity)
      _ = _ := by ring
  change M.current - 2 * g * M.cross + β ^ 2 * M.previous ≤ _
  nlinarith only [hCross, hu, mul_nonneg (sq_nonneg β) hs]

/-- All deterministic initial errors converge in mean square exactly below
the variance margin, provided the mean coefficient lies inside the deterministic stability range. -/
theorem heavyBallMomentRun_tendsto_zero_iff {β c v : ℝ} (hβ : 0 ≤ β) (hv : 0 ≤ v)
    (hc : |c| < 1 + β) :
    (∀ x y, Tendsto (fun n => (heavyBallMomentRun β c v x y n).current) atTop (𝓝 0)) ↔
      v < heavyBallVarianceMargin β c := by
  let D := heavyBallVarianceMargin β c - v
  constructor
  · intro h
    by_contra! hD
    let S := heavyBallMomentRun β c v 1 0
    let P (n : ℕ) := momentEnergy β c (S n)
    have hS (n : ℕ) : (S n).Valid := heavyBallMomentRun_valid β c 1 0 hv n
    have hP (n : ℕ) : 1 ≤ P n := by
      induction n with
      | zero => simp [P, S, heavyBallMomentRun, momentEnergy]
      | succ n ih =>
        change 1 ≤ momentEnergy β c (heavyBallMomentStep β c v (S n))
        rw [momentEnergy_step hβ]
        have hh := mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hD) (hS n).1
        linarith only [hh, ih]
    have hs : Tendsto (fun n => (S n).current) atTop (𝓝 0) := h 1 0
    have hn : Tendsto (fun n => (S (n + 1)).current) atTop (𝓝 0) := by
      simpa only [Function.comp_def] using hs.comp (tendsto_add_atTop_nat 1)
    have hlim := (hn.add hs).const_mul (1 + |β * c / (1 + β)| + β ^ 2)
    simp only [add_zero, mul_zero] at hlim
    have hb (n : ℕ) :
        1 ≤ (1 + |β * c / (1 + β)| + β ^ 2) * ((S (n + 1)).current + (S n).current) :=
      (hP (n + 1)).trans (momentEnergy_le (hS (n + 1)))
    have := ge_of_tendsto hlim (Eventually.of_forall hb)
    norm_num at this
  · intro hD x y
    let S := heavyBallMomentRun β c v x y
    let P (n : ℕ) := momentEnergy β c (S n)
    have hPos : 0 < D := sub_pos.mpr hD
    have hS (n : ℕ) : (S n).Valid := heavyBallMomentRun_valid β c x y hv n
    have hP (n : ℕ) : 0 ≤ P n := momentEnergy_nonneg hβ hc (hS n)
    have hsum (n : ℕ) : D * (∑ i ∈ range n, (S i).current) = P 0 - P n := by
      induction n with
      | zero => simp
      | succ n ih =>
        rw [sum_range_succ, mul_add, ih]
        have he : P (n + 1) = P n - D * (S n).current := momentEnergy_step hβ (S n)
        rw [he]
        ring
    apply (summable_of_sum_range_le (c := P 0 / D) (fun n => (hS n).1) fun n => ?_).tendsto_atTop_zero
    apply (le_div_iff₀ hPos).mpr
    rw [mul_comm, hsum]
    exact sub_le_self _ (hP n)

example := heavyBallMomentRun_tendsto_zero_iff (β := 1 / 2) (c := 1 / 2) (v := 1 / 3)
  (by norm_num) (by norm_num) (by norm_num)

end Transformer.Grokking.FiniteRecovery
