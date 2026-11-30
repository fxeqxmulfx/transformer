import CapriNanoGrid.Discovery

/-!
# Coherent root and driving term

Retain the squared change of the aligned mean when bounding the seed-421
discovery time. A signed lower bound on the radial projection and a lower
bound on the energy outside the scaled old profile give an affine
comparison that can create signal when the old mean vanishes.
-/

namespace Transformer.Grokking.FiniteRecovery.CapriNano

open Transformer.Rotate90.CapriMini
open scoped BigOperators

noncomputable section

variable {X C : Type*} [Fintype X] [Fintype C]

/-- Inner product of the mean profiles before and after the step. -/
def coherentOverlap (z z' : X → C → ℝ) : ℝ :=
  ∑ c, quotientMean z c * quotientMean z' c

/-- Energy in the new mean after subtracting a multiple of the old mean. -/
def coherentOffsetEnergy (z z' : X → C → ℝ) (factor : ℝ) : ℝ :=
  ∑ c, (quotientMean z' c - factor * quotientMean z c) ^ 2

/-- Separate a radial gain and a nonnegative energy term from the full
change in the mean. The offset is orthogonal when the radial lower
bound is tight. -/
theorem coherentEnergy_ge_radial_add (z z' : X → C → ℝ) {f drive : ℝ}
    (hf : 0 ≤ f) (hr : f * coherentEnergy z ≤ coherentOverlap z z')
    (hd : drive ≤ coherentOffsetEnergy z z' f) :
    f ^ 2 * coherentEnergy z + drive ≤ coherentEnergy z' := by
  have heq : coherentOffsetEnergy z z' f =
      coherentEnergy z' - 2 * f * coherentOverlap z z' + f ^ 2 * coherentEnergy z := by
    have hpoint (c : C) : (quotientMean z' c - f * quotientMean z c) ^ 2 =
        quotientMean z' c ^ 2 - 2 * f * (quotientMean z c * quotientMean z' c) +
          f ^ 2 * quotientMean z c ^ 2 := by ring
    simp only [coherentOffsetEnergy, coherentEnergy, coherentOverlap, hpoint,
      Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.mul_sum]
  rw [heq] at hd
  nlinarith only [hd, mul_le_mul_of_nonneg_left hr hf]

example :
    (1 : ℝ) ^ 2 * coherentEnergy (fun _ _ : Fin 1 => (1 : ℝ)) + 1 ≤
      coherentEnergy (fun _ _ : Fin 1 => (2 : ℝ)) := by
  apply coherentEnergy_ge_radial_add
  all_goals norm_num [coherentEnergy, coherentOverlap, coherentOffsetEnergy, quotientMean]

omit [Fintype C] in
/-- Average independently bounded row errors to bound the mean forecast. -/
theorem quotientMean_error_le [Nonempty X] (z forecast errors : X → C → ℝ)
    (herror : ∀ x c, |z x c - forecast x c| ≤ errors x c) (c : C) :
    |quotientMean z c - quotientMean forecast c| ≤ quotientMean errors c := by
  have hcard : (0 : ℝ) < Fintype.card X := by exact_mod_cast (Fintype.card_pos (α := X))
  simp only [quotientMean, ← sub_div, ← Finset.sum_sub_distrib, abs_div, abs_of_pos hcard]
  apply div_le_div_of_nonneg_right _ hcard.le
  exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun x _ => herror x c)

example := quotientMean_error_le (fun _ _ : Fin 1 => (2 : ℝ))
  (fun _ _ => 1) (fun _ _ => 1) (by norm_num) 0

/-- A forecast of the new mean lower bounds the radial projection and
the energy left after subtracting the scaled old mean. A coordinate can
contribute to the latter once its error interval excludes the scaled
old coordinate. -/
theorem coherentEnergy_radial_of_forecast (z z' : X → C → ℝ)
    (pred error : C → ℝ) {f : ℝ} (hf : 0 ≤ f)
    (herror : ∀ c, |quotientMean z' c - pred c| ≤ error c)
    (hr : f * coherentEnergy z ≤
      ∑ c, (quotientMean z c * pred c - |quotientMean z c| * error c)) :
    f ^ 2 * coherentEnergy z +
        (∑ c, (max 0 (|pred c - f * quotientMean z c| - error c)) ^ 2) ≤
      coherentEnergy z' := by
  apply coherentEnergy_ge_radial_add z z' hf
  · refine hr.trans (Finset.sum_le_sum fun c _ => ?_)
    have h := mul_le_mul_of_nonneg_left (herror c) (abs_nonneg (quotientMean z c))
    have hneg := neg_abs_le (quotientMean z c * (quotientMean z' c - pred c))
    rw [abs_mul] at hneg
    nlinarith only [h, hneg]
  · apply Finset.sum_le_sum
    intro c _
    have h := abs_sub_abs_le_abs_sub (pred c - f * quotientMean z c)
      (quotientMean z' c - f * quotientMean z c)
    have hdiff : pred c - f * quotientMean z c - (quotientMean z' c - f * quotientMean z c) =
        -(quotientMean z' c - pred c) := by ring
    rw [hdiff, abs_neg] at h
    have hmax : max 0 (|pred c - f * quotientMean z c| - error c) ≤
        |quotientMean z' c - f * quotientMean z c| :=
      max_le (abs_nonneg _) (by linarith only [h, herror c])
    simpa only [sq_abs] using pow_le_pow_left₀ (le_max_left 0 _) hmax 2

example :
    (1 : ℝ) ^ 2 * coherentEnergy (fun _ _ : Fin 1 => (1 : ℝ)) +
        (∑ c : Fin 1, (max 0 (|2 - 1 * quotientMean (fun _ _ : Fin 1 => (1 : ℝ)) c| - 0)) ^ 2) ≤
      coherentEnergy (fun _ _ : Fin 1 => (2 : ℝ)) := by
  apply coherentEnergy_radial_of_forecast
    (fun _ _ => 1) (fun _ _ => 2) (fun _ => 2) (fun _ => 0) (by norm_num)
  · intro c
    norm_num [quotientMean]
  · norm_num [coherentEnergy, quotientMean]

/-- The signed alignment with a fixed unit-norm witness is a lower bound
on the square root of the coherent energy, in absolute value. -/
theorem coherentEnergy_ge_witness (z : X → C → ℝ) (v : C → ℝ)
    (hv : (∑ c, v c ^ 2) ≤ 1) :
    (∑ c, quotientMean z c * v c) ^ 2 ≤ coherentEnergy z := by
  calc
    _ ≤ coherentEnergy z * ∑ c, v c ^ 2 :=
      Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (quotientMean z) v
    _ ≤ coherentEnergy z * 1 := mul_le_mul_of_nonneg_left hv
      (Finset.sum_nonneg fun _ _ => sq_nonneg _)
    _ = _ := mul_one _

example := coherentEnergy_ge_witness (fun _ _ : Fin 1 => (2 : ℝ))
  (fun _ => 1) (by norm_num)

/-- Propagate a lower bound with time-dependent radial factors and source
terms. Each source term is amplified by the subsequent factors. -/
def affineCoherentFloor (start : ℝ) (factor drive : ℕ → ℝ) : ℕ → ℝ
  | 0 => start
  | t + 1 => factor t ^ 2 * affineCoherentFloor start factor drive t + drive t

variable {cfg : RunConfig}

/-- An invariant for the scheduled AdamW updates yields a discovery
deadline using both radial growth and supplied new coherent energy. -/
theorem seeded_discovery_by_affine_growth (profile : RunState cfg → X → C → ℝ)
    (region : ℕ → RunState cfg → Prop) (factor drive upper : ℕ → ℝ) (horizon : ℕ)
    {s₀ : RunState cfg} (hinit : initial cfg = some s₀) (hregion : region 0 s₀)
    (hpositive : ∀ t < horizon, 0 ≤ factor t ∧ 0 ≤ upper t)
    (hstep : ∀ t < horizon, ∀ s, region t s →
      ∃ s', step t s = some s' ∧ region (t + 1) s' ∧
        factor t * coherentEnergy (profile s) ≤ coherentOverlap (profile s) (profile s') ∧
        drive t ≤ coherentOffsetEnergy (profile s) (profile s') (factor t) ∧
        residualEnergy (profile s') ≤ upper t * residualEnergy (profile s))
    (hfloor : 0 < affineCoherentFloor (coherentEnergy (profile s₀)) factor drive horizon)
    (hcross : residualEnergy (profile s₀) * (∏ i ∈ Finset.range horizon, upper i) ≤
      affineCoherentFloor (coherentEnergy (profile s₀)) factor drive horizon) :
    ∃ s, run cfg horizon = some s ∧ Discovered (profile s) := by
  have bounds : ∀ t ≤ horizon, ∃ s, run cfg t = some s ∧ region t s ∧
      affineCoherentFloor (coherentEnergy (profile s₀)) factor drive t ≤ coherentEnergy (profile s) ∧
      residualEnergy (profile s) ≤ residualEnergy (profile s₀) * (∏ i ∈ Finset.range t, upper i) := by
    intro t
    induction t with
    | zero => intro _; exact ⟨s₀, hinit, hregion, le_rfl, by simp⟩
    | succ t ih =>
      intro ht
      have hlt : t < horizon := by omega
      obtain ⟨s, hrun, hreg, hc, hr⟩ := ih (by omega)
      obtain ⟨s', hs, hreg', ho, hd, hr'⟩ := hstep t hlt s hreg
      obtain ⟨hf, hu⟩ := hpositive t hlt
      refine ⟨s', ?_, hreg', ?_, ?_⟩
      · change (run cfg t).bind (step t) = some s'
        rw [hrun, Option.bind_some, hs]
      · change factor t ^ 2 * affineCoherentFloor (coherentEnergy (profile s₀)) factor drive t +
            drive t ≤ coherentEnergy (profile s')
        exact (add_le_add (mul_le_mul_of_nonneg_left hc (sq_nonneg (factor t))) le_rfl).trans
          (coherentEnergy_ge_radial_add (profile s) (profile s') hf ho hd)
      · rw [Finset.prod_range_succ, ← mul_assoc]
        exact hr'.trans (by simpa only [mul_comm] using mul_le_mul_of_nonneg_left hr hu)
  obtain ⟨s, hs, -, hc, hr⟩ := bounds horizon le_rfl
  exact ⟨s, hs, hfloor.trans_le hc, hr.trans (hcross.trans hc)⟩

open Classical in
example {s₀ s₁ : RunState cfg} (hinit : initial cfg = some s₀)
    (hstep : step 0 s₀ = some s₁) (hchange : s₁ ≠ s₀) :
    ∃ s, run cfg 1 = some s ∧
      Discovered (fun _ _ : Fin 1 => if s = s₀ then (0 : ℝ) else 1) := by
  classical
  let score (s : RunState cfg) (_ _ : Fin 1) : ℝ := if s = s₀ then 0 else 1
  let region (t : ℕ) (s : RunState cfg) := s = if t = 0 then s₀ else s₁
  apply seeded_discovery_by_affine_growth score region (fun _ => 0) (fun _ => 1) (fun _ => 1) 1 hinit
  · simp [region]
  · intro t _
    norm_num
  · intro t ht s hs
    have he : t = 0 := by omega
    subst t
    have hstate : s = s₀ := by simpa [region] using hs
    subst s
    refine ⟨s₁, hstep, by simp [region], ?_, ?_, ?_⟩
    all_goals simp [score, hchange, coherentOverlap, coherentOffsetEnergy, residualEnergy, quotientMean]
  · norm_num [affineCoherentFloor]
  · norm_num [affineCoherentFloor, score, residualEnergy, quotientMean]

end

end Transformer.Grokking.FiniteRecovery.CapriNano
