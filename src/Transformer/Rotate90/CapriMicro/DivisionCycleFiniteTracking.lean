module

public import Transformer.Rotate90.CapriMicro.DivisionCycleTracking
public import Transformer.Grokking.AdamW.PeriodicFiniteTracking

/-!
# Finite tracking estimates for the native division buffers

Source: `review/flat_spectrum.md`, *A finite entry test for the native attraction region*.
With the actual scheduled batch, the retained first and second moments
track periodic moments at the moving weights. Finite bounds include the
error from comparing to the weights at the beginning of a cycle.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Grokking.AdamW

/-- The initialized native direction bound also applies when the
continuation starts with retained buffers. -/
theorem divisionNativeDirection_abs_le {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    (t : ℕ) (i : Coordinate 8 16 4) : |divisionNativeDirection (s t) t i| ≤ 17 / 10 := by
  obtain ⟨full, hfull, hlink⟩ := divisionContinuation_as_scheduled hpath
  obtain ⟨hinit, g, hg⟩ := scheduledRun_scalarHistory hfull i
  have he := congrArg ScalarState.moment (hg (2000 + t))
  rw [Nat.add_assoc, ← hlink (t + 1), ← hlink t] at he
  have ha := congrArg ScalarState.moment (divisionContinuation_optimizer hpath t i)
  simp only [scalarNativeStep] at he ha
  have hgrad : g (2000 + t) = divisionContinuationGradient (s t) t i := by
    linarith only [he, ha]
  have hh := scalar_scheduled_original_direction_ceiling (1 / 100000000) (1 / 100)
    (divisionAdamWExtendedRate rate) (fun k => (full k).optimizer i) g hg
    (by simp [hinit, seededScalarState]) (by simp [hinit, seededScalarState])
    (by simp [hinit, seededScalarState]) (by norm_num) (2000 + t)
  rw [← hlink t, hgrad, show (49 / 50 : ℝ) = 98 / 100 by norm_num] at hh
  exact hh.le

/-- The scalar minibatch gradient of a frozen cycle. -/
noncomputable def divisionCycleGradient (w : Weights 8 16 4) (batch : ℕ → List (Fin 9312))
    (i : Coordinate 8 16 4) (t : ℕ) : ℝ :=
  divisionBatchGradient CapriMini.epsilon w (batch t) i

/-- Bounds on both retained buffers against the periodic reference at the
current weights, just before phase `t` inserts its gradient. -/
def DivisionCycleBuffersClose (s : DivisionAdamWState) (p : ℕ) (batch : ℕ → List (Fin 9312))
    (t : ℕ) (em ev : ℝ) : Prop :=
  ∀ i, let g := divisionCycleGradient s.weights batch i
    |(s.optimizer i).moment - periodicMoment (9 / 10) p g t| ≤ em ∧
    |(s.optimizer i).variance - periodicMoment (98 / 100) p (fun k => g k ^ 2) t| ≤ ev

theorem DivisionCycleBuffersClose.mono {s : DivisionAdamWState} {p t : ℕ}
    {batch : ℕ → List (Fin 9312)} {em ev fm fv : ℝ}
    (h : DivisionCycleBuffersClose s p batch t em ev) (hm : em ≤ fm) (hv : ev ≤ fv) :
    DivisionCycleBuffersClose s p batch t fm fv :=
  fun i => ⟨(h i).1.trans hm, (h i).2.trans hv⟩

/-- A native step damps each raw tracking error and adds the change in
the corresponding periodic input at the next weight vector. -/
theorem divisionCycleBuffersClose_step {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} {t : ℕ}
    (hbatch : (divisionContinuationSample (s t) t).2 = batch t)
    {em ev dm dv : ℝ} (hclose : DivisionCycleBuffersClose (s t) p batch t em ev)
    (hinput : ∀ i k, |divisionCycleGradient (s t).weights batch i k -
      divisionCycleGradient (s (t + 1)).weights batch i k| ≤ dm)
    (hsq : ∀ i k, |divisionCycleGradient (s t).weights batch i k ^ 2 -
      divisionCycleGradient (s (t + 1)).weights batch i k ^ 2| ≤ dv) :
    DivisionCycleBuffersClose (s (t + 1)) p batch (t + 1)
      ((9 / 10 : ℝ) * em + dm) ((98 / 100 : ℝ) * ev + dv) := by
  intro i
  let u := (s t).optimizer i
  let g := divisionCycleGradient (s t).weights batch i
  let next := divisionCycleGradient (s (t + 1)).weights batch i
  have h := divisionContinuation_optimizer hpath t i
  have hg : divisionContinuationGradient (s t) t i = g t := by
    simp only [divisionContinuationGradient, hbatch, g, divisionCycleGradient]
  rw [hg] at h
  have hM := abs_periodicMoment_insert_sub_of_input_change hp
    (by norm_num : (0 : ℝ) ≤ 9 / 10) (by norm_num) g next (hinput i) t u.moment
  have hV := abs_periodicMoment_insert_sub_of_input_change hp
    (by norm_num : (0 : ℝ) ≤ 98 / 100) (by norm_num) (fun k => g k ^ 2)
    (fun k => next k ^ 2) (hsq i) t u.variance
  obtain ⟨h0, h1⟩ := hclose i
  change |((s (t + 1)).optimizer i).moment - periodicMoment (9 / 10) p next (t + 1)| ≤
      (9 / 10 : ℝ) * em + dm ∧
    |((s (t + 1)).optimizer i).variance - periodicMoment (98 / 100) p
      (fun k => next k ^ 2) (t + 1)| ≤ (98 / 100 : ℝ) * ev + dv
  rw [h]
  exact ⟨hM.trans (by linarith only [h0]), hV.trans (by linarith only [h1])⟩

/-- Buffer mismatch bounds persist if the gradient-stream changes fit
within the damping of the two buffers. -/
theorem divisionCycleBuffersClose_succ {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} {t : ℕ}
    (hbatch : (divisionContinuationSample (s t) t).2 = batch t)
    {em ev dm dv : ℝ} (hclose : DivisionCycleBuffersClose (s t) p batch t em ev)
    (hm : dm ≤ em / 10) (hv : dv ≤ ev / 50)
    (hinput : ∀ i k, |divisionCycleGradient (s t).weights batch i k -
      divisionCycleGradient (s (t + 1)).weights batch i k| ≤ dm)
    (hsq : ∀ i k, |divisionCycleGradient (s t).weights batch i k ^ 2 -
      divisionCycleGradient (s (t + 1)).weights batch i k ^ 2| ≤ dv) :
    DivisionCycleBuffersClose (s (t + 1)) p batch (t + 1) em ev :=
  (divisionCycleBuffersClose_step hpath hp hbatch hclose hinput hsq).mono
    (by linarith only [hm]) (by linarith only [hv])

/-- Direction error from two raw tracking errors and a bound on the
remaining bias powers of the native clock. -/
noncomputable def divisionCycleDirectionError (B cap em ev : ℝ) : ℝ :=
  let eps : ℝ := 1 / 100000000
  ((em + cap * B) / (1 - cap) +
    (17 / 10) * Real.sqrt ((ev + cap * B ^ 2) / (1 - cap))) / eps

/-- A single native direction can be compared to the same periodic phase
frozen at a nearby reference weight vector. Both bias corrections use
the retained clock. -/
theorem divisionCycle_direction_error_le {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} {t : ℕ}
    (hbatch : (divisionContinuationSample (s t) t).2 = batch t)
    {em ev B cap dm dv : ℝ} (hclose : DivisionCycleBuffersClose (s t) p batch t em ev)
    (hcap : (98 / 100 : ℝ) ^ (2001 + t) ≤ cap) (hcap' : cap < 1)
    (ref : Weights 8 16 4) (i : Coordinate 8 16 4)
    (hB : ∀ k, |divisionCycleGradient ref batch i k| ≤ B)
    (hinput : ∀ k, |divisionCycleGradient (s t).weights batch i k -
      divisionCycleGradient ref batch i k| ≤ dm)
    (hsq : ∀ k, |divisionCycleGradient (s t).weights batch i k ^ 2 -
      divisionCycleGradient ref batch i k ^ 2| ≤ dv) :
    |divisionNativeDirection (s t) t i - divisionFrozenCycleDirection ref p batch i t| ≤
      divisionCycleDirectionError B cap (em + dm) (ev + dv) := by
  let u := (s t).optimizer i
  let g := divisionCycleGradient (s t).weights batch i
  let f := divisionCycleGradient ref batch i
  let mr := periodicMoment (9 / 10) p f (t + 1)
  let vr := periodicMoment (98 / 100) p (fun k => f k ^ 2) (t + 1)
  let ma := (9 / 10 : ℝ) * u.moment + (1 - 9 / 10) * g t
  let va := (98 / 100 : ℝ) * u.variance + (1 - 98 / 100) * g t ^ 2
  let bm := (9 / 10 : ℝ) ^ (u.clock + 1)
  let bv := (98 / 100 : ℝ) ^ (u.clock + 1)
  have hm := abs_periodicMoment_insert_sub_of_input_change hp
    (by norm_num : (0 : ℝ) ≤ 9 / 10) (by norm_num) g f hinput t u.moment
  have hv := abs_periodicMoment_insert_sub_of_input_change hp
    (by norm_num : (0 : ℝ) ≤ 98 / 100) (by norm_num) (fun k => g k ^ 2)
    (fun k => f k ^ 2) hsq t u.variance
  obtain ⟨h0, h1⟩ := hclose i
  have hm' : |ma - mr| ≤ em + dm :=
    hm.trans (add_le_add
      ((mul_le_of_le_one_left (abs_nonneg _) (by norm_num : (9 / 10 : ℝ) ≤ 1)).trans h0) le_rfl)
  have hv' : |va - vr| ≤ ev + dv :=
    hv.trans (add_le_add
      ((mul_le_of_le_one_left (abs_nonneg _) (by norm_num : (98 / 100 : ℝ) ≤ 1)).trans h1) le_rfl)
  have hclock : u.clock + 1 = 2001 + t := by
    dsimp only [u]
    rw [divisionContinuation_clock_eq hpath]
    omega
  have hbv : bv ≤ cap := by simpa only [bv, hclock] using hcap
  have hbm : bm ≤ cap := (pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 9 / 10)
    (by norm_num : (9 / 10 : ℝ) ≤ 98 / 100) _).trans hbv
  have hmB : |mr| ≤ B := abs_periodicMoment_le f hp (by norm_num) (by norm_num) hB _
  have hvB : |vr| ≤ B ^ 2 := by
    apply abs_periodicMoment_le _ hp (by norm_num) (by norm_num) _ _
    intro k
    rw [abs_of_nonneg (sq_nonneg _), ← sq_abs (f k)]
    exact pow_le_pow_left₀ (abs_nonneg _) (hB k) 2
  have hmC := abs_bias_corrected_sub_le (pow_nonneg (by norm_num : (0 : ℝ) ≤ 9 / 10) _)
    hbm hcap' hm' hmB
  have hvC := abs_bias_corrected_sub_le (pow_nonneg (by norm_num : (0 : ℝ) ≤ 98 / 100) _)
    hbv hcap' hv' hvB
  have hvpos : 0 ≤ va / (1 - bv) :=
    div_nonneg (add_nonneg
      (mul_nonneg (by norm_num) (divisionContinuation_variance_nonneg hpath i t))
      (mul_nonneg (by norm_num) (sq_nonneg _))) (sub_nonneg.mpr (hbv.trans hcap'.le))
  have hrpos : 0 ≤ vr := periodicMoment_sq_nonneg f hp (by norm_num) (by norm_num) _
  have hg : divisionContinuationGradient (s t) t i = g t := by
    simp only [divisionContinuationGradient, hbatch, g, divisionCycleGradient]
  have hdir := divisionNativeDirection_abs_le hpath t i
  simp only [divisionNativeDirection, hg] at hdir ⊢
  change |(ma / (1 - bm)) / (Real.sqrt (va / (1 - bv)) + 1 / 100000000)| ≤ 17 / 10 at hdir
  change |(ma / (1 - bm)) / (Real.sqrt (va / (1 - bv)) + 1 / 100000000) -
    mr / (Real.sqrt vr + 1 / 100000000)| ≤ _
  apply (abs_normalized_direction_sub_le_of_direction_bound (by norm_num) hvpos hrpos hdir).trans
  exact div_le_div_of_nonneg_right
    (add_le_add hmC (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hvC) (by norm_num))) (by norm_num)

end Transformer.Rotate90.CapriMicro
