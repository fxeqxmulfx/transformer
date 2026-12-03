module

public import Transformer.Rotate90.CapriMicro.DivisionDecayPhaseWindow
public import Mathlib.Topology.Order.IntermediateValue
public import Transformer.Rotate90.CapriMicro.DivisionRescaledSteering

/-!
# A lower phase-moment ratio for native score descent

Source: `review/flat_spectrum.md`, *Several decay steps before restoring scale*.
A finite window allows the coefficient of the first phase moment to be
as close to one half as needed for any strict descent comparison.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open scoped Topology

/-- One half is the strict upper bound for the first-phase coefficient of
a finite window with a positive decay multiplier below one. -/
theorem divisionDecayPhaseShare_lt_half {a : ℝ} (ha : a ∈ Ioo (0 : ℝ) 1) (n : ℕ) :
    divisionDecayPhaseShare a n < 1 / 2 := by
  have hpos : 0 < 1 + a := add_pos one_pos ha.1
  have hcoefficient : 0 ≤ a / (1 + a) := div_nonneg ha.1.le hpos.le
  calc
    divisionDecayPhaseShare a n ≤ a / (1 + a) * 1 :=
      mul_le_mul_of_nonneg_left (sub_le_self _ (pow_nonneg ha.1.le _)) hcoefficient
    _ = a / (1 + a) := mul_one _
    _ < 1 / 2 := (div_lt_iff₀ hpos).2 (by linarith only [ha.2])

/-- Any strict comparison `2 * later < earlier` can be achieved using
the first-phase coefficient of a finite window of positive decay steps. -/
theorem exists_divisionDecayPhaseShare_gt {earlier later : ℝ} (h : 2 * later < earlier) :
    ∃ a ∈ Ioo (0 : ℝ) 1, ∃ n : ℕ, later < divisionDecayPhaseShare a n * earlier := by
  let limit (a : ℝ) := a / (1 + a) * earlier
  have hc : ContinuousAt limit 1 :=
    (continuous_id.continuousAt.div (continuousAt_const.add continuous_id.continuousAt) (by norm_num)).mul_const _
  have ht : Tendsto limit (𝓝[<] (1 : ℝ)) (𝓝 (earlier / 2)) := by
    have heq : limit 1 = earlier / 2 := by dsimp [limit]; ring
    exact heq ▸ hc.continuousWithinAt.tendsto
  have hlim : later < earlier / 2 := by linarith
  have h₁ : ∀ᶠ a : ℝ in 𝓝[<] (1 : ℝ), a < 1 := self_mem_nhdsWithin
  have h₀ : ∀ᶠ a : ℝ in 𝓝[<] (1 : ℝ), 0 < a :=
    continuous_id.continuousAt.continuousWithinAt.tendsto.eventually_const_lt zero_lt_one
  let _ : (𝓝[<] (1 : ℝ)).NeBot := nhdsWithin_Iio_neBot le_rfl
  obtain ⟨a, ha, ha', hfinal⟩ := (h₀.and (h₁.and (ht.eventually_const_lt hlim))).exists
  have hpow : Tendsto (fun n : ℕ => a ^ (2 * n)) atTop (𝓝 0) := by
    simp only [pow_mul]
    exact tendsto_pow_atTop_nhds_zero_of_lt_one (sq_nonneg a) (pow_lt_one₀ ha.le ha' (by decide))
  have hshare : Tendsto (fun n => divisionDecayPhaseShare a n * earlier) atTop (𝓝 (limit a)) := by
    simpa only [divisionDecayPhaseShare, limit, sub_zero, mul_one] using
      (((tendsto_const_nhds (x := (1 : ℝ))).sub hpow).const_mul (a / (1 + a))).mul_const earlier
  obtain ⟨n, hn⟩ := (hshare.eventually_const_lt hfinal).exists
  exact ⟨a, ⟨ha, ha'⟩, n, hn⟩

/-- A fixed finite window can realize any positive share below one half.
Source: `review/flat_spectrum.md`, *Realizing one epoch's training gradient*. -/
theorem exists_divisionDecayPhaseShare_eq {share : ℝ} (hshare : 0 < share) (hhalf : share < 1 / 2) :
    ∃ a ∈ Ioo (0 : ℝ) 1, ∃ n : ℕ, divisionDecayPhaseShare a n = share := by
  obtain ⟨a, ha, n, habove⟩ := exists_divisionDecayPhaseShare_gt (earlier := 1) (by linarith : 2 * share < 1)
  rw [mul_one] at habove
  let f (x : ℝ) := divisionDecayPhaseShare x n
  have hcont : ContinuousOn f (Icc 0 a) := by
    unfold f divisionDecayPhaseShare
    exact (continuous_id.continuousOn.div (continuous_const.add continuous_id).continuousOn
      (fun x (hx : x ∈ Icc (0 : ℝ) a) => (add_pos_of_pos_of_nonneg one_pos hx.1).ne')).mul
      (continuous_const.sub (continuous_id.pow _)).continuousOn
  have hf₀ : f 0 = 0 := by simp [f, divisionDecayPhaseShare]
  have hs : share ∈ Icc (f 0) (f a) := ⟨hf₀.symm ▸ hshare.le, habove.le⟩
  obtain ⟨b, hb, hbf⟩ := intermediate_value_Icc ha.1.le hcont hs
  have hb₀ : 0 < b := by
    by_contra! h
    have hb' : b = 0 := le_antisymm h hb.1
    rw [hb', hf₀] at hbf
    exact hshare.ne' hbf.symm
  exact ⟨b, ⟨hb₀, hb.2.trans_lt ha.2⟩, n, hbf⟩

/-- A strict factor-two comparison of the projected phase moments suffices
for native score descent when the finite windows have continuous batch
gradients and their normalized base point is regular. Every step realizes
the original seed's sampler, retained buffers, clock and decay. -/
theorem divisionReached_line_decreases_score_of_decay_window {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    (hgrad : ∀ v ∈ R, ∀ batch : List (Fin 9312), ContinuousAt
      (fun u => divisionBatchGradient CapriMini.epsilon u batch) v)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (first second : ℕ)
    (hregular : ∀ a ∈ Ioo (0 : ℝ) 1, ∀ n : ℕ, ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ),
      ∀ k ≤ n, divisionDecayPhaseWindow w p batch first a δ k ∈ R)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b)
    (hzero : ∀ t i, ContinuousAt (fun z : ℝ × Weights 8 16 4 =>
      divisionBatchGradient z.1 z.2 (batch t) i) (0, w))
    {score : Weights 8 16 4 → ℝ} {D : Weights 8 16 4 →L[ℝ] ℝ}
    (hscore : HasFDerivAt score D w)
    (hdown : 2 * D (divisionZeroEpsilonPhaseMoment w p batch second) <
      D (divisionZeroEpsilonPhaseMoment w p batch first)) :
    ∃ z : Weights 8 16 4, score z < score w ∧
      ∀ c : ℝ, c • z ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
  obtain ⟨a, ha, n, hcmp⟩ := exists_divisionDecayPhaseShare_gt hdown
  let x (δ : ℝ) (k : ℕ) := divisionDecayPhaseWindow w p batch first a δ k
  have hsc (δ : ℝ) (h : 0 < δ) : 0 < 100 * (δ / a ^ n) := by have := ha.1; positivity
  have hrate : 0 < 100 * (1 - a) := mul_pos (by norm_num) (sub_pos.mpr ha.2)
  have hpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  have hready : ∀ᶠ δ in 𝓝[>] (0 : ℝ), 0 < 100 * (δ / a ^ n) ∧ x δ n ∈ R ∧
      x δ n ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
    filter_upwards [hpos, hregular a ha n] with δ hδ h
    refine ⟨hsc δ hδ, h n le_rfl, ?_⟩
    suffices ∀ k ≤ n, x δ k ∈ closure (divisionReachedWeights seed prefixRate anchor) from this n le_rfl
    intro k hk
    induction k with
    | zero => exact hline δ⁻¹
    | succ k ih =>
      exact closure_divisionReachedWeights_frozen_step href hp hperiod hbatch hR hgrad
        (h k (Nat.le_of_succ_le hk)) (ih (Nat.le_of_succ_le hk)) first hrate
  let direction : Weights 8 16 4 := fun i => (divisionZeroEpsilonPhaseMoment w p batch second i -
    divisionDecayPhaseShare a n * divisionZeroEpsilonPhaseMoment w p batch first i) / (1 / 100000000)
  have hdir : D direction < 0 := by
    have heq : direction = (1 / 100000000 : ℝ)⁻¹ • (divisionZeroEpsilonPhaseMoment w p batch second -
        divisionDecayPhaseShare a n • divisionZeroEpsilonPhaseMoment w p batch first) := by
      funext i
      simp only [direction, Pi.smul_apply, Pi.sub_apply, smul_eq_mul, div_eq_mul_inv, mul_comm]
    rw [heq, map_smul, map_sub, map_smul, smul_eq_mul, smul_eq_mul]
    exact mul_neg_of_pos_of_neg (by norm_num) (sub_neg.mpr hcmp)
  have hb : 0 < 100 / (a ^ n) ^ 2 := by have := ha.1; positivity
  exact divisionReached_line_decreases_score_of_rescaled_curve href hp hperiod hbatch hR hgrad
    hreg second hready hb (tendsto_divisionRescaledPhaseWindow_displacement w p batch first second ha.1 hzero n)
    hscore hdir

example : ∃ a ∈ Ioo (0 : ℝ) 1, ∃ n : ℕ, (2 : ℝ) < divisionDecayPhaseShare a n * 5 :=
  exists_divisionDecayPhaseShare_gt (by norm_num : 2 * (2 : ℝ) < 5)

example : divisionDecayPhaseShare (1 / 2) 1 = 1 / 4 := by
  norm_num [divisionDecayPhaseShare]

end Transformer.Rotate90.CapriMicro
