module

public import Transformer.Rotate90.CapriMicro.DivisionCycleAverageTracking

/-!
# A local convergence criterion for the harmonic continuation

Source: `review/flat_spectrum.md`, *Tracking the periodic AdamW direction at moving weights*.
If the actual continuation eventually stays in a region where the
averaged periodic direction contracts toward a fixed point after the
decay update, the harmonic schedule converges to that fixed point.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Grokking.AdamW Filter Finset
open scoped Topology

/-- The fixed-point map determined by the decay and the batch-cycle directions. -/
noncomputable def divisionCycleTarget (p : ℕ) (batch : ℕ → List (Fin 9312)) (w : Weights 8 16 4) :
    Weights 8 16 4 :=
  fun i => -100 * ((∑ r ∈ range p, divisionFrozenCycleDirection w p batch i r) / p)

private theorem tendsto_of_period_phases {X : Type*} [PseudoMetricSpace X]
    {w : ℕ → X} {target : X} {p : ℕ} (hp : 0 < p)
    (h : Tendsto (fun t => dist (w t) (w (t + 1))) atTop (𝓝 0))
    (hbase : Tendsto (fun n => w (n * p)) atTop (𝓝 target)) :
    Tendsto w atTop (𝓝 target) := by
  have hphase (r : ℕ) : Tendsto (fun n => w (n * p + r)) atTop (𝓝 target) := by
    apply tendsto_iff_dist_tendsto_zero.mpr
    have hclock : Tendsto (fun n : ℕ => n * p) atTop atTop := tendsto_id.atTop_mul_const' hp
    have hd : Tendsto (fun n => dist (w (n * p + r)) (w (n * p))) atTop (𝓝 0) :=
      ((tendsto_stepSpan h r).comp hclock).congr (fun _ => dist_comm _ _)
    have he := hd.add (tendsto_iff_dist_tendsto_zero.mp hbase)
    refine squeeze_zero (fun _ => dist_nonneg) (fun n => dist_triangle (w (n * p + r)) (w (n * p)) target) ?_
    simpa only [zero_add] using he
  apply Metric.tendsto_atTop.mpr
  intro ε hε
  have hclose (r : Fin p) : ∀ᶠ n in atTop, dist (w (n * p + r)) target < ε := by
    obtain ⟨k, hk⟩ := (Metric.tendsto_atTop.mp (hphase r)) ε hε
    exact eventually_atTop.mpr ⟨k, hk⟩
  obtain ⟨cut, hcut⟩ := eventually_atTop.mp (eventually_all.mpr hclose)
  refine ⟨cut * p, ?_⟩
  intro n hn
  have he := hcut (n / p) ((Nat.le_div_iff_mul_le hp).mpr hn) ⟨n % p, Nat.mod_lt _ hp⟩
  change dist (w ((n / p) * p + n % p)) target < ε at he
  rwa [Nat.mul_comm (n / p), Nat.add_comm, Nat.mod_add_div] at he

private theorem harmonic_period_mass {p : ℕ} (hp : 0 < p) :
    let a (n : ℕ) := (p : ℝ) / ((((n + 1) * p : ℕ) : ℝ) + 500)
    (∀ n, a n ∈ Set.Icc 0 1) ∧ ¬ Summable a := by
  let a (n : ℕ) := (p : ℝ) / ((((n + 1) * p : ℕ) : ℝ) + 500)
  have hp' : (1 : ℝ) ≤ p := by exact_mod_cast hp
  have hd (n : ℕ) : (0 : ℝ) < (((n + 1) * p : ℕ) : ℝ) + 500 := by positivity
  refine ⟨fun n => ⟨by positivity, (div_le_one (hd n)).mpr ?_⟩, ?_⟩
  · push_cast
    nlinarith [Nat.cast_nonneg (α := ℝ) n, hp']
  · intro h
    apply divisionNativeRate_const_oneFifth_not_summable
    refine (h.mul_left (100 : ℝ)).of_nonneg_of_le
      (fun n => (divisionNativeRate_pos_lt zero_lt_one (fun _ => by norm_num) n).1.le) ?_
    intro n
    rw [divisionNativeRate_const_oneFifth]
    apply mul_le_mul_of_nonneg_left _ (by norm_num)
    rw [← one_div]
    change 1 / ((n : ℝ) + 501) ≤ (p : ℝ) / ((((n + 1) * p : ℕ) : ℝ) + 500)
    apply (div_le_div_iff₀ (by positivity) (hd n)).mpr
    push_cast
    nlinarith only [hp']

/-- On the native harmonic continuation, a contracting cycle target
gives convergence when the exact trajectory eventually stays in the
region of bounded Lipschitz batch gradients. -/
theorem divisionContinuation_tendsto_of_cycle_contraction {seed : UInt32} {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation (divisionNativeRate 1 (fun _ => 1 / 5)) t seed = some (s t))
    {U : Set (Weights 8 16 4)} (hU : ∀ᶠ t in atTop, (s t).weights ∈ U)
    {p : ℕ} (hp : 0 < p) (batch : ℕ → List (Fin 9312)) (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (s t) t).2) =ᶠ[atTop] batch)
    (B L : ℝ)
    (hB : ∀ i t w, w ∈ U → |divisionBatchGradient CapriMini.epsilon w (batch t) i| ≤ B)
    (hL : ∀ i t w v, w ∈ U → v ∈ U →
      |divisionBatchGradient CapriMini.epsilon w (batch t) i -
        divisionBatchGradient CapriMini.epsilon v (batch t) i| ≤ L * dist w v)
    (wStar : Weights 8 16 4) {q : ℝ} (hq : 0 ≤ q) (hq' : q < 1)
    (hcontract : ∀ w ∈ U, dist (divisionCycleTarget p batch w) wStar ≤ q * dist w wStar) :
    Tendsto (fun t => (s t).weights) atTop (𝓝 wStar) := by
  let w (t : ℕ) := (s t).weights
  let x (n : ℕ) := w (n * p)
  let F := divisionCycleTarget p batch
  let A (n : ℕ) : Weights 8 16 4 :=
    fun i => -100 * ((∑ r ∈ range p, divisionNativeDirection (s (n * p + r)) (n * p + r) i) / p)
  let a (n : ℕ) := (p : ℝ) / ((((n + 1) * p : ℕ) : ℝ) + 500)
  have hpos (t : ℕ) : 0 ≤ divisionNativeRate 1 (fun _ => 1 / 5) t :=
    (divisionNativeRate_pos_lt zero_lt_one (fun _ => by norm_num) t).1.le
  have hrate := divisionNativeRate_const_tendsto_zero 1 (step := 1 / 5) (by norm_num)
  have hmove := divisionContinuation_step_dist_tendsto hpath hpos hrate
  have hnoise : Tendsto (fun n => ‖A n - F (x n)‖ / (1 - q)) atTop (𝓝 0) := by
    have ht : Tendsto (fun n => A n - F (x n)) atTop (𝓝 (0 : Weights 8 16 4)) := by
      rw [tendsto_pi_nhds]
      intro i
      have h := divisionContinuation_cycle_average_tracks hpath hpos hrate hU hp batch hperiod
        hbatch i B L (hB i) (hL i)
      simpa only [A, F, x, w, divisionCycleTarget, Pi.sub_apply, Pi.zero_apply, ← mul_sub, mul_zero]
        using h.const_mul (-100 : ℝ)
    simpa only [norm_zero, zero_div] using ht.norm.div_const (1 - q)
  have hblock (n : ℕ) : x (n + 1) = (1 - a n) • x n + a n • A n := by
    funext i
    have ho := divisionContinuation_harmonic_window hpath (n * p) p i
    change (w ((n + 1) * p)) i = (1 - a n) * (w (n * p)) i + a n * (A n i)
    rw [show (n + 1) * p = n * p + p by rw [Nat.add_mul, one_mul]]
    have hp₀ : (p : ℝ) ≠ 0 := by positivity
    have hd : ((((n * p + p : ℕ) : ℝ) + 500)) ≠ 0 := by positivity
    simp only [a, Nat.add_mul, one_mul, A, w]
    field_simp [hp₀, hd]
    push_cast at ho ⊢
    linear_combination ho
  obtain ⟨ha, hmass⟩ := harmonic_period_mass hp
  have hgain (n : ℕ) : a n * (1 - q) ∈ Set.Icc 0 1 :=
    ⟨mul_nonneg (ha n).1 (sub_nonneg.mpr hq'.le),
      (mul_le_of_le_one_right (ha n).1 (by linarith only [hq])).trans (ha n).2⟩
  have hstep : ∀ᶠ n in atTop, dist (x (n + 1)) wStar ≤
      (1 - a n * (1 - q)) * dist (x n) wStar + a n * (1 - q) * (‖A n - F (x n)‖ / (1 - q)) := by
    have hclock : Tendsto (fun n : ℕ => n * p) atTop atTop := tendsto_id.atTop_mul_const' hp
    filter_upwards [hclock.eventually hU] with n hn
    have he : x (n + 1) - wStar =
        ((1 - a n) • (x n - wStar) + a n • (F (x n) - wStar)) + a n • (A n - F (x n)) := by
      rw [hblock n]
      funext i
      simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
      ring
    have hD := hcontract (x n) hn
    have hDn : ‖F (x n) - wStar‖ ≤ q * ‖x n - wStar‖ := by
      simpa only [dist_eq_norm] using hD
    simp only [dist_eq_norm]
    rw [he]
    refine ((norm_add_le _ _).trans (add_le_add (norm_add_le _ _) le_rfl)).trans ?_
    have ha₀ : 0 ≤ a n := (ha n).1
    have ha₁ : 0 ≤ 1 - a n := sub_nonneg.mpr (ha n).2
    simp only [norm_smul, Real.norm_eq_abs, abs_of_nonneg ha₀, abs_of_nonneg ha₁]
    have hh := mul_le_mul_of_nonneg_left hDn ha₀
    have hq₀ : 1 - q ≠ 0 := (sub_pos.mpr hq').ne'
    rw [mul_assoc (a n), ← mul_div_assoc, mul_div_cancel_left₀ _ hq₀]
    linarith only [hh]
  obtain ⟨cut, hcut⟩ := eventually_atTop.mp hstep
  apply tendsto_of_period_phases hp hmove
  apply tendsto_iff_dist_tendsto_zero.mpr
  apply (tendsto_add_atTop_iff_nat cut).mp
  apply tendsto_of_scheduled_contraction
    (gain := fun t => a (t + cut) * (1 - q))
    (noise := fun t => ‖A (t + cut) - F (x (t + cut))‖ / (1 - q))
  · exact fun t => hgain (t + cut)
  · intro h
    apply hmass
    exact (summable_mul_right_iff (sub_pos.mpr hq').ne').mp ((summable_nat_add_iff cut).mp h)
  · exact fun _ => dist_nonneg
  · exact (tendsto_add_atTop_iff_nat cut).mpr hnoise
  · intro t
    simpa only [add_right_comm t 1 cut] using hcut (t + cut) (by omega)

end Transformer.Rotate90.CapriMicro
