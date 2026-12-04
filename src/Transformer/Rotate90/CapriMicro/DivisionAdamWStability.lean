module

public import Transformer.Rotate90.CapriMicro.DivisionAdamWTrajectory
public import Transformer.Rotate90.CapriMicro.Continuity
public import Transformer.Grokking.FlatSpectrum.Training.Scope.MarginContinuity

/-!
# Stability of the division criteria at the end of the AdamW prefix

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
Strict code and nuclear budgets and a positive held-out margin define an
open set of weights. When the observed features move, each admissible
completion is translated by the observed part of the feature difference.
A summable continuation of the original seed-17 run can keep its limit
inside any open neighborhood of the endpoint.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set Matrix
open scoped Topology
open Grokking.FlatSpectrum (nuclearNorm nuclearNorm_zero nuclearNorm_add_le)
open Grokking.FlatSpectrum.Training.Scope (continuous_nuclearNorm)

/-- The two strict spectral budgets for the division probe, with the
observations fixed to the seed-17 split in the continuation theorem. -/
def divisionStrictSpectralFeatureBounds (observed : Finset (Token × Fin 96)) (χ : MulChar (ZMod 97) ℂ) :
    Set (Matrix Token (Fin 96) ℂ) :=
  {X |
       (∑ cell ∈ observed, ‖X cell.1 cell.2 -
         χ ((division97Label cell.1 (divisionDenominator cell.2)).val : ZMod 97)‖ ^ 2) < 1 ∧
       ∃ budget : ℝ, budget < 1 ∧ ∀ Y : Matrix Token (Fin 96) ℂ,
         (∀ cell ∈ observed, Y cell.1 cell.2 = X cell.1 cell.2) →
           nuclearNorm X ≤ nuclearNorm Y + budget}

/-- The two spectral budgets evaluated on the native division features. -/
noncomputable def divisionStrictSpectralBounds (observed : Finset (Token × Fin 96)) (χ : MulChar (ZMod 97) ℂ) :
    Set (Weights 8 16 4) :=
  divisionFeature χ ⁻¹' divisionStrictSpectralFeatureBounds observed χ

/-- The strict form of the two unit budgets and the positive held-out margin
for the multiplicative-character probe in the seed-17 experiment. -/
def divisionStrictBounds (observed : Finset (Token × Fin 96)) (χ : MulChar (ZMod 97) ℂ) :
    Set (Weights 8 16 4) :=
  {w | let X := divisionFeature χ w
       (∑ cell ∈ observed, ‖X cell.1 cell.2 -
         χ ((division97Label cell.1 (divisionDenominator cell.2)).val : ZMod 97)‖ ^ 2) < 1 ∧
       (∃ budget : ℝ, budget < 1 ∧ ∀ Y : Matrix Token (Fin 96) ℂ,
         (∀ cell ∈ observed, Y cell.1 cell.2 = X cell.1 cell.2) →
           nuclearNorm X ≤ nuclearNorm Y + budget) ∧
       ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin}

/-- The softmax character probe is continuous in the logit table because
the softmax denominator is positive. -/
theorem continuous_divisionFeatureOfLogits (χ : MulChar (ZMod 97) ℂ) :
    Continuous (divisionFeatureOfLogits χ) := by
  refine continuous_pi fun a => continuous_pi fun b => ?_
  apply continuous_finsetSum
  intro q hq
  have h (j : Token) : Continuous (fun z : Token → Fin 96 → Token → ℝ => Real.exp (z a b j)) := Real.continuous_exp.comp
    ((continuous_apply j).comp ((continuous_apply b).comp (continuous_apply a)))
  have hsoft : Continuous fun z : Token → Fin 96 → Token → ℝ =>
      CapriMini.softmaxValue (z a b) q := by
    exact (h q).div (continuous_finsetSum _ fun j _ => h j)
      (fun w => (Landscape.Neural.sum_exp_pos _ q).ne')
  exact hsoft.smul continuous_const

/-- The native logits give a continuous character probe. -/
theorem continuous_divisionFeature (χ : MulChar (ZMod 97) ℂ) :
    Continuous (divisionFeature χ : Weights 8 16 4 → Matrix Token (Fin 96) ℂ) := by
  have hlogits : Continuous (fun (w : Weights 8 16 4) a b =>
      CapriNorm.logits w a (divisionDenominator b)) :=
    continuous_pi fun a => continuous_pi fun b => continuous_pi fun q =>
      CapriNorm.continuous_logits a (divisionDenominator b) q
  have heq : (divisionFeatureOfLogits χ ∘ fun (w : Weights 8 16 4) a b =>
      CapriNorm.logits w a (divisionDenominator b)) = divisionFeature χ :=
    funext (divisionFeatureOfLogits_native χ)
  rw [← heq]
  exact (continuous_divisionFeatureOfLogits χ).comp hlogits

/-- The two spectral budgets with slack persist under sufficiently small
perturbations. The translated-completion argument controls the nuclear budget
uniformly over all completions of the new observed entries. -/
theorem isOpen_divisionStrictSpectralFeatureBounds (observed : Finset (Token × Fin 96))
    (χ : MulChar (ZMod 97) ℂ) : IsOpen (divisionStrictSpectralFeatureBounds observed χ) := by
  apply isOpen_iff_mem_nhds.mpr
  intro w₀ hw₀
  obtain ⟨hcode, ⟨budget, hbudget, hnuclear⟩⟩ := hw₀
  let correction (w : Matrix Token (Fin 96) ℂ) : Matrix Token (Fin 96) ℂ :=
    fun a b => if (a, b) ∈ observed then w₀ a b - w a b else 0
  have hentry (a : Token) (b : Fin 96) : Continuous fun w : Matrix Token (Fin 96) ℂ => w a b :=
    (continuous_apply b).comp (continuous_apply a)
  have hc : Continuous correction := by
    refine continuous_pi fun a => continuous_pi fun b => ?_
    by_cases h : (a, b) ∈ observed
    · have hdiff : Continuous fun w : Matrix Token (Fin 96) ℂ => w₀ a b - w a b :=
        continuous_const.sub (hentry a b)
      simpa only [correction, ite_eq_left h] using hdiff
    · simpa only [correction, ite_eq_right h] using (continuous_const (y := (0 : ℂ)))
  have hc₀ : correction w₀ = 0 := by
    ext a b
    by_cases h : (a, b) ∈ observed <;> simp [correction, h]
  let total (w : Matrix Token (Fin 96) ℂ) := nuclearNorm w + nuclearNorm (correction w)
  have htotal : Continuous total :=
    continuous_nuclearNorm.add (continuous_nuclearNorm.comp hc)
  have hsmall : ∀ᶠ w in 𝓝 w₀, total w < nuclearNorm w₀ + (1 - budget) := by
    apply (htotal.tendsto w₀).eventually_lt_const
    simp only [total, hc₀, nuclearNorm_zero, add_zero]
    linarith
  have hcodeEvent : ∀ᶠ w in 𝓝 w₀,
      (∑ cell ∈ observed, ‖w cell.1 cell.2 -
        χ ((division97Label cell.1 (divisionDenominator cell.2)).val : ZMod 97)‖ ^ 2) < 1 := by
    have h : Continuous fun w : Matrix Token (Fin 96) ℂ => ∑ cell ∈ observed, ‖w cell.1 cell.2 -
        χ ((division97Label cell.1 (divisionDenominator cell.2)).val : ZMod 97)‖ ^ 2 :=
      continuous_finsetSum _ fun cell _ =>
        (((hentry cell.1 cell.2).sub continuous_const).norm).pow 2
    exact (h.tendsto w₀).eventually_lt_const hcode
  filter_upwards [hsmall, hcodeEvent] with w hw hcode'
  refine ⟨hcode', budget + (total w - nuclearNorm w₀), by linarith, ?_⟩
  intro Y hY
  have hfit (cell : Token × Fin 96) (hcell : cell ∈ observed) :
      (Y + correction w) cell.1 cell.2 = w₀ cell.1 cell.2 := by
    change Y cell.1 cell.2 + (if cell ∈ observed then
      w₀ cell.1 cell.2 - w cell.1 cell.2 else 0) = w₀ cell.1 cell.2
    rw [ite_eq_left hcell, show Y cell.1 cell.2 = w cell.1 cell.2 from hY cell hcell]
    ring
  have hY₀ := hnuclear (Y + correction w) hfit
  have htriangle := nuclearNorm_add_le Y (correction w)
  dsimp only [total]
  linarith

theorem isOpen_divisionStrictSpectralBounds (observed : Finset (Token × Fin 96))
    (χ : MulChar (ZMod 97) ℂ) : IsOpen (divisionStrictSpectralBounds observed χ) :=
  (isOpen_divisionStrictSpectralFeatureBounds observed χ).preimage (continuous_divisionFeature χ)

/-- The positive held-out margin and strict spectral budgets together
define an open region of the native weights. -/
theorem isOpen_divisionStrictBounds (observed : Finset (Token × Fin 96))
    (χ : MulChar (ZMod 97) ℂ) : IsOpen (divisionStrictBounds observed χ) := by
  apply isOpen_iff_mem_nhds.mpr
  intro w₀ hw₀
  obtain ⟨hcode, hbudget, margin, hmargin, hhold⟩ := hw₀
  have hspec : ∀ᶠ w in 𝓝 w₀, w ∈ divisionStrictSpectralBounds observed χ :=
    (isOpen_divisionStrictSpectralBounds observed χ).mem_nhds ⟨hcode, hbudget⟩
  have hmarginEvent : ∀ᶠ w in 𝓝 w₀, HasDivisionHeldoutMarginOn observed w (margin / 2) := by
    have hcell : ∀ᶠ w in 𝓝 w₀, ∀ (cell : Token × Fin 96) (q : Token),
        cell ∉ observed → q ≠ division97Label cell.1 (divisionDenominator cell.2) →
        margin / 2 ≤ CapriNorm.logits w cell.1 (divisionDenominator cell.2)
          (division97Label cell.1 (divisionDenominator cell.2)) -
          CapriNorm.logits w cell.1 (divisionDenominator cell.2) q := by
      refine eventually_all.mpr fun cell => eventually_all.mpr fun q => ?_
      by_cases h : cell ∉ observed ∧ q ≠ division97Label cell.1 (divisionDenominator cell.2)
      · let a := cell.1
        let b := divisionDenominator cell.2
        have hg : Continuous fun w : Weights 8 16 4 =>
            CapriNorm.logits w a b (division97Label a b) - CapriNorm.logits w a b q :=
          (CapriNorm.continuous_logits _ _ _).sub (CapriNorm.continuous_logits _ _ _)
        have hgap := hhold cell h.1 q h.2
        have hhalf : margin / 2 < CapriNorm.logits w₀ a b (division97Label a b) -
            CapriNorm.logits w₀ a b q := (by linarith : margin / 2 < margin).trans_le hgap
        exact ((hg.tendsto w₀).eventually_const_lt hhalf).mono fun _ hw _ _ => hw.le
      · exact Eventually.of_forall fun _ hc hq => (h ⟨hc, hq⟩).elim
    exact hcell.mono fun _ h cell hc q hq => h cell q hc hq
  filter_upwards [hspec, hmarginEvent] with w hs hm
  exact ⟨hs.1, hs.2, margin / 2, by positivity, hm⟩

/-- A neighborhood of a seeded endpoint contains a limit of a positive
geometric continuation of that same run, including its sampler and optimizer
state. Applying this to `divisionStrictBounds` transfers all three strict
criteria at update 2000 to a single limit. -/
theorem division_adamW_limit_mem_of_open {seed : UInt32} {S : Set (Weights 8 16 4)} (hS : IsOpen S)
    {s : DivisionAdamWState} (hs : divisionAdamWRun 2000 seed = some s) (hmem : s.weights ∈ S) :
    ∃ (amplitude : ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      let tail (t : ℕ) := amplitude * (1 / 2 : ℝ) ^ t
      (∀ t, divisionAdamWContinuation tail t seed = some (state t)) ∧
      (∀ t, (state t).table = s.table) ∧
      (∀ t, 0 < tail t) ∧ Tendsto tail atTop (𝓝 0) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧ w ∈ S := by
  obtain ⟨radius, hradius, hball⟩ := Metric.isOpen_iff.mp hS s.weights hmem
  let C := max ‖initialWeights 8 16 4 seed‖ (170 : ℝ) / 100 + 17 / 10
  have hC : 0 < C := by dsimp only [C]; positivity
  let amplitude := min 1 (radius / (4 * C))
  have ha : 0 < amplitude := lt_min (by norm_num) (by positivity)
  obtain ⟨state, w, hrun, htable, hpos, hrate, hw, hdist⟩ :=
    division_adamW_geometric_continuation ha (min_le_left _ _) seed
  have h₀ : state 0 = s := Option.some.inj ((hrun 0).symm.trans hs)
  have hcap : amplitude * (4 * C) ≤ radius :=
    (le_div_iff₀ (by positivity)).mp (min_le_right _ _)
  have hd : dist s.weights w ≤ C * (2 * amplitude) := h₀ ▸ hdist
  refine ⟨amplitude, state, w, hrun, fun t => (htable t).trans (congrArg _ h₀), hpos, hrate, hw, ?_⟩
  apply hball (Metric.mem_ball.mpr ?_)
  rw [dist_comm]
  linarith

example :
    ∃ (amplitude : ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t, divisionAdamWContinuation (fun t => amplitude * (1 / 2 : ℝ) ^ t) t = some (state t)) ∧
      dist w (state 0).weights < 1 := by
  obtain ⟨state₀, w₀, hrun, _⟩ :=
    division_adamW_geometric_continuation (amplitude := 1) (by norm_num) le_rfl
  have hstart : divisionAdamWRun 2000 = some (state₀ 0) := hrun 0
  obtain ⟨amplitude, state, w, htail, _, _, _, _, hw⟩ :=
    division_adamW_limit_mem_of_open (S := Metric.ball (state₀ 0).weights 1)
      Metric.isOpen_ball hstart (Metric.mem_ball_self (by norm_num))
  have h₀ : state 0 = state₀ 0 := Option.some.inj ((htail 0).symm.trans hstart)
  exact ⟨amplitude, state, w, htail, h₀.symm ▸ Metric.mem_ball.mp hw⟩

end Transformer.Rotate90.CapriMicro
