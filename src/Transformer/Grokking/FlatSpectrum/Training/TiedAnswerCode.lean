module

public import Transformer.Grokking.FlatSpectrum.Training.TiedLoss
public import Transformer.Grokking.FlatSpectrum.Training.MovingGradient
public import Transformer.Grokking.FlatSpectrum.Training.Sublevel

/-!
# Full-gradient training with one tied operand coordinate

Source: `review/flat_spectrum.md`, *From the joint code to Capri Micro*, stage 1.
The code is the first column of the left factor. Its derivative includes both
the derivative of the product and the derivative of the class readout.

The tied run is gradient descent on the tied loss (`tiedCodeRun_eq_iterate`), which is
real-analytic with compact sublevel sets. So, as for the untied code of `JointAnswerCode`,
small steps converge by the Łojasiewicz theorem, the field stays bounded on the sublevel set
of the start, and WD4 with the moving field gives the nuclear minimum for the free product in
the loss translated by the limiting offset (`tiedCodeGradientDescent_nuclearMin`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix Filter Topology MeasureTheory
open Transformer.Landscape.SaddleAvoidance (gradientStep)

variable {C k : Type*} [Fintype C] [Fintype k] [DecidableEq C]

/-- **The tied first column leaves a nuclear minimum for the free product**
(`review/flat_spectrum.md`, *From the joint code to Capri Micro*, stage 1).
The rank condition is on the free stack. The loss at the limit includes the
rank-one offset of the two learned columns. The earlier statement also asked for a nonempty
observed set. Stage 1 of the source does not, and the proof does not use it, so it is dropped. -/
theorem tiedCodeGradientDescent_nuclearMin
    {observed : Finset (C × C)} (label : C × C → C)
    {lam mu : ℝ} (hlam : 0 < lam) (hmu : 0 < mu) (start : TiedCodeState C k)
    (hstart : Function.Surjective (stack start.1.1 start.1.2).mulVec) :
    ∃ η₀ > 0, ∀ η ∈ Set.Ioo 0 η₀,
      ∃ (U V : Matrix C k ℂ) (code v : C → ℂ),
        Tendsto (tiedCodeRun observed label lam mu η start) atTop (𝓝 ((U, V), code, v)) ∧
          IsNuclearMin (fun R => codedCrossEntropy observed label code (tiedCodeOffset code v + R))
            lam (U * Vᴴ) := by
  set F := tiedLoss (k := k) observed label lam mu
  set x₀ : JointSpace C C k (C ⊕ C) := tiedFlatten start
  have hf : AnalyticOnNhd ℝ F Set.univ := fun x _ => analyticAt_tiedLoss observed label lam mu x
  have hK : IsCompact {x | F x ≤ F x₀} := isCompact_setOf_tiedLoss_le observed label hlam hmu _
  obtain ⟨η₁, hη₁, h1⟩ :=
    Landscape.SaddleAvoidance.exists_pos_measure_sublevel_tendsto_strictSaddle_eq_zero volume
      hf.contDiff hK
  obtain ⟨η₂, hη₂, h2⟩ := Landscape.SaddleAvoidance.exists_pos_tendsto_of_mapsTo hf.contDiff hK
    fun z _ _ => Landscape.SaddleAvoidance.exists_isLojasiewiczAt_of_analyticOnNhd hf z
  let G : (C → ℂ) × (C → ℂ) → Matrix C C ℂ → Matrix C C ℂ := fun p R =>
    (observed.card : ℝ)⁻¹ • ceGrad (fun cell : observed => codedProbe p.1 cell.val)
      (fun cell => label cell.val) (tiedCodeOffset p.1 p.2 + R)
  have hG : Continuous fun y : ((C → ℂ) × (C → ℂ)) × Matrix C C ℂ => G y.1 y.2 := by
    have hGeq : (fun y : ((C → ℂ) × (C → ℂ)) × Matrix C C ℂ => G y.1 y.2) =
        fun y => offsetGradient observed label y.1.1 0 (tiedCodeOffset y.1.1 y.1.2 + y.2) :=
      funext fun y => ceGrad_eq_offsetGradient observed label y.1.1 _
    have hoff : Continuous fun y : ((C → ℂ) × (C → ℂ)) × Matrix C C ℂ =>
        tiedCodeOffset y.1.1 y.1.2 := by
      refine continuous_matrix fun i j => ?_
      simp only [tiedCodeOffset, vecMulVec_apply]
      fun_prop
    have hin : Continuous fun y : ((C → ℂ) × (C → ℂ)) × Matrix C C ℂ =>
        ((y.1.1, (0 : C × C → C → ℝ), tiedCodeOffset y.1.1 y.1.2 + y.2) :
          (C → ℂ) × (C × C → C → ℝ) × Matrix C C ℂ) :=
      continuous_fst.fst.prodMk (continuous_const.prodMk (hoff.add continuous_snd))
    rw [hGeq]
    have h := (continuous_offsetGradient observed label).comp hin
    exact h
  have hstate : Continuous fun x : JointSpace C C k (C ⊕ C) =>
      ((tiedState x).2, (tiedState x).1.1 * (tiedState x).1.2ᴴ) :=
    continuous_tiedState.snd.prodMk (continuous_mul_conjTranspose.comp continuous_tiedState.fst)
  have hcG : Continuous fun x : JointSpace C C k (C ⊕ C) =>
      frobeniusSq (G (tiedState x).2 ((tiedState x).1.1 * (tiedState x).1.2ᴴ)) := by
    have h := continuous_frobeniusSq.comp (hG.comp hstate)
    exact h
  obtain ⟨M, hM⟩ := hK.exists_bound_of_continuousOn hcG.continuousOn
  refine ⟨min (min η₁ η₂) (1 / (lam + (|M| + 1) + 1)),
    lt_min (lt_min hη₁ hη₂) (by positivity), fun η hη => ?_⟩
  obtain ⟨hη0, hlt⟩ := hη
  have hlt1 : η < η₁ := hlt.trans_le ((min_le_left _ _).trans (min_le_left _ _))
  have hlt2 : η < η₂ := hlt.trans_le ((min_le_left _ _).trans (min_le_right _ _))
  have hlt3 := hlt.trans_le (min_le_right _ _)
  rw [lt_div_iff₀ (by positivity)] at hlt3
  have hmap := (h1 η hη0 hlt1).1
  have hx₀K : x₀ ∈ {x | F x ≤ F x₀} := le_refl (F x₀)
  obtain ⟨w, -, -, hw⟩ := h2 η hη0 hlt2 hmap x₀ hx₀K
  have hrun (t : ℕ) : tiedCodeRun observed label lam mu η start t =
      tiedState ((gradientStep F η)^[t] x₀) := tiedCodeRun_eq_iterate _ _ _ _ _ _ t
  have hlim : Tendsto (tiedCodeRun observed label lam mu η start) atTop
      (𝓝 (tiedState w)) := by
    rw [funext hrun]
    exact (continuous_tiedState.tendsto w).comp hw
  refine ⟨(tiedState w).1.1, (tiedState w).1.2, (tiedState w).2.1, (tiedState w).2.2, hlim, ?_⟩
  refine isNuclearMin_of_tendsto_of_moving (G := G)
    (p := fun t => (tiedCodeRun observed label lam mu η start t).2)
    (W := fun t => (tiedCodeRun observed label lam mu η start t).1)
    (fun X Y => ?_) hG.continuousAt hη0 hlam.le
    (fun t => by simp only [tiedCodeRun, Function.iterate_succ_apply']; rfl) hstart
    (fun t => ?_) ((continuous_snd.tendsto _).comp hlim) ((continuous_fst.tendsto _).comp hlim)
  · have h := codedCrossEntropy_first_order observed label (tiedState w).2.1
      (tiedCodeOffset (tiedState w).2.1 (tiedState w).2.2 + X)
      (tiedCodeOffset (tiedState w).2.1 (tiedState w).2.2 + Y)
    rwa [add_sub_add_left_eq_sub] at h
  have hMt := hM _ (hmap.iterate t hx₀K)
  rw [Real.norm_eq_abs, ← hrun] at hMt
  refine one_sub_smul_lift_posDef (g := |M| + 1) hη0.le (by positivity) ?_ ?_
  · nlinarith [le_abs_self (frobeniusSq (G (tiedCodeRun observed label lam mu η start t).2
      ((tiedCodeRun observed label lam mu η start t).1.1 *
        (tiedCodeRun observed label lam mu η start t).1.2ᴴ))), le_abs_self M, abs_nonneg M]
  · rw [abs_of_pos hlam]
    nlinarith [abs_nonneg M]

/-- One observed cell with unit penalties, an identity free stack and unit tied columns. -/
example := tiedCodeGradientDescent_nuclearMin (observed := ({(0, 0)} : Finset (Fin 1 × Fin 1)))
    (fun _ => 0) one_pos one_pos
    (((fromCols 1 0, fromCols 0 1), 1, 1) : TiedCodeState (Fin 1) (Fin 1 ⊕ Fin 1)) <| by
  intro v
  refine ⟨v, ?_⟩
  rw [stack, fromRows_mulVec]
  funext i
  cases i <;> simp

end Transformer.Grokking.FlatSpectrum.Training
