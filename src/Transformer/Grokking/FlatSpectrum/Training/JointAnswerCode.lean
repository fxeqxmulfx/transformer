module

public import Transformer.Grokking.FlatSpectrum.Training.JointStep
public import Transformer.Grokking.FlatSpectrum.Training.MovingGradient
public import Transformer.Grokking.FlatSpectrum.Training.Sublevel

/-!
# Full-gradient training with a learned answer code

Source: `review/flat_spectrum.md`, *Joint full-gradient training of an answer code*.
The product `U Vᴴ` gives one complex feature per input pair. Each class has a
trainable complex readout. A full-batch step updates both factors and the readout
from the same state. For small steps the run converges, and the limiting product
minimizes the nuclear objective with the limiting readout held fixed
(`jointGradientDescent_nuclearMin`).

The run is gradient descent on one function of the factors and the code
(`jointCodeRun_eq_iterate`). That function is real-analytic with compact sublevel sets, so the
Łojasiewicz theorem of `Transformer.Landscape.SaddleAvoidance` makes every small step converge.
On the compact sublevel set of the start the field `|S|⁻¹ ceGrad` is bounded, so small steps
keep the lifted step matrices positive definite. The variable-matrix form of WD4
(`isNuclearMin_of_tendsto_of_moving`) then gives the certificate at the limiting code.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix Filter Topology MeasureTheory
open Transformer.Landscape.SaddleAvoidance (gradientStep)
open Geometry (probability)

variable {m n k C : Type*} [Fintype m] [Fintype n] [Fintype k] [Fintype C]
  [DecidableEq m] [DecidableEq n] [DecidableEq C]

/-- **Joint full-gradient training of an answer code** (`review/flat_spectrum.md`,
WD4 and XE7, proposed extension). With positive penalties and a full-row-rank
initial stack, all sufficiently small positive steps yield a convergent run.
The limiting product minimizes the nuclear-penalized observed loss for the
limiting code.

The source also assumes that `Ω` is nonempty. The proof does not use it: with no observed
cell the loss is zero and the run is plain weight decay. So that hypothesis is dropped. -/
theorem jointGradientDescent_nuclearMin
    {observed : Finset (m × n)} (label : m × n → C)
    {lam mu : ℝ} (hlam : 0 < lam) (hmu : 0 < mu)
    {U₀ : Matrix m k ℂ} {V₀ : Matrix n k ℂ} (code₀ : C → ℂ)
    (hstart : Function.Surjective (stack U₀ V₀).mulVec) :
    ∃ η₀ > 0, ∀ η ∈ Set.Ioo 0 η₀,
      ∃ (U : Matrix m k ℂ) (V : Matrix n k ℂ) (code : C → ℂ),
        Tendsto (jointCodeRun observed label lam mu η U₀ V₀ code₀) atTop (𝓝 ((U, V), code)) ∧
          IsNuclearMin (codedCrossEntropy observed label code) lam (U * Vᴴ) := by
  set F := jointLoss (k := k) observed label lam mu
  set x₀ : JointSpace m n k C := jointFlatten ((U₀, V₀), code₀)
  have hf : AnalyticOnNhd ℝ F Set.univ := fun x _ => analyticAt_jointLoss observed label lam mu x
  have hK : IsCompact {x | F x ≤ F x₀} := isCompact_setOf_jointLoss_le observed label hlam hmu _
  obtain ⟨η₁, hη₁, h1⟩ :=
    Landscape.SaddleAvoidance.exists_pos_measure_sublevel_tendsto_strictSaddle_eq_zero volume
      hf.contDiff hK
  obtain ⟨η₂, hη₂, h2⟩ := Landscape.SaddleAvoidance.exists_pos_tendsto_of_mapsTo hf.contDiff hK
    fun z _ _ => Landscape.SaddleAvoidance.exists_isLojasiewiczAt_of_analyticOnNhd hf z
  let G : (C → ℂ) → Matrix m n ℂ → Matrix m n ℂ := fun code X => (observed.card : ℝ)⁻¹ •
    ceGrad (fun cell : observed => codedProbe code cell.val) (fun cell => label cell.val) X
  have hG : Continuous fun y : (C → ℂ) × Matrix m n ℂ => G y.1 y.2 := by
    have hGeq : (fun y : (C → ℂ) × Matrix m n ℂ => G y.1 y.2) =
        fun y => offsetGradient observed label y.1 0 y.2 :=
      funext fun y => ceGrad_eq_offsetGradient observed label y.1 y.2
    have hin : Continuous fun y : (C → ℂ) × Matrix m n ℂ =>
        ((y.1, (0 : m × n → C → ℝ), y.2) : (C → ℂ) × (m × n → C → ℝ) × Matrix m n ℂ) :=
      continuous_fst.prodMk (continuous_const.prodMk continuous_snd)
    rw [hGeq]
    have h := (continuous_offsetGradient observed label).comp hin
    exact h
  have hstate : Continuous fun x : JointSpace m n k C =>
      ((jointParts x).2, (jointParts x).1.1 * (jointParts x).1.2ᴴ) :=
    continuous_jointParts.snd.prodMk (continuous_mul_conjTranspose.comp continuous_jointParts.fst)
  have hcG : Continuous fun x : JointSpace m n k C =>
      frobeniusSq (G (jointParts x).2 ((jointParts x).1.1 * (jointParts x).1.2ᴴ)) := by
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
  have hrun (t : ℕ) : jointCodeRun observed label lam mu η U₀ V₀ code₀ t =
      jointParts ((gradientStep F η)^[t] x₀) := jointCodeRun_eq_iterate _ _ _ _ _ _ _ _ t
  have hlim : Tendsto (jointCodeRun observed label lam mu η U₀ V₀ code₀) atTop
      (𝓝 (jointParts w)) := by
    rw [funext hrun]
    exact (continuous_jointParts.tendsto w).comp hw
  refine ⟨(jointParts w).1.1, (jointParts w).1.2, (jointParts w).2, hlim, ?_⟩
  refine isNuclearMin_of_tendsto_of_moving (G := G)
    (p := fun t => (jointCodeRun observed label lam mu η U₀ V₀ code₀ t).2)
    (W := fun t => (jointCodeRun observed label lam mu η U₀ V₀ code₀ t).1)
    (fun X Y => codedCrossEntropy_first_order observed label _ X Y) hG.continuousAt hη0 hlam.le
    (fun t => by simp only [jointCodeRun, Function.iterate_succ_apply']; rfl) hstart
    (fun t => ?_) ((continuous_snd.tendsto _).comp hlim) ((continuous_fst.tendsto _).comp hlim)
  have hMt := hM _ (hmap.iterate t hx₀K)
  rw [Real.norm_eq_abs, ← hrun] at hMt
  refine one_sub_smul_lift_posDef (g := |M| + 1) hη0.le (by positivity) ?_ ?_
  · nlinarith [le_abs_self (frobeniusSq (G (jointCodeRun observed label lam mu η U₀ V₀ code₀ t).2
      ((jointCodeRun observed label lam mu η U₀ V₀ code₀ t).1.1 *
        (jointCodeRun observed label lam mu η U₀ V₀ code₀ t).1.2ᴴ))), le_abs_self M,
      abs_nonneg M]
  · rw [abs_of_pos hlam]
    nlinarith [abs_nonneg M]

private def modFourObservations : Finset (Fin 4 × Fin 4) :=
  {(0, 0), (1, 1), (2, 2), (3, 3), (0, 1), (1, 2), (2, 3), (3, 0)}

private def modFourLabel (cell : Fin 4 × Fin 4) : Fin 4 := cell.1 + cell.2

private def modFourLeft : Matrix (Fin 4) (Fin 4 ⊕ Fin 4) ℂ := fromCols 1 0

private def modFourRight : Matrix (Fin 4) (Fin 4 ⊕ Fin 4) ℂ := fromCols 1 1

private theorem modFourStart_surjective :
    Function.Surjective (stack modFourLeft modFourRight).mulVec := by
  intro v
  refine ⟨Sum.elim (fun i => v (.inl i)) (fun j => v (.inr j) - v (.inl j)), ?_⟩
  rw [stack, fromRows_mulVec]
  funext i
  cases i <;> simp [modFourLeft, modFourRight]

private theorem modFourStart_product : modFourLeft * modFourRightᴴ = 1 := by
  rw [modFourLeft, modFourRight, conjTranspose_fromCols_eq_fromRows_conjTranspose,
    fromCols_mul_fromRows]
  simp

example (code : Fin 4 → ℂ) :
    codedCrossEntropy modFourObservations modFourLabel code (Matrix.single 0 2 1) =
      codedCrossEntropy modFourObservations modFourLabel code 0 := by
  apply codedCrossEntropy_eq_of_seen
  intro cell hcell
  apply Matrix.single_apply_of_ne
  rintro ⟨ha, hb⟩
  have hhidden : ((0, 2) : Fin 4 × Fin 4) ∉ modFourObservations := by decide
  have heq : ((0, 2) : Fin 4 × Fin 4) = cell := Prod.ext ha hb
  exact hhidden (heq.symm ▸ hcell)

/-- The two observed diagonals of addition mod four, unit penalties and a zero initial code
satisfy the hypotheses of the theorem. -/
example := jointGradientDescent_nuclearMin (observed := modFourObservations) modFourLabel
  one_pos one_pos (0 : Fin 4 → ℂ) modFourStart_surjective

/-- The diagonal of the initial product contributes to the code gradient.
Its labels are even, twice for each even class. The other observed diagonal
has initial product zero. -/
private theorem modFourCodeGradient (q : Fin 4) :
    answerCodeGradient modFourObservations modFourLabel 0 1 q =
      if q.val % 2 = 0 then -(1 / 8 : ℂ) else 1 / 8 := by
  have hcard : modFourObservations.card = 8 := by decide
  have hlogit (cell : Fin 4 × Fin 4) (c : Fin 4) :
      pairing (codedProbe (0 : Fin 4 → ℂ) cell c) 1 = 0 := by
    rw [codedProbe, pairing_single]
    simp
  have hprob (cell : Fin 4 × Fin 4) (c : Fin 4) :
      probability (fun q => pairing (codedProbe (0 : Fin 4 → ℂ) cell q) 1) c = 1 / 4 := by
    norm_num [probability, hlogit]
  unfold answerCodeGradient
  rw [hcard]
  simp only [hprob]
  fin_cases q <;>
    norm_num [modFourObservations, modFourLabel, Matrix.one_apply, Finset.sum_insert,
      Algebra.smul_def]

/-- From a zero code, the first joint step separates even and odd answers. -/
example (η lam mu : ℝ) (q : Fin 4) :
    (jointCodeStep modFourObservations modFourLabel lam mu η
        ((modFourLeft, modFourRight), 0)).2 q =
      if q.val % 2 = 0 then (η : ℂ) / 8 else -(η : ℂ) / 8 := by
  simp only [jointCodeStep, modFourStart_product, modFourCodeGradient, Pi.zero_apply, smul_zero,
    add_zero, zero_sub]
  split <;> simp [Algebra.smul_def] <;> ring

end Transformer.Grokking.FlatSpectrum.Training
