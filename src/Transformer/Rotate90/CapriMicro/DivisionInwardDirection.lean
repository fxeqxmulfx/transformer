module

public import Transformer.Rotate90.CapriMicro.RightTangentContinuity
public import Transformer.Rotate90.CapriMicro.DivisionNuclearSlope
public import Transformer.Rotate90.CapriMicro.DivisionAffineTangent

/-!
# Open sets of exact inward directions

Source: `review/flat_spectrum.md`, *Testing the phase sum directly*.
Strict directional inequalities persist in the packed tangent.
Compactness makes the full dual-face comparison uniform.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open CapriNorm Filter Finset Set
open CapriMini (softmaxValue)
open Grokking.FlatSpectrum.Training (pairing continuous_pairing)
open Grokking.FlatSpectrum.Training.Scope
open scoped Topology

private theorem continuous_divisionPhaseRightTangent_direction (χ : MulChar (ZMod 97) ℂ)
    (w : Weights 8 16 4) :
    Continuous (fun u => Matrix.of (divisionPhaseRightTangent χ w u)) := by
  apply continuous_pi
  intro a
  apply continuous_pi
  intro b
  let d := divisionDenominator b
  let p := softmaxValue (logits w a d)
  let code (q : Token) := χ (q.val : ZMod 97)
  let base := ∑ q, p q • code q
  change Continuous (fun u => ∑ q, (p q * logitRightTangent w u a d q) • (code q - base))
  exact continuous_finsetSum _ fun q _ =>
    (continuous_const.mul ((continuous_apply q).comp (continuous_logitRightTangent_direction w a d))).smul
      continuous_const

private theorem continuous_divisionCorrectLogitGapTangent_direction (w : Weights 8 16 4)
    (cell : Token × Fin 96) (q : Token) :
    Continuous (fun u => divisionCorrectLogitGapTangent w u cell q) := by
  let d := divisionDenominator cell.2
  let hc := continuous_logitRightTangent_direction w cell.1 d
  exact ((continuous_apply (division97Label cell.1 d)).comp hc).sub ((continuous_apply q).comp hc)

/-- The two exact spectral inward inequalities define an open set of
directions at fixed weights, even when a dual face has multiple witnesses. -/
theorem isOpen_divisionInwardSpectralBudgets (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4) :
    IsOpen {u | HasDivisionInwardSpectralBudgets χ observed w u} := by
  apply isOpen_iff_mem_nhds.mpr
  intro u hu
  let X := divisionFeature χ w
  let Y := divisionTargetFeature χ
  let U (v : Weights 8 16 4) := Matrix.of (divisionPhaseRightTangent χ w v)
  let Ω : Set (Token × Fin 96) := ↑observed
  have hU : Continuous U := continuous_divisionPhaseRightTangent_direction χ w
  obtain ⟨hE, hN, hEactive, hNactive⟩ := hu
  have he : ∀ᶠ v in 𝓝 u, observedSquaredError observed Y X = 1 →
      observedErrorSlope observed Y X (U v) < 0 := by
    by_cases ha : observedSquaredError observed Y X = 1
    · have hc : Continuous (fun v => observedErrorSlope observed Y X (U v)) := by
        unfold observedErrorSlope
        apply continuous_finsetSum
        intro cell _
        have hcell := (continuous_apply cell.2).comp ((continuous_apply cell.1).comp hU)
        exact continuous_const.mul (Complex.continuous_re.comp (continuous_const.mul hcell))
      exact (hc.continuousAt.tendsto.eventually_lt_const (hEactive ha)).mono fun _ hv _ => hv
    · exact Eventually.of_forall fun _ h => (ha h).elim
  have hn : ∀ᶠ v in 𝓝 u, nuclearCompletionExcess Ω X = 1 →
      ∃ Z ∈ nuclearCompletionDualFace Ω X,
        ∀ W ∈ nuclearCompletionDualFace univ X, pairing W (U v) < pairing Z (U v) := by
    by_cases ha : nuclearCompletionExcess Ω X = 1
    · obtain ⟨Z, hZ, hgap⟩ := hNactive ha
      have hperturb : ∀ᶠ v in 𝓝 u, ∀ W ∈ nuclearCompletionDualFace univ X,
          pairing W (U v) < pairing Z (U v) := by
        apply (isCompact_nuclearCompletionDualFace univ X).eventually_forall_of_forall_eventually
        intro W hW
        have ht : Continuous (fun z : Weights 8 16 4 × Matrix Token (Fin 96) ℂ => U z.1) :=
          hU.comp continuous_fst
        have hl := continuous_pairing continuous_snd ht
        have hr := continuous_pairing (continuous_const (y := Z)) ht
        exact hl.continuousAt.eventually_lt hr.continuousAt (hgap W hW)
      exact hperturb.mono fun _ hv _ => ⟨Z, hZ, hv⟩
    · exact Eventually.of_forall fun _ h => (ha h).elim
  filter_upwards [he, hn] with v hvE hvN
  exact ⟨hE, hN, hvE, hvN⟩

/-- The signed inward inequalities are open in the common direction.
Each comparison keeps its selected affine support as the direction varies. -/
theorem isOpen_divisionInwardAffineSupports (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4) :
    IsOpen {u | HasDivisionInwardAffineSupports χ observed w u} := by
  apply isOpen_iff_mem_nhds.mpr
  intro u hu
  let P (v : Weights 8 16 4) (p : DivisionHeldoutComparison observed) : Prop :=
    let cell := p.val.1
    let wrong := p.val.2
    let y := division97Label cell.1 (divisionDenominator cell.2)
    ∃ (d : ℂ) (s offset : ℝ),
      let support := divisionProbeLinear d s
      let score := support (divisionProbePair χ w cell) + offset
      (∀ q : Token, support (divisionProbeCode χ q) + offset ≤
        if q = y then 1 else if q = wrong then -1 else 0) ∧
      0 ≤ score ∧ (score = 0 → 0 < support
        (divisionPhaseRightTangent χ w v cell.1 cell.2,
          (divisionPhaseRightTangent 1 w v cell.1 cell.2).re))
  have he : ∀ᶠ v in 𝓝 u, ∀ p, P v p := by
    apply eventually_all.mpr
    intro p
    let cell := p.val.1
    obtain ⟨d, s, offset, hcode, hweak, hactive⟩ := hu cell p.2.1 p.val.2 p.2.2
    let support := divisionProbeLinear d s
    let score := support (divisionProbePair χ w cell) + offset
    by_cases ha : score = 0
    · have hcell (ψ : MulChar (ZMod 97) ℂ) :=
        (continuous_apply cell.2).comp ((continuous_apply cell.1).comp
          (continuous_divisionPhaseRightTangent_direction ψ w))
      have hc : Continuous (fun v => support
          (divisionPhaseRightTangent χ w v cell.1 cell.2,
            (divisionPhaseRightTangent 1 w v cell.1 cell.2).re)) :=
        support.continuous.comp ((hcell χ).prodMk (Complex.continuous_re.comp (hcell 1)))
      exact (hc.continuousAt.tendsto.eventually_const_lt (hactive ha)).mono
        fun _ hv => ⟨d, s, offset, hcode, hweak, fun _ => hv⟩
    · exact Eventually.of_forall fun _ => ⟨d, s, offset, hcode, hweak, fun hz => (ha hz).elim⟩
  filter_upwards [he] with v hv
  intro cell hcell
  dsimp only
  intro wrong hwrong
  exact hv ⟨(cell, wrong), hcell, hwrong⟩

/-- Weak native held-out gaps with a strictly positive slope at every tie. -/
def HasDivisionInwardHeldoutMargin (observed : Finset (Token × Fin 96)) (w u : Weights 8 16 4) : Prop :=
  HasDivisionHeldoutMarginOn observed w 0 ∧
    ∀ cell ∉ observed, ∀ q : Token, q ≠ division97Label cell.1 (divisionDenominator cell.2) →
      divisionCorrectLogitGap w cell q = 0 → 0 < divisionCorrectLogitGapTangent w u cell q

/-- Strict slopes on the finitely many tied native gaps persist under
perturbations of the direction. -/
theorem isOpen_divisionInwardHeldoutMargin (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4) :
    IsOpen {u | HasDivisionInwardHeldoutMargin observed w u} := by
  apply isOpen_iff_mem_nhds.mpr
  rintro u ⟨hmargin, hactive⟩
  have he : ∀ᶠ v in 𝓝 u, ∀ p : DivisionHeldoutComparison observed,
      divisionCorrectLogitGap w p.val.1 p.val.2 = 0 →
        0 < divisionCorrectLogitGapTangent w v p.val.1 p.val.2 := by
    apply eventually_all.mpr
    intro p
    by_cases ha : divisionCorrectLogitGap w p.val.1 p.val.2 = 0
    · have hc := continuous_divisionCorrectLogitGapTangent_direction w p.val.1 p.val.2
      exact (hc.continuousAt.tendsto.eventually_const_lt (hactive p.val.1 p.2.1 p.val.2 p.2.2 ha)).mono
        fun _ hv _ => hv
    · exact Eventually.of_forall fun _ h => (ha h).elim
  filter_upwards [he] with v hv
  exact ⟨hmargin, fun cell hcell q hq => hv ⟨(cell, q), hcell, hq⟩⟩

example (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) :
    IsOpen {u | HasDivisionInwardSpectralBudgets χ univ w u ∧ HasDivisionInwardAffineSupports χ univ w u} :=
  (isOpen_divisionInwardSpectralBudgets χ univ w).inter (isOpen_divisionInwardAffineSupports χ univ w)

end Transformer.Rotate90.CapriMicro
