module

public import Transformer.Rotate90.CapriMicro.DivisionLimitViolations
public import Transformer.Rotate90.CapriMicro.DivisionObservableTangent
public import Transformer.Grokking.FlatSpectrum.Training.Scope.CompletionDescentSlope

/-!
# The right tangent of the exact division nuclear violation

Source: `review/flat_spectrum.md`, *Right slopes of the nuclear
budgets*. The native phase curve has a right tangent even at opening
ReLUs. The nuclear violation's derivative is the difference of the best
tangent pairings on the two tight dual faces of its phase table.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Set Finset Filter
open Grokking.FlatSpectrum (nuclearNorm)
open Grokking.FlatSpectrum.Training (pairing)
open Grokking.FlatSpectrum.Training.Scope
  (nuclearCompletionDualFace hasDerivWithinAt_nuclearCompletionExcess
    observedSquaredError observedErrorSlope hasDerivWithinAt_observedSquaredError
    nuclearCompletionExcess exists_jointSpectralSlope_descent)
open scoped Topology

/-- The exact nuclear violation has a right slope along any native
weight curve with a right tangent, without a rank or uniqueness
hypothesis on the phase table or on its minimum completion. -/
theorem hasDerivWithinAt_divisionNuclearViolation {I : Type*}
    (χ : MulChar (ZMod 97) ℂ) (observed : Finset (Token × Fin 96))
    (radius : ℝ) (comparison : I → Weights 8 16 4 → ℝ)
    {weights : ℝ → Weights 8 16 4} {u : Weights 8 16 4}
    (hw : ∀ i, HasDerivWithinAt (fun t => weights t i) (u i) (Ioi 0) 0) :
    let X := divisionFeature χ (weights 0)
    let U := divisionPhaseRightTangent χ (weights 0) u
    ∃ full restricted,
      IsGreatest ((fun Z => pairing Z U) '' nuclearCompletionDualFace Set.univ X) full ∧
      IsGreatest ((fun Z => pairing Z U) '' nuclearCompletionDualFace (↑observed) X) restricted ∧
      HasDerivWithinAt (fun t => divisionLimitViolation χ observed radius comparison (.inl 1) (weights t))
        (full - restricted) (Ioi 0) 0 := by
  obtain ⟨full, restricted, hf, hr, hd⟩ := hasDerivWithinAt_nuclearCompletionExcess (↑observed)
    (fun a b => hasDerivWithinAt_divisionFeature_right χ hw a b)
  exact ⟨full, restricted, hf, hr, hd.sub_const 1⟩

/-- One tight observed contraction whose tangent pairing exceeds all
tight full-mask pairings certifies a decrease of the exact nuclear
violation along the given curve. -/
theorem eventually_divisionNuclearViolation_lt_of_dual_faces {I : Type*}
    (χ : MulChar (ZMod 97) ℂ) (observed : Finset (Token × Fin 96))
    (radius : ℝ) (comparison : I → Weights 8 16 4 → ℝ)
    {weights : ℝ → Weights 8 16 4} {u : Weights 8 16 4}
    (hw : ∀ i, HasDerivWithinAt (fun t => weights t i) (u i) (Ioi 0) 0) :
    let X := divisionFeature χ (weights 0)
    let U := divisionPhaseRightTangent χ (weights 0) u
    (∃ Z ∈ nuclearCompletionDualFace (↑observed) X,
      ∀ W ∈ nuclearCompletionDualFace Set.univ X, pairing W U < pairing Z U) →
    ∀ᶠ t in 𝓝[>] (0 : ℝ),
      divisionLimitViolation χ observed radius comparison (.inl 1) (weights t) <
        divisionLimitViolation χ observed radius comparison (.inl 1) (weights 0) := by
  dsimp only
  rintro ⟨Z, hZ, hgt⟩
  obtain ⟨full, restricted, hfull, hrestricted, hslope⟩ :=
    hasDerivWithinAt_divisionNuclearViolation χ observed radius comparison hw
  obtain ⟨W, hW, he⟩ := hfull.1
  have hlt : full < restricted := by
    rw [← he]
    exact (hgt W hW).trans_le (hrestricted.2 (mem_image_of_mem _ hZ))
  let score (t : ℝ) := divisionLimitViolation χ observed radius comparison (.inl 1) (weights t)
  have h := eventually_pos_of_right_tangent (hslope.const_sub (score 0))
    (by change 0 ≤ score 0 - score 0; rw [sub_self])
    (fun _ => neg_pos.mpr (sub_neg.mpr hlt))
  exact h.mono fun _ ht => sub_pos.mp ht

/-- A neighborhood in table tangent space certifies both active
spectral slopes of the native worst-violation test. The packed weight
curve must realize a tangent in that neighborhood. -/
theorem exists_divisionSpectralSlope_descent {I : Type*} (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (radius : ℝ) (comparison : I → Weights 8 16 4 → ℝ)
    (w : Weights 8 16 4) :
    ∃ (D : Matrix Token (Fin 96) ℂ) (ε : ℝ), 0 < ε ∧
      ∀ {weights : ℝ → Weights 8 16 4} {u : Weights 8 16 4}, weights 0 = w →
        (∀ i, HasDerivWithinAt (fun t => weights t i) (u i) (Ioi 0) 0) →
        nuclearNorm (Matrix.of (divisionPhaseRightTangent χ w u) - D) < ε →
        ∀ k : Fin 2,
          let score := divisionLimitViolation χ observed radius comparison (.inl k.castSucc)
          0 ≤ score w →
            ∃ d < 0, HasDerivWithinAt (fun t => score (weights t)) d (Ioi 0) 0 := by
  obtain ⟨D, ε, hε, hD⟩ := exists_jointSpectralSlope_descent observed (divisionTargetFeature χ)
    (divisionFeature χ w) 1 1 zero_lt_one zero_lt_one
  refine ⟨D, ε, hε, fun {weights u} h0 hw hnear k => ?_⟩
  have htable := congrArg (divisionFeature χ) h0
  have hnear' :
      nuclearNorm (Matrix.of (divisionPhaseRightTangent χ (weights 0) u) - D) < ε := by
    rwa [h0]
  obtain ⟨he, hg⟩ := hD htable hnear' (fun a b => hasDerivWithinAt_divisionFeature_right χ hw a b)
  dsimp only
  fin_cases k
  · intro h
    change 0 ≤ observedSquaredError observed (divisionTargetFeature χ) (divisionFeature χ w) - 1 at h
    obtain ⟨d, hd, hs⟩ := he (le_of_sub_nonneg h)
    exact ⟨d, hd, hs.sub_const 1⟩
  · intro h
    change 0 ≤ nuclearCompletionExcess (↑observed) (divisionFeature χ w) - 1 at h
    obtain ⟨d, hd, hs⟩ := hg (le_of_sub_nonneg h)
    exact ⟨d, hd, hs.sub_const 1⟩

/-- The exact weak spectral budgets with strictly inward slopes at
the active bounds. The tight observed dual witness is needed only when
the actual nuclear excess equals one. -/
noncomputable def HasDivisionInwardSpectralBudgets (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (w u : Weights 8 16 4) : Prop :=
  let X := divisionFeature χ w
  let U := divisionPhaseRightTangent χ w u
  let K := divisionTargetFeature χ
  observedSquaredError observed K X ≤ 1 ∧
  nuclearCompletionExcess (↑observed) X ≤ 1 ∧
  (observedSquaredError observed K X = 1 → observedErrorSlope observed K X U < 0) ∧
  (nuclearCompletionExcess (↑observed) X = 1 →
    ∃ Z ∈ nuclearCompletionDualFace (↑observed) X,
      ∀ W ∈ nuclearCompletionDualFace Set.univ X, pairing W U < pairing Z U)

/-- A tight observed witness beating every tight full witness is
equivalent to a negative right derivative of the completion excess. -/
theorem divisionNuclearExcess_right_tangent_test (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96))
    {weights : ℝ → Weights 8 16 4} {u : Weights 8 16 4}
    (hw : ∀ i, HasDerivWithinAt (fun t => weights t i) (u i) (Ioi 0) 0) :
    let X := divisionFeature χ (weights 0)
    let U := divisionPhaseRightTangent χ (weights 0) u
    ∃ d, HasDerivWithinAt (fun t => nuclearCompletionExcess (↑observed) (divisionFeature χ (weights t)))
      d (Ioi 0) 0 ∧
      (d < 0 ↔ ∃ Z ∈ nuclearCompletionDualFace (↑observed) X,
        ∀ W ∈ nuclearCompletionDualFace Set.univ X, pairing W U < pairing Z U) := by
  obtain ⟨full, restricted, hf, hr, hd⟩ := hasDerivWithinAt_nuclearCompletionExcess
    (↑observed : Set (Token × Fin 96)) (fun a b => hasDerivWithinAt_divisionFeature_right χ hw a b)
  refine ⟨full - restricted, hd, ?_⟩
  constructor
  · intro h
    obtain ⟨Z, hZ, he⟩ := hr.1
    refine ⟨Z, hZ, fun W hW => ?_⟩
    change pairing Z (divisionPhaseRightTangent χ (weights 0) u) = restricted at he
    rw [he]
    exact (hf.2 (mem_image_of_mem _ hW)).trans_lt (sub_neg.mp h)
  · rintro ⟨Z, hZ, hbeats⟩
    obtain ⟨W, hW, he⟩ := hf.1
    rw [← he]
    exact sub_neg.mpr ((hbeats W hW).trans_le (hr.2 (mem_image_of_mem _ hZ)))

/-- The exact observed loss and exact minimum-completion excess
can be tested at the boundary, with no full-table rank-one residual
bound required along the weight curve. -/
theorem eventually_division_strictSpectralBounds_of_exact_inward (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96))
    {weights : ℝ → Weights 8 16 4} {u : Weights 8 16 4}
    (hw : ∀ i, HasDerivWithinAt (fun t => weights t i) (u i) (Ioi 0) 0)
    (hin : HasDivisionInwardSpectralBudgets χ observed (weights 0) u) :
    ∀ᶠ t in 𝓝[>] (0 : ℝ), weights t ∈ divisionStrictSpectralBounds observed χ := by
  let X (t : ℝ) := divisionFeature χ (weights t)
  let U := divisionPhaseRightTangent χ (weights 0) u
  let K := divisionTargetFeature χ
  let Ω : Set (Token × Fin 96) := ↑observed
  have hX (a : Token) (b : Fin 96) :
      HasDerivWithinAt (fun t => X t a b) (U a b) (Ioi 0) 0 :=
    hasDerivWithinAt_divisionFeature_right χ hw a b
  obtain ⟨he, hn, hactiveE, hactiveN⟩ := hin
  have hevent := eventually_pos_of_right_tangent ((hasDerivWithinAt_observedSquaredError observed K hX).const_sub 1)
    (sub_nonneg.mpr he) (fun h => neg_pos.mpr (hactiveE (sub_eq_zero.mp h).symm))
  obtain ⟨slope, hd, htest⟩ := divisionNuclearExcess_right_tangent_test χ observed hw
  have hnegative (h : 1 - nuclearCompletionExcess Ω (X 0) = 0) : 0 < -slope :=
    neg_pos.mpr (htest.mpr (hactiveN (sub_eq_zero.mp h).symm))
  have hnevent := eventually_pos_of_right_tangent (hd.const_sub 1) (sub_nonneg.mpr hn) hnegative
  filter_upwards [hevent, hnevent] with t hEt hNt
  exact (divisionStrictSpectralBounds_iff_exact χ observed (weights t)).mpr
    ⟨sub_pos.mp hEt, sub_pos.mp hNt⟩

example (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) :=
  hasDerivWithinAt_divisionNuclearViolation χ univ 1
    (fun (_ : Unit) _ => 0) (weights := fun _ => w) (u := fun _ => 0)
    (fun i => hasDerivWithinAt_const _ _ (w i))

example (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) :=
  exists_divisionSpectralSlope_descent χ univ 1 (fun (_ : Unit) _ => 0) w

example (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) :=
  divisionNuclearExcess_right_tangent_test χ univ (weights := fun _ => w) (u := fun _ => 0)
    (fun i => hasDerivWithinAt_const _ _ (w i))

end Transformer.Rotate90.CapriMicro
