module

public import Transformer.Grokking.FlatSpectrum.Training.Scope.CompletionDual
public import Transformer.Grokking.FlatSpectrum.Training.Scope.SupportSlope

/-!
# Right slopes of the nuclear budgets

Source: `review/flat_spectrum.md`, *Right slopes of the nuclear
budgets*. The right slope of the exact completion cost is the largest
pairing of the phase tangent with a tight supported contraction.
Subtracting this slope from the corresponding full-mask slope gives
the right derivative of the nuclear excess, including changes of rank.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training.Scope

open Matrix Set Filter
open scoped Topology

variable {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]

/-- Supported contractions attaining the completion cost at a fixed table. -/
def nuclearCompletionDualFace (Ω : Set (m × n)) (X : Matrix m n ℂ) : Set (Matrix m n ℂ) :=
  nuclearCompletionDualSet Ω ∩ {Z | pairing Z X = nuclearCompletionCost Ω X}

omit [DecidableEq m] in
/-- The tight supported contractions form a closed part of the compact
dual set. Source: `review/flat_spectrum.md`, *Dual feasibility for the exact nuclear slope*. -/
theorem isCompact_nuclearCompletionDualFace (Ω : Set (m × n)) (X : Matrix m n ℂ) :
    IsCompact (nuclearCompletionDualFace Ω X) :=
  (isCompact_nuclearCompletionDualSet Ω).inter_right
    (isClosed_eq (continuous_pairing continuous_id continuous_const) continuous_const)

/-- A convex combination of tight contractions remains tight and
supported on the same mask. -/
theorem convex_nuclearCompletionDualFace (Ω : Set (m × n)) (X : Matrix m n ℂ) :
    Convex ℝ (nuclearCompletionDualFace Ω X) := by
  intro A hA B hB a b ha hb hab
  refine ⟨⟨isContraction_of_re_trace_le ?_, ?_⟩, ?_⟩
  · intro V
    have hcost : nuclearCompletionCost Ω V ≤ nuclearNorm V :=
      nuclearCompletionCost_le Ω V V (fun _ _ => rfl)
    have hu := (pairing_le_nuclearCompletionCost Ω hA.1 V).trans hcost
    have hv := (pairing_le_nuclearCompletionCost Ω hB.1 V).trans hcost
    change pairing (a • A + b • B) V ≤ nuclearNorm V
    rw [pairing_add_left, pairing_smul_left, pairing_smul_left]
    calc
      _ ≤ a * nuclearNorm V + b * nuclearNorm V :=
        add_le_add (mul_le_mul_of_nonneg_left hu ha) (mul_le_mul_of_nonneg_left hv hb)
      _ = _ := by rw [← add_mul, hab, one_mul]
  · intro i j hij
    rw [Matrix.add_apply, Matrix.smul_apply, Matrix.smul_apply, hA.1.2 i j hij, hB.1.2 i j hij,
      smul_zero, smul_zero, add_zero]
  · have hA' : pairing A X = nuclearCompletionCost Ω X := hA.2
    have hB' : pairing B X = nuclearCompletionCost Ω X := hB.2
    change pairing (a • A + b • B) X = _
    rw [pairing_add_left, pairing_smul_left, pairing_smul_left, hA', hB', ← add_mul, hab, one_mul]

/-- A tight contraction exists for the full mask and for every observation mask. -/
theorem nuclearCompletionDualFace_nonempty (Ω : Set (m × n)) (X : Matrix m n ℂ) :
    (nuclearCompletionDualFace Ω X).Nonempty := by
  obtain ⟨Z, hZ, he⟩ := (nuclearCompletionCost_isGreatest_pairing Ω X).1
  exact ⟨Z, hZ, he⟩

private theorem hasDerivWithinAt_nuclearCompletionCost_affine (Ω : Set (m × n))
    (X U : Matrix m n ℂ) :
    ∃ d, IsGreatest ((fun Z => pairing Z U) '' nuclearCompletionDualFace Ω X) d ∧
      HasDerivWithinAt (fun t : ℝ => nuclearCompletionCost Ω (X + t • U)) d (Ioi 0) 0 := by
  let value (t : ℝ) := nuclearCompletionCost Ω (X + t • U)
  have h₀ : value 0 = nuclearCompletionCost Ω X := by simp [value]
  have hmax (t : ℝ) :
      IsGreatest ((fun Z => pairing Z X + t * pairing Z U) '' nuclearCompletionDualSet Ω) (value t) := by
    simpa only [value, pairing_add_right, pairing_smul_right] using
      nuclearCompletionCost_isGreatest_pairing Ω (X + t • U)
  obtain ⟨Z, hZ, he, hmaxSlope, hderiv⟩ := hasDerivWithinAt_compact_affine_max
    (isCompact_nuclearCompletionDualSet Ω) (fun Z => pairing Z X) (fun Z => pairing Z U)
    (continuous_pairing continuous_id continuous_const)
    (continuous_pairing continuous_id continuous_const) hmax
  rw [h₀] at he hmaxSlope
  refine ⟨pairing Z U, ⟨⟨Z, ⟨hZ, he⟩, rfl⟩, ?_⟩, hderiv⟩
  rintro _ ⟨W, hW, rfl⟩
  exact hmaxSlope W hW.1 hW.2

private theorem hasDerivWithinAt_completionCost_difference (Ω : Set (m × n))
    {X : ℝ → Matrix m n ℂ} {U : Matrix m n ℂ}
    (hX : ∀ i j, HasDerivWithinAt (fun t => X t i j) (U i j) (Ioi 0) 0) :
    HasDerivWithinAt (fun t : ℝ =>
      nuclearCompletionCost Ω (X t) - nuclearCompletionCost Ω (X 0 + t • U)) 0 (Ioi 0) 0 := by
  let err (t : ℝ) := X t - (X 0 + t • U)
  let diff (t : ℝ) := nuclearCompletionCost Ω (X t) - nuclearCompletionCost Ω (X 0 + t • U)
  have hnot : (0 : ℝ) ∉ Ioi 0 := lt_irrefl 0
  have herr : Tendsto (fun t => t⁻¹ • err t) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    apply tendsto_pi_nhds.mpr
    intro i
    apply tendsto_pi_nhds.mpr
    intro j
    have hlinear := ((hasDerivWithinAt_iff_tendsto_slope' hnot).mp (hX i j)).sub
      (tendsto_const_nhds (x := U i j))
    rw [sub_self] at hlinear
    refine hlinear.congr' ?_
    filter_upwards [self_mem_nhdsWithin (s := Ioi (0 : ℝ)) (a := (0 : ℝ))] with t ht
    have ht' : 0 < t := ht
    change slope (fun s => X s i j) 0 t - U i j = t⁻¹ • err t i j
    have he : err t i j = (X t i j - X 0 i j) - t • U i j := by
      simp only [err, Matrix.sub_apply, Matrix.add_apply, Matrix.smul_apply]
      abel
    simp only [slope_def_module, sub_zero, he, smul_sub, inv_smul_smul₀ ht'.ne']
  have hnorm : Tendsto (fun t => nuclearNorm (t⁻¹ • err t)) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    simpa only [nuclearNorm_zero, Function.comp_def] using (continuous_nuclearNorm.tendsto _).comp herr
  have hdiff : Tendsto (fun t => diff t / t) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    apply squeeze_zero_norm' _ hnorm
    filter_upwards [self_mem_nhdsWithin (s := Ioi (0 : ℝ)) (a := (0 : ℝ))] with t ht
    have ht' : 0 < t := ht
    rw [Real.norm_eq_abs, abs_div, abs_of_pos ht', nuclearNorm_real_smul (inv_nonneg.mpr ht'.le),
      ← div_eq_inv_mul]
    exact div_le_div_of_nonneg_right (abs_nuclearCompletionCost_sub_le Ω (X t) (X 0 + t • U)) ht'.le
  have hdiff₀ : diff 0 = 0 := by simp [diff]
  apply (hasDerivWithinAt_iff_tendsto_slope' hnot).mpr
  change Tendsto (slope diff 0) (𝓝[>] (0 : ℝ)) (𝓝 0)
  exact hdiff.congr' (Eventually.of_forall fun t => by rw [slope_def_field, hdiff₀, sub_zero, sub_zero])

/-- Along any matrix curve with a right tangent, the completion cost's
right derivative is the largest tangent pairing on the tight dual face. -/
theorem hasDerivWithinAt_nuclearCompletionCost (Ω : Set (m × n))
    {X : ℝ → Matrix m n ℂ} {U : Matrix m n ℂ}
    (hX : ∀ i j, HasDerivWithinAt (fun t => X t i j) (U i j) (Ioi 0) 0) :
    ∃ d, IsGreatest ((fun Z => pairing Z U) '' nuclearCompletionDualFace Ω (X 0)) d ∧
      HasDerivWithinAt (fun t => nuclearCompletionCost Ω (X t)) d (Ioi 0) 0 := by
  obtain ⟨d, hmax, hAff⟩ := hasDerivWithinAt_nuclearCompletionCost_affine Ω (X 0) U
  have hcurve := (hasDerivWithinAt_completionCost_difference Ω hX).fun_add hAff
  exact ⟨d, hmax, by simpa only [sub_add_cancel, zero_add] using hcurve⟩

/-- The nuclear excess has a right derivative equal to the full-mask
maximum slope minus the observed-mask maximum slope. -/
theorem hasDerivWithinAt_nuclearCompletionExcess (Ω : Set (m × n))
    {X : ℝ → Matrix m n ℂ} {U : Matrix m n ℂ}
    (hX : ∀ i j, HasDerivWithinAt (fun t => X t i j) (U i j) (Ioi 0) 0) :
    ∃ full observed,
      IsGreatest ((fun Z => pairing Z U) '' nuclearCompletionDualFace Set.univ (X 0)) full ∧
      IsGreatest ((fun Z => pairing Z U) '' nuclearCompletionDualFace Ω (X 0)) observed ∧
      HasDerivWithinAt (fun t => nuclearNorm (X t) - nuclearCompletionCost Ω (X t))
        (full - observed) (Ioi 0) 0 := by
  obtain ⟨full, hf, hF⟩ := hasDerivWithinAt_nuclearCompletionCost Set.univ hX
  obtain ⟨observed, ho, hO⟩ := hasDerivWithinAt_nuclearCompletionCost Ω hX
  exact ⟨full, observed, hf, ho, by simpa only [nuclearCompletionCost_univ] using hF.fun_sub hO⟩

example (X : Matrix (Fin 2) (Fin 2) ℂ) :=
  isCompact_nuclearCompletionDualFace ({(0, 0)} : Set (Fin 2 × Fin 2)) X

example (X : Matrix (Fin 2) (Fin 2) ℂ) :=
  convex_nuclearCompletionDualFace ({(0, 0)} : Set (Fin 2 × Fin 2)) X

example (X : Matrix (Fin 2) (Fin 2) ℂ) :=
  nuclearCompletionDualFace_nonempty ({(0, 0)} : Set (Fin 2 × Fin 2)) X

end Transformer.Grokking.FlatSpectrum.Training.Scope
