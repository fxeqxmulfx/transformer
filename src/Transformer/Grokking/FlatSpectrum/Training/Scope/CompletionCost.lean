module

public import Transformer.Grokking.FlatSpectrum.Training.Scope.MarginContinuity
public import Transformer.Grokking.FlatSpectrum.NuclearBounds

/-!
# The minimum completion cost as a continuous score

Source: `review/flat_spectrum.md`, *Descent of the worst violation*.
The minimum completion cost is attained on a compact nuclear-norm
sublevel. Translating any completion by the masked change of observed
entries bounds the change of this minimum by the nuclear norm of that
masked perturbation.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training.Scope

open Matrix Set Filter
open scoped Topology

variable {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]

/-- The smallest nuclear cost among matrices matching the observations. -/
noncomputable def nuclearCompletionCost (Ω : Set (m × n)) (X : Matrix m n ℂ) : ℝ :=
  sInf (nuclearNorm '' {Y | ∀ cell ∈ Ω, Y cell.1 cell.2 = X cell.1 cell.2})

omit [DecidableEq m] in
/-- The completion cost is at most the nuclear norm of each completion. -/
theorem nuclearCompletionCost_le (Ω : Set (m × n)) (X Y : Matrix m n ℂ)
    (hY : ∀ cell ∈ Ω, Y cell.1 cell.2 = X cell.1 cell.2) :
    nuclearCompletionCost Ω X ≤ nuclearNorm Y := by
  apply csInf_le
  · exact ⟨0, fun _ ⟨Z, _, hz⟩ => hz ▸ nuclearNorm_nonneg Z⟩
  · exact ⟨Y, hY, rfl⟩

/-- A completion with minimum nuclear norm exists for every table and mask. -/
theorem exists_nuclearCompletionCost (Ω : Set (m × n)) (X : Matrix m n ℂ) :
    ∃ Y : Matrix m n ℂ,
      (∀ cell ∈ Ω, Y cell.1 cell.2 = X cell.1 cell.2) ∧
      nuclearNorm Y = nuclearCompletionCost Ω X := by
  let S : Set (Matrix m n ℂ) := {Y | ∀ cell ∈ Ω, Y cell.1 cell.2 = X cell.1 cell.2}
  let B := {Y : Matrix m n ℂ | nuclearNorm Y ≤ nuclearNorm X}
  let K := S ∩ B
  have hentry (i : m) (j : n) : Continuous fun Y : Matrix m n ℂ => Y i j :=
    (continuous_apply j).comp (continuous_apply i)
  have hS : IsClosed S := by
    have he : S = ⋂ cell : Ω, {Y | Y cell.1.1 cell.1.2 = X cell.1.1 cell.1.2} := by
      ext Z
      simp only [S, mem_ofPred_eq, mem_iInter, Subtype.forall]
    rw [he]
    exact isClosed_iInter fun cell => isClosed_eq (hentry cell.1.1 cell.1.2) continuous_const
  have hB : IsClosed B := isClosed_le continuous_nuclearNorm continuous_const
  let box : Set (Matrix m n ℂ) :=
    Set.univ.pi fun _ => Set.univ.pi fun _ => Metric.closedBall 0 (nuclearNorm X)
  have hbox : IsCompact box :=
    isCompact_univ_pi fun _ => isCompact_univ_pi fun _ => isCompact_closedBall _ _
  have hsub : K ⊆ box := by
    intro Z hZ i _ j _
    rw [Metric.mem_closedBall, dist_zero_right]
    exact (norm_apply_le_nuclearNorm Z i j).trans hZ.2
  have hK : IsCompact K := hbox.of_isClosed_subset (hS.inter hB) hsub
  have hX : X ∈ K := ⟨fun _ _ => rfl, by
    change nuclearNorm X ≤ nuclearNorm X
    exact le_rfl⟩
  obtain ⟨Y, hY, hmin⟩ := hK.exists_isMinOn ⟨X, hX⟩ continuous_nuclearNorm.continuousOn
  refine ⟨Y, hY.1, le_antisymm ?_ (nuclearCompletionCost_le Ω X Y hY.1)⟩
  change nuclearNorm Y ≤ sInf (nuclearNorm '' S)
  have hne : (nuclearNorm '' S).Nonempty := ⟨nuclearNorm X, mem_image_of_mem _ hX.1⟩
  apply le_csInf hne
  rintro _ ⟨Z, hZ, rfl⟩
  by_cases hb : nuclearNorm Z ≤ nuclearNorm X
  · exact hmin (show Z ∈ K from ⟨hZ, hb⟩)
  · exact hY.2.trans (le_of_not_ge hb)

/-- The change in optimal completion cost is bounded by the masked
perturbation of the observed entries. -/
theorem nuclearCompletionCost_sub_le (Ω : Set (m × n)) (X Z : Matrix m n ℂ) :
    nuclearCompletionCost Ω X - nuclearCompletionCost Ω Z ≤ nuclearNorm (mask Ω (X - Z)) := by
  classical
  obtain ⟨Y, hY, hcost⟩ := exists_nuclearCompletionCost Ω Z
  let D := mask Ω (X - Z)
  have hfit (cell : m × n) (hc : cell ∈ Ω) :
      (Y + D) cell.1 cell.2 = X cell.1 cell.2 := by
    change Y cell.1 cell.2 + (if cell ∈ Ω then
      (X - Z) cell.1 cell.2 else 0) = X cell.1 cell.2
    rw [hY cell hc, ite_eq_left hc, Matrix.sub_apply]
    ring
  have hu := (nuclearCompletionCost_le Ω X (Y + D) hfit).trans (nuclearNorm_add_le Y D)
  change nuclearCompletionCost Ω X - nuclearCompletionCost Ω Z ≤ nuclearNorm D
  linarith only [hu, hcost]

/-- The minimum completion cost is continuous in the observed entries. -/
theorem continuous_nuclearCompletionCost (Ω : Set (m × n)) :
    Continuous (nuclearCompletionCost Ω : Matrix m n ℂ → ℝ) := by
  classical
  apply continuous_iff_continuousAt.mpr
  intro X
  apply Metric.tendsto_nhds.mpr
  intro ε hε
  have hm (X Y : Matrix m n ℂ) : mask Ω (X - Y) = -(mask Ω (Y - X)) := by
    ext i j
    by_cases h : (i, j) ∈ Ω <;> simp [mask, h]
  have hdiff (Y : Matrix m n ℂ) :
      |nuclearCompletionCost Ω Y - nuclearCompletionCost Ω X| ≤ nuclearNorm (mask Ω (Y - X)) := by
    apply abs_le.mpr
    constructor
    · have h := nuclearCompletionCost_sub_le Ω X Y
      rw [hm X Y, ← neg_one_smul ℂ (mask Ω (Y - X)), nuclearNorm_smul, norm_neg,
        norm_one, one_mul] at h
      linarith only [h]
    · exact nuclearCompletionCost_sub_le Ω Y X
  have hc : Continuous (fun Y : Matrix m n ℂ => nuclearNorm (mask Ω (Y - X))) :=
    continuous_nuclearNorm.comp (continuous_mask_sub Ω X)
  have he : nuclearNorm (mask Ω (X - X)) = 0 := by
    rw [sub_self]
    have hz : mask Ω (0 : Matrix m n ℂ) = 0 := by ext i j; simp [mask]
    rw [hz, nuclearNorm_zero]
  have ht := (hc.tendsto X).eventually_lt_const (show nuclearNorm (mask Ω (X - X)) < ε by rwa [he])
  filter_upwards [ht] with Y hY
  rw [Real.dist_eq]
  exact (hdiff Y).trans_lt hY

example := exists_nuclearCompletionCost (∅ : Set (Fin 2 × Fin 2)) (1 : Matrix (Fin 2) (Fin 2) ℂ)

end Transformer.Grokking.FlatSpectrum.Training.Scope
