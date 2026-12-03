module

public import Transformer.Grokking.FlatSpectrum.Training.Scope.CompletionCost
public import Transformer.Grokking.FlatSpectrum.DualCertificate

/-!
# The compact dual set of a nuclear completion

Source: `review/flat_spectrum.md`, *Right slopes of the nuclear
budgets*, using the minimum completion certificate from Theorem A.
The completion cost is the maximum pairing with contractions supported
on the observed cells. The set of these contractions is compact.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training.Scope

open Matrix Finset Set

variable {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]

/-- Contractions that pair only with the observed entries. -/
def nuclearCompletionDualSet (Ω : Set (m × n)) : Set (Matrix m n ℂ) :=
  {Z | IsContraction Z ∧ ∀ i j, (i, j) ∉ Ω → Z i j = 0}

omit [DecidableEq m] [DecidableEq n] in
/-- A supported dual matrix pairs equally with tables that agree on
its mask. -/
theorem pairing_eq_of_supported {Ω : Set (m × n)} {Z X Y : Matrix m n ℂ}
    (hs : ∀ i j, (i, j) ∉ Ω → Z i j = 0)
    (hXY : ∀ cell ∈ Ω, X cell.1 cell.2 = Y cell.1 cell.2) :
    pairing Z X = pairing Z Y := by
  unfold pairing
  rw [trace_conjTranspose_mul, trace_conjTranspose_mul]
  congr 1
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  by_cases hij : (i, j) ∈ Ω
  · rw [hXY (i, j) hij]
  · rw [hs i j hij, star_zero, zero_mul, zero_mul]

/-- Every contraction supported on the observations pairs with the
input at most as much as the minimum completion costs. -/
theorem pairing_le_nuclearCompletionCost (Ω : Set (m × n)) {Z : Matrix m n ℂ}
    (hZ : Z ∈ nuclearCompletionDualSet Ω) (X : Matrix m n ℂ) :
    pairing Z X ≤ nuclearCompletionCost Ω X := by
  obtain ⟨Y, hY, he⟩ := exists_nuclearCompletionCost Ω X
  rw [← pairing_eq_of_supported hZ.2 hY, ← he]
  exact (Complex.re_le_norm _).trans (norm_trace_le_nuclearNorm hZ.1 Y)

/-- The supported contraction pairing attains the exact completion cost. -/
theorem nuclearCompletionCost_isGreatest_pairing (Ω : Set (m × n)) (X : Matrix m n ℂ) :
    IsGreatest ((fun Z => pairing Z X) '' nuclearCompletionDualSet Ω) (nuclearCompletionCost Ω X) := by
  obtain ⟨Y, hY, he⟩ := exists_nuclearCompletionCost Ω X
  have hmin : IsMinOn nuclearNorm {W | ∀ cell ∈ Ω, W cell.1 cell.2 = Y cell.1 cell.2} Y := by
    intro Z hZ
    rw [he]
    exact nuclearCompletionCost_le Ω X Z (fun cell hc => (hZ cell hc).trans (hY cell hc))
  obtain ⟨Z, hs, hZ, htr⟩ := exists_isContraction_of_isMinOn hmin
  refine ⟨⟨Z, ⟨hZ, hs⟩, ?_⟩, ?_⟩
  · change pairing Z X = nuclearCompletionCost Ω X
    rw [← pairing_eq_of_supported hs hY, pairing, htr, Complex.ofReal_re, he]
  · rintro _ ⟨Z', hZ', rfl⟩
    exact pairing_le_nuclearCompletionCost Ω hZ' X

omit [DecidableEq m] in
private theorem norm_entry_le_one_of_contraction {Z : Matrix m n ℂ} (hZ : IsContraction Z)
    (i : m) (j : n) : ‖Z i j‖ ≤ 1 := by
  have h := (isContraction_iff_sum_norm_sq_le.mp hZ) (Pi.single j 1)
  have hr : (∑ k, ‖(Pi.single j 1 : n → ℂ) k‖ ^ 2) = 1 := by
    rw [sum_eq_single j]
    · simp
    · intro k _ hk
      simp [hk]
    · simp
  rw [hr, mulVec_single] at h
  simp only [MulOpposite.op_one, one_smul, col_apply] at h
  have hi : ‖Z i j‖ ^ 2 ≤ ∑ k, ‖Z k j‖ ^ 2 :=
    single_le_sum (fun k _ => sq_nonneg (‖Z k j‖)) (mem_univ i)
  nlinarith only [hi.trans h, norm_nonneg (Z i j)]

omit [DecidableEq m] in
/-- The dual set is closed by the contraction inequalities and support
equations. Each entry is in the closed complex unit disk. -/
theorem isCompact_nuclearCompletionDualSet (Ω : Set (m × n)) :
    IsCompact (nuclearCompletionDualSet Ω) := by
  let box : Set (Matrix m n ℂ) := Set.univ.pi fun _ => Set.univ.pi fun _ => Metric.closedBall 0 1
  have hc : IsCompact box :=
    isCompact_univ_pi fun _ => isCompact_univ_pi fun _ => isCompact_closedBall _ _
  refine hc.of_isClosed_subset ?_ ?_
  · have he : nuclearCompletionDualSet Ω =
        (⋂ X : Matrix m n ℂ, {Z | pairing Z X ≤ nuclearNorm X}) ∩
        ⋂ cell : (Ωᶜ : Set (m × n)), {Z | Z cell.1.1 cell.1.2 = 0} := by
      ext Z
      simp only [nuclearCompletionDualSet, mem_ofPred_eq, mem_inter_iff, mem_iInter, Subtype.forall]
      constructor
      · rintro ⟨hZ, hs⟩
        exact ⟨fun X => (Complex.re_le_norm _).trans (norm_trace_le_nuclearNorm hZ X),
          fun cell hcell => hs cell.1 cell.2 hcell⟩
      · rintro ⟨hp, hs⟩
        exact ⟨isContraction_of_re_trace_le hp, fun i j hij => hs (i, j) hij⟩
    rw [he]
    exact (isClosed_iInter fun X => isClosed_le (continuous_pairing continuous_id continuous_const)
      continuous_const).inter (isClosed_iInter fun cell => isClosed_eq
        ((continuous_apply cell.1.2).comp (continuous_apply cell.1.1)) continuous_const)
  · intro Z hZ i _ j _
    rw [Metric.mem_closedBall, dist_zero_right]
    exact norm_entry_le_one_of_contraction hZ.1 i j

/-- The full mask fixes every entry, so its completion cost is the
nuclear norm of the input. -/
theorem nuclearCompletionCost_univ (X : Matrix m n ℂ) :
    nuclearCompletionCost Set.univ X = nuclearNorm X := by
  obtain ⟨Y, hY, he⟩ := exists_nuclearCompletionCost Set.univ X
  have h : Y = X := Matrix.ext fun i j => hY (i, j) (Set.mem_univ _)
  rw [h] at he
  exact he.symm

/-- The exact completion cost is nonexpansive in the full nuclear norm.
The bound holds with a fixed mask and all possible optimal completions. -/
theorem abs_nuclearCompletionCost_sub_le (Ω : Set (m × n)) (X Y : Matrix m n ℂ) :
    |nuclearCompletionCost Ω X - nuclearCompletionCost Ω Y| ≤ nuclearNorm (X - Y) := by
  have hstep (A B : Matrix m n ℂ) :
      nuclearCompletionCost Ω A - nuclearCompletionCost Ω B ≤ nuclearNorm (A - B) := by
    obtain ⟨Z, hZ, he⟩ := (nuclearCompletionCost_isGreatest_pairing Ω A).1
    have hle := pairing_le_nuclearCompletionCost Ω hZ B
    rw [← he]
    calc
      _ ≤ pairing Z A - pairing Z B := sub_le_sub_left hle _
      _ = pairing Z (A - B) := (pairing_sub_right _ _ _).symm
      _ ≤ _ := (Complex.re_le_norm _).trans (norm_trace_le_nuclearNorm hZ.1 _)
  refine abs_le.mpr ⟨?_, hstep X Y⟩
  have h := hstep Y X
  rw [← neg_sub X Y, ← neg_one_smul ℂ (X - Y), nuclearNorm_smul, norm_neg, norm_one, one_mul] at h
  linarith only [h]

example := isCompact_nuclearCompletionDualSet ({(0, 0)} : Set (Fin 2 × Fin 2))

end Transformer.Grokking.FlatSpectrum.Training.Scope
