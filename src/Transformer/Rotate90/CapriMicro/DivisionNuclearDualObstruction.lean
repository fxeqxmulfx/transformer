module

public import Transformer.Rotate90.CapriMicro.DivisionNuclearPhaseDual

/-!
# A single full contraction in a phase obstruction

Source: `review/flat_spectrum.md`, *Dual feasibility for the exact nuclear slope*.
All full-contraction rows in a convex obstruction can be averaged
into one tight full contraction. The residual weights belong to the
finite family of other active scores.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Set Matrix Grokking.AdamW
open Grokking.FlatSpectrum.Training
open Grokking.FlatSpectrum.Training.Scope

/-- The obstruction is equivalent to a single tight full contraction
and nonnegative weights of total one, including its own weight. -/
theorem division_nuclearPhaseObstruction_iff {I : Type*} [Fintype I]
    (X Z : Matrix Token (Fin 96) ℂ) {p : ℕ} (V : Fin p → Matrix Token (Fin 96) ℂ)
    (other : I → Fin p → ℝ) :
    ¬Disjoint (convexHull ℝ (divisionNuclearPhaseSlopeRows X Z V other)) {x | ∀ j, x j ≤ 0} ↔
      ∃ W ∈ nuclearCompletionDualFace Set.univ X, ∃ (a : I → ℝ) (b : ℝ),
        (∀ i, 0 ≤ a i) ∧ 0 ≤ b ∧ (∑ i, a i) + b = 1 ∧
        ∀ j, (∑ i, a i * other i j) + b * (pairing Z (V j) - pairing W (V j)) ≤ 0 := by
  let face := nuclearCompletionDualFace Set.univ X
  let row (W : Matrix Token (Fin 96) ℂ) (j : Fin p) := pairing Z (V j) - pairing W (V j)
  let C := row '' face
  have hc : Convex ℝ C := by
    rintro _ ⟨U, hU, rfl⟩ _ ⟨W, hW, rfl⟩ a b ha hb hab
    refine ⟨a • U + b • W, convex_nuclearCompletionDualFace _ X hU hW ha hb hab, ?_⟩
    ext j
    change pairing Z (V j) - pairing (a • U + b • W) (V j) =
      a * (pairing Z (V j) - pairing U (V j)) + b * (pairing Z (V j) - pairing W (V j))
    rw [pairing_add_left, pairing_smul_left, pairing_smul_left]
    have hconst : a * pairing Z (V j) + b * pairing Z (V j) = pairing Z (V j) := by
      rw [← add_mul, hab, one_mul]
    linarith only [hconst]
  have hne : C.Nonempty := (nuclearCompletionDualFace_nonempty _ X).image row
  rw [Set.not_disjoint_iff]
  constructor
  · rintro ⟨x, hx, hn⟩
    obtain ⟨y, a, b, hy, ha, hb, hs, hEq⟩ := (mem_convexHull_range_union_iff other hc hne x).mp hx
    obtain ⟨W, hW, rfl⟩ := hy
    refine ⟨W, hW, a, b, ha, hb, hs, fun j => ?_⟩
    have h := congrArg (fun v : Fin p → ℝ => v j) hEq
    have hj := hn j
    rw [← h] at hj
    simpa only [Pi.add_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, row] using hj
  · rintro ⟨W, hW, a, b, ha, hb, hs, hle⟩
    let x := (∑ i, a i • other i) + b • row W
    refine ⟨x, (mem_convexHull_range_union_iff other hc hne x).mpr
      ⟨row W, a, b, mem_image_of_mem _ hW, ha, hb, hs, rfl⟩, ?_⟩
    intro j
    simpa only [x, Pi.add_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, row] using hle j

example (X Z : Matrix Token (Fin 96) ℂ) :
    ¬Disjoint (convexHull ℝ (divisionNuclearPhaseSlopeRows X Z
      (fun _ : Fin 1 => 0) (fun (_ : Unit) _ => 0))) {x | ∀ j, x j ≤ 0} := by
  obtain ⟨W, hW⟩ := nuclearCompletionDualFace_nonempty Set.univ X
  exact (division_nuclearPhaseObstruction_iff X Z (fun _ : Fin 1 => 0) (fun (_ : Unit) _ => 0)).mpr
    ⟨W, hW, fun _ => 0, 1, fun _ => le_rfl, zero_le_one, by simp, by simp [pairing_zero_right]⟩

end Transformer.Rotate90.CapriMicro
