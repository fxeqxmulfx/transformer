module

public import Transformer.Rotate90.CapriMicro.DivisionCycleOrbitMeans
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

/-!
# Training-row span from scheduled batches

Source: `review/flat_spectrum.md`, *From batches to individual training rows*.
Replacing an incidence column by the batch length divided by a common
divisor lets a determinant modulo two witness the span over the reals.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset
open scoped BigOperators

/-- Counts of training positions, with one column replaced by the batch
length divided by a common divisor. -/
def divisionScaledBatchIncidence {I : Type*} [DecidableEq I]
    (positions : I → List I) (last : I) (divisor : ℕ) : Matrix I I ℤ :=
  fun j i => if i = last then Int.ofNat ((positions j).length / divisor)
    else ↑((positions j).count i)

private theorem batch_sum_eq_incidence {I E : Type*} [Fintype I] [DecidableEq I]
    [AddCommGroup E] [Module ℝ E] (f : I → E) (positions : List I) :
    (positions.map f).sum = ∑ i, (positions.count i : ℝ) • f i := by
  induction positions with
  | nil => simp
  | cons a l ih =>
    have hcount (i : I) : ((a :: l).count i : ℝ) • f i =
        (l.count i : ℝ) • f i + (if a = i then f i else 0) := by
      by_cases h : a = i
      · subst i
        rw [List.count_cons_self, Nat.cast_add, add_smul, Nat.cast_one, one_smul, ite_eq_left rfl]
      · rw [List.count_cons_of_ne h, ite_eq_right h, add_zero]
    simp_rw [List.map_cons, List.sum_cons, ih, hcount, sum_add_distrib]
    rw [sum_ite_eq, ite_eq_left (mem_univ a), add_comm]

private theorem batch_sum_eq_scaled_incidence {I E : Type*} [Fintype I] [DecidableEq I]
    [AddCommGroup E] [Module ℝ E] (f : I → E) (positions : I → List I)
    (last : I) (divisor : ℕ) (j : I) (hdiv : divisor ∣ (positions j).length) :
    (∑ i, (Int.castRingHom ℝ).mapMatrix (divisionScaledBatchIncidence positions last divisor) j i •
      (if i = last then (divisor : ℝ) • f last else f i - f last)) =
      ((positions j).map f).sum := by
  let n (i : I) : ℝ := (positions j).count i
  have hn : (∑ i, n i) = ((positions j).length : ℝ) := by
    have h := batch_sum_eq_incidence (fun _ : I => (1 : ℝ)) (positions j)
    simpa [n, List.map_const, List.sum_replicate] using h.symm
  have hlength : (((positions j).length / divisor : ℕ) : ℝ) * (divisor : ℝ) =
      ((positions j).length : ℝ) := by
    exact_mod_cast Nat.div_mul_cancel hdiv
  rw [batch_sum_eq_incidence, ← sum_erase_add univ _ (mem_univ last),
    ← sum_erase_add univ _ (mem_univ last)]
  have hrows :
      (∑ i ∈ univ.erase last,
          (Int.castRingHom ℝ).mapMatrix (divisionScaledBatchIncidence positions last divisor) j i •
            (if i = last then (divisor : ℝ) • f last else f i - f last)) =
        ∑ i ∈ univ.erase last, n i • (f i - f last) := by
    refine sum_congr rfl fun i hi => ?_
    simp [divisionScaledBatchIncidence, (mem_erase.mp hi).1, n]
  rw [hrows]
  have hdiag : (Int.castRingHom ℝ).mapMatrix
      (divisionScaledBatchIncidence positions last divisor) j last =
        (((positions j).length / divisor : ℕ) : ℝ) := by
    rw [RingHom.mapMatrix_apply, Matrix.map_apply]
    unfold divisionScaledBatchIncidence
    rw [ite_eq_left rfl]
    exact Int.cast_natCast _
  rw [hdiag, ite_eq_left rfl, smul_smul, hlength]
  change (∑ i ∈ univ.erase last, n i • (f i - f last)) + ((positions j).length : ℝ) • f last =
    (∑ i ∈ univ.erase last, n i • f i) + n last • f last
  rw [← hn, ← sum_erase_add univ n (mem_univ last)]
  simp_rw [smul_sub, sum_sub_distrib, ← sum_smul, add_smul]
  abel

/-- A nonzero determinant modulo two of the scaled incidence of a square
selection of batches puts each individual row in their real linear span. -/
theorem division_row_mem_span_of_scaled_incidence {I E : Type*} [Fintype I] [DecidableEq I]
    [AddCommGroup E] [Module ℝ E] (f : I → E) (positions : I → List I)
    (last : I) {divisor : ℕ} (hd : 0 < divisor) (hdiv : ∀ j, divisor ∣ (positions j).length)
    (hdet : ((Int.castRingHom (ZMod 2)).mapMatrix
      (divisionScaledBatchIncidence positions last divisor)).det ≠ 0) (i : I) :
    f i ∈ Submodule.span ℝ (Set.range fun j => ((positions j).map f).sum) := by
  let A := divisionScaledBatchIncidence positions last divisor
  let B := (Int.castRingHom ℝ).mapMatrix A
  have hA : A.det ≠ 0 := by
    intro h
    apply hdet
    change ((Int.castRingHom (ZMod 2)).mapMatrix A).det = 0
    rw [← RingHom.map_det, h, map_zero]
  have hB : B.det ≠ 0 := by
    dsimp only [B]
    rw [← RingHom.map_det]
    change (↑A.det : ℝ) ≠ 0
    exact_mod_cast hA
  have hsurj := Matrix.vecMul_surjective_iff_isUnit.mpr
    ((Matrix.isUnit_iff_isUnit_det B).mpr (isUnit_iff_ne_zero.mpr hB))
  let f' (j : I) := if j = last then (divisor : ℝ) • f last else f j - f last
  let S := Submodule.span ℝ (Set.range fun j => ((positions j).map f).sum)
  have hrow (j : I) : f' j ∈ S := by
    obtain ⟨q, hq⟩ := hsurj (Pi.single j 1)
    have hlin : ∑ k, q k • ((positions k).map f).sum = f' j := by
      have hsum (k : I) : ((positions k).map f).sum = ∑ l, B k l • f' l :=
        (batch_sum_eq_scaled_incidence f positions last divisor k (hdiv k)).symm
      simp_rw [hsum, smul_sum, smul_smul]
      rw [sum_comm]
      simp_rw [← sum_smul]
      change ∑ l, Matrix.vecMul q B l • f' l = f' j
      change Matrix.vecMul q B = Pi.single j 1 at hq
      rw [hq]
      simp [Pi.single_apply, ite_smul]
    rw [← hlin]
    exact Submodule.sum_mem S fun k _ => S.smul_mem _ (Submodule.subset_span ⟨k, rfl⟩)
  have hlast : f last ∈ S := by
    have h := S.smul_mem ((divisor : ℝ)⁻¹) (hrow last)
    have hd' : (divisor : ℝ) ≠ 0 := by exact_mod_cast hd.ne'
    simpa only [f', ite_eq_left rfl, smul_smul, inv_mul_cancel₀ hd', one_smul] using h
  by_cases h : i = last
  · simpa only [h] using hlast
  · have hi := S.add_mem (hrow i) hlast
    simpa only [f', ite_eq_right h, sub_add_cancel] using hi

/-- To use singleton training gradients in the signed steering theorem,
it suffices to find a nonsingular scaled incidence minor among the
eventual sampler phases. Each batch may have its own length. -/
theorem division_trainingGradient_span_le_of_scaled_incidence {I : Type*} [Fintype I] [DecidableEq I]
    (w : Weights 8 16 4) (slot : I → Fin 9312) (batch : ℕ → List (Fin 9312))
    (phase : I → ℕ) (positions : I → List I) (last : I) {divisor : ℕ} (hd : 0 < divisor)
    (hbatch : ∀ j, batch (phase j) = (positions j).map slot)
    (hdiv : ∀ j, divisor ∣ (positions j).length)
    (hdet : ((Int.castRingHom (ZMod 2)).mapMatrix
      (divisionScaledBatchIncidence positions last divisor)).det ≠ 0) :
    Submodule.span ℝ (Set.range (fun j i => divisionBatchGradient 0 w [slot j] i)) ≤
      Submodule.span ℝ (Set.range (fun t i => divisionBatchGradient 0 w (batch t) i)) := by
  let F (j : I) : Weights 8 16 4 := fun i => divisionBatchGradient 0 w [slot j] i
  let S := Submodule.span ℝ (Set.range (fun t i => divisionBatchGradient 0 w (batch t) i))
  have hsum (j : I) : ((positions j).map F).sum =
      ((positions j).length : ℝ) • (fun i => divisionBatchGradient 0 w (batch (phase j)) i) := by
    funext i
    have happly (l : List I) : ((l.map F).sum : Weights 8 16 4) i =
        (l.map (fun k => F k i)).sum := by
      induction l with
      | nil => simp
      | cons a l ih => simp only [List.map_cons, List.sum_cons, Pi.add_apply, ih]
    rw [happly, Pi.smul_apply, smul_eq_mul, divisionBatchGradient_eq_batchMean,
      hbatch, divisionBatchMean, List.length_map, List.map_map]
    cases h : positions j with
    | nil => simp
    | cons a l =>
      rw [mul_div_cancel₀]
      · rfl
      · exact_mod_cast List.length_pos_of_mem (List.mem_cons_self (a := a) (l := l)) |>.ne'
  have hle : Submodule.span ℝ (Set.range fun j => ((positions j).map F).sum) ≤ S :=
    Submodule.span_le.mpr (by
      rintro _ ⟨j, rfl⟩
      change ((positions j).map F).sum ∈ S
      rw [hsum]
      exact S.smul_mem _ (Submodule.subset_span ⟨phase j, rfl⟩))
  apply Submodule.span_le.mpr
  rintro _ ⟨j, rfl⟩
  exact hle (division_row_mem_span_of_scaled_incidence F positions last hd hdiv hdet j)

private def triangleBatches (i : Fin 3) : List (Fin 3) :=
  if i = 0 then [0, 1] else if i = 1 then [0, 2] else [1, 2]

private theorem triangleBatches_det :
    ((Int.castRingHom (ZMod 2)).mapMatrix
      (divisionScaledBatchIncidence triangleBatches 2 2)).det ≠ 0 := by
  rw [Matrix.det_fin_three]
  decide

private theorem triangleBatches_length (i : Fin 3) : 2 ∣ (triangleBatches i).length := by
  fin_cases i <;> decide

example : ((2 : Fin 3).val : ℝ) ∈ Submodule.span ℝ
    (Set.range fun j => ((triangleBatches j).map fun i => (i.val : ℝ)).sum) :=
  division_row_mem_span_of_scaled_incidence (fun i : Fin 3 => (i.val : ℝ))
    triangleBatches 2 (by decide) triangleBatches_length triangleBatches_det 2

example (w : Weights 8 16 4) :
    let slot (i : Fin 3) : Fin 9312 := i.castLE (by decide)
    let batch (t : ℕ) := (triangleBatches ⟨t % 3, Nat.mod_lt _ (by decide)⟩).map slot
    Submodule.span ℝ (Set.range (fun j i => divisionBatchGradient 0 w [slot j] i)) ≤
      Submodule.span ℝ (Set.range (fun t i => divisionBatchGradient 0 w (batch t) i)) := by
  dsimp only
  apply division_trainingGradient_span_le_of_scaled_incidence w _ _ Fin.val triangleBatches 2
    (by decide) _ triangleBatches_length triangleBatches_det
  intro j
  simp only [Nat.mod_eq_of_lt j.isLt, Fin.eta]

end Transformer.Rotate90.CapriMicro
