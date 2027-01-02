module

public import Transformer.Rotate90.CapriNanoVersionTwo.BasisEnergy
public import Mathlib.Data.Finset.Powerset
public import Mathlib.Data.Finset.Lattice.Fold

/-!
# Convexity of the energy in the leading Fourier pairs

Source `experiments/capri_nano/basis_growth.md`, §4, equations (8)–(10).
The selected pairs may change at every table. A finite average of
translations preserves convexity. A separate bound handles the actual
nonlinear displacement in a fixed-rate addition step.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

/-- Basis growth note (8). All selections of the requested size. -/
def basisChoices (count : Fin 49) : Finset (Finset BasisFrequency) :=
  Finset.univ.powersetCard count.val

/-- Basis growth note (8). The sizes include zero and all 48 pairs. -/
theorem basisChoicesNonempty (count : Fin 49) : (basisChoices count).Nonempty := by
  rw [basisChoices, Finset.powersetCard_nonempty, Finset.card_univ, Fintype.card_fin]
  exact Nat.le_of_lt_succ count.isLt

/-- Basis growth note (8). Maximum power over selections of a prescribed size. -/
noncomputable def leadingPower (count : Fin 49) (table : AdditionTable) : ℝ :=
  (basisChoices count).sup' (basisChoicesNonempty count)
    (fun selection => selectedPower selection table)

/-- Basis growth note (8). Attainment needs no rule for ties. -/
theorem leadingPowerAttained (count : Fin 49) (table : AdditionTable) :
    ∃ selection ∈ basisChoices count, leadingPower count table = selectedPower selection table :=
  Finset.exists_mem_eq_sup' (basisChoicesNonempty count)
    (fun selection => selectedPower selection table)

/-- Basis growth note (8). The maximum bounds every selection, including
an earlier leading set that has since lost rank. -/
theorem selectedPowerBound {count : Fin 49} {selection : Finset BasisFrequency}
    (chosen : selection ∈ basisChoices count) (table : AdditionTable) :
    selectedPower selection table ≤ leadingPower count table :=
  Finset.le_sup' (fun choice => selectedPower choice table) chosen

example := selectedPowerBound (count := 1) (selection := {31})
  (by simp [basisChoices]) (fun token _ => (token.val : ℝ))

/-- Basis growth note (8). The leaders at a mixture give a common
selection on both endpoints. Bounding those two powers by their own
maxima proves convexity even where two pairs exchange rank. -/
theorem leadingPowerConvex (count : Fin 49) :
    ConvexOn ℝ Set.univ (leadingPower count) := by
  refine ⟨convex_univ, ?_⟩
  intro first _ second _ left right leftBound rightBound unit
  obtain ⟨selection, chosen, attaining⟩ :=
    leadingPowerAttained count (left • first + right • second)
  rw [attaining]
  apply le_trans ((selectedPowerConvex selection).2 (Set.mem_univ first)
    (Set.mem_univ second) leftBound rightBound unit)
  simp only [smul_eq_mul]
  exact add_le_add (mul_le_mul_of_nonneg_left (selectedPowerBound chosen first) leftBound)
    (mul_le_mul_of_nonneg_left (selectedPowerBound chosen second) rightBound)

/-- Basis growth note (9). Finite nonnegative smoothing. The same shifts
and masses are used at all evaluation points. -/
theorem translatedLeadingPowerConvex {Sample : Type*} [Fintype Sample]
    (count : Fin 49) (shift : Sample → AdditionTable) (mass : Sample → ℝ)
    (nonnegative : ∀ sample, 0 ≤ mass sample) :
    ConvexOn ℝ Set.univ
      (fun table => ∑ sample, mass sample * leadingPower count (table + shift sample)) := by
  refine ⟨convex_univ, ?_⟩
  intro first _ second _ left right leftBound rightBound unit
  simp only [smul_eq_mul, Finset.mul_sum]
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_le_sum
  intro sample _
  have shifted : left • (first + shift sample) + right • (second + shift sample) =
      left • first + right • second + shift sample := by
    rw [smul_add, smul_add, add_add_add_comm, ← add_smul, unit, one_smul]
  have bound := (leadingPowerConvex count).2
    (Set.mem_univ (first + shift sample)) (Set.mem_univ (second + shift sample))
    leftBound rightBound unit
  rw [shifted, smul_eq_mul, smul_eq_mul] at bound
  apply le_trans (mul_le_mul_of_nonneg_left bound (nonnegative sample))
  exact le_of_eq (by ring)

example := translatedLeadingPowerConvex 4
  (fun sample : Fin 2 => fun token _ => (sample.val : ℝ) * token.val)
  (fun _ => 1 / 2) (by intro sample; norm_num)

/-- Basis growth note (10). The actual power change is the sum of
the signed tangent, the power of the motion and the rank-switch gain. -/
theorem leadingPowerChange (count : Fin 49) (table motion : AdditionTable) :
    ∃ selection ∈ basisChoices count,
      leadingPower count table = selectedPower selection table ∧
      0 ≤ leadingPower count (table + motion) - selectedPower selection (table + motion) ∧
      leadingPower count (table + motion) - leadingPower count table =
        selectedWork selection table motion + selectedPower selection motion +
          (leadingPower count (table + motion) - selectedPower selection (table + motion)) := by
  obtain ⟨selection, chosen, attaining⟩ := leadingPowerAttained count table
  refine ⟨selection, chosen, attaining, sub_nonneg.mpr (selectedPowerBound chosen _), ?_⟩
  rw [attaining, selectedPowerChange]
  ring

/-- Basis growth note (10). Only the tangent term can be negative.
Here the motion is computed from the actual tied training gradient. -/
theorem additionLeadingPowerProgress (count : Fin 49) (rate : ℝ)
    (training : AdditionTraining) (weight : AdditionWeights) :
    ∃ selection ∈ basisChoices count,
      leadingPower count (additionTable weight) = selectedPower selection (additionTable weight) ∧
      selectedWork selection (additionTable weight) (additionTableStep rate training weight) ≤
        leadingPower count (additionTable (weight - rate • gradient (additionLoss training) weight)) -
          leadingPower count (additionTable weight) := by
  rw [additionTableStepIdentity]
  obtain ⟨selection, chosen, attaining, gain, change⟩ :=
    leadingPowerChange count (additionTable weight) (additionTableStep rate training weight)
  refine ⟨selection, chosen, attaining, ?_⟩
  rw [change]
  exact le_trans (le_add_of_nonneg_right (selectedPowerNonnegative _ _))
    (le_add_of_nonneg_right gain)

example := additionLeadingPowerProgress 4 (1 / 10) (fun _ => (1, 2)) 0

end Transformer.Rotate90.CapriNanoVersionTwo
