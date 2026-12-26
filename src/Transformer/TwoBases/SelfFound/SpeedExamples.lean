module

public import Transformer.TwoBases.SelfFound.SpeedLeft
public import Transformer.TwoBases.SelfFound.SpeedZeroUnit

/-!
# The conditions of the theorems on the number of steps can be satisfied

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
many steps are needed.

The theorems of `SpeedDecay`, `SpeedDrift`, `SpeedLeft`, `SpeedLateNext`, `SpeedLateLeft` and
`SpeedLateLayer` have long lists of conditions. Here the table and the unit of `SpeedZeroUnit`
satisfy each of them, so none of the theorems is empty. The unit is at its end from the start on.
`SpeedLateNetwork` has the example for `right_after_enough_steps`, with all `194` units.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix Filter Topology
open scoped ComplexConjugate

/-- `missing_iterate_le` for the run that stays at its end. -/
example := missing_iterate_le isParts_zero isOrthogonal_denominators isOrthogonal_numerators
  layerNumbers_one (total := 98) (by norm_num) isNear_zero (isSlight_zero _) (rate := 1 / 1000000)
  (by norm_num) (by norm_num) (unit := zeroUnit)
  (fun step => by rw [iterate_zeroUnit]; exact within_zeroUnit) (first := 0)
  (by rw [missing_zeroUnit, mul_zero]) (by norm_num)

/-- `drift_le` for the same run. -/
example := drift_le isParts_zero isOrthogonal_denominators isOrthogonal_numerators
  layerNumbers_one (total := 98) (by norm_num) isNear_zero (isSlight_zero _) (rate := 1 / 1000000)
  (by norm_num) (by norm_num) (unit := zeroUnit)
  (fun step => by rw [iterate_zeroUnit]; exact within_zeroUnit) (first := 0) le_rfl
  (by rw [missing_zeroUnit]; norm_num) (by norm_num)

lemma isLate_zero : IsLate numeratorInput denominators zeroPart (fun _ => numeratorInput)
    (fun _ => formData numeratorInput denominators zeroPart) (fun _ => zeroPart) (fun _ => 0)
      fun _ => 0 :=
  ⟨Eventually.of_forall fun _ => ⟨isParts_zero, isNear_zero⟩, by simp, by simp,
    tendsto_const_nhds⟩

lemma tends_zeroUnit (rate : ℝ) : Tendsto (fun step => (dataDescend rate numeratorInput
    (formData numeratorInput denominators zeroPart))^[step] zeroUnit) atTop (𝓝 zeroUnit) := by
  simp only [iterate_zeroUnit]
  exact tendsto_const_nhds

/-- `IsLate.tends_unit` for residuals that do not change. -/
example := isLate_zero.tends_unit isOrthogonal_denominators isOrthogonal_numerators
  layerNumbers_one (rate := 1 / 1000000) (by norm_num)
  (by rw [totalSize_zeroUnit]; norm_num) isParts_zero singleWave_zero (tends_zeroUnit _)

/-- `IsLate.next` for the same residuals. -/
example := isLate_zero.next isOrthogonal_denominators isOrthogonal_numerators
  layerNumbers_one (rate := 1 / 1000000) (by norm_num)
  (by rw [totalSize_zeroUnit]; norm_num) isParts_zero singleWave_zero (tends_zeroUnit _)

lemma settled_zero (number : ℕ) : Settled (width := 1) numeratorInput denominators
    (formData numeratorInput denominators zeroPart) (fun _ => number) fun _ => zeroUnit := by
  have before (j : Fin 1) (find : Fin 1 → (ZMod 97 → ZMod 97 → ℂ) →
      (ZMod 97 → (ZMod 97)ˣ → ZMod 97 → ℂ) → ProductUnit (ZMod 97) (ZMod 97)ˣ (ZMod 97)) :
      leftOnData numeratorInput (formData numeratorInput denominators zeroPart) find j.castSucc =
        formData numeratorInput denominators zeroPart := by
    rw [Subsingleton.elim j 0]
    rfl
  have own (j : Fin 1) : trainedOnData numeratorInput (formData numeratorInput denominators
      zeroPart) (descendToTheEnd (fun _ => number) fun _ => zeroUnit) j = zeroUnit := by
    rw [trainedOnData, before, descendToTheEnd]
    exact (tends_zeroUnit _).limUnder_eq
  refine ⟨fun j => ?_, fun j => ⟨zeroPart, isParts_zero, before j _, 1, ?_⟩⟩
  · rw [own]
    unfold runOnData
    rw [before]
    exact tends_zeroUnit _
  · rw [own]
    exact singleWave_zero

/-- `layer_late` for a layer of this one unit. -/
example := layer_late (other := fun _ => numeratorInput) (gap := fun _ => 0) (settled_zero 1000000)
  isParts_zero isOrthogonal_denominators isOrthogonal_numerators layerNumbers_one sum_trace_zero
  (fun _ => by rw [totalSize_zeroUnit]; norm_num)
  (Eventually.of_forall fun _ => by rw [sub_self]; simp [featureSize]) (by simp)

/-- `norm_leftOnData_le` for the same layer, after `10000000000000` steps with the rate
`1 / 1000001`. The unit has crossed before its first step. -/
example := norm_leftOnData_le (width := 1) (total := 98) (gap := 0) (crossing := fun _ => 0)
  (stop := fun _ => 10000000000000) (number := fun _ => 1000000) (start := fun _ => zeroUnit)
  ⟨fun _ => totalSize_zeroUnit.le, fun _ => by rw [totalSize_zeroUnit]; norm_num, fun j => by
    have won := missing_eq_error (wave := denominators) (part := zeroPart) (mass := 96)
      isOrthogonal_numerators zeroUnit
    rw [missing_zeroUnit, errorGain] at won
    rw [Subsingleton.elim j 0]
    change dataError numeratorInput (formData numeratorInput denominators zeroPart) zeroUnit + _ ≤
      dataError numeratorInput (formData numeratorInput denominators zeroPart) 0
    linarith, fun _ => by rw [totalSize_zeroUnit]; norm_num⟩
  isParts_zero isOrthogonal_denominators isOrthogonal_numerators layerNumbers_one (by norm_num)
  sum_trace_zero le_rfl (by rw [sub_self]; simp [featureSize]) (by
    obtain ⟨large, below⟩ := growth_facts (total := 98) (by norm_num)
    have positive : 0 < growthOf (reachOf 98 5) := by linarith
    rw [beginOf, zero_mul, zero_add, pow_one, mul_one_div, div_mul_eq_mul_div,
      div_le_one₀ (by positivity)]
    calc growthOf (reachOf 98 5) * reachOf 98 5 ^ 3
        ≤ growthOf (reachOf 98 5) * growthOf (reachOf 98 5) := by gcongr
      _ = growthOf (reachOf 98 5) ^ 2 := by ring
      _ ≤ growthOf (reachOf 98 5) ^ 196 := pow_le_pow_right₀ (by linarith) (by norm_num))

end Transformer.TwoBases.SelfFound
