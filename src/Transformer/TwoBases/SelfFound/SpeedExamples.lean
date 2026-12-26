module

public import Transformer.TwoBases.SelfFound.DescentFinite
public import Transformer.TwoBases.SelfFound.SpeedLeft
public import Transformer.TwoBases.SelfFound.SpeedZeroUnit

/-!
# The conditions of the theorems on the number of steps can be satisfied

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
many steps are needed.

The theorems of `SpeedDecay`, `SpeedDrift`, `SpeedLeft`, `SpeedLateNext`, `SpeedLateLeft` and
`SpeedLateLayer` and `layer_of_ends` of `DescentFinite` have long lists of conditions. Here the
table of `SpeedZeroUnit` satisfies each of them, so none of the theorems is empty.

In the first two examples the unit is `largeUnit`, whose first function is a tenth too large, so it
has something to win and its run moves. In the others it is `zeroUnit`, which is at its end from the
start on, with exact features and residuals. The instance that counts for these is `ae_enough_steps`
of `SpeedLateNetwork`: it uses them for almost every start of all `194` units, where the second
layer reads features that are not exact. The example for `right_after_enough_steps` is there too.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix Filter Topology
open scoped ComplexConjugate

section Large

/-- `zeroUnit` with a first function that is a tenth too large. -/
noncomputable def largeUnit : ProductUnit (ZMod 97) (ZMod 97)ˣ (ZMod 97) :=
  (Pi.single 0 (11 / 10), fun _ => 1, Pi.single 0 1)

lemma roleSize_largeUnit : roleSize largeUnit = ![121 / 100, 96, 1] := by
  obtain ⟨-, two, three⟩ := size_zeroUnit
  have one : size (Pi.single 0 (11 / 10) : ZMod 97 → ℂ) ^ 2 = 121 / 100 := by
    rw [size_sq, sum_eq_single 0 (fun other _ differ => by rw [Pi.single_eq_of_ne differ]; simp)
      (by simp), Pi.single_eq_same]
    norm_num
  rw [roleSize, show size largeUnit.1 ^ 2 = _ from one, show size largeUnit.2.1 ^ 2 = _ from two,
    show size largeUnit.2.2 ^ 2 = _ from three]

lemma totalSize_largeUnit : totalSize largeUnit = 9821 / 100 := by
  rw [totalSize, roleSize_largeUnit]
  norm_num [Fin.sum_univ_three]

/-- It has something to win. -/
lemma missing_largeUnit : missing divisorWave zeroPart 96 largeUnit = 12 / 25 := by
  have volume : volume3 largeUnit ^ 2 = 121 / 100 * 96 * 1 := by
    have sizes := roleSize_largeUnit
    have one : size largeUnit.1 ^ 2 = _ := congrFun sizes 0
    have two : size largeUnit.2.1 ^ 2 = _ := congrFun sizes 1
    have three : size largeUnit.2.2 ^ 2 = _ := congrFun sizes 2
    rw [volume3, mul_pow, mul_pow, one, two, three]
    rfl
  have reads : correlation (formTable divisorWave zeroPart) largeUnit = 96 * (11 / 10) := by
    have count : Nat.totient 97 = 96 := Nat.totient_prime (by decide)
    simp [correlation, formTable_zero, largeUnit, Pi.single_apply, ite_and, count]
  rw [missing, volume, reads]
  norm_num

lemma fits_largeUnit : FitsRate 1 5 10000000 largeUnit := by
  refine ⟨by rw [totalSize_largeUnit]; norm_num, fun role other differ => ?_⟩
  rw [totalSize_largeUnit, roleSize_largeUnit]
  fin_cases role <;> fin_cases other <;> first | exact absurd rfl differ | norm_num [abs]

lemma within_largeUnit (step : ℕ) : Within (reachOf (9821 / 100) 5)
    (vectorsOf ((dataDescend (1 / ((10000000 : ℕ) + 1)) numeratorInput
      (formData numeratorInput divisorWave zeroPart))^[step] largeUnit)) := by
  rw [← totalSize_largeUnit]
  exact (fits_largeUnit.run isParts_zero isOrthogonal_divisorWave isOrthogonal_numerators
    (by norm_num) (by norm_num)).2.1 step

/-- `missing_iterate_le` for a run that has `0.48` to win. -/
example := missing_iterate_le isParts_zero isOrthogonal_divisorWave isOrthogonal_numerators
  layerNumbers_one (total := 9821 / 100) (by norm_num) isNear_zero (isSlight_zero _)
  (rate := 1 / ((10000000 : ℕ) + 1)) (by norm_num) (by norm_num) within_largeUnit
  (first := 12 / 25) (by rw [missing_largeUnit, one_mul]) (by norm_num)

/-- `drift_le` for the same run. -/
example := drift_le isParts_zero isOrthogonal_divisorWave isOrthogonal_numerators
  layerNumbers_one (total := 9821 / 100) (by norm_num) isNear_zero (isSlight_zero _)
  (rate := 1 / ((10000000 : ℕ) + 1)) (by norm_num) (by norm_num) within_largeUnit
  (first := 1) zero_le_one (by rw [missing_largeUnit]; norm_num) (by norm_num)

end Large

lemma isLate_zero : IsLate numeratorInput divisorWave zeroPart (fun _ => numeratorInput)
    (fun _ => formData numeratorInput divisorWave zeroPart) (fun _ => zeroPart) (fun _ => 0)
      fun _ => 0 :=
  ⟨Eventually.of_forall fun _ => ⟨isParts_zero, isNear_zero⟩, by simp, by simp,
    tendsto_const_nhds⟩

lemma tends_zeroUnit (rate : ℝ) : Tendsto (fun step => (dataDescend rate numeratorInput
    (formData numeratorInput divisorWave zeroPart))^[step] zeroUnit) atTop (𝓝 zeroUnit) := by
  simp only [iterate_zeroUnit]
  exact tendsto_const_nhds

/-- `IsLate.tends_unit` for residuals that do not change. -/
example := isLate_zero.tends_unit isOrthogonal_divisorWave isOrthogonal_numerators
  layerNumbers_one (rate := 1 / 1000000) (by norm_num)
  (by rw [totalSize_zeroUnit]; norm_num) isParts_zero singleWave_zero (tends_zeroUnit _)

/-- `IsLate.next` for the same residuals. -/
example := isLate_zero.next isOrthogonal_divisorWave isOrthogonal_numerators
  layerNumbers_one (rate := 1 / 1000000) (by norm_num)
  (by rw [totalSize_zeroUnit]; norm_num) isParts_zero singleWave_zero (tends_zeroUnit _)

/-- `layer_of_ends` for a layer of this one unit. -/
example := layer_of_ends (width := 1) isOrthogonal_divisorWave isOrthogonal_numerators
  isParts_zero sum_trace_zero (scale := 1) one_pos (one_pow 3) (number := fun _ => 1000000)
  (start := fun _ => zeroUnit) fun j => ⟨zeroPart, isParts_zero, by
    rw [Subsingleton.elim j 0]
    rfl, 1, zeroUnit, singleWave_zero, by
    rw [gatheredRules_seen isOrthogonal_numerators one_ne_zero (one_pow 3)]
    exact tends_zeroUnit _⟩

lemma settled_zero (number : ℕ) : Settled (width := 1) numeratorInput divisorWave
    (formData numeratorInput divisorWave zeroPart) (fun _ => number) fun _ => zeroUnit := by
  have before (j : Fin 1) (find : Fin 1 → (ZMod 97 → ZMod 97 → ℂ) →
      (ZMod 97 → (ZMod 97)ˣ → ZMod 97 → ℂ) → ProductUnit (ZMod 97) (ZMod 97)ˣ (ZMod 97)) :
      leftOnData numeratorInput (formData numeratorInput divisorWave zeroPart) find j.castSucc =
        formData numeratorInput divisorWave zeroPart := by
    rw [Subsingleton.elim j 0]
    rfl
  have own (j : Fin 1) : trainedOnData numeratorInput (formData numeratorInput divisorWave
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
  isParts_zero isOrthogonal_divisorWave isOrthogonal_numerators layerNumbers_one sum_trace_zero
  (fun _ => by rw [totalSize_zeroUnit]; norm_num)
  (Eventually.of_forall fun _ => by rw [sub_self]; simp [featureSize]) (by simp)

/-- `norm_leftOnData_le` for the same layer, after `10000000000000` steps with the rate
`1 / 1000001`. The unit has crossed before its first step. -/
example := norm_leftOnData_le (width := 1) (total := 98) (gap := 0) (crossing := fun _ => 0)
  (stop := fun _ => 10000000000000) (number := fun _ => 1000000) (start := fun _ => zeroUnit)
  ⟨fun _ => totalSize_zeroUnit.le, fun _ => by rw [totalSize_zeroUnit]; norm_num, fun j => by
    have won := missing_eq_error (wave := divisorWave) (part := zeroPart) (mass := 96)
      isOrthogonal_numerators zeroUnit
    rw [missing_zeroUnit, errorGain] at won
    rw [Subsingleton.elim j 0]
    change dataError numeratorInput (formData numeratorInput divisorWave zeroPart) zeroUnit + _ ≤
      dataError numeratorInput (formData numeratorInput divisorWave zeroPart) 0
    linarith, fun _ => by rw [totalSize_zeroUnit]; norm_num⟩
  isParts_zero isOrthogonal_divisorWave isOrthogonal_numerators layerNumbers_one (by norm_num)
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
