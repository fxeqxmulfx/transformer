module

public import Transformer.Rotate90.CapriNano.SmallNet

/-!
# Closed instances on an update

One coordinate of weight one without gradient, at 44 fractional bits before
the first update and 40 after it.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural Transformer.Grokking.AdamW

noncomputable section

/-- The constants of the first update with a batch of one row. -/
def smallAdam : AdamConst := ⟨40, 4, 1, 1, 1, 10 * 2 ^ 40, 7774721279938⟩

/-- The Adam epsilon with 80 fractional bits. -/
def smallEps : ℕ := 12089258196146291

theorem small_constants : (0 < smallAdam.batch ∧ smallAdam.chunks ≤ smallAdam.batch ∧ smallAdam.a ≤ 1000000) ∧
    Corrections 40 smallAdam.k1 smallAdam.k2 (1 / (1 - (9 / 10) ^ (0 + 1))) (1 / Real.sqrt (1 - (98 / 100) ^ (0 + 1))) ∧
      |1 / 100000000 - smallEps * (ulp 40 * ulp 40)| ≤ ulp 40 * ulp 40 :=
  constK_spec (C := smallAdam) (t := 0) (by decide +kernel)

/-- The hint: the least denominator and the greatest update, with the multipliers. -/
def smallHint : Hint := ⟨12089258196146291, 0, 9000000000000000, 60000000000000000, 4000000⟩

/-- The radius of the weight after the update. -/
def smallRadius : ℕ := 1000000000000

theorem small_radii : 1 ≤ 1 ∧ RadiiOk smallAdam 1 0 0 0 0 smallRadius 1 (1 - 1) smallHint.dmin smallHint.qmax smallHint.dlow
    smallHint.j1 smallHint.j2 := radiiK_spec (Rs' := 1) (by decide +kernel)

theorem small_moment : momentK smallAdam (2 ^ 54) 0 (2 ^ 54) (2 ^ 50) 0 = true := by decide +kernel

/-- The weight after the update, in digits. -/
def smallWeight : ℕ := ((1000000 - 1) * (2 ^ 54 + 2 ^ 44) + 2 ^ 54) / (1000000 * 2 ^ 4)

theorem small_weight : weightK smallAdam smallEps smallHint.dmin smallHint.qmax (2 ^ 54 + 2 ^ 44) (2 ^ 50) 0 smallWeight = true := by
  decide +kernel

example : ((7 / 2 : ℕ) : ℝ) ≤ (7 : ℕ) / (2 : ℕ) ∧ ((7 : ℕ) : ℝ) / (2 : ℕ) ≤ (7 / 2 : ℕ) + 1 := div_floor (by norm_num)

example : |Real.sqrt (1 * 3 ^ 2 + 1 * 4 ^ 2) - Real.sqrt (1 * 0 ^ 2 + 1 * 4 ^ 2)| ≤ Real.sqrt (1 * (3 - 0) ^ 2 + 1 * (4 - 4) ^ 2) :=
  abs_sqrt_sub_le 1 1 3 4 0 4 zero_le_one zero_le_one

example : (|9 / 10 * dec 44 (44 + 10) (2 ^ 54) + 1 / 10 * (sumDec 44 1 (2 ^ 54) / (1 : ℕ)) - dec 40 (40 + 10) (2 ^ 50)| ≤ ulp 40 ∧
      |dec 40 (40 + 10) (2 ^ 50)| ≤ 1024) ∧
    (|Real.sqrt (98 / 100 * ((0 : ℕ) * ulp 44) ^ 2 + 2 / 100 * (sumDec 44 1 (2 ^ 54) / (1 : ℕ)) ^ 2) - (0 : ℕ) * ulp 40| ≤ ulp 40 ∧
      (0 : ℕ) * ulp 40 ≤ 1024) :=
  momentK_spec (C := smallAdam) (p := 44) rfl (by decide) le_rfl small_moment

/-- No error in the weight, and none in the moments. -/
example : |(1 - (1 : ℕ) / 1000000) * 1 - (1 : ℕ) / 100 * (1 / (1 - (9 / 10) ^ (0 + 1)) * 0 /
      (1 / Real.sqrt (1 - (98 / 100) ^ (0 + 1)) * 0 + 1 / 100000000)) - dec 40 (40 + 10) smallWeight| ≤
    (1 - (1 : ℕ) / 1000000) * |1 - dec 44 (44 + 10) (2 ^ 54 + 2 ^ 44)| +
      (fx smallHint.j1 * (|0 - dec 40 (40 + 10) (2 ^ 50)| + 1024 * ulp 40) +
        fx smallHint.j2 * (|0 - (0 : ℕ) * ulp 40| + 1025 * ulp 40) + 2 * ulp 40) :=
  weightK_spec (C := smallAdam) (p := 44) (R := 1) (x' := 0) rfl (by decide) small_constants.2.1 small_radii.2.multipliers small_constants.2.2
    (by rw [Nat.cast_zero, zero_mul, sub_zero, abs_zero]; exact mul_nonneg (Nat.cast_nonneg _) (ulp_pos 40).le)
    (by rw [Nat.cast_zero, zero_mul]; norm_num) (by norm_num [dec, smallAdam]) small_weight

/-! ## Groups -/

theorem small_card : CardBound (Fin 1) 1 := by
  unfold CardBound
  simp

example : nrm (fun _ : Fin 1 => (3 : ℝ)) ≤ (1 : ℕ) * 3 := small_card.nrm_le (by norm_num) fun _ => by norm_num

/-- One coordinate with the weight one and no moments. -/
theorem small_group : GroupNear 44 0 0 0 (fun _ : Fin 1 => 2 ^ 54 + 2 ^ 44) (fun _ => 2 ^ 54) (fun _ => 0) (fun _ => 1) (fun _ => 0) fun _ => 0 := by
  refine ⟨fun _ => le_rfl, ?_, ?_, ?_⟩
  · norm_num [nrm, dec]
  · norm_num [nrm, dec]
  · norm_num [nrm]

theorem small_sum : nrm (fun _ : Fin 1 => (0 : ℝ) - sumDec 44 smallAdam.chunks (2 ^ 54)) ≤ (0 : ℕ) * ulp 44 := by
  norm_num [nrm, sumDec, smallAdam]

example : nrm (fun _ : Fin 1 => 9 / 10 * (0 : ℝ) + 1 / 10 * (0 / (1 : ℕ)) - dec 40 (40 + 10) (2 ^ 50)) ≤ (1 : ℕ) * ulp 40 :=
  (GroupNear.moments (C := smallAdam) (γ := fun _ => 0) (M' := fun _ => 2 ^ 50) (X' := fun _ => 0) rfl (by decide) le_rfl small_card small_group
    small_sum small_radii.2 fun _ => small_moment).1

example : GroupNear 40 smallRadius 1 (0 + 1) (fun _ : Fin 1 => smallWeight) (fun _ => 2 ^ 50) (fun _ => 0)
    (fun _ => (1 - (1 : ℕ) / 1000000) * 1 - (1 : ℕ) / 100 * (1 / (1 - (9 / 10) ^ (0 + 1)) * (9 / 10 * 0 + 1 / 10 * (0 / (1 : ℕ))) /
      (1 / Real.sqrt (1 - (98 / 100) ^ (0 + 1)) * Real.sqrt (98 / 100 * 0 + 2 / 100 * (0 / (1 : ℕ)) ^ 2) + 1 / 100000000)))
    (fun _ => 9 / 10 * 0 + 1 / 10 * (0 / (1 : ℕ))) fun _ => 98 / 100 * 0 + 2 / 100 * (0 / (1 : ℕ)) ^ 2 :=
  GroupNear.weights (C := smallAdam) (γ := fun _ => 0) rfl (by decide) le_rfl (by decide) small_card small_group small_sum small_radii.2
    small_constants.2.1 small_constants.2.2 (fun _ => small_moment) fun _ => small_weight

/-! ## Programs of an update -/

example : [2 ^ 54 + 2 ^ 44].length ≤ [2 ^ 54].length ∧ ∀ i, i < 1 →
    momentK smallAdam (at' [2 ^ 54] i) (at' [0] i) (at' [2 ^ 54] i) (at' [2 ^ 50] i) (at' [0] i) = true ∧
      weightK smallAdam smallEps smallHint.dmin smallHint.qmax (at' [2 ^ 54 + 2 ^ 44] i) (at' [2 ^ 50] i) (at' [0] i) (at' [smallWeight] i) = true :=
  coordsK_spec (C := smallAdam) [2 ^ 54 + 2 ^ 44] (Ms := [2 ^ 54]) (Xs := [0]) (gs := [2 ^ 54]) (Ws' := [smallWeight]) (Ms' := [2 ^ 50])
    (Xs' := [0]) (by decide +kernel)

example : ∃ out : List ℕ, (∀ i, i < out.length → at' out i = ([⟨[], [5], [], []⟩].map fun g : GradData => at' g.tableRadii i).sum) ∧ true = true :=
  gsumK_spec (n := 1) GradData.tableRadii [⟨[], [5], [], []⟩] (k := fun _ => true) (by decide)

example : ∀ i, i < 3 → Nat.ble i 5 = true := allK_spec (f := fun i => Nat.ble i 5) (by decide)

example : smallData.table.length = 97 ∧ smallData.layers.length = 4 ∧ ∀ l ∈ smallData.layers, IsMat 64 32 32 l.mat :=
  shapeK_spec (by decide +kernel)

example : nrm (fun _ : Fin 1 => ([[0]].flatten.map fun _ : Fin 9312 => (0 : ℝ)).sum - sumDec 64 1 ([2 ^ 74].sum)) ≤ ([0].sum : ℕ) * ulp 64 :=
  chunkSum_near (p := 64) (fun _ _ => 0) (fun _ (_ : Fin 1) => 2 ^ 74) (fun _ => 0) (Gs := [⟨[], [], [], []⟩]) (ss := [[0]])
    (List.Forall₂.cons (by norm_num [nrm, dec]) List.Forall₂.nil)

/-- The small net with no moments. -/
def smallState : State :=
  ⟨smallData, List.replicate 97 (List.replicate 32 (2 ^ 74)), List.replicate 97 (List.replicate 32 0), List.replicate 97 0, List.replicate 97 0,
    List.replicate 4 (List.replicate 32 (List.replicate 32 (2 ^ 74))), List.replicate 4 (List.replicate 32 (List.replicate 32 0)),
    List.replicate 4 0, List.replicate 4 0⟩

theorem small_stateNear : StateNear 64 smallState 0 fun i => seededScalarState (smallWeights i) := by
  have hw := small_weightNear
  have hz : dec 64 (64 + 10) (2 ^ 74) = 0 := dec_bias 64 74
  refine ⟨fun _ => rfl, fun q => ⟨fun _ => le_rfl, hw.radii q, ?_, ?_⟩, fun l => ⟨fun _ => le_rfl, ?_, ?_, ?_⟩, hw.length, by decide +kernel, hw.mats⟩
  · have h : ∀ q : Fin 97, ∀ i : Fin 32, at' (row smallState.tableM q.val) i.val = 2 ^ 74 := by decide +kernel
    have e : (fun i : Channel => (0 : ℝ) - dec 64 (64 + 10) (at' (row smallState.tableM q.val) (idx i))) = fun _ => 0 := by
      funext i
      rw [h q ⟨idx i, idx_lt i⟩, hz, sub_zero]
    change nrm (fun i : Channel => (0 : ℝ) - dec 64 (64 + 10) (at' (row smallState.tableM q.val) (idx i))) ≤ _
    rw [e, zero_nrm]
    have := ulp_pos 64
    positivity
  · have h : ∀ q : Fin 97, ∀ i : Fin 32, at' (row smallState.tableX q.val) i.val = 0 := by decide +kernel
    have e : (fun i : Channel => Real.sqrt 0 - at' (row smallState.tableX q.val) (idx i) * ulp 64) = fun _ => 0 := by
      funext i
      rw [h q ⟨idx i, idx_lt i⟩, Real.sqrt_zero, Nat.cast_zero, zero_mul, sub_zero]
    change nrm (fun i : Channel => Real.sqrt 0 - at' (row smallState.tableX q.val) (idx i) * ulp 64) ≤ _
    rw [e, zero_nrm]
    have := ulp_pos 64
    positivity
  · have hf := ((List.forall₂_iff_get.1 hw.layers).2 l.val (by have := l.isLt; simpa [smallData] using this) (by have := l.isLt; simpa using this))
    rw [frob_eq_nrm] at hf
    simp only [List.get_eq_getElem, List.getElem_ofFn, id_eq] at hf
    have hl : (layerAt smallState.net l.val) = smallLayer := by
      have h : ∀ l : Fin 4, (layerAt smallState.net l.val) = smallLayer := by
        intro l
        fin_cases l <;> rfl
      exact h l
    have hg : smallData.layers[l.val]'(by have := l.isLt; simpa [smallData] using this) = smallLayer :=
      List.eq_of_mem_replicate (n := 4) (List.getElem_mem _)
    rw [hg] at hf
    rw [hl]
    exact hf
  · have h : ∀ l : Fin 4, ∀ i j : Fin 32, at' (row (nth [] smallState.layersM l.val) i.val) j.val = 2 ^ 74 := by decide +kernel
    have e : (fun k : Channel × Channel => (0 : ℝ) - dec 64 (64 + 10) (at' (row (nth [] smallState.layersM l.val) (idx k.1)) (idx k.2))) = fun _ => 0 := by
      funext k
      rw [h l ⟨idx k.1, idx_lt k.1⟩ ⟨idx k.2, idx_lt k.2⟩, hz, sub_zero]
    change nrm (fun k : Channel × Channel => (0 : ℝ) - dec 64 (64 + 10) (at' (row (nth [] smallState.layersM l.val) (idx k.1)) (idx k.2))) ≤ _
    rw [e, zero_nrm]
    have := ulp_pos 64
    positivity
  · have h : ∀ l : Fin 4, ∀ i j : Fin 32, at' (row (nth [] smallState.layersX l.val) i.val) j.val = 0 := by decide +kernel
    have e : (fun k : Channel × Channel => Real.sqrt 0 - at' (row (nth [] smallState.layersX l.val) (idx k.1)) (idx k.2) * ulp 64) = fun _ => 0 := by
      funext k
      rw [h l ⟨idx k.1, idx_lt k.1⟩ ⟨idx k.2, idx_lt k.2⟩, Real.sqrt_zero, Nat.cast_zero, zero_mul, sub_zero]
    change nrm (fun k : Channel × Channel => Real.sqrt 0 - at' (row (nth [] smallState.layersX l.val) (idx k.1)) (idx k.2) * ulp 64) ≤ _
    rw [e, zero_nrm]
    have := ulp_pos 64
    positivity

example : WeightNear 64 smallState.net smallWeights := small_stateNear.weightNear

end

end Transformer.Rotate90.CapriNano
