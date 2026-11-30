module

public import Transformer.Rotate90.CapriNano.UpdateParts

/-!
# Soundness of one update
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural Transformer.Grokking.AdamW

noncomputable section

/-- The exact optimizer state after `t` updates is near a state's digits. -/
structure StateNear (p : ℕ) (S : State) (t : ℕ) (o : Paired.Coordinate 16 4 → ScalarState) : Prop where
  clock : ∀ i, (o i).clock = t
  table : ∀ q : Token, GroupNear p (at' S.net.radii q.val) (at' S.tableRm q.val) (at' S.tableRs q.val)
    (fun i : Channel => at' (row S.net.table q.val) (idx i)) (fun i => at' (row S.tableM q.val) (idx i))
    (fun i => at' (row S.tableX q.val) (idx i)) (fun i => (o (.inl (q, i))).parameter)
    (fun i => (o (.inl (q, i))).moment) fun i => (o (.inl (q, i))).variance
  layers : ∀ l : Fin (4 : ℕ+), GroupNear p (layerAt S.net l.val).radius (at' S.layerRm l.val) (at' S.layerRs l.val)
    (fun k : Channel × Channel => at' (row (layerAt S.net l.val).mat (idx k.1)) (idx k.2))
    (fun k => at' (row (nth [] S.layersM l.val) (idx k.1)) (idx k.2))
    (fun k => at' (row (nth [] S.layersX l.val) (idx k.1)) (idx k.2)) (fun k => (o (.inr (l, k.1, k.2))).parameter)
    (fun k => (o (.inr (l, k.1, k.2))).moment) fun k => (o (.inr (l, k.1, k.2))).variance
  length : S.net.table.length = 97
  count : S.net.layers.length = 4
  mats : ∀ l ∈ S.net.layers, IsMat p 32 32 l.mat

theorem frob_eq_nrm {ι κ : Type*} [Fintype ι] [Fintype κ] (A : ι → κ → ℝ) : frob A = nrm fun k : ι × κ => A k.1 k.2 := by
  unfold frob nrm
  rw [Fintype.sum_prod_type]

theorem StateNear.weightNear {p : ℕ} {S : State} {t : ℕ} {o : Paired.Coordinate 16 4 → ScalarState}
    (h : StateNear p S t o) : WeightNear p S.net fun i => (o i).parameter := by
  refine ⟨fun q => (h.table q).weight, h.length, h.mats, ?_⟩
  refine List.forall₂_iff_get.2 ⟨by rw [List.length_ofFn]; exact h.count, fun i hi hi' => ?_⟩
  have hl := (h.layers ⟨i, by rw [List.length_ofFn] at hi'; exact hi'⟩).weight
  rw [List.get_ofFn, frob_eq_nrm]
  have e : layerAt S.net i = S.net.layers.get ⟨i, hi⟩ := by
    rw [layerAt, nth_eq, List.getD_eq_getElem _ _ hi]
    rfl
  rw [e] at hl
  exact hl

theorem constK_spec {C : AdamConst} {E t : ℕ} (h : constK C E (t + 1) = true) :
    (0 < C.batch ∧ C.chunks ≤ C.batch ∧ C.a ≤ 1000000) ∧
    Corrections C.q C.k1 C.k2 (1 / (1 - (9 / 10) ^ (t + 1))) (1 / Real.sqrt (1 - (98 / 100) ^ (t + 1))) ∧
    |1 / 100000000 - E * (ulp C.q * ulp C.q)| ≤ ulp C.q * ulp C.q := by
  simp only [constK, force_eq] at h
  obtain ⟨-, h⟩ := of_guard h
  obtain ⟨h₁, h⟩ := of_guard h
  obtain ⟨h₂, h⟩ := of_guard h
  obtain ⟨h₃, h⟩ := of_guard h
  obtain ⟨h₄, h⟩ := of_guard h
  obtain ⟨h₅, h⟩ := of_guard h
  obtain ⟨h₆, h⟩ := of_guard h
  obtain ⟨h₇, h₈⟩ := of_guard h
  have hu := ulp_pos C.q
  have hQ : (0 : ℝ) < 2 ^ C.q := by positivity
  have hqu : ulp C.q = 1 / 2 ^ C.q := rfl
  have h9 : (9 : ℕ) ^ (t + 1) < 10 ^ (t + 1) := Nat.pow_lt_pow_left (by norm_num) (by omega)
  have h98 : (98 : ℕ) ^ (t + 1) < 100 ^ (t + 1) := Nat.pow_lt_pow_left (by norm_num) (by omega)
  have hd1 : ((10 ^ (t + 1) - 9 ^ (t + 1) : ℕ) : ℝ) = 10 ^ (t + 1) - 9 ^ (t + 1) := by
    rw [Nat.cast_sub h9.le]
    push_cast
    rfl
  have hd2 : ((100 ^ (t + 1) - 98 ^ (t + 1) : ℕ) : ℝ) = 100 ^ (t + 1) - 98 ^ (t + 1) := by
    rw [Nat.cast_sub h98.le]
    push_cast
    rfl
  have p9 : (0 : ℝ) < 10 ^ (t + 1) - 9 ^ (t + 1) := sub_pos.2 (by exact_mod_cast h9)
  have p98 : (0 : ℝ) < 100 ^ (t + 1) - 98 ^ (t + 1) := sub_pos.2 (by exact_mod_cast h98)
  have e1 : (1 : ℝ) / (1 - (9 / 10) ^ (t + 1)) = 10 ^ (t + 1) / (10 ^ (t + 1) - 9 ^ (t + 1)) := by
    have : (1 : ℝ) - (9 / 10) ^ (t + 1) = (10 ^ (t + 1) - 9 ^ (t + 1)) / 10 ^ (t + 1) := by
      rw [div_pow]
      field_simp
    rw [this, one_div_div]
  have e2 : (1 : ℝ) - (98 / 100) ^ (t + 1) = (100 ^ (t + 1) - 98 ^ (t + 1)) / 100 ^ (t + 1) := by
    rw [div_pow]
    field_simp
  refine ⟨⟨Nat.le_of_ble_eq_true h₁, Nat.le_of_ble_eq_true h₂, Nat.le_of_ble_eq_true h₃⟩, ?_, ?_⟩
  · have hv : (0 : ℝ) < 1 - (98 / 100) ^ (t + 1) := by rw [e2]; positivity
    have hs : 0 < Real.sqrt (1 - (98 / 100) ^ (t + 1)) := Real.sqrt_pos.2 hv
    have hs2 : Real.sqrt (1 - (98 / 100) ^ (t + 1)) ^ 2 = (100 ^ (t + 1) - 98 ^ (t + 1)) / 100 ^ (t + 1) := by
      rw [Real.sq_sqrt hv.le, e2]
    have hle1 : Real.sqrt (1 - (98 / 100) ^ (t + 1)) ≤ 1 := Real.sqrt_le_one.2 (by
      have : (0 : ℝ) ≤ (98 / 100) ^ (t + 1) := by positivity
      linarith)
    have h7 := Nat.le_of_ble_eq_true h₅
    have h8 := Nat.le_of_ble_eq_true h₆
    change C.k2 * C.k2 * (100 ^ (t + 1) - 98 ^ (t + 1)) ≤ 2 ^ (2 * C.q) * 100 ^ (t + 1) at h7
    change 2 ^ (2 * C.q) * 100 ^ (t + 1) ≤ (C.k2 + 1) * (C.k2 + 1) * (100 ^ (t + 1) - 98 ^ (t + 1)) at h8
    have r7 : (C.k2 : ℝ) * C.k2 * (100 ^ (t + 1) - 98 ^ (t + 1)) ≤ 2 ^ (2 * C.q) * 100 ^ (t + 1) := by
      rw [← hd2]
      exact_mod_cast h7
    have r8 : (2 : ℝ) ^ (2 * C.q) * 100 ^ (t + 1) ≤ (C.k2 + 1) * (C.k2 + 1) * (100 ^ (t + 1) - 98 ^ (t + 1)) := by
      rw [← hd2]
      exact_mod_cast h8
    have p100 : (0 : ℝ) < 100 ^ (t + 1) := by positivity
    have l₁ : C.k2 * ulp C.q ≤ 1 / Real.sqrt (1 - (98 / 100) ^ (t + 1)) := by
      rw [le_div_iff₀ hs]
      refine le_of_sq_le_sq ?_ zero_le_one
      rw [mul_pow, hs2, hqu, one_pow, mul_one_div, div_pow, ← pow_mul, mul_comm C.q 2, div_mul_div_comm,
        div_le_one (by positivity)]
      linarith
    have l₂ : 1 / Real.sqrt (1 - (98 / 100) ^ (t + 1)) ≤ (C.k2 + 1) * ulp C.q := by
      rw [div_le_iff₀ hs]
      refine le_of_sq_le_sq ?_ (by positivity)
      rw [mul_pow, hs2, hqu, one_pow, mul_one_div, div_pow, ← pow_mul, mul_comm C.q 2, div_mul_div_comm,
        le_div_iff₀ (by positivity)]
      linarith
    refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · rw [e1, le_div_iff₀ p9]
      have : (0 : ℝ) < 9 ^ (t + 1) := by positivity
      linarith
    · rw [le_div_iff₀ hs]
      linarith
    · rw [div_le_iff₀ hs]
      have : (1 / 8 : ℝ) ≤ Real.sqrt (1 - (98 / 100) ^ (t + 1)) := by
        refine Real.le_sqrt_of_sq_le ?_
        have : ((98 : ℝ) / 100) ^ (t + 1) ≤ 98 / 100 := by
          rw [pow_succ]
          exact mul_le_of_le_one_left (by norm_num) (pow_le_one₀ (by norm_num) (by norm_num))
        linarith
      linarith
    · have h1 := Nat.eq_of_beq_eq_true h₄
      change C.k1 = 10 ^ (t + 1) * 2 ^ C.q / (10 ^ (t + 1) - 9 ^ (t + 1)) at h1
      obtain ⟨d₁, d₂⟩ := div_floor (a := 10 ^ (t + 1) * 2 ^ C.q) (b := 10 ^ (t + 1) - 9 ^ (t + 1)) (Nat.sub_pos_of_lt h9)
      rw [← h1, hd1] at d₁ d₂
      push_cast at d₁ d₂
      have e : (10 : ℝ) ^ (t + 1) * 2 ^ C.q / (10 ^ (t + 1) - 9 ^ (t + 1)) * ulp C.q =
          10 ^ (t + 1) / (10 ^ (t + 1) - 9 ^ (t + 1)) := by
        rw [hqu]
        field_simp
      have i₁ := mul_le_mul_of_nonneg_right d₁ hu.le
      have i₂ := mul_le_mul_of_nonneg_right d₂ hu.le
      rw [e] at i₁ i₂
      rw [e1, abs_le]
      constructor <;> linarith
    · rw [abs_le]
      constructor <;> linarith
  · have h9' := Nat.le_of_ble_eq_true h₇
    have h10 := Nat.le_of_ble_eq_true h₈
    have r9 : (E : ℝ) * 100000000 ≤ 2 ^ (2 * C.q) := by exact_mod_cast h9'
    have r10 : (2 : ℝ) ^ (2 * C.q) ≤ (E + 1) * 100000000 := by exact_mod_cast h10
    have huu : ulp C.q * ulp C.q = 1 / 2 ^ (2 * C.q) := by
      rw [hqu, two_mul, pow_add]
      field_simp
    have hpos : (0 : ℝ) < 2 ^ (2 * C.q) := by positivity
    have i₁ : (E : ℝ) * (1 / 2 ^ (2 * C.q)) ≤ 1 / 100000000 := by
      rw [mul_one_div, div_le_div_iff₀ hpos (by norm_num), one_mul]
      exact r9
    have i₂ : (1 : ℝ) / 100000000 ≤ (E + 1) * (1 / 2 ^ (2 * C.q)) := by
      rw [mul_one_div, div_le_div_iff₀ (by norm_num) hpos, one_mul]
      exact r10
    rw [huu, abs_le]
    constructor <;> linarith

end

end Transformer.Rotate90.CapriNano
