module

public import Transformer.Rotate90.CapriNano.DataOps

/-!
# Soundness of the scalar certificates
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

private theorem gain_four {p gn : ℕ} (h₁ : 8 * (gn * gn) ≤ 2 ^ (2 * p)) (h₂ : 2 ^ (2 * p) ≤ 8 * ((gn + 1) * (gn + 1))) :
    GainNear p gn 1518500250 (residualGain 4) := by
  have e : residualGain 4 = 1 / Real.sqrt 8 := by
    rw [residualGain]
    norm_num
  have h8 : (0 : ℝ) < Real.sqrt 8 := Real.sqrt_pos.2 (by norm_num)
  have hs : Real.sqrt 8 * Real.sqrt 8 = 8 := Real.mul_self_sqrt (by norm_num)
  have hp : (0 : ℝ) < 2 ^ p := by positivity
  have r₁ : (8 : ℝ) * (gn * gn) ≤ 2 ^ p * 2 ^ p := by
    rw [← pow_add, ← two_mul]
    exact_mod_cast h₁
  have r₂ : (2 : ℝ) ^ p * 2 ^ p ≤ 8 * ((gn + 1) * (gn + 1)) := by
    rw [← pow_add, ← two_mul]
    exact_mod_cast h₂
  have b₁ : gn * Real.sqrt 8 ≤ 2 ^ p := by
    refine le_of_sq_le_sq ?_ hp.le
    nlinarith
  have b₂ : (2 : ℝ) ^ p ≤ (gn + 1) * Real.sqrt 8 := by
    refine le_of_sq_le_sq ?_ (by positivity)
    nlinarith
  rw [e]
  refine ⟨by positivity, ?_, ?_⟩
  · rw [abs_le, ulp]
    constructor
    · have : (gn : ℝ) * (1 / 2 ^ p) ≤ 1 / Real.sqrt 8 := by
        rw [mul_one_div, div_le_div_iff₀ hp h8, one_mul]
        exact b₁
      have : 0 < 1 / (2 : ℝ) ^ p := by positivity
      linarith
    · have : 1 / Real.sqrt 8 ≤ (gn + 1) * (1 / 2 ^ p) := by
        rw [mul_one_div, div_le_div_iff₀ h8 hp, one_mul]
        exact b₂
      linarith
  · rw [fx, div_le_div_iff₀ h8 (by positivity), one_mul]
    refine le_of_sq_le_sq ?_ (by positivity)
    rw [mul_pow, Real.sq_sqrt (by norm_num)]
    norm_num

/-- The distance of the real weights to a state's digits. -/
structure WeightNear (p : ℕ) (d : NetData) (w : Paired.Weights 16 4) : Prop where
  radii : ∀ q : Token, nrm (fun i => embedding w q i - tab p d.table q i) ≤ at' d.radii q.val * ulp p
  length : d.table.length = 97
  mats : ∀ l ∈ d.layers, IsMat p 32 32 l.mat
  layers : List.Forall₂ (fun l t => frob (fun i j => blockMatrix w t i j - (matv p l.mat i j : ℝ)) ≤ l.radius * ulp p)
    d.layers (List.ofFn id)

private theorem layers_near {p : ℕ} (hp : 32 ≤ p) {w : Paired.Weights 16 4} {lds : List LayerData} {ts : List (Fin (4 : ℕ+))}
    (hl : List.Forall₂ (fun l t => frob (fun i j => blockMatrix w t i j - (matv p l.mat i j : ℝ)) ≤ l.radius * ulp p) lds ts)
    (hall : ∀ l ∈ lds, IsMat p 32 32 l.mat ∧ opOkK p l = true) : List.Forall₂ (fun l t =>
      frob (fun i j => blockMatrix w t i j - (matv p l.mat i j : ℝ)) ≤ l.radius * ulp p ∧
        OpBound (blockMatrix w t) (fx l.op) ∧ OpBound (matv p l.mat : Channel → Channel → ℝ) (fx l.op)) lds ts := by
  induction hl with
  | nil => exact List.Forall₂.nil
  | @cons l t ls ts hlt _ ih =>
    obtain ⟨hm, ho⟩ := hall l List.mem_cons_self
    exact List.Forall₂.cons ⟨hlt, opOkK_spec hp hm hlt ho⟩ (ih fun l' hl' => hall l' (List.mem_cons_of_mem _ hl'))

theorem dataK_spec {p : ℕ} {d : NetData} {w : Paired.Weights 16 4} (hw : WeightNear p d w) (h : dataK p d = true) :
    DataNear p d w := by
  unfold dataK at h
  obtain ⟨h₁, h⟩ := of_guard h
  obtain ⟨h₂, h⟩ := of_guard h
  obtain ⟨h₃, h⟩ := of_guard h
  obtain ⟨h₄, h⟩ := of_guard h
  obtain ⟨h₅, h⟩ := of_guard h
  obtain ⟨h₆, h⟩ := of_guard h
  obtain ⟨h₇, h⟩ := of_guard h
  obtain ⟨h₈, h⟩ := of_guard h
  have hp := Nat.le_of_ble_eq_true h₁
  have hs := sizesOkK_spec hp d.table h₈
  have hops := opsOkK_spec d.layers h
  have hsize (q : Token) : nrm (tab p d.table q) + at' d.radii q.val * ulp p ≤ fx d.size :=
    hs q.val (by rw [hw.length]; exact q.isLt)
  have h₆' := Nat.le_of_ble_eq_true h₆
  rw [factN_eq] at h₆'
  have hgu : d.gainUp = 1518500250 := Nat.eq_of_beq_eq_true h₄
  refine ⟨hp, ?_, Nat.le_of_ble_eq_true h₅, h₆', hw.radii, fun q => radiiOk_spec d.radii h₇ q.val, fun q => ?_, fun q => ?_, ?_⟩
  · rw [hgu]
    exact gain_four (Nat.le_of_ble_eq_true h₂) (Nat.le_of_ble_eq_true h₃)
  · have := nrm_le_add_sub (embedding w q) (tab p d.table q)
    linarith [hw.radii q, hsize q]
  · have h0 : 0 ≤ at' d.radii q.val * ulp p := mul_nonneg (Nat.cast_nonneg _) (ulp_pos p).le
    linarith [hsize q]
  · have hall : ∀ l ∈ d.layers, IsMat p 32 32 l.mat ∧ opOkK p l = true := fun l hl => ⟨hw.mats l hl, hops l hl⟩
    exact layers_near hp hw.layers hall

end

end Transformer.Rotate90.CapriNano
