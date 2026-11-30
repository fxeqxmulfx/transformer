import CapriNanoGrid.CheckpointForward
import Transformer.Rotate90.CapriNano.Reached

/-!
# A certified lower-precision network for forward-only checks

The rounded table and layer weights come from the checkpoint's grid.
The operator bounds and the packed network are checked on the new grid.
This transfer uses the archived reached-state theorem once.
-/

namespace Transformer.Grokking.FiniteRecovery.CapriNano

open Transformer.Rotate90.CapriNano Transformer.Rotate90.CapriMini
open Transformer.Landscape.Neural

noncomputable section

/-- Truncate digits in every row, leaving the row and column order fixed. -/
def truncateMatrix (shift : ℕ) (A : List (List ℕ)) : List (List ℕ) :=
  A.map (List.map fun d => d >>> shift)

private theorem rounded_entry (shift : ℕ) (A : List (List ℕ)) (i j : ℕ) :
    at' (row (truncateMatrix shift A) i) j = at' (row A i) j >>> shift := by
  change ((A.map (List.map fun d => d >>> shift)).getD i []).getD j 0 =
    ((A.getD i []).getD j 0) >>> shift
  have h₁ := List.getD_map (n := i) A [] (List.map fun d => d >>> shift)
  have h₂ := List.getD_map (n := j) (A.getD i []) 0 (fun d => d >>> shift)
  have he : (A.map (List.map fun d => d >>> shift)).getD i [] =
      (A.getD i []).map (fun d => d >>> shift) := by simpa only [List.map_nil] using h₁
  rw [he]
  simpa only [Nat.zero_shiftRight] using h₂

private theorem truncate_matv {I J : Type*} [Fintype I] [Fintype J] {m n : ℕ}
    [Enum I m] [Enum J n] (q shift : ℕ) (A : List (List ℕ)) (i : I) (j : J) :
    matv q (truncateMatrix shift A) i j =
      dec q (q + 10) (at' (row A (idx i)) (idx j) >>> shift) := by
  unfold matv
  rw [rounded_entry]

/-- The conditions for attaching the new radii to rounded checkpoint
digits. Matrix shape checks belong to the new network. -/
def RoundedWeights (q shift : ℕ) (old new : NetData) : Prop :=
  new.table = truncateMatrix shift old.table ∧
    (∀ c : Token, at' old.radii c.val ≤ 2 ^ shift ∧ 12 ≤ at' new.radii c.val) ∧
    (∀ l ∈ new.layers, IsMat q 32 32 l.mat) ∧
    List.Forall₂ (fun a b : LayerData =>
      b.mat = truncateMatrix shift a.mat ∧ a.radius ≤ 2 ^ shift ∧ 64 ≤ b.radius) old.layers new.layers

private def layerRoundingK (shift : ℕ) : List LayerData → List LayerData → Bool
  | [], [] => true
  | a :: as, b :: bs =>
    decide (b.mat = truncateMatrix shift a.mat ∧ a.radius ≤ 2 ^ shift ∧ 64 ≤ b.radius) &&
      layerRoundingK shift as bs
  | _, _ => false

private theorem layerRoundingK_spec (shift : ℕ) (as bs : List LayerData)
    (h : layerRoundingK shift as bs = true) :
    List.Forall₂ (fun a b : LayerData =>
      b.mat = truncateMatrix shift a.mat ∧ a.radius ≤ 2 ^ shift ∧ 64 ≤ b.radius) as bs := by
  induction as generalizing bs with
  | nil => cases bs <;> simp_all [layerRoundingK]
  | cons a as ih =>
    cases bs with
    | nil => simp [layerRoundingK] at h
    | cons b bs =>
      rw [layerRoundingK, Bool.and_eq_true] at h
      exact .cons (of_decide_eq_true h.1) (ih bs h.2)

/-- Check the correspondence of an exported coarse grid with the
archive, including digit widths and the enlarged radii. -/
def roundedWeightsK (q shift : ℕ) (old new : NetData) : Bool :=
  decide (new.table = truncateMatrix shift old.table ∧
    ∀ c : Token, at' old.radii c.val ≤ 2 ^ shift ∧ 12 ≤ at' new.radii c.val) &&
  (new.layers.all fun layer => Nat.beq layer.mat.length 32 &&
    layer.mat.all (digitsOk 32 (2 ^ (q + 10 + 1)))) &&
  layerRoundingK shift old.layers new.layers

theorem roundedWeightsK_spec {q shift : ℕ} {old new : NetData}
    (h : roundedWeightsK q shift old new = true) : RoundedWeights q shift old new := by
  simp only [roundedWeightsK, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  obtain ⟨⟨⟨htable, hradii⟩, hshape⟩, hlayers⟩ := h
  refine ⟨htable, hradii, ?_, layerRoundingK_spec shift old.layers new.layers hlayers⟩
  intro l hl
  obtain ⟨hlen, hrows⟩ := hshape l hl
  exact ⟨Nat.eq_of_beq_eq_true hlen, fun r hr => (digitsOk_spec (hrows r hr)).1,
    fun r hr => (digitsOk_spec (hrows r hr)).2⟩

/-- The coarse table and layer radii cover the exact weights. -/
theorem rounded_weight_near {q shift : ℕ} {old new : NetData} {w : Paired.Weights 16 4}
    (hw : WeightNear (q + shift) old w) (hround : RoundedWeights q shift old new) :
    WeightNear q new w := by
  obtain ⟨hT, hR, hmat, hL⟩ := hround
  refine ⟨?_, by rw [hT, truncateMatrix, List.length_map, hw.length], hmat, ?_⟩
  · intro c
    obtain ⟨h₁, h₂⟩ := hR c
    have hsize : Real.sqrt (Fintype.card (Paired.Channel 16)) ≤ 6 := by
      rw [card_enum (Paired.Channel 16), Real.sqrt_le_iff]
      norm_num
    have h := truncated_group_error
      (fun i : Paired.Channel 16 => at' (row old.table (idx c)) (idx i))
      (Paired.embedding w c) h₁ hsize (hw.radii c)
    simp_rw [hT, truncate_matv]
    refine h.trans ?_
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast h₂) (ulp_pos q).le
  · refine List.forall₂_iff_get.2 ⟨hL.length_eq.symm.trans hw.layers.length_eq, ?_⟩
    intro i hi ht
    have hio : i < old.layers.length := by rwa [hL.length_eq]
    let a := old.layers.get ⟨i, hio⟩
    let b := new.layers.get ⟨i, hi⟩
    let t := (List.ofFn id : List (Fin (4 : ℕ+))).get ⟨i, ht⟩
    obtain ⟨h₁, h₂, h₃⟩ := (List.forall₂_iff_get.1 hL).2 i hio hi
    have hold := (List.forall₂_iff_get.1 hw.layers).2 i hio ht
    have hsize : Real.sqrt (Fintype.card (Paired.Channel 16 × Paired.Channel 16)) ≤ 32 := by
      rw [Fintype.card_prod, card_enum (Paired.Channel 16), Real.sqrt_le_iff]
      norm_num
    rw [frob_eq_nrm] at hold ⊢
    have h := truncated_group_error
      (fun k : Paired.Channel 16 × Paired.Channel 16 => at' (row a.mat (idx k.1)) (idx k.2))
      (fun k => Paired.blockMatrix w t k.1 k.2) h₂ hsize hold
    change nrm (fun k : Paired.Channel 16 × Paired.Channel 16 =>
      Paired.blockMatrix w t k.1 k.2 - matv q b.mat k.1 k.2) ≤ b.radius * ulp q
    change b.mat = truncateMatrix shift a.mat at h₁
    simp_rw [h₁, truncate_matv]
    refine h.trans ?_
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast h₃) (ulp_pos q).le

/-- An already reached state can be checked through the rounded
network without constructing another optimizer update. -/
theorem reached_rounded_net {t T st N q shift : ℕ} {S : State} {coarse : NetData} {net : Net}
    (hreached : Reached t T st N (q + shift) S) (hround : RoundedWeights q shift S.net coarse)
    (hdata : dataK q coarse = true) (hpack : packedK q coarse net = true) :
    ∃ s, run (fast 4 421) t = some s ∧ NetNear q net s.weights := by
  obtain ⟨s, hs, -, -, -, hnear⟩ := hreached
  exact ⟨s, hs, packedK_spec (dataK_spec (rounded_weight_near hnear.weightNear hround) hdata) hpack⟩

end

end Transformer.Grokking.FiniteRecovery.CapriNano
