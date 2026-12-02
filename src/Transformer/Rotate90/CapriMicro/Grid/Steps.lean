module

public import Transformer.Rotate90.CapriNano.Dense
public import Transformer.Rotate90.CapriNano.Root
public import Transformer.Rotate90.CapriNano.Vec

/-!
# Grid steps of capri-micro: ReLU and dense maps

Source: `review/flat_spectrum.md`, *From the joint code to Capri Micro*, stage 2, and the
capri-norm forward pass `Transformer.Rotate90.CapriMicro.CapriNorm.hidden_eq_fold`.

The certificate keeps each real vector of 16 entries `Near p ρ D x` its digits `D`, in the
grid of `Transformer.Rotate90.CapriNano`: the digits have `p` fractional bits and bias
`2 ^ (p + 10)`, and the Euclidean distance is at most `ρ / 2 ^ p`. This file adds two steps
of the capri-micro block on that grid. `rectK` applies the ReLU, which moves no two points
farther apart. `dense_near` multiplies by grid weights through capri-nano's packed `linK`.
The weights are exactly the grid values, so the error grows by the Frobenius norm and the
rounding, which `sqSum` bounds once per matrix.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.Grid

open Transformer.Rotate90.CapriNano
open Finset Landscape.Neural

noncomputable section

/-- The 16 channels of capri-micro in pair order. -/
instance : Enum (CapriMini.Paired.Channel 8) 16 := ⟨finProdFinEquiv⟩

theorem idx_channel (i : CapriMini.Paired.Channel 8) : idx i = 2 * i.1.val + i.2.val := by
  change i.2.val + 2 * i.1.val = _
  omega

variable {ι κ : Type*} [Fintype ι] [Fintype κ] [Enum ι 16] [Enum κ 16]

theorem sqrt_card_eq_four : Real.sqrt (Fintype.card ι) = 4 := by
  rw [card_enum ι, show ((16 : ℕ) : ℝ) = 4 ^ 2 by norm_num]
  exact Real.sqrt_sq (by norm_num)

/-- Entries within `c` give a Euclidean norm within `4 c`. -/
theorem nrm_le_four {v : ι → ℝ} {c : ℝ} (hc : 0 ≤ c) (h : ∀ i, |v i| ≤ c) : nrm v ≤ 4 * c := by
  simpa only [sqrt_card_eq_four (ι := ι)] using nrm_le_of_abs_le hc h

theorem abs_vec_le {p : ℕ} {D : List ℕ} (hD : Digits (p + 10) D) (i : ι) :
    |(vec p D : ι → ℝ) i| ≤ 1024 :=
  abs_dec_le (hD (idx i))

/-- The values of a vector of digits have Euclidean norm at most `4096`. -/
theorem nrm_vec_le {p : ℕ} {D : List ℕ} (hD : Digits (p + 10) D) : nrm (vec p D : ι → ℝ) ≤ 4096 := by
  have h := nrm_le_four (ι := ι) (by norm_num) (abs_vec_le hD)
  linarith

/-- `max 0 y` on each digit with bias `2 ^ e`. -/
def rectK (e : ℕ) (ys : List ℕ) (k : List ℕ → Bool) : Bool :=
  force (Nat.pow 2 e) fun G =>
    mapK (Nat.pow 2 (Nat.succ e)) (fun _ => true) (fun y => pick (Nat.ble (Nat.succ G) y) y G) ys k

theorem dec_pick_max (p e D : ℕ) :
    dec p e (pick (Nat.ble (Nat.succ (Nat.pow 2 e)) D) D (Nat.pow 2 e)) = max 0 (dec p e D) := by
  have hp : (0 : ℝ) < 2 ^ p := by positivity
  rw [show Nat.pow 2 e = 2 ^ e from rfl, pick_eq]
  split_ifs with hb
  · have hle : ((2 ^ e + 1 : ℕ) : ℝ) ≤ D := by exact_mod_cast Nat.le_of_ble_eq_true hb
    push_cast at hle
    have hpos : 0 ≤ dec p e D := div_nonneg (by linarith) hp.le
    rw [max_eq_right hpos]
  · have hle : D ≤ 2 ^ e := by
      by_contra hc
      exact hb (Nat.ble_eq_true_of_le (by omega))
    have hle' : (D : ℝ) ≤ ((2 ^ e : ℕ) : ℝ) := by exact_mod_cast hle
    push_cast at hle'
    have hneg : dec p e D ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by linarith) hp.le
    rw [max_eq_left hneg]
    exact_mod_cast dec_bias p e

/-- The ReLU keeps the radius. -/
theorem rectK_near {p ρ : ℕ} {Y : List ℕ} {y : ι → ℝ} (hy : Near p ρ Y y) {k : List ℕ → Bool}
    (h : rectK (p + 10) Y k = true) :
    ∃ out, Near p ρ out (fun i => max 0 (y i)) ∧ k out = true := by
  rw [rectK, force_eq] at h
  obtain ⟨out, hlen, hdig, hout, hk⟩ := mapK_spec (e := p + 10) Y h
  refine ⟨out, ⟨hlen.trans hy.length, hdig, hy.near.trans' (nrm_mono fun i => ?_)⟩, hk⟩
  have hi : idx i < Y.length := by rw [hy.length]; exact idx_lt i
  have e : (vec p out : ι → ℝ) i = max 0 ((vec p Y : ι → ℝ) i) := by
    simp only [vec]
    rw [(hout (idx i) hi).2, dec_pick_max]
  rw [e, max_comm 0 (y i), max_comm 0]
  exact abs_max_sub_max_le_abs _ _ _

/-- A dense map with grid weights moves the radius by a Frobenius bound and adds the
rounding of 16 entries. -/
theorem dense_near {p ρ F : ℕ} {A : List (List ℕ)} {Xs s N : List ℕ} {x : κ → ℝ}
    (hA : IsMat p 16 16 A) (hP : Packed p 16 A Xs s) (hF : frob (matv p A : κ → ι → ℝ) ≤ F)
    (hN : Near p ρ N x) {k : List ℕ → Bool} (h : linK p (p + 10) (2 * p + 32) N Xs s k = true) :
    ∃ out, Near p (F * ρ + 4) out (dense (matv p A : κ → ι → ℝ) x) ∧ k out = true := by
  obtain ⟨out, hl, hd, hout, hk⟩ :=
    linK_matv (κ := κ) (ι := ι) hA hP hN.length hN.digits (by norm_num) h
  refine ⟨out, ⟨hl, hd, ?_⟩, hk⟩
  have hu := ulp_pos p
  have e : (fun i => dense (matv p A : κ → ι → ℝ) x i - dense (matv p A) (vec p N : κ → ℝ) i) =
      dense (matv p A) (fun j => x j - vec p N j) := by
    funext i
    simp only [dense, sub_mul, sum_sub_distrib]
  have t₁ : nrm (fun i => dense (matv p A : κ → ι → ℝ) x i - dense (matv p A) (vec p N : κ → ℝ) i) ≤
      F * (ρ * ulp p) := by
    rw [e]
    exact ((frob_opBound _).left _).trans (mul_le_mul hF hN.near (nrm_nonneg _) (by positivity))
  have t₂ := nrm_le_four (ι := ι) hu.le hout
  have t := nrm_sub_le (dense (matv p A : κ → ι → ℝ) x) (dense (matv p A) (vec p N : κ → ℝ))
    (vec p out)
  push_cast
  linarith

/-- The sum of the squared values of all entries of a matrix, in units of `2 ^ (-2 p)`. -/
def sqSum (e : ℕ) (A : List (List ℕ)) : ℕ :=
  List.rec (motive := fun _ => ℕ) 0 (fun r _ ih => Nat.add (sumSq e r) ih) A

theorem sqSum_eq (e : ℕ) (A : List (List ℕ)) :
    sqSum e A = ∑ j ∈ range A.length, sumSq e (row A j) := by
  induction A with
  | nil => rfl
  | cons r A ih =>
    rw [List.length_cons, sum_range_succ']
    change sumSq e r + sqSum e A = _
    rw [ih, add_comm]
    rfl

/-- A checked sum of squares bounds the Frobenius norm of a 16 × 16 grid matrix. -/
theorem frob_le {p F : ℕ} {A : List (List ℕ)} (hA : IsMat p 16 16 A)
    (h : Nat.ble (sqSum (p + 10) A) (F * F * 2 ^ (2 * p)) = true) :
    frob (matv p A : κ → ι → ℝ) ≤ F := by
  have hrow (j : ℕ) (hj : j < 16) : (sumSq (p + 10) (row A j) : ℝ) =
      (∑ i : ι, (vec p (row A j) : ι → ℝ) i ^ 2) * 2 ^ (2 * p) := by
    refine sumSq_vec (ι := ι) ?_
    rw [row, List.getD_eq_getElem _ _ (by rw [hA.length]; exact hj)]
    exact hA.width _ (List.getElem_mem _)
  have hsum : (∑ k : κ, ∑ i : ι, (matv p A : κ → ι → ℝ) k i ^ 2) * 2 ^ (2 * p) =
      (sqSum (p + 10) A : ℝ) := by
    rw [sqSum_eq, hA.length, Nat.cast_sum, sum_mul, ← sum_idx (ι := κ)
      (fun j => (sumSq (p + 10) (row A j) : ℝ))]
    exact sum_congr rfl fun k _ => (hrow (idx k) (idx_lt k)).symm
  have hle : (sqSum (p + 10) A : ℝ) ≤ F * F * 2 ^ (2 * p) := by
    exact_mod_cast Nat.le_of_ble_eq_true h
  refine Real.sqrt_le_iff.2 ⟨Nat.cast_nonneg F, ?_⟩
  rw [← hsum, pow_two] at *
  exact le_of_mul_le_mul_right hle (by positivity)

end

end Transformer.Rotate90.CapriMicro.Grid
