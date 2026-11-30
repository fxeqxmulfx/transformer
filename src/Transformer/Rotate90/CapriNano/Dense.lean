module

public import Transformer.Rotate90.CapriNano.Mat
public import Transformer.Rotate90.CapriMini.BlockAdjoint

/-!
# Dense maps on the grid

The real matrix is within a Frobenius radius of its digits, and both have
a common Euclidean operator bound.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

variable {ι κ : Type*} [Fintype ι] [Fintype κ] {m n : ℕ} [Enum κ m] [Enum ι n]

/-- The matrix of values of a list of rows. -/
def matv (p : ℕ) (A : List (List ℕ)) (k : κ) (i : ι) : ℝ := dec p (p + 10) (at' (row A (idx k)) (idx i))

theorem slot_bound (p : ℕ) {m : ℕ} (hm : m < 1024) : m * 2 ^ (2 * (p + 10) + 2) < 2 ^ (2 * p + 32) := by
  have e : 2 ^ (2 * p + 32) = 1024 * 2 ^ (2 * (p + 10) + 2) := by
    rw [show 1024 = 2 ^ 10 by norm_num, ← pow_add]
    congr 1
    omega
  rw [e]
  exact Nat.mul_lt_mul_of_pos_right hm (by positivity)

theorem linK_matv {p : ℕ} {A : List (List ℕ)} {as Xs s : List ℕ} (hA : IsMat p m n A) (hP : Packed p n A Xs s)
    (hlen : as.length = m) (has : Digits (p + 10) as) (hm : m < 1024) {k : List ℕ → Bool}
    (h : linK p (p + 10) (2 * p + 32) as Xs s k = true) :
    ∃ out, out.length = n ∧ Digits (p + 10) out ∧
      (∀ i : ι, |dense (matv p A : κ → ι → ℝ) (vec p as) i - vec p out i| ≤ ulp p) ∧ k out = true := by
  obtain ⟨out, hl, hd, hout, hk⟩ := linK_spec (n := n) hP.packs (hA.length.trans hlen.symm) hA.width hP.length
    (by rw [hlen, ← hA.length]; exact hP.sums) has hA.digits (by
      rw [hlen]
      exact slot_bound p hm) h
  refine ⟨out, hl, hd, fun i => ?_, hk⟩
  have e : dense (matv p A : κ → ι → ℝ) (vec p as) i = combR p (p + 10) as A (idx i) := by
    unfold combR
    rw [hlen, ← sum_idx (ι := κ)]
    rfl
  rw [e]
  exact abs_floor (hout (idx i) (idx_lt i))

/-- Real weights near a matrix of digits, with a common operator bound. -/
structure MatNear (p R O : ℕ) (A : List (List ℕ)) (w : κ → ι → ℝ) : Prop where
  mat : IsMat p m n A
  frob : frob (fun k i => w k i - matv p A k i) ≤ R * ulp p
  op : OpBound w (fx O)
  opGrid : OpBound (matv p A : κ → ι → ℝ) (fx O)

omit [Fintype ι] in
private theorem dense_sub (A B : κ → ι → ℝ) (u v : κ → ℝ) (i : ι) :
    dense A u i - dense B v i = dense (fun k i => A k i - B k i) u i + dense B (fun k => u k - v k) i := by
  simp only [dense, mul_sub, sub_mul, sum_sub_distrib]
  ring

omit [Fintype κ] in
private theorem denseAdjoint_sub (A B : κ → ι → ℝ) (u v : ι → ℝ) (k : κ) :
    denseAdjoint A u k - denseAdjoint B v k =
      denseAdjoint (fun k i => A k i - B k i) v k + denseAdjoint A (fun i => u i - v i) k := by
  simp only [denseAdjoint, mul_sub, sub_mul, sum_sub_distrib]
  ring

theorem shift_mul_bound {c R s : ℕ} : (c : ℝ) / 2 ^ s * R ≤ (Nat.shiftRight (Nat.mul c R) s : ℕ) + 1 := by
  have h := Nat.lt_mul_div_succ (c * R) (show 0 < 2 ^ s by positivity)
  have e : Nat.shiftRight (Nat.mul c R) s = c * R / 2 ^ s := Nat.shiftRight_eq_div_pow (c * R) s
  rw [e, div_mul_eq_mul_div, div_le_iff₀ (by positivity), mul_comm (_ + 1 : ℝ)]
  exact_mod_cast h.le

end

section Square

variable {ι : Type*} [Fintype ι] [Enum ι 32]

/-- The radius of a dense map of a normalized vector. -/
def denseRadius (R O ρ : ℕ) : ℕ := Nat.add (Nat.add (mulUp ρ O) (Nat.shiftRight (Nat.mul 1449 R) 8)) 7

/-- The radius of a transposed dense map. -/
def adjointRadius (R O ρ U : ℕ) : ℕ := Nat.add (Nat.add (mulUp R U) (mulUp ρ O)) 6

theorem dense_near {p R O ρ : ℕ} {A : List (List ℕ)} {w : ι → ι → ℝ} {N Xs s : List ℕ} {x : ι → ℝ}
    (hw : MatNear p R O A w) (hP : Packed p 32 A Xs s) (hN : Near p ρ N x) (hx : nrm x ≤ 1449 / 256)
    {k : List ℕ → Bool} (h : linK p (p + 10) (2 * p + 32) N Xs s k = true) :
    ∃ out, Near p (denseRadius R O ρ) out (dense w x) ∧ k out = true := by
  obtain ⟨out, hl, hd, hout, hk⟩ := linK_matv (κ := ι) (ι := ι) hw.mat hP hN.length hN.digits (by norm_num) h
  refine ⟨out, ⟨hl, hd, ?_⟩, hk⟩
  have hu := ulp_pos p
  have t₁ : nrm (fun i => dense w x i - dense (matv p A) (vec p N : ι → ℝ) i) ≤
      R * ulp p * (1449 / 256) + fx O * (ρ * ulp p) := by
    simp only [dense_sub]
    refine (nrm_add_le _ _).trans (add_le_add ?_ ?_)
    · exact ((frob_opBound _).left x).trans (mul_le_mul hw.frob hx (nrm_nonneg _) (by positivity))
    · exact (hw.opGrid.left _).trans (mul_le_mul_of_nonneg_left hN.near (fx_nonneg O))
  have t₂ : nrm (fun i => dense (matv p A) (vec p N : ι → ℝ) i - (vec p out : ι → ℝ) i) ≤ 6 * ulp p :=
    nrm_le_six hu.le hout
  have t := nrm_sub_le (dense w x) (dense (matv p A) (vec p N : ι → ℝ)) (vec p out)
  have h₁ := mul_fx_le_mulUp ρ O
  have h₂ := shift_mul_bound (c := 1449) (R := R) (s := 8)
  have h₃ : (denseRadius R O ρ : ℝ) = mulUp ρ O + (Nat.shiftRight (Nat.mul 1449 R) 8 : ℕ) + 7 := by
    change ((mulUp ρ O + Nat.shiftRight (Nat.mul 1449 R) 8 + 7 : ℕ) : ℝ) = _
    push_cast
    rfl
  rw [h₃]
  push_cast at h₂
  generalize (Nat.shiftRight (Nat.mul 1449 R) 8 : ℕ) = b at h₂ ⊢
  generalize mulUp ρ O = a at h₁ ⊢
  nlinarith

theorem denseAdjoint_near {p R O ρ U : ℕ} {A C : List (List ℕ)} {w : ι → ι → ℝ} {Z Xs s : List ℕ} {z : ι → ℝ}
    (hw : MatNear p R O A w) (hC : IsMat p 32 32 C) (hP : Packed p 32 C Xs s)
    (hT : ∀ i j : ι, (matv p C j i : ℝ) = matv p A i j) (hZ : Near p ρ Z z) (hU : nrm (vec p Z : ι → ℝ) ≤ fx U)
    {k : List ℕ → Bool} (h : linK p (p + 10) (2 * p + 32) Z Xs s k = true) :
    ∃ out, Near p (adjointRadius R O ρ U) out (denseAdjoint w z) ∧ k out = true := by
  obtain ⟨out, hl, hd, hout, hk⟩ := linK_matv (κ := ι) (ι := ι) hC hP hZ.length hZ.digits (by norm_num) h
  refine ⟨out, ⟨hl, hd, ?_⟩, hk⟩
  have hu := ulp_pos p
  have e : dense (matv p C : ι → ι → ℝ) (vec p Z : ι → ℝ) = denseAdjoint (matv p A : ι → ι → ℝ) (vec p Z : ι → ℝ) := by
    funext i
    exact sum_congr rfl fun j _ => by rw [hT i j, mul_comm]
  rw [e] at hout
  have t₁ : nrm (fun i => denseAdjoint w z i - denseAdjoint (matv p A) (vec p Z : ι → ℝ) i) ≤
      R * ulp p * fx U + fx O * (ρ * ulp p) := by
    simp only [denseAdjoint_sub]
    refine (nrm_add_le _ _).trans (add_le_add ?_ ?_)
    · exact ((frob_opBound _).right _).trans (mul_le_mul hw.frob hU (nrm_nonneg _) (by positivity))
    · exact (hw.op.right _).trans (mul_le_mul_of_nonneg_left hZ.near (fx_nonneg O))
  have t₂ : nrm (fun i => denseAdjoint (matv p A) (vec p Z : ι → ℝ) i - (vec p out : ι → ℝ) i) ≤ 6 * ulp p :=
    nrm_le_six hu.le hout
  have t := nrm_sub_le (denseAdjoint w z) (denseAdjoint (matv p A) (vec p Z : ι → ℝ)) (vec p out)
  have h₁ := mul_fx_le_mulUp ρ O
  have h₂ := mul_fx_le_mulUp R U
  have h₃ : (adjointRadius R O ρ U : ℝ) = mulUp R U + mulUp ρ O + 6 := by
    change ((mulUp R U + mulUp ρ O + 6 : ℕ) : ℝ) = _
    push_cast
    rfl
  rw [h₃]
  generalize mulUp R U = b at h₂ ⊢
  generalize mulUp ρ O = a at h₁ ⊢
  nlinarith

end Square

end Transformer.Rotate90.CapriNano
