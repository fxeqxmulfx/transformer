module

public import Transformer.Rotate90.CapriNano.Block

/-!
# A residual block on the grid, backward

The matrix cotangent of a block is the outer product of the normalized
input and the cotangent at the dense output. Its factors and a Frobenius
radius of the product are kept for the chunk's gradient.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

/-- The factors of a matrix cotangent and the radius of their product. -/
structure Outer where
  left : List ℕ
  right : List ℕ
  radius : ℕ

/-- The adjoint of a block, from the traces that its forward pass left. -/
def blockBackK (p gn gj : ℕ) (l : Layer) (I j ρn : ℕ) (N : List ℕ) (I' j' ρy : ℕ) (Y : List ℕ) (ρ : ℕ) (u : List ℕ)
    (k : ℕ → List ℕ → Outer → Bool) : Bool :=
  scaleK p (Nat.add p 10) gn u fun gu =>
  gateK (Nat.add p 10) Y gu fun t =>
  nrmUpK p t fun Ut =>
  backK p I' j' ρy Y (Nat.add (mulUp ρ gj) 8192) Ut t fun ρz z =>
  nrmUpK p z fun Uz =>
  linK p (Nat.add p 10) (Nat.add (Nat.mul 2 p) 32) z (Layer.cols l) (Layer.colSums l) fun w =>
  force (Nat.add ρ (adjointRadius (Layer.radius l) (Layer.op l) ρz Uz)) fun ρd =>
  addK (Nat.add p 10) u w fun d =>
  nrmUpK p d fun Ud =>
  backK p I j ρn N ρd Ud d fun ρ' out =>
  force (Nat.add (Nat.add (mulUp ρn Uz) (Nat.shiftRight (Nat.mul 1449 ρz) 8)) 1) fun ρA =>
  k ρ' out (Outer.mk N z ρA)

variable {ι : Type*} [Fintype ι] [Enum ι 32]

/-- The kept factors are near those of a matrix cotangent. -/
structure OuterNear (p : ℕ) (g : Outer) (n z : ι → ℝ) : Prop where
  left : g.left.length = 32 ∧ Digits (p + 10) g.left
  right : g.right.length = 32 ∧ Digits (p + 10) g.right
  near : frob (fun i j => n i * z j - vec p g.left i * vec p g.right j) ≤ g.radius * ulp p

omit [Enum ι 32] in
theorem frob_add_le {κ : Type*} [Fintype κ] (A B : ι → κ → ℝ) : frob (fun i j => A i j + B i j) ≤ frob A + frob B := by
  have h (M : ι → κ → ℝ) : frob M = nrm fun k : ι × κ => M k.1 k.2 := by
    unfold frob nrm
    rw [Fintype.sum_prod_type]
  rw [h, h, h]
  exact nrm_add_le _ _

omit [Enum ι 32] in
private theorem frob_outer {κ : Type*} [Fintype κ] (u : ι → ℝ) (v : κ → ℝ) : frob (fun i j => u i * v j) = nrm u * nrm v := by
  unfold frob nrm
  rw [← Real.sqrt_mul (sum_sq_nonneg u), sum_mul_sum]
  simp only [mul_pow]

private theorem abs_vec_le {p : ℕ} {D : List ℕ} (h : Digits (p + 10) D) (i : ι) : |(vec p D : ι → ℝ) i| ≤ 1024 :=
  abs_dec_le (h _)

private theorem nrm_vec_le {p : ℕ} {D : List ℕ} (h : Digits (p + 10) D) : nrm (vec p D : ι → ℝ) ≤ 6144 := by
  refine (nrm_le_six (by norm_num : (0 : ℝ) ≤ 1024) fun i => abs_vec_le h i).trans_eq ?_
  norm_num

private theorem gain_near {p gn gj ρ : ℕ} {gain : ℝ} {D : List ℕ} {u : ι → ℝ} (hg : GainNear p gn gj gain)
    (hu : Near p ρ D u) {k : List ℕ → Bool} (h : scaleK p (p + 10) gn D k = true) :
    ∃ out, Near p (mulUp ρ gj + 8192) out (fun i => gain * u i) ∧ k out = true := by
  obtain ⟨out, hlen, hdig, hout, hk⟩ := scaleK_spec h
  refine ⟨out, ⟨hlen.trans hu.length, hdig, ?_⟩, hk⟩
  have hu0 := ulp_pos p
  have t₁ : nrm (fun i => gain * u i - gn * ulp p * (vec p D : ι → ℝ) i) ≤ gain * (ρ * ulp p) + ulp p * 6144 := by
    have e : (fun i => gain * u i - gn * ulp p * (vec p D : ι → ℝ) i) =
        fun i => gain * (u i - vec p D i) + (gain - gn * ulp p) * (vec p D : ι → ℝ) i := by
      funext i
      ring
    rw [e]
    refine (nrm_add_le _ _).trans (add_le_add ?_ ?_)
    · rw [nrm_mul, abs_of_nonneg hg.nonneg]
      exact mul_le_mul_of_nonneg_left hu.near hg.nonneg
    · rw [nrm_mul]
      exact mul_le_mul hg.grid (nrm_vec_le hu.digits) (nrm_nonneg _) hu0.le
  have t₂ : nrm (fun i => gn * ulp p * (vec p D : ι → ℝ) i - vec p out i) ≤ 6 * ulp p := by
    refine nrm_le_six hu0.le fun i => ?_
    have := abs_floor (hout (idx i) (by rw [hu.length]; exact idx_lt i))
    rwa [← mul_one_div, show (1 : ℝ) / 2 ^ p = ulp p from rfl] at this
  have t := nrm_sub_le (fun i => gain * u i) (fun i => gn * ulp p * (vec p D : ι → ℝ) i) (vec p out)
  have h₁ : gain * ρ ≤ mulUp ρ gj :=
    (mul_comm _ _).trans_le ((mul_le_mul_of_nonneg_left hg.le (Nat.cast_nonneg _)).trans (mul_fx_le_mulUp ρ gj))
  push_cast
  nlinarith

theorem sum_near {p ρ σ : ℕ} {D F : List ℕ} {u v : ι → ℝ} (hu : Near p ρ D u) (hv : Near p σ F v) {k : List ℕ → Bool}
    (h : addK (p + 10) D F k = true) : ∃ out, Near p (ρ + σ) out (fun i => u i + v i) ∧ k out = true := by
  obtain ⟨out, hlen, hdig, hout, hk⟩ := addK_spec (p := p) h
  refine ⟨out, ⟨hlen.trans hu.length, hdig, ?_⟩, hk⟩
  have e : (fun i => u i + v i - vec p out i) = fun i => (u i - vec p D i) + (v i - vec p F i) := by
    funext i
    have := hout (idx i) (by rw [hu.length]; exact idx_lt i)
    change vec p out i = vec p D i + vec p F i at this
    rw [this]
    ring
  rw [e]
  push_cast
  rw [add_mul]
  exact (nrm_add_le _ _).trans (add_le_add hu.near hv.near)

private theorem outer_near {p ρn ρz U : ℕ} {N Z : List ℕ} {n z : ι → ℝ} (hn : Near p ρn N n) (hz : Near p ρz Z z)
    (hn0 : nrm n ≤ 1449 / 256) (hU : nrm (vec p Z : ι → ℝ) ≤ fx U) :
    OuterNear p ⟨N, Z, mulUp ρn U + Nat.shiftRight (Nat.mul 1449 ρz) 8 + 1⟩ n z := by
  refine ⟨⟨hn.length, hn.digits⟩, ⟨hz.length, hz.digits⟩, ?_⟩
  have e : (fun i j => n i * z j - (vec p N : ι → ℝ) i * (vec p Z : ι → ℝ) j) = fun i j =>
      (n i - vec p N i) * vec p Z j + n i * (z j - vec p Z j) := by
    funext i j
    ring
  have hu := ulp_pos p
  rw [e]
  refine (frob_add_le _ _).trans ?_
  rw [frob_outer, frob_outer]
  have h₁ := mul_le_mul hn.near hU (nrm_nonneg _) (by positivity)
  have h₂ := mul_le_mul hn0 hz.near (nrm_nonneg _) (by norm_num)
  have h₃ := mul_fx_le_mulUp ρn U
  have h₄ := shift_mul_bound (c := 1449) (R := ρz) (s := 8)
  push_cast at h₄ ⊢
  generalize (Nat.shiftRight (Nat.mul 1449 ρz) 8 : ℕ) = b at h₄ ⊢
  generalize mulUp ρn U = a at h₃ ⊢
  nlinarith

theorem blockBackK_spec {p gn gj ρ I j ρn I' j' ρy : ℕ} {gain : ℝ} {l : Layer} {w : ι → ι → ℝ} {N Y D : List ℕ}
    {x u : ι → ℝ} (hp : 32 ≤ p) (hg : GainNear p gn gj gain) (hl : LayerNear p l w) (hs : Site p I j ρn N x)
    (hs' : Site p I' j' ρy Y (dense w (rmsNorm epsilon x)))
    (hsign : ∀ i : ι, 0 < (vec p Y : ι → ℝ) i ↔ 0 < rmsNorm epsilon (dense w (rmsNorm epsilon x)) i)
    (hu : Near p ρ D u) {k : ℕ → List ℕ → Outer → Bool}
    (h : blockBackK p gn gj l I j ρn N I' j' ρy Y ρ D k = true) :
    ∃ ρ' out g, let dz := rmsTangent (dense w (rmsNorm epsilon x)) fun i =>
        reluTangent (rmsNorm epsilon (dense w (rmsNorm epsilon x)) i) (gain * u i)
      Near p ρ' out (rmsTangent x fun i => u i + denseAdjoint w dz i) ∧
        OuterNear p g (rmsNorm epsilon x) dz ∧ k ρ' out g = true := by
  have : Nonempty ι := ⟨(Enum.equiv (ι := ι)).symm 0⟩
  obtain ⟨A, C, hA, -, hC, hP, hT⟩ := hl.holds
  simp only [blockBackK, force_eq] at h
  obtain ⟨gu, hgu, h⟩ := gain_near hg hu h
  obtain ⟨t, ht, h⟩ := gateK_near hs'.near.length hgu hsign h
  obtain ⟨Ut, hUt, h⟩ := nrmUpK_spec (ι := ι) hp ht.length h
  obtain ⟨ρz, z, hz, h⟩ := backK_spec hs' ht hUt h
  obtain ⟨Uz, hUz, h⟩ := nrmUpK_spec (ι := ι) hp hz.length h
  obtain ⟨W, hW, h⟩ := denseAdjoint_near hA hC hP hT hz hUz h
  obtain ⟨d, hd, h⟩ := sum_near hu hW h
  obtain ⟨Ud, hUd, h⟩ := nrmUpK_spec (ι := ι) hp hd.length h
  obtain ⟨ρ', out, hout, hk⟩ := backK_spec hs hd hUd h
  exact ⟨ρ', out, _, hout,
    outer_near hs.near hz ((nrm_rmsNorm_le epsilon_pos x).trans sqrt_card_le) hUz, hk⟩

end

end Transformer.Rotate90.CapriNano
