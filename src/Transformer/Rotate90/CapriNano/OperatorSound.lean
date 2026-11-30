module

public import Transformer.Rotate90.CapriNano.Operator

/-!
# Soundness of the operator bound
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Finset Landscape.Neural

noncomputable section

private theorem dec_zero (e D : ℕ) : dec 0 e D = (((D : ℤ) - 2 ^ e : ℤ) : ℝ) := by
  unfold dec
  push_cast
  rw [pow_zero, div_one]

/-- Without fractional bits `linK` is exact. -/
private theorem linK_int {n : ℕ} {as Xs s : List ℕ} {M : List (List ℕ)} (hM : IsMat 90 M.length n M) (hP : Packed 90 n M Xs s)
    (hlen : as.length = M.length) (hm : M.length ≤ 32) (has : Digits 100 as) {k : List ℕ → Bool}
    (h : linK 0 100 212 as Xs s k = true) :
    ∃ out, out.length = n ∧ Digits 100 out ∧
      (∀ i, i < n → dec 0 100 (at' out i) = combR 0 100 as M i) ∧ k out = true := by
  obtain ⟨out, hl, hd, hout, hk⟩ := linK_spec (n := n) hP.packs hlen.symm hM.width hP.length
    (by rw [hlen]; exact hP.sums) has hM.digits (by
      rw [hlen]
      exact slot_bound 90 (hm.trans_lt (by norm_num))) h
  refine ⟨out, hl, hd, fun i hi => ?_, hk⟩
  obtain ⟨h₁, h₂⟩ := hout i hi
  have e : combR 0 100 as M i =
      ((∑ k ∈ range as.length, ((at' as k : ℤ) - 2 ^ 100) * ((at' (M.getD k []) i : ℤ) - 2 ^ 100) : ℤ) : ℝ) := by
    unfold combR
    rw [Int.cast_sum]
    exact sum_congr rfl fun k _ => by rw [dec_zero, dec_zero, Int.cast_mul]
  rw [e, dec_zero] at h₁ h₂ ⊢
  rw [pow_zero, div_one] at h₂
  generalize (∑ k ∈ range as.length, ((at' as k : ℤ) - 2 ^ 100) * ((at' (M.getD k []) i : ℤ) - 2 ^ 100)) = z at h₁ h₂ ⊢
  generalize (at' out i : ℤ) - 2 ^ 100 = y at h₁ h₂ ⊢
  have h₃ : y ≤ z := by exact_mod_cast h₁
  have h₄ : z < y + 1 := by exact_mod_cast h₂
  rw [show y = z by omega]

private theorem rowsTimesK_spec {n : ℕ} {Xs s : List ℕ} {M : List (List ℕ)} (hM : IsMat 90 M.length n M)
    (hP : Packed 90 n M Xs s) (hm : M.length ≤ 32) (cs : List (List ℕ)) : ∀ {k : List (List ℕ) → Bool},
    (∀ c ∈ cs, c.length = M.length ∧ Digits 100 c) → rowsTimesK Xs s cs k = true →
    ∃ N, N.length = cs.length ∧ (∀ j, j < cs.length → (row N j).length = n ∧
      ∀ i, i < n → dec 0 100 (at' (row N j) i) = combR 0 100 (row cs j) M i) ∧ k N = true := by
  induction cs with
  | nil => exact fun _ h => ⟨[], rfl, fun j hj => absurd hj (Nat.not_lt_zero j), h⟩
  | cons c cs ih =>
    intro k hc h
    obtain ⟨hcl, hcd⟩ := hc c List.mem_cons_self
    obtain ⟨out, hl, hd, hout, h⟩ := linK_int hM hP hcl hm hcd h
    obtain ⟨N, hN, hv, hk⟩ := ih (fun c' hm => hc c' (List.mem_cons_of_mem _ hm)) h
    refine ⟨out :: N, congrArg Nat.succ hN, fun j hj => ?_, hk⟩
    cases j with
    | zero => exact ⟨hl, hout⟩
    | succ j => exact hv j (by simpa using hj)

private theorem squaresN_eq (A : List (List ℕ)) (hA : ∀ r ∈ A, r.length = 32) :
    (squaresN A : ℝ) = ∑ i ∈ range A.length, ∑ j ∈ range 32, dec 0 100 (at' (row A i) j) ^ 2 := by
  induction A with
  | nil => simp [squaresN]
  | cons r A ih =>
    rw [List.length_cons, sum_range_succ', add_comm]
    change ((sumSq 100 r + squaresN A : ℕ) : ℝ) = _
    rw [Nat.cast_add, ih fun r' hm => hA r' (List.mem_cons_of_mem _ hm), sumSq_real, hA r List.mem_cons_self]
    congr 1
    exact sum_congr rfl fun k _ => by rw [dec, pow_zero, div_one]; rfl

variable {ι : Type*} [Fintype ι] [Enum ι 32]

/-- The integers of a matrix with bias `2 ^ 100`. -/
def intv (A : List (List ℕ)) (i j : ι) : ℝ := dec 0 100 (at' (row A (idx i)) (idx j))

theorem gramK_spec {A : List (List ℕ)} {c : ℕ} (hA : A.length = 32) (h : gramK A c = true) :
    OpBound (intv A : ι → ι → ℝ) c := by
  unfold gramK at h
  obtain ⟨Xs, s, hM, hP, h⟩ := packK_spec A h
  obtain ⟨C, hC, hCA, h⟩ := columnsK_spec 32 h
  rw [hA] at hCA
  have hCd : ∀ c ∈ C, c.length = A.length ∧ Digits 100 c := by
    intro c hc
    obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hc
    obtain ⟨h1, h2⟩ := hCA j (hC ▸ hj)
    rw [row, List.getD_eq_getElem _ _ hj] at h1 h2
    refine ⟨h1.trans hA.symm, fun i => ?_⟩
    by_cases hi : i < 32
    · rw [h2 i hi]
      have : row A i ∈ A := by
        rw [row, List.getD_eq_getElem _ _ (hA ▸ hi)]
        exact List.getElem_mem _
      exact hM.digits _ this j
    · rw [at', List.getD_eq_default _ _ (by omega)]
      positivity
  obtain ⟨M, hMl, hMv, h⟩ := rowsTimesK_spec hM hP hA.le C hCd h
  rw [hC] at hMl hMv
  obtain ⟨Ys, t, hM', hP', h⟩ := packK_spec M h
  have hMd : ∀ c ∈ M, c.length = M.length ∧ Digits 100 c := fun c hc =>
    ⟨(hM'.width c hc).trans hMl.symm, hM'.digits c hc⟩
  obtain ⟨N, hNl, hNv, h⟩ := rowsTimesK_spec hM' hP' hMl.le M hMd h
  rw [hMl] at hNl hNv
  have hle := Nat.le_of_ble_eq_true h
  have hNw : ∀ r ∈ N, r.length = 32 := by
    intro r hr
    obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hr
    have := (hNv j (hNl ▸ hj)).1
    rwa [row, List.getD_eq_getElem _ _ hj] at this
  refine opBound_of_gram (M := fun i j => intv M i j) (N := fun i j => intv N i j) (fun i j => ?_) (fun i j => ?_)
    (Nat.cast_nonneg c) ?_
  · obtain ⟨-, hv⟩ := hMv (idx i) (idx_lt i)
    obtain ⟨hl, hcv⟩ := hCA (idx i) (idx_lt i)
    rw [intv, hv (idx j) (idx_lt j), combR, hl, ← sum_idx (ι := ι)]
    exact sum_congr rfl fun k _ => by rw [hcv (idx k) (idx_lt k)]; rfl
  · obtain ⟨-, hv⟩ := hNv (idx i) (idx_lt i)
    have hl : (row M (idx i)).length = 32 := (hMv (idx i) (idx_lt i)).1
    have hsym (k : ι) : dec 0 100 (at' (row M (idx i)) (idx k)) = dec 0 100 (at' (row M (idx k)) (idx i)) := by
      rw [(hMv (idx i) (idx_lt i)).2 (idx k) (idx_lt k), (hMv (idx k) (idx_lt k)).2 (idx i) (idx_lt i), combR, combR,
        (hCA (idx i) (idx_lt i)).1, (hCA (idx k) (idx_lt k)).1]
      refine sum_congr rfl fun l hl => ?_
      rw [(hCA (idx i) (idx_lt i)).2 l (mem_range.1 hl), (hCA (idx k) (idx_lt k)).2 l (mem_range.1 hl)]
      exact mul_comm _ _
    rw [intv, hv (idx j) (idx_lt j), combR, hl, ← sum_idx (ι := ι)]
    exact sum_congr rfl fun k _ => by rw [hsym k]; rfl
  · have hr : (squaresN N : ℝ) ≤ (c : ℝ) ^ 8 := by exact_mod_cast hle
    rw [squaresN_eq N hNw, hNl] at hr
    refine le_trans (le_of_eq ?_) hr
    rw [← sum_idx (ι := ι) fun i => ∑ j ∈ range 32, dec 0 100 (at' (row N i) j) ^ 2]
    refine sum_congr rfl fun i _ => ?_
    rw [← sum_idx (ι := ι) fun j => dec 0 100 (at' (row N (idx i)) j) ^ 2]
    rfl

end

end Transformer.Rotate90.CapriNano
