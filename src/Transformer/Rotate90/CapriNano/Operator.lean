module

public import Transformer.Rotate90.CapriNano.Gather
public import Transformer.Rotate90.CapriNano.Root

/-!
# Operator bounds from a fourth power

For a matrix `A` with Gram matrix `M = Aᵀ A`, the eighth power of the
Euclidean operator norm is at most the sum of the squares of `M²`. The
program forms `M²` with integers, as `linK` without fractional bits.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Finset Landscape.Neural

noncomputable section

variable {ι : Type*} [Fintype ι]

/-- Pair a vector with the image of another. -/
private theorem nrm_sq_le_of_inner {u v w : ι → ℝ} (h : nrm u ^ 2 = ∑ i, v i * w i) : nrm u ^ 2 ≤ nrm v * nrm w :=
  h.trans_le ((le_abs_self _).trans (abs_inner_le v w))

private theorem nrm_right_sq (A M : ι → ι → ℝ) (hM : ∀ i j, M i j = ∑ k, A k i * A k j) (u : ι → ℝ) :
    nrm (fun i => ∑ j, A i j * u j) ^ 2 = ∑ i, u i * dense M u i := by
  rw [nrm_sq]
  calc ∑ k, (∑ j, A k j * u j) ^ 2 = ∑ k, ∑ i, ∑ j, A k i * u i * (A k j * u j) :=
        sum_congr rfl fun k _ => by rw [pow_two, sum_mul_sum]
    _ = ∑ i, ∑ j, ∑ k, A k i * u i * (A k j * u j) := by
        rw [sum_comm]
        exact sum_congr rfl fun i _ => sum_comm
    _ = ∑ i, u i * dense M u i := by
        refine sum_congr rfl fun i _ => ?_
        rw [dense, mul_sum]
        refine sum_congr rfl fun j _ => ?_
        rw [hM j i, mul_sum, mul_sum]
        exact sum_congr rfl fun k _ => by ring

/-- Apply a symmetric matrix twice. -/
private theorem nrm_dense_sq (M N : ι → ι → ℝ) (hM : ∀ i j, M i j = M j i) (hN : ∀ i j, N i j = ∑ k, M k i * M k j)
    (u : ι → ℝ) : nrm (dense M u) ^ 2 = ∑ i, u i * dense N u i := by
  rw [← nrm_right_sq M N hN u]
  congr 2
  funext j
  exact sum_congr rfl fun i _ => by rw [hM i j, mul_comm]

/-- An operator bound of the transposed map gives one of the map. -/
theorem OpBound.of_right {A : ι → ι → ℝ} {c : ℝ} (hc : 0 ≤ c)
    (h : ∀ u : ι → ℝ, nrm (fun i => ∑ j, A i j * u j) ≤ c * nrm u) : OpBound A c := by
  refine ⟨hc, fun v => ?_, h⟩
  have e : nrm (dense A v) ^ 2 = ∑ i, v i * ∑ j, A i j * dense A v j := by
    rw [nrm_sq]
    generalize hd : dense A v = d
    simp only [mul_sum]
    rw [sum_comm]
    refine sum_congr rfl fun j _ => ?_
    have hj : d j = ∑ i, v i * A i j := (congrFun hd j).symm
    rw [pow_two]
    nth_rewrite 1 [hj]
    rw [sum_mul]
    exact sum_congr rfl fun i _ => by ring
  have h1 := nrm_sq_le_of_inner e
  have h2 := mul_le_mul_of_nonneg_left (h (dense A v)) (nrm_nonneg v)
  have h3 := nrm_nonneg (dense A v)
  rcases h3.eq_or_lt with h0 | h0
  · rw [← h0]
    exact mul_nonneg hc (nrm_nonneg v)
  · refine le_of_mul_le_mul_right ?_ h0
    calc nrm (dense A v) * nrm (dense A v) = nrm (dense A v) ^ 2 := by ring
      _ ≤ _ := h1.trans h2
      _ = _ := by ring

theorem opBound_of_gram {A M N : ι → ι → ℝ} (hM : ∀ i j, M i j = ∑ k, A k i * A k j)
    (hN : ∀ i j, N i j = ∑ k, M k i * M k j) {c : ℝ} (hc : 0 ≤ c) (h : ∑ i, ∑ j, N i j ^ 2 ≤ c ^ 8) : OpBound A c := by
  refine OpBound.of_right hc fun u => ?_
  have hsym : ∀ i j, M i j = M j i := fun i j => by
    rw [hM, hM]
    exact sum_congr rfl fun k _ => mul_comm _ _
  have hu := nrm_nonneg u
  have h1 := nrm_sq_le_of_inner (nrm_right_sq A M hM u)
  have h2 := nrm_sq_le_of_inner (nrm_dense_sq M N hsym hN u)
  have h3 := (frob_opBound N).left u
  have hF : frob N ≤ c ^ 4 := Real.sqrt_le_iff.2 ⟨by positivity, h.trans_eq (by ring)⟩
  set a := nrm fun i => ∑ j, A i j * u j
  set b := nrm (dense M u)
  have ha : 0 ≤ a := nrm_nonneg _
  have hb : 0 ≤ b := nrm_nonneg _
  have h4 : b ^ 2 ≤ (c ^ 2 * nrm u) ^ 2 := by
    calc b ^ 2 ≤ nrm u * nrm (dense N u) := h2
      _ ≤ nrm u * (c ^ 4 * nrm u) := mul_le_mul_of_nonneg_left (h3.trans (mul_le_mul_of_nonneg_right hF hu)) hu
      _ = _ := by ring
  have h5 : b ≤ c ^ 2 * nrm u := le_of_sq_le_sq h4 (by positivity)
  refine le_of_sq_le_sq ?_ (by positivity)
  calc a ^ 2 ≤ nrm u * b := h1
    _ ≤ nrm u * (c ^ 2 * nrm u) := mul_le_mul_of_nonneg_left h5 hu
    _ = (c * nrm u) ^ 2 := by ring

theorem OpBound.add_frob {A B : ι → ι → ℝ} {c ε : ℝ} (hA : OpBound A c) (h : frob (fun i j => B i j - A i j) ≤ ε) :
    OpBound B (c + ε) := by
  have hε : 0 ≤ ε := (frob_nonneg _).trans h
  refine OpBound.of_right (add_nonneg hA.nonneg hε) fun u => ?_
  have e : (fun i => ∑ j, B i j * u j) = fun i => (∑ j, A i j * u j) + ∑ j, (B i j - A i j) * u j := by
    funext i
    rw [← sum_add_distrib]
    exact sum_congr rfl fun j _ => by ring
  rw [e, add_mul]
  exact (nrm_add_le _ _).trans (add_le_add (hA.right u)
    (((frob_opBound _).right u).trans (mul_le_mul_of_nonneg_right h (nrm_nonneg u))))

/-- Products of integer vectors, with bias `2 ^ 100`. -/
def rowsTimesK (Xs s : List ℕ) (cs : List (List ℕ)) : (List (List ℕ) → Bool) → Bool :=
  List.rec (motive := fun _ => (List (List ℕ) → Bool) → Bool) (fun k => k [])
    (fun c _ ih k => linK 0 100 212 c Xs s fun out => ih fun l => k (List.cons out l)) cs

/-- The sum of all squared entries of integers with bias `2 ^ 100`. -/
def squaresN (A : List (List ℕ)) : ℕ := List.rec (motive := fun _ => ℕ) 0 (fun r _ ih => Nat.add (sumSq 100 r) ih) A

/-- Check that the sum of squares of `(Aᵀ A)²` is at most `c ^ 8`, for integers `A` with bias `2 ^ 100`. -/
def gramK (A : List (List ℕ)) (c : ℕ) : Bool :=
  packK 90 32 A fun Xs s => columnsK 32 A fun C => rowsTimesK Xs s C fun M =>
  packK 90 32 M fun Ys t => rowsTimesK Ys t M fun N => Nat.ble (squaresN N) (Nat.pow c 8)

end

end Transformer.Rotate90.CapriNano
