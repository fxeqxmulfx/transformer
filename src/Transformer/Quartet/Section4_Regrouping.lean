module

public import Transformer.Quartet.Section3_Codebook

/-!
# Choosing the shared groups before a backward GEMM

Quartet II (arXiv:2601.22813v2), §§3.1, 3.3 and 4. The manuscript
uses consecutive groups of sixteen after the common rotation. As an
alternative, apply one permutation of the contraction coordinates to every
row of both operands. It can depend on both unrounded tensors. Independent
operand rounding still gives the correct expectation for every matrix entry.

The pair of values 1 and 5/4 illustrates the cost of fixing the original
groups. Any shared scale incurs positive error on these two values. Putting
the ones and the five-quarters in separate groups represents both exactly.
The lower bound in `Codebook.sphere_lower_bound` applies for each fixed
layout. Regrouping changes which coordinates must share a scale. Both
operands use the same layout along the contraction dimension.
-/

@[expose] public section

namespace Transformer.Quartet.Regrouping

open Codebook

/-- Apply one common ordering to the rotated coordinates before making the
§3.1 blocks. The permutation may move a coordinate across a group boundary. -/
def regroup {g : ℕ} (σ : Equiv.Perm (Fin g × Fin 16)) (x : Fin g → Block)
    (i : Fin g) (j : Fin 16) : ℝ := x (σ (i, j)).1 (σ (i, j)).2

/-- Permuting the inner dimension in both §4 operands preserves a contraction
exactly, including when the permutation was chosen from the unrounded inputs. -/
theorem regroup_dot {g : ℕ} (σ : Equiv.Perm (Fin g × Fin 16)) (x z : Fin g → Block) :
    (∑ i, ∑ j, regroup σ x i j * regroup σ z i j) = ∑ i, ∑ j, x i j * z i j := by
  simpa only [Fintype.sum_prod_type, regroup] using
    Equiv.sum_comp σ (fun u => x u.1 u.2 * z u.1 u.2)

/-- The expected §4 backward matrix product for one common RHT and one common
permutation. For any fixed inputs, choosing the permutation before drawing
independent operand coins gives an unbiased result simultaneously entrywise. -/
theorem backward_matrix {rows cols : Type*} {n m k : ℕ}
    (ε : Fin (2 ^ k) → Fin 16 → Bool) (σ : Equiv.Perm (Fin (2 ^ k) × Fin 16))
    (x : rows → Fin (2 ^ k) → Block) (z : cols → Fin (2 ^ k) → Block)
    (p : rows → Fin (2 ^ k) → Fin n → ℝ) (q : cols → Fin (2 ^ k) → Fin m → ℝ)
    (v : rows → Fin (2 ^ k) → Fin n → Block) (w : cols → Fin (2 ^ k) → Fin m → Block)
    (hx : ∀ r i, Represents (p r i) (v r i) (regroup σ (rht k ε (x r)) i))
    (hz : ∀ c i, Represents (q c i) (w c i) (regroup σ (rht k ε (z c)) i)) :
    ∀ r c, (∑ i, ∑ j, ∑ a, ∑ b, (p r i a * q c i b) * (v r i a j * w c i b j)) =
      ∑ i, ∑ j, x r i j * z c i j := by
  intro r c
  rw [← sum_rht_mul_rht ε (x r) (z c), ← regroup_dot σ]
  exact Finset.sum_congr rfl fun i _ =>
    Finset.sum_congr rfl fun j _ => (hx r i).product_mean (hz c i) j

/-- Two mixed lanes of a §3.1 group have squared error at least 1/400 for
every scale, even allowing any real multiplier. The best ray has ratio 4/3.
The proof checks the angle against every signed E2M1 direction. -/
theorem mixed_pair_floor {a b : ℝ} (ha : a ∈ fp4) (hb : b ∈ fp4) (s : ℝ) :
    1 / 400 ≤ (s * a - 1)^2 + (s * b - 5 / 4)^2 := by
  have angle : a^2 + b^2 ≤ 25 * (4*b - 5*a)^2 := by
    simp only [fp4, Set.mem_insert_iff, Set.mem_singleton_iff] at ha hb
    rcases ha with (rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl) <;>
      rcases hb with (rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl) <;>
      norm_num
  by_cases h : a^2 + b^2 = 0
  · have ha0 : a^2 = 0 := by nlinarith [sq_nonneg a, sq_nonneg b]
    have hb0 : b^2 = 0 := by linarith
    simp only [sq_eq_zero_iff] at ha0 hb0
    norm_num [ha0, hb0]
  · have pos : 0 < a^2 + b^2 := lt_of_le_of_ne (by positivity) (Ne.symm h)
    have decomp : (a^2+b^2) * ((s*a-1)^2 + (s*b-5/4)^2) =
        (s*(a^2+b^2)-a-5*b/4)^2 + (b-5*a/4)^2 := by ring
    by_contra! low
    nlinarith only [mul_lt_mul_of_pos_left low pos, angle, decomp,
      sq_nonneg (s*(a^2+b^2)-a-5*b/4)]

/-- A legal FP4 pair attaining that distance at a real scale. -/
example : (3 : ℝ) ∈ fp4 ∧ (4 : ℝ) ∈ fp4 ∧
    (((8 / 25 : ℝ) * 3 - 1)^2 + ((8 / 25 : ℝ) * 4 - 5 / 4)^2) = 1 / 400 := by
  norm_num [fp4]

/-- Two homogeneous blocks, each exactly encodable at tensor scale one. -/
noncomputable def homogeneous (i : Fin 2) : Block := fun _ => if i = 0 then 1 else 5 / 4

/-- Exchange the first lanes of the two homogeneous blocks, forcing two
different magnitudes into each fixed group. This permutation is its own inverse. -/
def exchange : Equiv.Perm (Fin 2 × Fin 16) := Equiv.swap (0, 0) (1, 0)

/-- A strict layout separation for the §3.1 encoding. In the exchanged layout
two lanes in the first block already incur error 1/400 or more in *every*
legal output. Undoing the exchange gives two exactly representable blocks. -/
theorem strict_layout_gain :
    (∀ t, ∀ v ∈ words t,
      1 / 400 ≤ (v 1 - regroup exchange homogeneous 0 1)^2 +
        (v 0 - regroup exchange homogeneous 0 0)^2) ∧
    (∀ i, regroup exchange (regroup exchange homogeneous) i ∈ words 1) := by
  constructor
  · rintro t v ⟨g, -, -, q, hq, hv⟩
    rw [hv 1, hv 0]
    simpa [regroup, exchange, homogeneous, Equiv.swap_apply_def] using
      mixed_pair_floor (hq 1) (hq 0) (t*g)
  · intro i
    have undo : regroup exchange (regroup exchange homogeneous) i = homogeneous i := by
      funext j
      simp [regroup, exchange]
    rw [undo]
    have enc (u : ℝ) (hu : u ∈ fp8) (hp : 0 < u) : (fun _ => u) ∈ words 1 := by
      exact ⟨u, hu, hp, fun _ => 1, fun _ => by norm_num [fp4], fun _ => by ring⟩
    change (fun _ : Fin 16 => if i = 0 then (1 : ℝ) else 5 / 4) ∈ words 1
    by_cases hi : i = 0
    · simp only [ite_eq_left hi]
      exact enc 1 ⟨by norm_num, 1, 0, by norm_num⟩ (by norm_num)
    · simp only [ite_eq_right hi]
      exact enc (5/4) ⟨by norm_num, 10, -3, by norm_num⟩ (by norm_num)

/-- Randomization cannot eliminate the error in the first mixed block. The
floor holds for any finite law, even with a different tensor scale per draw
and without assuming the law has the input as its mean. -/
theorem mixed_expected_floor {n : ℕ} (p : Fin n → ℝ) (v : Fin n → Block)
    (hp : ∀ a, 0 ≤ p a) (hmass : ∑ a, p a = 1) (hv : ∀ a, ∃ t, v a ∈ words t) :
    1 / 400 ≤ ∑ a, p a * error (v a) (regroup exchange homogeneous 0) := by
  let x := regroup exchange homogeneous 0
  have floor (a : Fin n) : 1 / 400 ≤ error (v a) x := by
    obtain ⟨t, h⟩ := hv a
    have subset := Finset.sum_le_sum_of_subset_of_nonneg
      (f := fun j => (v a j - x j)^2) (Finset.subset_univ ({1, 0} : Finset (Fin 16)))
      (fun j _ _ => sq_nonneg _)
    rw [Finset.sum_pair (by decide : (1 : Fin 16) ≠ 0)] at subset
    exact (strict_layout_gain.1 t (v a) h).trans subset
  have weighted := Finset.sum_le_sum fun a (_ : a ∈ Finset.univ) =>
    mul_le_mul_of_nonneg_left (floor a) (hp a)
  rwa [← Finset.sum_mul, hmass, one_mul] at weighted

/-- A unit point mass on the zero word meets the mixed-block floor hypotheses. -/
example : (∀ a : Fin 1, 0 ≤ (fun _ => (1 : ℝ)) a) ∧ (∑ _ : Fin 1, (1 : ℝ)) = 1 ∧
    ∀ _a : Fin 1, ∃ t : ℝ, (fun _ => (0 : ℝ)) ∈ words t := by
  refine ⟨by simp, by simp, fun _ => ⟨1, 1, ⟨by norm_num, 1, 0, by norm_num⟩, by norm_num,
    fun _ => 0, fun _ => by norm_num [fp4], fun _ => by ring⟩⟩

/-- One-point zero laws realize both matrix hypotheses for arbitrary rows
and any common permutation of two groups. -/
example (ε : Fin (2 ^ 1) → Fin 16 → Bool) (σ : Equiv.Perm (Fin (2 ^ 1) × Fin 16)) :
    ∀ (_r : Fin 3) i, Represents (n := 1) (fun _ => 1) (fun _ _ => 0)
      (regroup σ (rht 1 ε (fun _ _ => 0)) i) := by
  intro r i
  exact ⟨by simp, by simp, by simp [regroup, rht]⟩

end Transformer.Quartet.Regrouping
