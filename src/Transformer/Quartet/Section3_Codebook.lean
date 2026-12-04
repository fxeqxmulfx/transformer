module

public import Transformer.Quartet.Hadamard
public import Transformer.Quartet.Section3_Grids

/-!
# Unbiased distributions on NVFP4 blocks

Quartet II (arXiv:2601.22813v2), §3.1, §3.3 and Algorithm 1.
Choose a distribution on complete 16-entry outputs before drawing one word.
A law with the input group as its barycenter is exactly unbiased at a fixed
rotation. A sphere around any center gives a lower bound on the MSE of
*every* such law on the codebook. The Rust solver uses this bound to check
its answer without enumerating the exponentially many blocks.
-/

@[expose] public section

namespace Transformer.Quartet.Codebook

abbrev Block := Fin 16 → ℝ

/-- Squared Euclidean error summed over one NVFP4 group (§3.1). -/
def error (v c : Block) : ℝ := ∑ j, (v j - c j) ^ 2

/-- All dequantized blocks at a fixed positive tensor scale `t` (§3.1).
The zero scale is redundant since FP4 code zero is available at any scale. -/
def words (t : ℝ) : Set Block :=
  {v | ∃ g ∈ fp8, 0 < g ∧ ∃ q : Block, (∀ j, q j ∈ fp4) ∧ ∀ j, v j = t * g * q j}

/-- Blocks available with an arbitrary nonnegative real group multiplier. -/
def rays : Set Block :=
  {v | ∃ s : ℝ, 0 ≤ s ∧ ∃ q : Block, (∀ j, q j ∈ fp4) ∧ ∀ j, v j = s * q j}

/-- Freeing the shared scale includes every positive-tensor-scale output (§3.1). -/
theorem words_subset_rays {t : ℝ} (ht : 0 < t) : words t ⊆ rays := by
  rintro v ⟨g, -, hg, q, hq, hv⟩
  exact ⟨t * g, (mul_pos ht hg).le, q, hq, hv⟩

variable {n : ℕ}

/-- The probability and barycenter constraints on a finite group encoder. -/
def Represents (p : Fin n → ℝ) (v : Fin n → Block) (x : Block) : Prop :=
  (∀ a, 0 ≤ p a) ∧ (∑ a, p a) = 1 ∧ ∀ j, (∑ a, p a * v a j) = x j

/-- Every input in the NVFP4 dynamic range at tensor scale `t` admits an
unbiased finite encoding (§3.1). Mix the corners at the largest group
scale 448, choosing the two endpoint probabilities separately in each lane. -/
theorem exists_represents {t : ℝ} (ht : 0 < t) (x : Block)
    (hx : ∀ j, |x j| ≤ t * 448 * 6) :
    ∃ (n : ℕ) (p : Fin n → ℝ) (v : Fin n → Block), Represents p v x ∧
      ∀ a, v a ∈ words t := by
  classical
  let m := t * 448 * 6
  have hm : 0 < m := by dsimp [m]; positivity
  let prob (j : Fin 16) (b : Bool) := (m + (if b then x j else -x j)) / (2 * m)
  let value (b : Bool) := if b then m else -m
  have nonneg (j : Fin 16) (b : Bool) : 0 ≤ prob j b := by
    have bounds := abs_le.mp (hx j)
    change -m ≤ x j ∧ x j ≤ m at bounds
    apply div_nonneg _ (by positivity)
    cases b <;> dsimp <;> linarith
  have mass (j : Fin 16) : ∑ b, prob j b = 1 := by
    rw [Fintype.sum_bool]
    dsimp [prob]
    field_simp
    linarith
  have mean (j : Fin 16) : ∑ b, prob j b * value b = x j := by
    rw [Fintype.sum_bool]
    dsimp [prob, value]
    field_simp
    ring
  let e := (Fintype.equivFin (Fin 16 → Bool)).symm
  let weight (s : Fin 16 → Bool) := ∏ j, prob j (s j)
  refine ⟨_, fun i => weight (e i), fun i j => value (e i j), ⟨?_, ?_, ?_⟩, ?_⟩
  · exact fun i => Finset.prod_nonneg fun j _ => nonneg j _
  · rw [e.sum_comp weight]
    change (∑ s : Fin 16 → Bool, ∏ j, prob j (s j)) = 1
    rw [← Fintype.prod_sum]
    simp only [mass, Finset.prod_const_one]
  · intro j
    rw [e.sum_comp (fun s => weight s * value (s j))]
    let factor (k : Fin 16) (b : Bool) := prob k b * (if k = j then value b else 1)
    have one (k : Fin 16) : ∑ b, factor k b = if k = j then x k else 1 := by
      by_cases h : k = j
      · simpa only [factor, ite_eq_left h] using mean k
      · simpa only [factor, ite_eq_right h, mul_one] using mass k
    have expand (s : Fin 16 → Bool) : weight s * value (s j) = ∏ k, factor k (s k) := by
      simp only [factor, Finset.prod_mul_distrib, Fintype.prod_ite_eq', weight]
    simp_rw [expand]
    rw [← Fintype.prod_sum]
    simp_rw [one]
    exact Fintype.prod_ite_eq' _ _
  · intro i
    refine ⟨448, ⟨by norm_num, 14, 5, by norm_num⟩, by norm_num,
      fun j => if e i j then 6 else -6, ?_, ?_⟩
    · intro j
      cases h : e i j <;> norm_num [h, fp4]
    · intro j
      cases e i j <;> simp [value, m]

/-- Translating the origin of the squared-error objective adds the squared
distance between the input and the new origin (alternative to §3.3). -/
theorem recenter {p : Fin n → ℝ} {v : Fin n → Block} {x : Block}
    (h : Represents p v x) (c : Block) :
    (∑ a, p a * error (v a) c) = (∑ a, p a * error (v a) x) + error x c := by
  have coord (j : Fin 16) :
      (∑ a, p a * (v a j - c j)^2) = (∑ a, p a * (v a j - x j)^2) + (x j - c j)^2 := by
    have expand (a : Fin n) : p a * (v a j - c j)^2 =
        p a * (v a j - x j)^2 + (p a * v a j) * (2 * (x j - c j)) +
        p a * ((c j)^2 - (x j)^2) := by ring
    simp_rw [expand]
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul,
      h.2.1, h.2.2]
    ring
  have swap (b : Block) : (∑ a, p a * error (v a) b) =
      ∑ j, ∑ a, p a * (v a j - b j)^2 := by
    simp only [error, Finset.mul_sum]
    exact Finset.sum_comm
  rw [swap c, swap x]
  simp_rw [coord]
  exact Finset.sum_add_distrib

/-- If every legal output lies outside an open sphere of squared radius
`r` about `c`, then `r - error x c` lower-bounds the total expected squared
error of every unbiased law. Take `S = words t` for a given tensor scale or
`S = rays` for a bound simultaneously valid at all positive tensor scales. -/
theorem sphere_lower_bound {S : Set Block} {p : Fin n → ℝ} {v : Fin n → Block}
    {x c : Block} {r : ℝ} (h : Represents p v x) (hv : ∀ a, v a ∈ S)
    (hr : ∀ z ∈ S, r ≤ error z c) :
    r - error x c ≤ ∑ a, p a * error (v a) x := by
  have hle : (∑ a, p a * r) ≤ ∑ a, p a * error (v a) c :=
    Finset.sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (hr _ (hv a)) (h.1 a)
  rw [← Finset.sum_mul, h.2.1, one_mul, recenter h c] at hle
  linarith

/-- A barycentric law supported on the nearest words attains the sphere
bound, so no other unbiased law on the same codebook has lower MSE. -/
theorem optimal_of_sphere {S : Set Block} {p : Fin n → ℝ}
    {v : Fin n → Block} {x c : Block} {r : ℝ}
    (h : Represents p v x) (hnear : ∀ a, error (v a) c = r)
    (hv : ∀ a, v a ∈ S) (hr : ∀ z ∈ S, r ≤ error z c) :
    IsLeast {e | ∃ (m : ℕ) (q : Fin m → ℝ) (w : Fin m → Block),
      Represents q w x ∧ (∀ b, w b ∈ S) ∧ e = ∑ b, q b * error (w b) x}
      (∑ a, p a * error (v a) x) := by
  refine ⟨⟨n, p, v, h, hv, rfl⟩, ?_⟩
  rintro _ ⟨m, q, w, hq, hw, rfl⟩
  have hit := recenter h c
  simp_rw [hnear] at hit
  rw [← Finset.sum_mul, h.2.1, one_mul] at hit
  linarith [sphere_lower_bound hq hw hr]

/-- Independent draws give the product of the input coordinates in expectation (§4). -/
theorem Represents.product_mean {m : ℕ} {p : Fin n → ℝ} {q : Fin m → ℝ}
    {v : Fin n → Block} {w : Fin m → Block} {x z : Block}
    (hx : Represents p v x) (hz : Represents q w z) (j : Fin 16) :
    (∑ a, ∑ b, (p a * q b) * (v a j * w b j)) = x j * z j := by
  rw [← hx.2.2 j, ← hz.2.2 j, Finset.sum_mul_sum]
  exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring

/-- With independent operand draws, each product in the §4 backward GEMM
has its exact mean whenever both finite laws reproduce the rotated inputs.
The two operands share the fixed RHT seed. -/
theorem backward_dot {m k : ℕ} (ε : Fin (2 ^ k) → Fin 16 → Bool)
    (x z : Fin (2 ^ k) → Block) (p : Fin (2 ^ k) → Fin n → ℝ)
    (q : Fin (2 ^ k) → Fin m → ℝ) (v : Fin (2 ^ k) → Fin n → Block)
    (w : Fin (2 ^ k) → Fin m → Block)
    (hx : ∀ i, Represents (p i) (v i) (rht k ε x i))
    (hz : ∀ i, Represents (q i) (w i) (rht k ε z i)) :
    (∑ i, ∑ j, ∑ a, ∑ b, (p i a * q i b) * (v i a j * w i b j)) =
      ∑ i, ∑ j, x i j * z i j := by
  rw [← sum_rht_mul_rht ε x z]
  exact Finset.sum_congr rfl fun i _ =>
    Finset.sum_congr rfl fun j _ => (hx i).product_mean (hz i) j

/-- The constant word with scale 1 and FP4 code 1 realizes the probability,
sphere and codebook hypotheses at zero radius for both laws. -/
example :
    let x : Block := fun _ => 1
    Represents (n := 1) (fun _ => 1) (fun _ => x) x ∧ x ∈ words 1 ∧
      error x x = 0 ∧ (∀ z ∈ words 1, 0 ≤ error z x) ∧ (0 : ℝ) < 1 := by
  dsimp only
  refine ⟨⟨by simp, by simp, by simp⟩, ?_, by simp [error], fun z _ => ?_, by norm_num⟩
  · exact ⟨1, ⟨by norm_num, 1, 0, by norm_num⟩, by norm_num, fun _ => 1,
      fun _ => by norm_num [fp4], fun _ => by norm_num⟩
  · exact Finset.sum_nonneg fun j _ => sq_nonneg _

example : (0 : ℝ) < 1 ∧ ∀ j : Fin 16, |(j : ℝ)| ≤ 1 * 448 * 6 := by
  refine ⟨by norm_num, fun j => ?_⟩
  have h : (j.val : ℝ) < 16 := by exact_mod_cast j.isLt
  rw [abs_of_nonneg (by positivity)]
  linarith

/-- A one-word law at zero realizes both backward operands. -/
example (ε : Fin (2 ^ 0) → Fin 16 → Bool) :
    ∀ i, Represents (n := 1) (fun _ => 1) (fun _ _ => 0) (rht 0 ε (fun _ _ => 0) i) := by
  intro i
  exact ⟨by simp, by simp, by simp [rht]⟩

end Transformer.Quartet.Codebook
