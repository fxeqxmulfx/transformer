module

public import Mathlib.Algebra.BigOperators.Intervals
public import Mathlib.Analysis.Real.Pi.Bounds
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
public import Mathlib.Data.Finset.Lattice.Fold

/-!
# The margins of three clocks

Source: Field Notes, *Capri-Micro divides with Dirichlet clocks*, § *How do you combine the hints?*
(`experiments/rotate90_analytic/blog/src/dirichlet-clocks.ts`). A clock `f(d) = Σₖ wₖ cos(2πkd/96)`
has margin "f(0) − max f(d), the score of the answer minus the best score of a wrong candidate,
d ≠ 0" (`clockMargin`, over the notches `d = 1, …, 95`). The note's three examples:

* `clockMargin_one`, `clockMargin_one_bounds`: "k = 1 has a margin of 1 − cos(2π/96) ≈ 0.002";
* `clockMargin_twelve`: "k = 12 has none, because every eighth notch ties with the answer";
* `sum_cos_48`, `clockMargin_all`: "With all 48 at weight 1, the answer scores 48 and every wrong
  candidate scores 0 or −1, a margin of 48", through the Dirichlet kernel
  `2 sin(x/2) Σ_{k=1}^{n} cos(kx) = sin((n + 1/2)x) − sin(x/2)` (`two_sin_mul_sum_cos`).
-/

@[expose] public section

namespace Transformer.DirichletClocks

open Real

lemma one_mem_notches : 1 ∈ Finset.Icc 1 95 := Finset.mem_Icc.mpr ⟨le_rfl, by norm_num⟩

/-- The margin of a clock `f` on the notches `0, …, 95`: `f(0) − max_{1 ≤ d ≤ 95} f(d)`. -/
noncomputable def clockMargin (f : ℕ → ℝ) : ℝ :=
  f 0 - (Finset.Icc 1 95).sup' ⟨1, one_mem_notches⟩ f

lemma clockMargin_eq {f : ℕ → ℝ} {m : ℝ} {d₀ : ℕ} (h₀ : d₀ ∈ Finset.Icc 1 95) (hm : f d₀ = m)
    (hle : ∀ d ∈ Finset.Icc 1 95, f d ≤ m) : clockMargin f = f 0 - m := by
  rw [clockMargin]
  congr 1
  exact le_antisymm (Finset.sup'_le _ _ hle) (Finset.le_sup'_of_le _ h₀ hm.ge)

/-- **The clock of `k = 1` alone has margin `1 − cos(2π/96)`**: the runner-up is one notch away. -/
theorem clockMargin_one : clockMargin (fun d => cos (2 * π * d / 96)) = 1 - cos (2 * π / 96) := by
  rw [clockMargin_eq (d₀ := 1) (m := cos (2 * π / 96)) one_mem_notches (by simp) ?_]
  · simp
  · intro d hd
    obtain ⟨h1, h95⟩ := Finset.mem_Icc.mp hd
    have hπ := pi_pos
    have hd1 : (1 : ℝ) ≤ d := by exact_mod_cast h1
    have hd95 : (d : ℝ) ≤ 95 := by exact_mod_cast h95
    by_cases h48 : d ≤ 48
    · have hd48 : (d : ℝ) ≤ 48 := by exact_mod_cast h48
      exact cos_le_cos_of_nonneg_of_le_pi (by positivity) (by nlinarith) (by nlinarith)
    · have hd48 : (48 : ℝ) ≤ d := by exact_mod_cast (Nat.le_of_not_le h48)
      rw [← cos_two_pi_sub (2 * π * d / 96)]
      exact cos_le_cos_of_nonneg_of_le_pi (by positivity) (by nlinarith) (by nlinarith)

/-- `1 − cos(2π/96)` lies between `0.002` and `0.0022`. -/
theorem clockMargin_one_bounds : 0.002 < 1 - cos (2 * π / 96) ∧ 1 - cos (2 * π / 96) < 0.0022 := by
  have h1 := pi_gt_d2
  have h2 := pi_lt_d2
  have hx0 : 0.0654 < 2 * π / 96 := by linarith
  have hx1 : 2 * π / 96 < 0.0657 := by linarith
  have hb := cos_bound (x := 2 * π / 96) (by rw [abs_le]; constructor <;> linarith)
  rw [abs_of_pos (a := 2 * π / 96) (by linarith)] at hb
  have hl := one_sub_sq_div_two_le_cos (x := 2 * π / 96)
  have hsq : (0.0654 : ℝ) ^ 2 < (2 * π / 96) ^ 2 := by gcongr
  have hsq' : (2 * π / 96) ^ 2 < (0.0657 : ℝ) ^ 2 := by gcongr
  have h4 : (2 * π / 96) ^ 4 < (0.0657 : ℝ) ^ 4 := by gcongr
  obtain ⟨-, hb2⟩ := abs_le.mp hb
  constructor <;> nlinarith

/-- **The clock of `k = 12` alone has margin 0**: notch 8 ties with the answer. -/
theorem clockMargin_twelve : clockMargin (fun d => cos (2 * π * 12 * d / 96)) = 0 := by
  rw [clockMargin_eq (d₀ := 8) (m := 1) (by simp) ?_ fun d _ => cos_le_one _]
  · simp
  · rw [show 2 * π * 12 * ((8 : ℕ) : ℝ) / 96 = 2 * π by push_cast; ring, cos_two_pi]

/-- The Dirichlet kernel: `2 sin(x/2) Σ_{k=1}^{n} cos(kx) = sin((n + 1/2)x) − sin(x/2)`. -/
theorem two_sin_mul_sum_cos (x : ℝ) (n : ℕ) :
    2 * sin (x / 2) * ∑ k ∈ Finset.Icc (1 : ℕ) n, cos (k * x) =
      sin ((n + 1 / 2) * x) - sin (x / 2) := by
  induction n with
  | zero => simp; ring_nf
  | succ n ih =>
    rw [Finset.sum_Icc_succ_top (by omega), mul_add, ih, two_mul_sin_mul_cos,
      show x / 2 - ((n + 1 : ℕ) : ℝ) * x = -((n + 1 / 2) * x) by push_cast; ring,
      show x / 2 + ((n + 1 : ℕ) : ℝ) * x = (((n + 1 : ℕ) : ℝ) + 1 / 2) * x by push_cast; ring,
      sin_neg]
    ring

/-- **All 48 frequencies at weight 1**: every wrong notch scores `0` (even `d`) or `−1`
(odd `d`). -/
theorem sum_cos_48 (d : ℕ) (hd : 0 < d) (hd' : d < 96) :
    ∑ k ∈ Finset.Icc (1 : ℕ) 48, cos (2 * π * k * d / 96) = if Even d then 0 else -1 := by
  have hterm : ∀ k : ℕ, cos (2 * π * k * d / 96) = cos (k * (2 * π * d / 96)) := fun k => by
    ring_nf
  simp_rw [hterm]
  have hdr : (0 : ℝ) < d := by exact_mod_cast hd
  have hdr' : (d : ℝ) < 96 := by exact_mod_cast hd'
  have hs : 0 < sin (2 * π * d / 96 / 2) :=
    sin_pos_of_pos_of_lt_pi (by positivity) (by nlinarith [pi_pos])
  have key := two_sin_mul_sum_cos (2 * π * d / 96) 48
  rw [show ((48 : ℕ) + 1 / 2 : ℝ) * (2 * π * d / 96) = 2 * π * d / 96 / 2 + d * π by
      push_cast; ring,
    sin_add_nat_mul_pi] at key
  split_ifs with he
  · rw [he.neg_one_pow, one_mul, sub_self] at key
    exact (mul_eq_zero.mp key).resolve_left (by positivity)
  · rw [(Nat.not_even_iff_odd.mp he).neg_one_pow] at key
    apply mul_left_cancel₀ (show 2 * sin (2 * π * d / 96 / 2) ≠ 0 by positivity)
    rw [key]
    ring

/-- **All 48 frequencies at weight 1 give a margin of 48.** -/
theorem clockMargin_all :
    clockMargin (fun d => ∑ k ∈ Finset.Icc (1 : ℕ) 48, cos (2 * π * k * d / 96)) = 48 := by
  rw [clockMargin_eq (d₀ := 2) (m := 0) (by simp) ?_ ?_]
  · simp
  · exact (sum_cos_48 2 (by norm_num) (by norm_num)).trans (by simp)
  · intro d hd
    obtain ⟨h1, h95⟩ := Finset.mem_Icc.mp hd
    rw [sum_cos_48 d (by omega) (by omega)]
    split_ifs <;> norm_num

example := sum_cos_48 3 (by norm_num) (by norm_num)

example := clockMargin_eq (f := fun _ => 0) (m := 0) (d₀ := 1) one_mem_notches rfl
  fun _ _ => le_rfl

end Transformer.DirichletClocks
