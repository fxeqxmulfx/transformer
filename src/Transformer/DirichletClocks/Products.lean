module

public import Transformer.DirichletClocks.Notches
public import Transformer.Landscape.Neural.Basic

/-!
# How a sum makes a product

Source: Field Notes, *Capri-Micro divides with Dirichlet clocks*, § *How can a sum make a product?*
(`experiments/rotate90_analytic/blog/src/dirichlet-clocks.ts`). A unit's input is `u(a) + v(b)`;
the note's picture of how its bend makes the product that division needs:

* `abs_silu_sub_taylor_le`: "Near 0, SiLU(h) = h/2 + h²/4 − h⁴/48 + …", with the remainder at most
  `|h|⁶ / 100` for `|h| ≤ 1` (`silu` is `Transformer.Landscape.Neural.silu`, `h / (1 + e^(−h))`).
* `taylor_add`: "(u + v)² = u² + 2uv + v². So the unit's output contains uv/2."
* `wave_mul_wave`: "uv = (AB/2) [cos(α − β + φ_u − φ_v) + cos(α + β + φ_u + φ_v)]";
  `cos_mul_cos_mul_cos`, `unit_product`: the same rule for `u · v / 2 · w`.
* `cos_logs_eq_cos_notch`, `unit_vote`: "uv/2 · w contains (ABC/8) cos(2π · k · d / 96 + φ_u − φ_v −
  φ_w), where d is again the number of notches between q and the answer", with the other three
  cosines written out.
* `forall_cos_add_le_iff`: "for this wave to peak at the answer, d = 0, what must φ_u − φ_v − φ_w
  be? Zero, or a whole number of turns."
-/

@[expose] public section

namespace Transformer.DirichletClocks

open Real
open Transformer.Landscape.Neural (silu)

lemma exp_neg_taylor (h : ℝ) :
    ∑ m ∈ Finset.range 6, (-h) ^ m / m.factorial =
      1 - h + h ^ 2 / 2 - h ^ 3 / 6 + h ^ 4 / 24 - h ^ 5 / 120 := by
  simp [Finset.sum_range_succ, Nat.factorial]
  ring

/-- **SiLU near 0**: `|SiLU(h) − (h/2 + h²/4 − h⁴/48)| ≤ |h|⁶ / 100` for `|h| ≤ 1`. -/
theorem abs_silu_sub_taylor_le {h : ℝ} (hh : |h| ≤ 1) :
    |silu h - (h / 2 + h ^ 2 / 4 - h ^ 4 / 48)| ≤ |h| ^ 6 / 100 := by
  have he : 0 < exp (-h) := exp_pos _
  have hb := Real.exp_bound (x := -h) (by rwa [abs_neg]) (n := 6) (by norm_num)
  rw [exp_neg_taylor, abs_neg] at hb
  norm_num [Nat.factorial] at hb
  obtain ⟨hl, hu⟩ := abs_le.mp hh
  have h2 : h ^ 2 ≤ 1 := by nlinarith
  obtain ⟨h3l, h3u⟩ := abs_le.mp (show |h ^ 3| ≤ 1 by
    rw [abs_pow]; exact pow_le_one₀ (abs_nonneg _) hh)
  have h4 : h ^ 4 ≤ 1 := by nlinarith
  set P := h / 2 + h ^ 2 / 4 - h ^ 4 / 48
  set B := exp (-h) - (1 - h + h ^ 2 / 2 - h ^ 3 / 6 + h ^ 4 / 24 - h ^ 5 / 120)
  set Q := 1 / 240 - h / 720 + h ^ 2 / 1152 - h ^ 3 / 5760
  have key : silu h - P = (h ^ 6 * Q - B * P) / (1 + exp (-h)) := by
    rw [silu, eq_div_iff (by positivity)]
    simp only [P, B, Q]
    field_simp
    ring
  have hQ : |Q| ≤ 1 / 240 + 1 / 720 + 1 / 1152 + 1 / 5760 := by
    rw [abs_le]
    simp only [Q]
    constructor <;> linarith [sq_nonneg h]
  have hP : |P| ≤ 79 / 100 := by
    rw [abs_le]
    simp only [P]
    have h4' : 0 ≤ h ^ 4 := by positivity
    constructor <;> linarith [sq_nonneg h]
  have hA : |h ^ 6 * Q| ≤ |h| ^ 6 * (1 / 240 + 1 / 720 + 1 / 1152 + 1 / 5760) := by
    rw [abs_mul, abs_pow]
    exact mul_le_mul_of_nonneg_left hQ (by positivity)
  have hBP : |B * P| ≤ |h| ^ 6 * (7 / 4320) * (79 / 100) := by
    rw [abs_mul]
    exact mul_le_mul hb hP (abs_nonneg _) (by positivity)
  have h6 : 0 ≤ |h| ^ 6 := by positivity
  rw [key, abs_div, abs_of_pos (a := 1 + exp (-h)) (by positivity), div_le_iff₀ (by positivity)]
  calc |h ^ 6 * Q - B * P| ≤ |h ^ 6 * Q| + |B * P| := abs_sub _ _
    _ ≤ |h| ^ 6 / 100 := by linarith
    _ ≤ |h| ^ 6 / 100 * (1 + exp (-h)) := le_mul_of_one_le_right (by positivity) (by linarith)

/-- **The square of a sum contains a product**: the quadratic part `h/2 + h²/4` of SiLU at `u + v`
is its parts at `u` and at `v` plus `uv/2`. -/
theorem taylor_add (u v : ℝ) :
    (u + v) / 2 + (u + v) ^ 2 / 4 = (u / 2 + u ^ 2 / 4) + (v / 2 + v ^ 2 / 4) + u * v / 2 := by
  ring

/-- **The product-to-sum rule**: for `u = A cos(α + φ_u)` and `v = B cos(β + φ_v)`,
`uv = (AB/2) [cos(α − β + φ_u − φ_v) + cos(α + β + φ_u + φ_v)]`. -/
theorem wave_mul_wave (A B α β φu φv : ℝ) :
    A * cos (α + φu) * (B * cos (β + φv)) =
      A * B / 2 * (cos (α - β + (φu - φv)) + cos (α + β + (φu + φv))) := by
  have h := two_mul_cos_mul_cos (α + φu) (β + φv)
  rw [show α + φu - (β + φv) = α - β + (φu - φv) by ring,
    show α + φu + (β + φv) = α + β + (φu + φv) by ring] at h
  linear_combination (A * B / 2) * h

/-- The product-to-sum rule for three cosines. -/
theorem cos_mul_cos_mul_cos (x y z : ℝ) :
    cos x * cos y * cos z =
      (cos (x - y - z) + cos (x - y + z) + cos (x + y - z) + cos (x + y + z)) / 4 := by
  linear_combination (cos z / 2) * two_mul_cos_mul_cos x y +
    (1 / 4) * two_mul_cos_mul_cos (x - y) z + (1 / 4) * two_mul_cos_mul_cos (x + y) z

/-- **A unit's product, as four waves**: for `u = A cos(x + φ_u)`, `v = B cos(y + φ_v)` and
`w = C cos(z + φ_w)`, `uv/2 · w = (ABC/8)` times four cosines, the first at `x − y − z`. -/
theorem unit_product (A B C φu φv φw x y z : ℝ) :
    A * cos (x + φu) * (B * cos (y + φv)) / 2 * (C * cos (z + φw)) =
      A * B * C / 8 * (cos (x - y - z + (φu - φv - φw)) + cos (x - y + z + (φu - φv + φw)) +
        cos (x + y - z + (φu + φv - φw)) + cos (x + y + z + (φu + φv + φw))) := by
  have h := cos_mul_cos_mul_cos (x + φu) (y + φv) (z + φw)
  rw [show x + φu - (y + φv) - (z + φw) = x - y - z + (φu - φv - φw) by ring,
    show x + φu - (y + φv) + (z + φw) = x - y + z + (φu - φv + φw) by ring,
    show x + φu + (y + φv) - (z + φw) = x + y - z + (φu + φv - φw) by ring,
    show x + φu + (y + φv) + (z + φw) = x + y + z + (φu + φv + φw) by ring] at h
  linear_combination (A * B * C / 2) * h

/-- The angle `2πk(log a − log b − log q)/96`, read on the natural numbers `0, …, 95`, gives the
same cosine as the notch `d` of `q` on the cell `(a, b)`. -/
theorem cos_logs_eq_cos_notch (k : ℕ) (φ : ℝ) (a b q : ZMod 97) :
    cos (2 * π * k * (log a).val / 96 - 2 * π * k * (log b).val / 96 -
        2 * π * k * (log q).val / 96 + φ) = cos (2 * π * k * (notch a b q).val / 96 + φ) := by
  have hcast : ((((log a).val : ℤ) - (log b).val - (log q).val : ℤ) : ZMod 96) =
      (((notch a b q).val : ℤ) : ZMod 96) := by
    push_cast
    simp only [ZMod.natCast_zmod_val, notch]
  obtain ⟨m, hm⟩ := (ZMod.intCast_eq_intCast_iff_dvd_sub _ _ 96).mp hcast
  have hmr : ((notch a b q).val : ℝ) = (log a).val - (log b).val - (log q).val + 96 * m := by
    have hz : ((notch a b q).val : ℤ) = (log a).val - (log b).val - (log q).val + 96 * m := by
      push_cast at hm ⊢
      linarith
    exact_mod_cast hz
  rw [hmr, show 2 * π * k * ((log a).val - (log b).val - (log q).val + 96 * m : ℝ) / 96 + φ =
      2 * π * k * (log a).val / 96 - 2 * π * k * (log b).val / 96 - 2 * π * k * (log q).val / 96 +
        φ + ((k * m : ℤ) : ℝ) * (2 * π) by push_cast; ring, cos_add_int_mul_two_pi]

/-- **One unit votes one wave of the clock**: with `u`, `v`, `w` waves of frequency `k` over the
logarithm, `uv/2 · w` is `(ABC/8) cos(2π · k · d / 96 + φ_u − φ_v − φ_w)`, `d` the notch of `q` on
`(a, b)`, plus three other cosines. -/
theorem unit_vote (k : ℕ) (A B C φu φv φw : ℝ) (a b q : ZMod 97) :
    A * cos (2 * π * k * (log a).val / 96 + φu) * (B * cos (2 * π * k * (log b).val / 96 + φv)) /
        2 * (C * cos (2 * π * k * (log q).val / 96 + φw)) =
      A * B * C / 8 * cos (2 * π * k * (notch a b q).val / 96 + (φu - φv - φw)) +
        A * B * C / 8 *
          (cos (2 * π * k * (log a).val / 96 - 2 * π * k * (log b).val / 96 +
              2 * π * k * (log q).val / 96 + (φu - φv + φw)) +
            cos (2 * π * k * (log a).val / 96 + 2 * π * k * (log b).val / 96 -
              2 * π * k * (log q).val / 96 + (φu + φv - φw)) +
            cos (2 * π * k * (log a).val / 96 + 2 * π * k * (log b).val / 96 +
              2 * π * k * (log q).val / 96 + (φu + φv + φw))) := by
  rw [unit_product, cos_logs_eq_cos_notch]
  ring

/-- **The vote peaks at the answer exactly when the phase is a whole number of turns**: the wave
`cos(θ + φ)` is largest at `θ = 0` if and only if `φ = 2πn` for an integer `n`. -/
theorem forall_cos_add_le_iff (φ : ℝ) :
    (∀ θ : ℝ, cos (θ + φ) ≤ cos (0 + φ)) ↔ ∃ n : ℤ, φ = n * (2 * π) := by
  constructor
  · intro h
    have h1 : cos φ = 1 := le_antisymm (cos_le_one φ) (by simpa using h (-φ))
    obtain ⟨n, hn⟩ := (cos_eq_one_iff φ).mp h1
    exact ⟨n, hn.symm⟩
  · rintro ⟨n, rfl⟩ θ
    rw [zero_add, cos_int_mul_two_pi]
    exact cos_le_one _

example := abs_silu_sub_taylor_le (h := 1 / 2) (by norm_num [abs_of_pos])

end Transformer.DirichletClocks
