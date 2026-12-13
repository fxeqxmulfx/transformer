module

public import Transformer.DirichletClocks.Characters

/-!
# Candidates on the notches of a clock

Source: Field Notes, *Capri-Micro divides with Dirichlet clocks*, § *How do you combine the hints?*
and § *How can it answer a pair it never saw?*
(`experiments/rotate90_analytic/blog/src/dirichlet-clocks.ts`). A clock scores the candidate `q`
of the cell `(a, b)` by `f(d)`, where `d = log a − log b − log q` (`notch a b q`) counted modulo 96.

* `re_chi_div_mul`: `Re χₖ(a/(bq)) = cos(2π · k · d / 96)`; `notch_div`: at the answer `d = 0`.
* `notch_bijOn`: "On every cell with a ≠ 0, the 96 nonzero candidates sit at the 96 notches
  d = 0, 1, …, 95, once each".
* `clock_right_iff`, `clock_right_iff_right`: "the answer wins exactly when f(0) beats every other
  value of f. A clock that is right on one such cell is right on all of them, seen or hidden."
* `notch_eq_of_div_eq`: cells with the same answer give every candidate the same notch;
  `card_cells_div_eq`: there are 96 of them, one in each column, `(c · b, b)`.
* `existsUnique_clock`: scores that depend on `a`, `b`, `q` only through `a / (bq)` are a clock,
  `Σₖ cₖ · wave k d`, for exactly one choice of the amounts `cₖ`.
-/

@[expose] public section

namespace Transformer.DirichletClocks

open Complex
open scoped Real

local instance fact97Notches : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- The notch of candidate `q` on cell `(a, b)`: `log a − log b − log q`. -/
noncomputable def notch (a b q : ZMod 97) : ZMod 96 := log a - log b - log q

lemma log_one : log 1 = 0 := by
  exact_mod_cast (log_eq_iff one_ne_zero 0).mpr (pow_zero _)

lemma log_injOn {x y : ZMod 97} (hx : x ≠ 0) (hy : y ≠ 0) (h : log x = log y) : x = y := by
  rw [← five_pow_log hx, ← five_pow_log hy, h]

lemma exists_log_eq (d : ZMod 96) : ∃ x : ZMod 97, x ≠ 0 ∧ log x = d := by
  have hx : (5 : ZMod 97) ^ d.val ≠ 0 := pow_ne_zero _ (by decide)
  exact ⟨_, hx, ((log_eq_iff hx d.val).mpr rfl).trans (ZMod.natCast_zmod_val d)⟩

theorem log_div_mul {a b q : ZMod 97} (ha : a ≠ 0) (hb : b ≠ 0) (hq : q ≠ 0) :
    log (a / (b * q)) = notch a b q := by
  rw [log_div ha (mul_ne_zero hb hq), log_mul hb hq, notch]
  ring

theorem chi_div_mul (k : ZMod 96) {a b q : ZMod 97} (ha : a ≠ 0) (hb : b ≠ 0) (hq : q ≠ 0) :
    chi k (a / (b * q)) = wave k (notch a b q) := by
  rw [chi_apply_of_ne _ (div_ne_zero ha (mul_ne_zero hb hq)), log_div_mul ha hb hq]

/-- **Each character's score**: `Re χₖ(a/(bq)) = cos(2π · k · d / 96)`, `d` the notch. -/
theorem re_chi_div_mul (k : ℕ) {a b q : ZMod 97} (ha : a ≠ 0) (hb : b ≠ 0) (hq : q ≠ 0) :
    (chi k (a / (b * q))).re = Real.cos (2 * π * k * (notch a b q).val / 96) := by
  rw [chi_eq_exp k (div_ne_zero ha (mul_ne_zero hb hq)), log_div_mul ha hb hq,
    show 2 * (π : ℂ) * I * k * (notch a b q).val / 96 =
      ((2 * π * k * (notch a b q).val / 96 : ℝ) : ℂ) * I by push_cast; ring,
    exp_ofReal_mul_I_re]

/-- At the answer the notch is `0`. -/
theorem notch_div {a b : ZMod 97} (ha : a ≠ 0) (hb : b ≠ 0) : notch a b (a / b) = 0 := by
  rw [notch, log_div ha hb, sub_self]

/-- **The 96 nonzero candidates sit at the 96 notches, once each.** -/
theorem notch_bijOn {a b : ZMod 97} : Set.BijOn (notch a b) {q | q ≠ 0} Set.univ := by
  refine ⟨fun _ _ => Set.mem_univ _, fun q hq q' hq' h => ?_, fun d _ => ?_⟩
  · exact log_injOn hq hq' (sub_right_injective h)
  · obtain ⟨x, hx, hxd⟩ := exists_log_eq (log a - log b - d)
    exact ⟨x, hx, by rw [notch, hxd, sub_sub_cancel]⟩

/-- **The answer wins on a cell exactly when `f(0)` beats every other value of `f`.** -/
theorem clock_right_iff (f : ZMod 96 → ℝ) {a b : ZMod 97} (ha : a ≠ 0) (hb : b ≠ 0) :
    (∀ q, q ≠ 0 → q ≠ a / b → f (notch a b q) < f (notch a b (a / b))) ↔
      ∀ d, d ≠ 0 → f d < f 0 := by
  rw [notch_div ha hb]
  constructor
  · intro h d hd
    obtain ⟨q, hq, hqd⟩ := (notch_bijOn (a := a) (b := b)).surjOn (Set.mem_univ d)
    refine hqd ▸ h q hq fun hqa => hd ?_
    rw [← hqd, hqa, notch_div ha hb]
  · intro h q hq hqa
    refine h _ fun h0 => hqa ((notch_bijOn (a := a) (b := b)).injOn hq (div_ne_zero ha hb) ?_)
    rw [h0, notch_div ha hb]

/-- **A clock right on one cell is right on every cell**, seen or hidden. -/
theorem clock_right_iff_right (f : ZMod 96 → ℝ) {a b a' b' : ZMod 97} (ha : a ≠ 0) (hb : b ≠ 0)
    (ha' : a' ≠ 0) (hb' : b' ≠ 0) :
    (∀ q, q ≠ 0 → q ≠ a / b → f (notch a b q) < f (notch a b (a / b))) ↔
      ∀ q, q ≠ 0 → q ≠ a' / b' → f (notch a' b' q) < f (notch a' b' (a' / b')) := by
  rw [clock_right_iff f ha hb, clock_right_iff f ha' hb']

/-- **Cells with the same answer put every candidate at the same notch.** -/
theorem notch_eq_of_div_eq {a b a' b' : ZMod 97} (ha : a ≠ 0) (hb : b ≠ 0) (ha' : a' ≠ 0)
    (hb' : b' ≠ 0) (h : a / b = a' / b') (q : ZMod 97) : notch a b q = notch a' b' q := by
  rw [notch, notch, ← log_div ha hb, ← log_div ha' hb', h]

/-- **The cells with answer `c` are 96, one in each column**: `(c · b, b)` for `b ≠ 0`. -/
theorem card_cells_div_eq (c : ZMod 97) :
    (Finset.univ.filter fun p : ZMod 97 × ZMod 97 => p.2 ≠ 0 ∧ p.1 / p.2 = c).card = 96 := by
  have h : (Finset.univ.filter fun p : ZMod 97 × ZMod 97 => p.2 ≠ 0 ∧ p.1 / p.2 = c) =
      (Finset.univ.erase 0).image fun b => (c * b, b) := by
    ext ⟨x, y⟩
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_image, Finset.mem_erase,
      and_true, Prod.mk.injEq]
    constructor
    · rintro ⟨hy, hxy⟩
      exact ⟨y, hy, ((div_eq_iff hy).mp hxy).symm, rfl⟩
    · rintro ⟨b, hb, hx, rfl⟩
      exact ⟨hb, by rw [← hx, mul_div_cancel_right₀ c hb]⟩
  rw [h, Finset.card_image_of_injective _ fun b b' h => (Prod.ext_iff.mp h).2,
    Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ, ZMod.card]

/-- **Scores that depend only on `a / (bq)` form a clock in the Dirichlet basis**, with amounts
fixed by the scores: for every `F` there is exactly one `c` with
`F(a / (bq)) = Σₖ cₖ · wave k (notch a b q)` on every cell and candidate with `a, b, q ≠ 0`. -/
theorem existsUnique_clock (F : ZMod 97 → ℂ) :
    ∃! c : ZMod 96 → ℂ, ∀ a b q, a ≠ 0 → b ≠ 0 → q ≠ 0 →
      F (a / (b * q)) = ∑ k, c k * wave k (notch a b q) := by
  have key : ∀ c : ZMod 96 → ℂ, (∀ x, x ≠ 0 → F x = ∑ k, c k * chi k x) ↔
      ∀ a b q, a ≠ 0 → b ≠ 0 → q ≠ 0 → F (a / (b * q)) = ∑ k, c k * wave k (notch a b q) := by
    intro c
    constructor
    · intro h a b q ha hb hq
      rw [h _ (div_ne_zero ha (mul_ne_zero hb hq))]
      simp_rw [chi_div_mul _ ha hb hq]
    · intro h x hx
      have h1 := h x 1 1 hx one_ne_zero one_ne_zero
      rw [mul_one, div_one, notch, log_one, sub_zero, sub_zero] at h1
      rw [h1]
      simp_rw [chi_apply_of_ne _ hx]
  obtain ⟨c, hc, huniq⟩ := existsUnique_chi_expansion F
  exact ⟨c, (key c).mp hc, fun c' hc' => huniq c' ((key c').mpr hc')⟩

example := re_chi_div_mul 12 (a := 68) (b := 52) (q := 61) (by decide) (by decide) (by decide)

example := clock_right_iff (fun d => if d = 0 then 1 else 0) (a := 68) (b := 52) (by decide)
  (by decide)

example := notch_eq_of_div_eq (a := 68) (b := 52) (a' := 61) (b' := 1) (by decide) (by decide)
  (by decide) (by decide) (log_values.2.2.2.2.2.2.2.trans (div_one _).symm) 7

end Transformer.DirichletClocks
