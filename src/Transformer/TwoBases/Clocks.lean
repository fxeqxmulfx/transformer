module

public import Transformer.DirichletClocks.Notches

/-!
# Two clocks for `a / b + c`

Source: Field Notes, *Capri-Milli computes a / b + c in two bases*, § *Two roads to the answer*
(`experiments/rotate90_analytic/blog/src/two-bases.ts`). Write `x = a / b` for the quotient and
`s = x + c` for the answer. The note reads the scores of the candidates `q` through two clocks:

* the additive clock `F(q − s)`, a function of the distance from the answer, and
* the Dirichlet clock `M(log(q − c) − log x)`, a function of the notch of `(q − c) / x`, defined
  when `x ≠ 0` and `q ≠ c`.

* `addClock_right_iff`, `addClock_right_iff_right`: the 97 candidates of a triple sit at the 97
  distances once each, so an additive clock is right on a triple exactly when `F(0)` beats every
  other value, and right on one triple exactly when it is right on all.
* `ratioNotch_bijOn`, `dirichletClock_right_iff`, `dirichletClock_right_iff_right`: for `x ≠ 0` the
  96 candidates `q ≠ c` sit at the 96 notches once each, the answer at notch 0, so the same holds
  for a Dirichlet clock among those candidates.
* `ratioNotch_mul`: multiplying `x`, `c` and `q` by one `λ ≠ 0` keeps every notch.
-/

@[expose] public section

namespace Transformer.TwoBases

open Transformer.DirichletClocks

local instance fact97Clocks : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- **An additive clock is right on a triple exactly when `F(0)` beats every other value.** -/
theorem addClock_right_iff (F : ZMod 97 → ℝ) (s : ZMod 97) :
    (∀ q, q ≠ s → F (q - s) < F (s - s)) ↔ ∀ t, t ≠ 0 → F t < F 0 := by
  rw [sub_self]
  constructor
  · intro h t ht
    simpa using h (t + s) (by simpa using ht)
  · intro h q hq
    exact h _ (sub_ne_zero.mpr hq)

/-- **An additive clock right on one triple is right on every triple**, seen or hidden. -/
theorem addClock_right_iff_right (F : ZMod 97 → ℝ) (s s' : ZMod 97) :
    (∀ q, q ≠ s → F (q - s) < F (s - s)) ↔ ∀ q, q ≠ s' → F (q - s') < F (s' - s') := by
  rw [addClock_right_iff, addClock_right_iff]

/-- The notch of candidate `q` against the quotient `x` and the shift `c`, `log(q − c) − log x`. -/
noncomputable def ratioNotch (x c q : ZMod 97) : ZMod 96 := log (q - c) - log x

/-- At the answer `q = x + c` the notch is `0`. -/
theorem ratioNotch_answer (x c : ZMod 97) : ratioNotch x c (x + c) = 0 := by
  rw [ratioNotch, add_sub_cancel_right, sub_self]

/-- **For `x ≠ 0` the 96 candidates `q ≠ c` sit at the 96 notches, once each.** -/
theorem ratioNotch_bijOn {x : ZMod 97} (c : ZMod 97) :
    Set.BijOn (ratioNotch x c) {q | q ≠ c} Set.univ := by
  refine ⟨fun _ _ => Set.mem_univ _, fun q hq q' hq' h => ?_, fun d _ => ?_⟩
  · have h1 : log (q - c) = log (q' - c) := sub_left_injective h
    exact sub_left_injective (log_injOn (sub_ne_zero.mpr hq) (sub_ne_zero.mpr hq') h1)
  · obtain ⟨y, hy, hyd⟩ := exists_log_eq (d + log x)
    refine ⟨y + c, fun h => hy (by simpa using h), ?_⟩
    rw [ratioNotch, add_sub_cancel_right, hyd, add_sub_cancel_right]

/-- **A Dirichlet clock is right on a triple with `x ≠ 0` against the candidates `q ≠ c` exactly
when `M(0)` beats every other value.** -/
theorem dirichletClock_right_iff (M : ZMod 96 → ℝ) {x : ZMod 97} (hx : x ≠ 0) (c : ZMod 97) :
    (∀ q, q ≠ c → q ≠ x + c → M (ratioNotch x c q) < M (ratioNotch x c (x + c))) ↔
      ∀ d, d ≠ 0 → M d < M 0 := by
  have hs : x + c ≠ c := fun h => hx (by simpa using h)
  rw [ratioNotch_answer]
  constructor
  · intro h d hd
    obtain ⟨q, hq, hqd⟩ := (ratioNotch_bijOn (x := x) c).surjOn (Set.mem_univ d)
    refine hqd ▸ h q hq fun hqs => hd ?_
    rw [← hqd, hqs, ratioNotch_answer]
  · intro h q hq hqs
    refine h _ fun h0 => hqs ((ratioNotch_bijOn (x := x) c).injOn hq hs ?_)
    rw [h0, ratioNotch_answer]

/-- **A Dirichlet clock right on one triple with `x ≠ 0` is right on every such triple.** -/
theorem dirichletClock_right_iff_right (M : ZMod 96 → ℝ) {x x' : ZMod 97} (hx : x ≠ 0)
    (hx' : x' ≠ 0) (c c' : ZMod 97) :
    (∀ q, q ≠ c → q ≠ x + c → M (ratioNotch x c q) < M (ratioNotch x c (x + c))) ↔
      ∀ q, q ≠ c' → q ≠ x' + c' → M (ratioNotch x' c' q) < M (ratioNotch x' c' (x' + c')) := by
  rw [dirichletClock_right_iff M hx c, dirichletClock_right_iff M hx' c']

/-- **Scaling `x`, `c` and `q` together keeps every notch**: for `λ ≠ 0`, `x ≠ 0` and `q ≠ c`. -/
theorem ratioNotch_mul {l x c q : ZMod 97} (hl : l ≠ 0) (hx : x ≠ 0) (hq : q ≠ c) :
    ratioNotch (l * x) (l * c) (l * q) = ratioNotch x c q := by
  rw [ratioNotch, ratioNotch, ← mul_sub, log_mul hl (sub_ne_zero.mpr hq), log_mul hl hx]
  ring

/-- The note's example: on the triple `(68, 52, 1)`, with `x = 61` and answer `62`, the Dirichlet
clock puts candidate `62` at notch 0. -/
example : ratioNotch ((68 : ZMod 97) / 52) 1 62 = 0 := by
  have h : (68 : ZMod 97) / 52 = 61 := (div_eq_iff (by decide)).mpr (by decide)
  rw [h, show (62 : ZMod 97) = 61 + 1 by decide, ratioNotch_answer]

example := dirichletClock_right_iff (fun d => if d = 0 then 1 else 0) (x := 61) (by decide) 1

example := dirichletClock_right_iff_right (fun d => if d = 0 then 1 else 0) (x := 61) (x' := 5)
  (by decide) (by decide) 1 7

example := ratioNotch_mul (l := 2) (x := 61) (c := 1) (q := 62) (by decide) (by decide) (by decide)

end Transformer.TwoBases
