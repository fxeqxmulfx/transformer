module

import Mathlib.Algebra.Ring.IsFormallyReal
public import TauCeti.NumberTheory.ModularForms.DedekindEta.LimitFormula
public import Lib.CM.Sigma.Basic

/-!
# Kronecker's first limit formula

Tau Ceti's Kronecker limit formula `UpperHalfPlane.tendsto_epsteinZeta_sub` expresses the
constant term using `UpperHalfPlane.logPeriod τ = log (4 π Im τ |η(τ)|⁴)`. For a period lattice
`a (ℤ τ + ℤ)`, `New.logPeriod_eq_of_eq_mul_tau` identifies this logarithmic period with
`log (area / π) + log |g₂³ - 27 g₃²| / 6`. This is the form used for the CM class average.

Notions from other files:
* `PeriodPair.area`: The area |Im(ω̄₁ω₂)| of the fundamental parallelogram spanned by the periods
  ω₁, ω₂ of a period pair.

## Relation to the literature

Known result: Kronecker's first limit formula. Tau Ceti takes the real limit from the right and
compares rows with integrals by the mean value theorem. See C. L. Siegel, On Advanced Analytic
Number Theory, TIFR reprint, Chapter I, §1, Theorem 1, p. 13. For a proof of this shape, see
F. Chamizo, A simple evaluation of a theta value, the Kronecker limit formula and a formula of
Ramanujan, Ramanujan J. 59 (2022),
[§3, Proposition 1, p. 949](https://doi.org/10.1007/s11139-022-00586-0).
For the area-normalized sum, take `Q(u,v) = |u − vτ|² / Im τ`. Then Chamizo's
`D = 4` and `z_Q = τ`, and reindexing by `(m,n) = (−v,u)` gives `UpperHalfPlane.epsteinZeta`.
-/

@[expose] public section

open Complex Real Function Periodic ModularForm

namespace New

section LatticeScaling

variable {L : PeriodPair} {a : ℂ} {τ : UpperHalfPlane} {e : ℤ × ℤ ≃ L.lattice}
  (hL : ∀ p : ℤ × ℤ, (e p : ℂ) = a * (p.1 * τ + p.2))
  (h_area : L.area = ‖a‖ ^ 2 * τ.im)

include hL h_area

/-- If the lattice of `L` is `a (ℤ τ + ℤ)`, enumerated by `e`, then the logarithmic period of `τ` is
`log A - log π + log |g₂³ - 27 g₃²| / 6`, `A` being the area of `L`. This uses
`g₂³ - 27 g₃² = (2 π / a)^12 * q * ∏ (1 - q^(j+1))^24` and `|q| = exp (-2 π Im τ)`.

The proof uses [Siegel, *On Advanced Analytic Number Theory* (Chapter I, §2, p. 14)][siegel1961]. -/
lemma logPeriod_eq_of_eq_mul_tau :
    UpperHalfPlane.logPeriod τ =
      Real.log L.area - Real.log π + Real.log ‖L.g₂ ^ 3 - 27 * L.g₃ ^ 2‖ / 6 := by
  have ha : a ≠ 0 := by
    rintro rfl
    exact (area_pos L).ne' (by simpa using h_area)
  have hy := τ.im_pos
  let P : ℂ := ∏' j : ℕ, (1 - eta_q j (τ : ℂ))
  have hP : P ≠ 0 := eta_tprod_ne_zero hy
  have h_disc : Real.log ‖L.g₂ ^ 3 - 27 * L.g₃ ^ 2‖ =
      12 * (Real.log 2 + Real.log π - Real.log ‖a‖) - 2 * π * τ.im + 24 * Real.log ‖P‖ := by
    rw [g₂_pow_three_sub_g₃_sq_eq_discriminant hL]
    norm_num [discriminant, ModularForm.eta, P, hP, norm_exp, qParam, Real.log_mul, log_div, ha]
    ring
  rw [UpperHalfPlane.logPeriod_eq_log_tprod, h_disc, h_area,
    Real.log_mul (by positivity) hy.ne', Real.log_pow, Real.log_mul (by norm_num) pi_ne_zero,
    show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]
  push_cast
  ring

end LatticeScaling

end New
