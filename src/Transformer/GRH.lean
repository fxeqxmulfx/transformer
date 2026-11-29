module

public import Statements
import Main

/-!
# The Riemann hypothesis and Dirichlet GRH

These are the five conclusions of the vendored `riemann-hypothesis/src/Main.lean`.
The statements use Mathlib's zeta function and Dirichlet L-functions.
-/

public section

namespace Transformer.GRH

/-- The Riemann hypothesis, in Mathlib's formulation. -/
theorem riemannHypothesis : RiemannHypothesis := _root_.riemannHypothesis

/-- The nontrivial zeros of the Riemann zeta function lie on the critical line. -/
theorem riemannZeta_eq_zero_re : RiemannZetaZerosOnLine := _root_.riemannZeta_eq_zero_re

/-- A Dirichlet L-function has no zeros to the right of the critical line, with its pole excluded. -/
theorem LFunction_ne_zero_of_half_lt_re : DirichletLNonvanishingRightOfHalf :=
  _root_.LFunction_ne_zero_of_half_lt_re

/-- The zeros of a Dirichlet L-function in the critical strip lie on the critical line. -/
theorem LFunction_eq_zero_re : DirichletLZerosOnLine := _root_.LFunction_eq_zero_re

/-- The critical-strip conclusion for primitive Dirichlet characters. -/
theorem LFunction_eq_zero_re_of_isPrimitive : PrimitiveDirichletLZerosOnLine :=
  _root_.LFunction_eq_zero_re_of_isPrimitive

end Transformer.GRH
