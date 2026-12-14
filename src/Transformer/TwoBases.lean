module

public import Transformer.TwoBases.Clocks
public import Transformer.TwoBases.Gauss
public import Transformer.TwoBases.Ledger

/-!
# Capri-Milli computes a / b + c in two bases

Source: Field Notes, *Capri-Milli computes a / b + c in two bases*
(`experiments/rotate90_analytic/blog/src/two-bases.ts`). The note's mathematics, in the order of its
sections; the arguments about a network's scores hold for any scores:

* `Gauss`: every Gauss sum of a nontrivial Dirichlet character and a nonconstant additive wave
  modulo 97 has size `√97`, so a character is all 96 nonconstant waves in equal amounts and a wave
  is all 96 characters in nearly equal amounts (§ *Can one wave be simple in both bases?*).
* `Clocks`: an additive clock of the distance `q − (a / b + c)`, and a Dirichlet clock of the notch
  `log(q − c) − log(a / b)`, are each right on one triple exactly when they are right on all
  (§ *Two roads to the answer*).
* `Ledger`: the parts of the scores that depend on `a`, `b`, `c` or the quotient alone, besides the
  candidate, lift the answers by exactly 0 over the table (§ *What eats the clock's lead?*).

The certificate that a held-out loss below `ln 2 / N` makes every held-out answer right is
`Transformer.DirichletClocks.forall_correct_of_mean_lt`, for any scores.
-/
