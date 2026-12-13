module

public import Transformer.DirichletClocks.Certificate
public import Transformer.DirichletClocks.Ledger

/-!
# Capri-Micro divides with Dirichlet clocks

Source: Field Notes, *Capri-Micro divides with Dirichlet clocks*
(`experiments/rotate90_analytic/blog/src/dirichlet-clocks.ts`). The note's arguments about the
scores of a network trained on half of the table `a / b mod 97`, proved for any scores:

* `Certificate`: a mean held-out cross-entropy below `log 2 / N` makes every held-out answer
  right (§ *Does the answer stay right?*).
* `Ledger`: the five parts of the scores, the zero total lift of the bias, `a`, `b` and rest
  parts, and the clock's lead as a bound on the mean margin (§ *What eats the clock's lead?*).
-/
