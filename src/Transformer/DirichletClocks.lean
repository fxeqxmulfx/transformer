module

public import Transformer.DirichletClocks.Candidates
public import Transformer.DirichletClocks.Certificate
public import Transformer.DirichletClocks.Characters
public import Transformer.DirichletClocks.ClockMargins
public import Transformer.DirichletClocks.Ledger
public import Transformer.DirichletClocks.Legendre
public import Transformer.DirichletClocks.Log97
public import Transformer.DirichletClocks.LossFloor
public import Transformer.DirichletClocks.Model
public import Transformer.DirichletClocks.Notches
public import Transformer.DirichletClocks.Products
public import Transformer.DirichletClocks.Recovery
public import Transformer.DirichletClocks.Waves

/-!
# Capri-Micro divides with Dirichlet clocks

Source: Field Notes, *Capri-Micro divides with Dirichlet clocks*
(`experiments/rotate90_analytic/blog/src/dirichlet-clocks.ts`). The note's mathematics, in the
order of its sections; the arguments about a network's scores hold for any scores:

* `Waves`: a shift only turns a wave, waves are orthogonal on the circle and on 96 points, and every
  function on 96 points is a sum of waves in exactly one way (§ *What does a shift do to a wave?*,
  § *What if the circle has only 96 points?*).
* `Log97`: the orders of 2, 3, 4 and 5 modulo 97, and the discrete logarithm to the base 5, which
  turns products into sums modulo 96 (§ *Is there a logarithm for remainders?*).
* `Characters`: the Dirichlet characters `χₖ(a) = exp(2πi · k · log a / 96)`, multiplicative,
  orthogonal and a basis, with `χₖ(a / b) = χₖ(a) · conj χₖ(b)` (§ *What does a wave look like on
  the remainders?*, § *What does division do to the arrows?*).
* `Legendre`: every character modulo 97 is `χₖ` for exactly one `k`, and `χ₄₈` is the Legendre
  symbol, `+1` on the squares (§ *What does a wave look like on the remainders?*).
* `Candidates`: one character points at 1 for `gcd(k, 96)` candidates, `χ₋ₖ` mirrors `χₖ`, and any
  entry of a character table follows from three others (§ *What does division do to the arrows?*,
  § *How can it answer a pair it never saw?*).
* `ClockMargins`: the margins `1 − cos(2π/96) ≈ 0.002` of `k = 1`, `0` of `k = 12`, and `48` of all
  48 frequencies at weight 1, through the Dirichlet kernel (§ *How do you combine the hints?*).
* `Notches`: the candidates of a cell sit at the 96 notches once each, so a clock right on one cell
  is right on all, and scores that depend only on `a / (bq)` form a clock (§ *How do you combine the
  hints?*, § *How can it answer a pair it never saw?*).
* `Model`: Capri-Micro as the note describes it, its 45,184 numbers, the input of a unit as
  `u(a) + v(b)`, and the softmax example (§ *Meet Capri-Micro*).
* `Products`: SiLU near 0 with an explicit remainder, the product `uv/2` in the square of a sum, and
  the wave `(ABC/8) cos(2π · k · d / 96 + φ_u − φ_v − φ_w)` that one unit votes into the clock
  (§ *How can a sum make a product?*).
* `Recovery`: the minimum-nuclear-norm method returns every character table `[χ((a / b)^k)]` on
  the units from the training half of seed 11 (§ *How can it answer a pair it never saw?*).
* `Ledger`: the five parts of the scores, the zero total lift of the bias, `a`, `b` and rest
  parts, and the clock's lead as a bound on the mean margin (§ *What eats the clock's lead?*).
* `Certificate`: a mean held-out cross-entropy below `log 2 / N` makes every held-out answer
  right (§ *Does the answer stay right?*).
* `LossFloor`: no score exceeds `(2 + 1/√2) · 128 ≈ 346` in size, so the loss of every cell stays
  above `10⁻²⁹⁹` and the held-out loss never reaches 0 (§ *Does the answer stay right?*, H1).
-/
