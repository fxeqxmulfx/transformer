module

public import Transformer.Grokking.FlatSpectrum.TablePart.AgainstM
public import Transformer.Grokking.FlatSpectrum.TablePart.Cyclotomic
public import Transformer.Grokking.FlatSpectrum.TablePart.Defs
public import Transformer.Grokking.FlatSpectrum.TablePart.Degree
public import Transformer.Grokking.FlatSpectrum.TablePart.DegreeHalf
public import Transformer.Grokking.FlatSpectrum.TablePart.DivClasses
public import Transformer.Grokking.FlatSpectrum.TablePart.DivCover
public import Transformer.Grokking.FlatSpectrum.TablePart.DivDeficient
public import Transformer.Grokking.FlatSpectrum.TablePart.DivFlat
public import Transformer.Grokking.FlatSpectrum.TablePart.DivPart
public import Transformer.Grokking.FlatSpectrum.TablePart.DivTasks
public import Transformer.Grokking.FlatSpectrum.TablePart.DivUnits
public import Transformer.Grokking.FlatSpectrum.TablePart.E6AbsBlind
public import Transformer.Grokking.FlatSpectrum.TablePart.E6AbsMax
public import Transformer.Grokking.FlatSpectrum.TablePart.E6BlindBlock
public import Transformer.Grokking.FlatSpectrum.TablePart.E6BlindDet
public import Transformer.Grokking.FlatSpectrum.TablePart.E6BlindInverse
public import Transformer.Grokking.FlatSpectrum.TablePart.E6BlindSystem
public import Transformer.Grokking.FlatSpectrum.TablePart.E6CosTable
public import Transformer.Grokking.FlatSpectrum.TablePart.E6Div
public import Transformer.Grokking.FlatSpectrum.TablePart.E6DivParts
public import Transformer.Grokking.FlatSpectrum.TablePart.E6Fill
public import Transformer.Grokking.FlatSpectrum.TablePart.E6FloorDigits
public import Transformer.Grokking.FlatSpectrum.TablePart.E6FloorDual
public import Transformer.Grokking.FlatSpectrum.TablePart.E6FloorFactors
public import Transformer.Grokking.FlatSpectrum.TablePart.E6FloorGram
public import Transformer.Grokking.FlatSpectrum.TablePart.E6FloorPhase
public import Transformer.Grokking.FlatSpectrum.TablePart.E6FloorPrimal
public import Transformer.Grokking.FlatSpectrum.TablePart.E6FloorProduct
public import Transformer.Grokking.FlatSpectrum.TablePart.E6FloorZIm
public import Transformer.Grokking.FlatSpectrum.TablePart.E6FloorZRe
public import Transformer.Grokking.FlatSpectrum.TablePart.E6Half
public import Transformer.Grokking.FlatSpectrum.TablePart.E6Lines
public import Transformer.Grokking.FlatSpectrum.TablePart.E6Marks
public import Transformer.Grokking.FlatSpectrum.TablePart.E6Mask
public import Transformer.Grokking.FlatSpectrum.TablePart.E6Outside
public import Transformer.Grokking.FlatSpectrum.TablePart.E6Pairing
public import Transformer.Grokking.FlatSpectrum.TablePart.E6ParityBlind
public import Transformer.Grokking.FlatSpectrum.TablePart.E6ParityCubic
public import Transformer.Grokking.FlatSpectrum.TablePart.E6Peel
public import Transformer.Grokking.FlatSpectrum.TablePart.E6PeelMasks
public import Transformer.Grokking.FlatSpectrum.TablePart.E6PermAdd
public import Transformer.Grokking.FlatSpectrum.TablePart.E6Shuffle
public import Transformer.Grokking.FlatSpectrum.TablePart.E6SumTasks
public import Transformer.Grokking.FlatSpectrum.TablePart.E6SumWitnesses
public import Transformer.Grokking.FlatSpectrum.TablePart.E6Sums
public import Transformer.Grokking.FlatSpectrum.TablePart.E6Symmetric
public import Transformer.Grokking.FlatSpectrum.TablePart.E6Tasks
public import Transformer.Grokking.FlatSpectrum.TablePart.E6Tridiagonal
public import Transformer.Grokking.FlatSpectrum.TablePart.E6Witnesses
public import Transformer.Grokking.FlatSpectrum.TablePart.FlatBest
public import Transformer.Grokking.FlatSpectrum.TablePart.FlatClass
public import Transformer.Grokking.FlatSpectrum.TablePart.FlatCount
public import Transformer.Grokking.FlatSpectrum.TablePart.FlatCycles
public import Transformer.Grokking.FlatSpectrum.TablePart.FlatRank
public import Transformer.Grokking.FlatSpectrum.TablePart.FlatThreshold
public import Transformer.Grokking.FlatSpectrum.TablePart.FlatWeight
public import Transformer.Grokking.FlatSpectrum.TablePart.FlatWorst
public import Transformer.Grokking.FlatSpectrum.TablePart.OffLine
public import Transformer.Grokking.FlatSpectrum.TablePart.RandomCount
public import Transformer.Grokking.FlatSpectrum.TablePart.RandomFlat
public import Transformer.Grokking.FlatSpectrum.TablePart.ReadoutCodes
public import Transformer.Grokking.FlatSpectrum.TablePart.ReadoutEnergy
public import Transformer.Grokking.FlatSpectrum.TablePart.ReadoutShare
public import Transformer.Grokking.FlatSpectrum.TablePart.Rectangles
public import Transformer.Grokking.FlatSpectrum.TablePart.RowSum
public import Transformer.Grokking.FlatSpectrum.TablePart.Threshold
public import Transformer.Grokking.FlatSpectrum.TablePart.Twist

/-!
# What a part of the table determines

Source: `review/flat_spectrum.md`, *What a part of the table determines*. A part `Ω` of the cells
determines a class `H` of tables when two members of `H` that agree on `Ω` are equal
(`TablePart.Defs`). Every part of `m` cells determines `H` exactly when `m > N − δ(H)`, and for a
linear class `δ(H)` is the least weight of a nonzero member (PT1, `TablePart.Threshold`). For
polynomials of degree at most `d < q`, `δ = (q − d) q^{k−1}` (PT2, `TablePart.Degree`), which at
`q = 97` puts the half of the table between degrees 48 and 49 (`TablePart.DegreeHalf`).

For the flat class `g(u) + h(v) + uᵀ M v` (`TablePart.FlatClass`), the members that vanish on `Ω`
have dimension `(c − 1) + (k l − s)`, with `c` the components of the graph of `Ω` and `s` the
dimension of the span of the twists of its closed walks (`TablePart.Twist`, `TablePart.FlatCount`).
So `Ω` determines the class exactly when its graph is connected and its twists span all matrices
(PT3, `TablePart.FlatRank`). A four-cycle gives a twist of rank one (`TablePart.FlatCycles`), and a
connected cycle with twist zero does not determine the class (`TablePart.OffLine`).

The least part that determines the flat class is the cross with `k l` more cells, of size `dim H`
(PT4, `TablePart.FlatBest`). Except at `q = 2`, `k = l = 1`, `δ = min(q^k, q^l)`
(`TablePart.FlatWeight`, `TablePart.FlatWorst`), so at `p = 97` every 9313 cells determine it and
the 9312 outside one row do not (`TablePart.FlatThreshold`).

A part with an empty row or column does not determine the class. Over the parts of `m` cells at
`k = l = 1` the empty lines average at most `2 p e^{−m/p}`, and at `p = 97` this is below 1 exactly
from `m = 511` (PT5, `TablePart.RandomCount`, `TablePart.RandomFlat`).

On a proper part with a connected graph and twists that span all matrices, the data leave one
function `g + h + uᵀ M v` of the class, and for injective `w ↦ wᵀ M` the minimum of M does not
return its kernel (PT6, `TablePart.AgainstM`). The training half of E6 at `p = 97` is such a part:
the kernel runs the SplitMix64(1) shuffle of the 9409 cells (`TablePart.E6Shuffle`), and its first
4704 entries are different cells (`TablePart.E6Marks`) that determine the class
(`TablePart.E6Half`). Inside the class they give all 4705 held-out cells of twelve tasks of the
data. M returns the kernel of none of the seven with `m ≠ 0`, and the five with `m = 0` have
kernels of rank one (`TablePart.E6Tasks`). For the other 21 tasks with the full table, two
rectangles of training cells ask for two couplings, so no function of the class fits them
(`TablePart.Rectangles`, `TablePart.E6Witnesses`, `TablePart.E6Outside`).

The 15 tasks `(a / b)^k` lie on tables without the column `b = 0`, at `p = 17`, `97` and `193`.
Their training part has an empty column and does not determine the class, but it fixes a function
of the class on the columns it has (`TablePart.DivPart`). So the constant `(a / b)⁰` comes back on
the whole table, and its kernel has rank one. The twelve others have no function of the class on
their training cells (`TablePart.DivTasks`, `TablePart.E6DivParts`, `TablePart.E6Div`).

Three tables that are neither flat nor in the class, `a² b`, `a³ + a b² + b` and the mixed task,
have a line orthogonal to all the others, and the half misses a cell of it, so M does not return
their kernels (`TablePart.E6Mask`, `TablePart.E6Lines`).

Twelve tables are functions of `a + b`. Eleven have an invertible kernel, proved by one inverse over
`ZMod 389` (`TablePart.Cyclotomic`), and every anti-diagonal has an unseen cell. In `perm-add` the
rows sum to zero, `K + J` is invertible, and any two anti-diagonals share a row with an unseen cell
on each (`TablePart.E6Sums`, `TablePart.E6SumTasks`, `TablePart.E6PermAdd`).

Five tables `(a / b)^k` have `k` dividing `p − 1`, so their columns fall into `R = (p − 1) / k`
classes of equal columns. The kernel on the rows `g^c` is a circulant with an inverse over
`ZMod q`, so the indicator of each class lies in its row space, and the scalings
`(a, b) ↦ (t a, t b)` hide a whole class in every row (`TablePart.DivClasses`, `TablePart.DivCover`,
`TablePart.DivDeficient`).

The kernels of `|a − b|` and `max(a, b)` have tridiagonal inverses up to a scalar and phases
(`TablePart.E6Tridiagonal`). Their one certificate `Y` is symmetric, and `Y T` is Hermitian up to a
phase, so an entry of `Y T` with a single live term kills that term. Four rounds of this, checked
by the kernel, empty all 4704 seen cells, so `Y = 0` and M returns neither table
(`TablePart.E6PeelMasks`, `TablePart.E6Peel`, `TablePart.E6AbsMax`).

The kernel of `⌊|a − b| / 2⌋` is invertible, by an inverse over `ZMod 389` (`TablePart.E6BlindDet`),
so its certificate is symmetric and keeps its form under the flip (`TablePart.E6Symmetric`). Four
columns then have two live rows each, and eight entries of `Kᴴ Y = Yᴴ K` close on their four
unknowns (`TablePart.E6BlindBlock`). This system is invertible too (`TablePart.E6BlindSystem`), so
a column of `Y` vanishes, and M does not return the table (`TablePart.E6AbsBlind`).

The table of `parity-cubic` moves `a³ + a b` by at most one step in every cell. So its kernel stays
close to the flat kernel of `a³ + a b`, and `‖K‖_S1 ≥ 0.9 · 97^{3/2}`, more than a minimum over half
of the cells can have (`TablePart.E6ParityCubic`).

The values of `parity-cubic-blind` lie in `0, …, 48`, on one half of the circle of phases. So its
kernel still correlates with the flat kernel of `a³ + a b` after a turn by `ψ(24)`, and its seen
cells lean towards `ψ(23)`. Filling the unseen cells with the constant `ψ(23) / 2` then gives a
completion of smaller norm (`TablePart.E6Pairing`, `TablePart.E6Fill`). The kernel adds up both
sums over certified lower bounds on the cosines (`TablePart.E6CosTable`, `TablePart.E6ParityBlind`).

The kernel of `⌊a b / 97⌋` has rank 96 and no exact structure these arguments could use, so the
proof is by certified numbers. The polar factor rounded to 13 bits, over `1.0044`, is a contraction
by the row-sum test (`TablePart.RowSum`). The rows of `Ẑᴴ Ẑ` reach the kernel packed into big
integers (`TablePart.E6FloorDigits`, `TablePart.E6FloorGram`), and the pairing gives
`‖K‖_S1 ≥ 153.7` (`TablePart.E6FloorPhase`, `TablePart.E6FloorDual`). A completion equal to a matrix
of rank 4 on the unseen cells has norm at most 152.8 (`TablePart.E6FloorFactors`,
`TablePart.E6FloorPrimal`), so M does not return the table (`TablePart.E6FloorProduct`).

Every code of a task pays. For `f = P(a) + a b` with `deg P ≥ 2`, every code `ρ` has
`(p − 1)² ‖ρ_c‖² ≤ (1 + √κ) ‖K_ρ‖²_S1` (`TablePart.ReadoutShare`), so a minimum of M needs seen
cells whatever the code (`TablePart.ReadoutCodes`, `TablePart.ReadoutEnergy`).
-/
