# How many training pairs could be missing?

At seed 1,094,238,549 the left token 74 appears in only 16 training pairs.
Remove all 16 and the observations say nothing about its row offset.
Can deleting just 15 observations ever destroy unique recovery?

This is a question about information in the split. **GD still uses all
4,704 training examples.** Here is a test that covers all deletion sets
at once. Write $p=97$ and regard the observations as edges from left
tokens to right tokens. Suppose that every vertex has degree at least
16. The [degree scan](README.md#does-any-seeded-split-omit-a-token-in-a-given-role)
checks this over all 32-bit seeds. We need one more number from the mask.
The [full scan](README.md#what-if-15-training-pairs-were-erased) computed
it for each of the $2^{32}$ splits. Its maximum was 1,028,368 at seed
204,110,947. The sum across all seeds was 3,879,502,784,317,424.
No shuffle needed a CPU fallback. This exhaustive computation and
the degree scan supply the numerical hypotheses of the proof below.

## How can a large rectangle be nearly empty?

Put $M_{ab}=1$ at a training input and $-1$ elsewhere. Write $G=MM^\top$.
The diagonal of $G$ is $p$. Consider the squared sum off its diagonal,

$$
O=\sum_{a\ne i}G_{ai}^2
  =2\sum_{a>i}\left(p-2\,\#\{b:M_{ab}\ne M_{ib}\}\right)^2. \tag{1}
$$

Each equal sign contributes $1$ to the dot product and each unequal sign
contributes $-1$. This explains why the computation only needs counts of
differing bits. Summing over **ordered** pairs is important here.

Take subsets $S,T$ with sizes $s,t$, let $A=st$ and let $e$ count training
pairs in $S\times T$. The sum of the signs there is $2e-A$. Apply
Cauchy–Schwarz first to the $t$ column sums. Squaring removes signs, so
we can include all columns in the upper bound. Expanding gives

$$
\begin{aligned}
(2e-A)^2
&\le t\sum_b\left(\sum_{a\in S}M_{ab}\right)^2\\
&=t\left(ps+\sum_{a,i\in S}(G_{ai}-p\,\mathbf1_{a=i})\right)\\
&\le t(ps+\sqrt{s^2 O})=A(p+\sqrt O). \tag{2}
\end{aligned}
$$

The second application of Cauchy–Schwarz uses the $s^2$ entries of the
diagonal-subtracted matrix. Their squared sum is at most $O$.

Suppose $O\le1100^2$. If $A\ge16\cdot81=1296$ and $e\le15$ then

$$
(2e-A)^2=A(A-4e)+4e^2\ge A(1296-60)>A(97+1100).
$$

This contradicts (2). Thus every rectangle of area at least 1,296
contains **at least 16 edges**. After any 15 deletions it still has
an edge. The value 1,100 leaves slack in the inequality.

The [Lean proof](../../src/Transformer/Rotate90/CapriNanoVersionTwo/SplitDiscrepancy.lean)
gives (2) for any finite square mask. For any nonnegative bound $B$
with $O\le B^2$, it proves $e>k$ whenever $A>p+B+4k$. The bound on
$O$ is an input to this proof.

## Can a perfect matching disappear?

After deletion, if some nonempty set of $s$ rows has fewer than $s$
neighbors, choose $t=98-s$ columns outside those neighbors. This gives
an empty rectangle. When $s\le16$, each row originally had at least
$16-(97-t)=17-s$ neighbors inside the rectangle. At least
$s(17-s)=16+(s-1)(16-s)\ge16$ edges would have to be removed.
The same argument works for $t\le16$ using the column degrees.

Otherwise $17\le s\le81$. Then
$st=17\cdot81+(s-17)(81-s)\ge1377$.
This contradicts the large rectangle bound. So every set of rows has at
least as many neighbors as rows. Hall's marriage theorem gives a perfect
matching. The [Lean proof of the count and matching](../../src/Transformer/Rotate90/CapriNanoVersionTwo/ObservationCounts.lean)
uses the full set of columns outside the neighbors. Its size is at
least $98-s$, which only increases the bounds above.

## Can a connected component split off?

A perfect matching stays within components. Thus every component
contains equally many rows and columns. If the graph disconnects,
take a component with $s$ rows and $s$ columns, $1\le s\le48$.
For $s\le15$ each of those rows and each of those columns originally
had at least $16-s$ neighbors outside the component. The two sets of
crossing edges are disjoint. Their total size was at least
$2s(16-s)=30+2(s-1)(15-s)\ge30$.

For $16\le s\le48$ the component rows and the outside columns give
an empty rectangle of area $s(97-s)=1296+(s-16)(81-s)\ge1296$.
Both cases contradict the deletion budget. This proves connectivity.

By the [rank-one recovery theorem](../../src/Transformer/Grokking/FlatSpectrum/ConnectedRecovery.lean),
the two graph properties imply unique minimum-nuclear-norm recovery
for every additive character from the remaining entries. Connectivity
alone gives uniqueness among additive label tables, since agreement
propagates along every path. This argument says nothing about whether
a training algorithm finds those tables.

The [connectivity and recovery proof](../../src/Transformer/Rotate90/CapriNanoVersionTwo/SplitRecovery.lean)
in Lean uses a cut defined by equal row potentials. It bounds both
empty rectangles to force equal numbers of rows and columns on each
side. The proof takes the three counting hypotheses from
`coverageOfSmallCorrelations` and works for arbitrary complex phases
of modulus one. In particular, set both phase vectors equal to the
same additive character $\chi$. Their outer product has entries
$\chi(a)\chi(b)=\chi(a+b)$. The numerical checks of the initial
degrees and $O$ remain separate from the implication in Lean.

## What arithmetic does the scan use?

The [device](src/coverage/device.rs) reconstructs the same membership
bits as the frequency check. It holds eight rows at a time for later
indices 1 through 96. For each of the eight, it counts only comparisons
with strictly earlier rows, including earlier rows within that group.
The sum before doubling is bounded by $4656\cdot97^2=43{,}808{,}304$.
Even the doubled sum fits in an unsigned 32-bit integer. The total across
$2^{32}$ seeds fits in an unsigned 64-bit integer.

The [CPU calculation](src/coverage/correlation.rs) shuffles the original
examples, packs columns into 128-bit integers and compares **columns**.
The sums for the two axes agree because expanding both squared Gram norms
gives $\sum_{a,i,b,j}M_{ab}M_{ib}M_{aj}M_{ij}$ and the same $p^3$ diagonal
contribution. The program checks the range and congruence of each result.
Each of the 4,656 unordered pairs contributes twice an odd square, hence
2 modulo 16. It checks the CPU result for 643 test seeds, the first seed
of each launch and every reported extremum. A potentially rejected draw
uses the full original CPU shuffle. Use `verify_all=true` for a comparison
on every seed in a smaller range.
