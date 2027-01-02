# Can we count the wrong sums without their labels?

How can one wrong answer among 9,409 be visible if the training
score is perfect? A held-out error leaves that score untouched. On the
full **predicted** table one wrong answer breaks 9,216 rectangles.

Write $Y_{ab}$ for the predicted class in $\mathbb Z/97\mathbb Z$.
First require a strict winner on every input. A tie already rules out a
strict solution. No held-out labels are needed to extract the winners.
For the argument below let the table have $p$ rows and $p$ columns and
write its true labels as $T_{ab}=L_a+R_b$. For our task $L_a=a$ and
$R_b=b$. The argument works with unknown row and column offsets.

## What does a rectangle test?

For two different rows $a,i$ and columns $b,j$, call the rectangle
inconsistent when

$$
Y_{ab}+Y_{ij}\ne Y_{aj}+Y_{ib}. \tag{1}
$$

An additive table makes both sides $L_a+L_i+R_b+R_j$. Let $D$ count
inconsistent rectangles, using unordered pairs of rows and columns.
For a fixed pair of rows, put $n_d=\#\{b:Y_{ab}-Y_{ib}=d\}$. There
are $p^2$ ordered column pairs, of which $\sum_d n_d^2$ give equal
differences. Each unequal pair contributes twice, once per order. Thus

$$
D=\tfrac12\sum_{a<i}\left(p^2-\sum_d n_d^2\right). \tag{2}
$$

The smallest positive value is $(p-1)^2$. To see this, group the rows
by their vectors $b\mapsto Y_{ab}-Y_{a0}$. Two rows belong to the same
group exactly when their difference is constant across columns.
If any rectangle fails, one group has size $s$ strictly between zero
and $p$. There are at least $s(p-s)\ge p-1$ pairs from different groups,
since $s(p-s)-(p-1)=(s-1)(p-1-s)$. For each such pair the column
differences have at least two values. Applying the same count to a fiber
of one value yields at least $p-1$ inconsistent column pairs. This proves
the bound. Changing just one cell of an additive table attains it. Pick
any of the $p-1$ other rows and any of the $p-1$ other columns to form
a rectangle containing that cell. Exactly these rectangles fail.

## Where does the Fourier spectrum enter?

For frequency $k$ form the matrix
$Z_k(a,b)=\exp(2\pi\mathrm i k Y_{ab}/p)$. Its singular values are
$\sigma_j(Z_k)$. The sum of their fourth powers is the squared Frobenius
norm of $Z_k Z_k^*$. Expanding that norm gives

$$
\sum_j \sigma_j(Z_k)^4
=\sum_{a,i,b,j}
\exp\left(\frac{2\pi\mathrm i k}{p}
(Y_{ab}-Y_{ib}-Y_{aj}+Y_{ij})\right).
$$

Average over $k=0,\ldots,p-1$. Each consistent term contributes one.
For a nonzero difference, the $p$ powers of the corresponding root of
unity sum to zero by the geometric series formula. Repeated indices
always give a consistent term. Every failing rectangle has exactly
four orders, two for the rows and two for the columns. Hence

$$
\frac1p\sum_{k=0}^{p-1}\sum_j\sigma_j(Z_k)^4=p^4-4D. \tag{3}
$$

The [integer calculation](src/additive_spectrum/rectangles.rs) evaluates
(2) and the right side of (3). No numerical singular values or complex
exponentials enter the decision. A character of a correct additive
table factors into row and column phases. Its one nonzero singular
value is $p$. At the other extreme, a constant predicted class also
gives rank one for every frequency. This is why training agreement
is essential.

## When does an anchor determine the errors?

Pick a row $i$ and a column $j$. Reconstruct a table from those
predictions alone,

$$
A^{ij}_{ab}=Y_{aj}+Y_{ib}-Y_{ij}. \tag{4}
$$

It is additive, with row offsets $Y_{aj}$ and column offsets
$Y_{ib}-Y_{ij}$. Its disagreement count with $Y$ is precisely the
number of inconsistent rectangles incident to $(i,j)$. For a second
row $a$ there are $p-n_{Y_{aj}-Y_{ij}}$ such columns. Adding these
counts for all other rows computes every anchor's disagreement count
in the same pass as (2).

Check $A^{ij}$ against the **training labels**. If they agree and the
training graph is connected, $A^{ij}=T$ everywhere. Indeed, subtract
the two tables' row offsets, and at each column take the opposite
difference of the two column offsets. Each training edge equates its
endpoint values. Along paths all values are equal, so the differences
cancel on every pair. It follows that

* the strict winners solve the table exactly when the training labels
  match and $D=0$,
* for any accepted anchor, its incident count is the exact total
  number of errors. The failing opposite corners locate all of them.

For the first assertion, when $D=0$ every anchor reconstructs $Y$
itself, including the anchor row and column. For the second, compare
each cell with (4).

Suppose the total number of wrong predictions is less than $p$.
These cells touch fewer than $p$ rows and fewer than $p$ columns.
Choose a clean row and a clean column. Substituting their true labels
in (4) gives $T$ on every input. This anchor must pass. If no anchor
passes, at least $p$ predictions are wrong. The threshold is sharp.
Changing one cell in each row of a diagonal leaves no clean column,
and every reconstruction preserves its chosen column.

The checker tries anchors in order of their incident counts. It uses
only the input pairs, predictions and training labels up to its decision.
It then checks each recovered class against the held-out labels. The
claim concerns the current predictions. It gives no bound on when GD
will reach zero violations.

[Lean checks](../../src/Transformer/Rotate90/CapriNanoVersionTwo/WinnerRectangles.lean)
the equivalence with a full solution, the recovery of each class, the
exact set of error positions and the sparse anchor guarantee. These
statements apply to any additive abelian group of labels. The graph
step uses [rigidity of a connected observation pattern](../../src/Transformer/Grokking/FlatSpectrum/PatternGraph.lean).
The formal proof takes connectivity as a hypothesis. The seed scan
and the numerical checks of the logits are separate computations.

## What does the fourth moment alone say about the number of errors?

Suppose we know only $D$ from (3), the number $r$ of training mistakes
and the observation mask. Can we infer a count without testing any
particular anchor against the training labels?

For each of the $p^2$ anchors, count the cells where its reconstruction
(4) differs from the predictions. The sum is $4D$ because every
inconsistent rectangle has four possible anchors. Write $m$ for the
**minimum** disagreement count. Thus $m\le\lfloor4D/p^2\rfloor$.
Now fix a minimizing anchor. For this paragraph “wrong” means different
from **that additive reconstruction**, whose relation to the true table
is still unknown.

Every inconsistent rectangle contains a wrong cell. One cell is incident
to $(p-1)^2$ rectangles. Conversely, a rectangle with just one wrong cell
is inconsistent, since changing exactly one summand breaks (1). Fix a
wrong cell. Each of the other $m-1$ wrong cells can spoil this argument
for at most $p-1$ rectangles through the fixed cell. There are $p-1$
choices of the other column for two cells in one column, $p-1$ choices
of the other row for two in one row and one rectangle for a diagonal pair.
Consequently at least $(p-1)^2-(m-1)(p-1)$ rectangles have that cell
as their unique mistake. They are disjoint as sets of rectangles for
different choices of the unique mistake. For $0\le m\le p$ this gives

$$
m(p-1)(p-m)\le D\le m(p-1)^2,\qquad mp^2\le4D. \tag{5}
$$

The zero case follows because the prediction table is then additive.
The first two inequalities also apply to the distance from **any**
additive table. Only the last inequality uses the choice of anchor.

For $p=97$ Lean checks the [single-error rectangle count](../../src/Transformer/Rotate90/CapriNanoVersionTwo/IsolatedCorners.lean),
the [four orientations and anchor identity](../../src/Transformer/Rotate90/CapriNanoVersionTwo/RectangleIncidence.lean)
and [both incidence inequalities](../../src/Transformer/Rotate90/CapriNanoVersionTwo/RectangleBounds.lean).
The inequalities use the ordered count $4D$ throughout. No rounding or
spectral approximation enters their proofs.

What if every possible $m$ in (5) satisfies $m+r\le15$? At most $m+r$
training labels disagree with the chosen reconstruction. Delete the
disagreements. Under the [15-erasure test](split_robustness.md) the
remaining graph is connected. Both the reconstruction and the true
table are additive and agree on this graph, so they agree everywhere.
Now $m$ **is** the number of wrong predictions. The
[count checker](src/additive_spectrum/rectangles/bounds.rs) first
rejects the bound if $\lfloor4D/p^2\rfloor\ge p$. Otherwise it searches
the integer interval in (5), applies the erasure test and retains
$m\ge r$. An empty result field indicates an inconclusive test.

### How far does the count work at 97 tokens?

Take $r=0$. If $D<124{,}416=16\cdot96\cdot81$, averaging gives
$m\le52$. Every $16\le m\le52$ satisfies
$m(97-m)=16\cdot81+(m-16)(81-m)\ge16\cdot81$.
Equation (5) rules out this whole range. Thus $m\le15$, and the
training observations identify the reconstruction.

If $D<90{,}816=11\cdot96\cdot86$, use
$m(97-m)=11\cdot86+(m-11)(86-m)$ on $11\le m\le15$ to obtain $m\le10$.
For $1\le m\le10$,

$$
m\cdot96(97-m)-(m-1)\cdot96^2=96(96-m(m-1))>0.
$$

So in this range **$m=\lceil D/9216\rceil$**, also correct at zero.
For $D=27{,}550$ we get $18{,}432<27{,}550\le27{,}648$, hence three
wrong predictions. The argument uses no information about which cells
went wrong.

The [Lean count theorem](../../src/Transformer/Rotate90/CapriNanoVersionTwo/SparseMoment.lean)
allows some observed errors too. Choose any budget $b\le15-r$.
If $D<(b+1)\cdot96(96-b)$ then $D<124{,}416$, because the difference
between the two thresholds is $96(15-b)(80-b)$. Thus $m\le52$ by
averaging. If $b+1\le m\le52$ then
$m(97-m)-(b+1)(96-b)=(m-b-1)(96-b-m)\ge0$, contradicting (5).
So $m\le b$, and the erasure argument identifies the table. At
$b=10$ we obtain the exact ceiling formula even if $r\le5$. Lean
expresses the ceiling as integer division of $4D+36{,}863$ by
$36{,}864$. Its inputs are the training pattern conditions, the
predicted table and the bounds on training errors and violations.

The threshold for guaranteeing at most 15 errors is sharp. In the
actual split of seed 1,094,238,549, row 74 has 16 observations and 81
unseen entries. Start with the true table. Increase $k$ of these unseen
entries by one modulo 97. Exactly the rectangles choosing that row,
one of the other 96 rows, one changed column and one unchanged column
fail. Thus $D=96k(97-k)$. Both $k=16$ and $k=81$ give $D=124{,}416$
with perfect training accuracy. These are examples of winner tables.
They need not occur as states of Nano v2.
