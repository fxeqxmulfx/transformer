# Does the network put enough power into telling four answers apart?

On seed 200 at update 40,000 with 48 names shuffled, character 1 alone would separate
every quotient if we knew its exact phase. Yet the model put the four answers associated
with one group of quotients in the top four places on 12,542 of 16,384 ordinary triples.
What if the strength of the distinction matters more than its presence?

## Which characters distinguish which answers?

Start with quotient 1. Multiplying by 22 repeatedly gives 22, 96, 75 and then 1 again.
Since 22 is 5 raised to the power 24 modulo 97, a character of index k advances by
24k / 96 = k / 4 turns at each step. There are three cases.

| Index | Phases starting at 1 | What the phase can distinguish |
| --- | --- | --- |
| Multiple of four | 1, 1, 1, 1 | Only differences outside the quartet |
| Remainder two on division by four | 1, −1, 1, −1 | Two pairs, each containing opposite elements |
| Odd | 1, i, −1, −i or its conjugate | All four members |

For any starting quotient the same factors multiply its initial phase. For each of the
384 units in the [earlier measurement](character-groups.md), let f(q) be the mean
activation over the 96 denominators of nonzero quotient q. Replacing q by −q multiplies
character k by (−1) to the power k. Subtracting the two values and halving cancels
every even character and preserves every odd one. Thus **odd power** is the average
square of (f(q) − f(−q)) / 2 over the 96 quotients, weighted by the unit's squared
write strength as in `Unit::size`, then summed over units.

Likewise, averaging over the quartet preserves precisely the characters divisible by
four. The mean square deviation from this average gives **within-quartet power**,
the sum of the odd and remainder-two powers. Orthogonality makes these squared
averages equal to the corresponding sums of character powers. We check both identities
directly against the activations. Divide each by total nonconstant power to get a share.
These quantities describe the units at the denominator. The [memory swaps](four-answers.md)
show why their contributions to the output require a separate test.

## Comparisons fixed before computing the new powers

We have seen the outcomes, leading indices and some individual shares for seeds 200–202.
Use these seeds for exploration and reserve 203. No training or tuning on 203.

1. **Time to 90% on hidden additions.** Follow the [same prediction protocol](character-groups.md#prediction)
   on the five shuffles. Fit an intercept, task entropy and the **odd share**. The primary
   check at update 10,000 is whether the mean absolute error beats both entropy alone
   and entropy with log multiplicity of the leading character. Also compare with using
   the same shuffle size on other seeds. Repeat at 30,000, including the matched subset.
   Secondary predictors in place of the odd share are the within-quartet share, natural
   log of odd power and natural log of total power. The last measures generic growth.
   Report the predicted delay of shuffle 48 relative to shuffle 72.
2. **Leaving the plateau on shuffle 48.** Every 10,000 updates from 10,000 through 80,000,
   retain snapshots before the first 50% ordinary accuracy where the winner belongs to the
   correct quartet on at least 80% of ordinary triples. Count correct winners too. Call an
   exit a first 50% crossing in the next 10,000 updates, checked every 250 updates. This
   threshold tests progress beyond guessing one out of four. We know it need not mark a
   permanent exit. Predict a larger odd share before an exit than before a non-exit.
   Compare every exit with every non-exit, counting a tie as half. Report the counts also
   within each seed. Use the same three secondary predictors, current accuracy and update
   number as controls. These comparisons share snapshots and are descriptive.

On 203 score the first prediction using all three development seeds for fitting. Check
the second within seed 203 alone, recording it as unresolved if either class is missing.
In particular, a run that never visits the plateau cannot test the exit prediction.
