# Why does training on (a / b + c) mod 97 end at right answers?

**TL;DR.** On the usual training split, a network often finds a partial rule for division, learns a table of seen sums,
and only later learns a rule for addition that works on hidden pairs. Interventions shortened each of those waits.
The first still has several possible exits, and 11 of 32 seeds kept their table through the 160,000-update observation
window. The Lean results explain specific mechanisms in smaller models. A convergence proof for the recorded
transformer and training recipe remains open.

## Question

The network of [`capri_milli_mixed`](../capri_milli_mixed) is told nothing but answers of `q = (a / b + c) mod 97` on half
of the 903,264 triples. In all ten recorded seeds of one recipe it ends with every answer right, also for pairs
`(a / b, c)` that it never met. It stands still first, then learns the seen pairs, and later changes to a rule. Why does it
get there, what sets the times, and when does it fail?

[`task.md`](task.md) has what was known, the guesses written before any run, and the tracks. The notes of a track are
`tracks/<track>.md`, its program `capri-milli-mixed why <track>`.

## Runs

| Runs, under `../capri_milli_mixed/runs/why/` | Seeds | What differs |
| --- | --- | --- |
| `cohort/s100` to `s131` | 100–131 | the seed alone; rate 0.01, decay 0.01, 500 hidden pairs, stopped at 160,000 of 441,047 updates |
| [Composition](tracks/composition.md) | 200–231, with paired tasks for 200–203 | Hide divisions and additions independently from initialization through cooldown and score their intersection separately. |

## Does the network pass the quotient from one basis to the other?

On two previously trained models, rotating the multiplicative characters after block 3 changed the
answer as if the quotient had been multiplied by 2 or 5. After the next attention layer, a correction
using eight additive frequency pairs restored 92.94–100% of the original answers. Eight character
pairs at matched energy restored 0–5.37%. Both corrections used the known quotient. This tests
how the change propagates at one position in those models.

On the new split at 40,000 updates, seed 200 got 3 of 2,400 cases with both pairs hidden. The same
seed got 2,386 when the addition used the quotient's logarithmic name. By 120,000 updates the
original task reached 2,372. At the end of the schedule, update 441,047, this seed got all 2,400
right and made two mistakes elsewhere in the full table. Replication across seeds is pending.

On this seed, shuffling 72 logarithmic names spread the wave power more widely than shuffling 48,
yet the first 90% on both hidden pairs came 35,750 updates earlier (52,500 versus 88,250).
Among the first five tasks observed through 120,000, this reversal survives requiring 90% at every
later check in the window. A kernel comparison of entropy and time is sensitive to the scale used.
[Protocol, controls and counts](tracks/composition.md)

Why did the shuffle of 48 take longer than the shuffle of 72 to generalize addition? On seeds
200–202 it spent longer near 25% on ordinary test triples. At a checkpoint chosen for each seed,
the four highest scores were exactly the four answers associated with one group of quotients on
71–79% of these triples. With 72 shuffled names the highest rate in the same window was below 1%.
On the plateau the donor group usually followed a swap at the numerator. Later a swap at the
denominator transferred the exact answer within the group on over 99% of the tested contexts
in all three models. Transfer to another group varied substantially across seeds.
[Four possible answers at the plateau](tracks/four-answers.md)

Does combining characters help predict the time to 90% on hidden additions? At update 10,000,
fitting task entropy and log multiplicity of the leading character gave a mean absolute error
of 14,669 updates on seeds 200–202, holding out one seed at a time. Using the three strongest
characters raised it to 17,546. Their joint phases would separate all 96 nonzero quotients in
13 of the 15 runs, including every shuffle of 48 and 72. Averaging the other two seeds at the
same shuffle size gave the lowest error among these comparisons, 12,117 updates.
[Joint character phases and prediction errors](tracks/character-groups.md)

What changes shortly before a model leaves the four-answer plateau? In the three snapshots
followed by a first crossing of 50% ordinary accuracy within 10,000 updates, characters that
vary within the quartet held 54.5–74.1% of the measured power. In the other six eligible
snapshots they held 1.7–19.0%. Current accuracy already ordered 17 of those 18 comparisons
correctly. At a 40% crossing the power measure ordered 10 of 15 pairs correctly and current
accuracy got all 15. At 10,000, adding the odd share to entropy predicted hidden addition less accurately
than adding leading multiplicity. [Power within a quartet](tracks/quartet-power.md)

One shuffle of 48 went through a distinct two-answer stage. On seed 202 at 40,000,
characters separating the quartet into two pairs held 54.23% of the power, while those
separating opposite members held 0.27%. The answers for the quotient and its negative
occupied the top two places on 84.06% of ordinary triples and 82.59% with hidden division.
The same concentration was absent from the other two seeds at the sampled checkpoints.
[From four answers to two](tracks/quartet-power.md#from-four-answers-to-two-on-seed-202)

Would removing these distinctions bring the earlier mistakes back? Subtracting the
relevant components of the mean unit activations at the denominator had little effect
on the predicted errors at 40,000 and 50,000 on seed 202. At 120,000, however, removing
the odd component on shuffle 48 sent 82.5–94.6% of newly wrong ordinary answers to the
opposite quotient across seeds 200–202. With 72 names shuffled the range was 1.2–26.7%.
[Interventions on quartet distinctions](tracks/quartet-intervention.md)

At 50,000 on seed 202, changing the numerator memory shifted the winning answer to
the other pair in the quartet on 14,309 of 16,384 ordinary triples. Changing the
denominator memory to that of an opposite quotient transferred the opposite answer
on 14,337. By 120,000 both choices followed the denominator. The early split between
positions appeared in one of six runs at comparable accuracy.
[How the two positions contributed](tracks/quartet-intervention.md#where-did-the-distinction-come-from-at-50000)

## What ends the standstill?

Give the network the quotient `x = a / b` as an input. In eight paired seeds, the exit comes around update 500,
compared with a median of 17,000 updates on the original task. Planting a useful multiplicative character of `x`
also brings the exit forward. At update 7,500, an implant of size 0.001 brought the exit within 1,250 updates in
five of six seeds. An equal-sized control brought none of six out within 1,500 updates. Yet all eight runs in
a separate intervention still left when the characters in the embedding table were capped near chance size.
The characters are one way the network can make progress, and early answers sometimes need only the square class
of `x`. [Standstill](tracks/standstill.md) · [Division first](tracks/division-first.md) · [Characters](tracks/characters.md)

With 500 whole pairs hidden, all five tested seeds left with a warmup of 1,000 updates. That rejects the prediction
that the short warmup alone accounts for the stalled runs. At 60,000 warmup updates, all six tested runs began
memorising individual triples. Changing batch size can also prolong the standstill or move a run into memorisation.
The effect of batch noise on whether the final switch occurs remains open.
[Warmup](tracks/warmup.md) · [Batch noise](tracks/batch-noise.md) · [Foretelling](tracks/foretelling.md)

## What makes a table give way to a rule?

In 30 of the 32 cohort seeds, the network learned division by a rule and memorised sums of `x` and `c`.
The other two used a rule for addition and memorised divisions. Planting additive waves in the embedding
table produced the second route in five of six seeds, compared with zero of six controls. Swapping the training
triples shortly before the exit blocked that route in 12 of 12 continuations that took it when the triples were kept.
[Two routes](tracks/roads.md) · [Additive waves](tracks/clock-waves.md)

The additive rule writes scores as a function of the difference between a candidate answer and `x + c`. With
a random Latin square in place of addition, none of 12 runs surpassed 0.6% on the hidden pairs. The layout of the
training set matters too. At the same counts of triples and pairs, keeping whole columns for 24 values of `c`
produced an addition rule in all three tested seeds. Scattering those pairs produced memorisation through update
15,000 in all three controls. [Symmetry](tracks/symmetry.md) · [Training set](tracks/data-size.md)

What changes if we transplant layers from further along in training? In seven seeds approaching a switch,
transplanting feed-forward layers 1–3 from 20,000 updates later cut the wait from 25,750–32,750 to
8,750–15,250 updates. Eleven cohort seeds kept a table through update 160,000, and age alone did little for
those seeds. When the clock was held at a fixed size and its contribution was removed from the loss, the
table still changed at about half its usual pace across five seeds. With the network's own clock held at zero,
the mean pace was close to zero across eight seeds. The weights that implement the rule matter even while
the loss sees no direct contribution from it.
[Table development](tracks/table-ripening.md) · [Feedback](tracks/feedback-loop.md) · [Basis change](tracks/basis-change.md)

In six seeds chosen for an eventual switch, multiplying weight decay by four shortened the wait to 50%
accuracy on hidden pairs. The median ratio to the original wait was 0.28. Without decay, none of five
seeds switched in a window 1.4 times the control wait. The settled
clock had lower training loss than the preceding table in all 19 compared seeds. Across seeds, the more expensive
table switched earlier in only a quarter of comparable pairs. At a fixed parameter count, a wider two-block network
could learn the task. In the narrower two-block follow-up, one of five seeds crossed 10% on hidden pairs by
update 106,000. [Small model](tracks/small-model.md) · [Solution cost](tracks/solution-price.md) · [Depth](tracks/depth.md)

## What the proofs cover

The proofs use product-unit or optimizer models with explicit assumptions. In one product layer, an
additive clock minimises weight decay among complex layers with a unit lead on every pair. Hiding a whole row
instead forces a least-cost layer to assign zero scores there. On the recorded splits, the clock is optimal
and every optimum answers all hidden pairs correctly under a per-unit size bound. The unrestricted minimum
for those splits is still open. Related theorems cover the effect of the clock's share on cost and local
stability near a table. [Decay and leads](tracks/leads-by-decay.md) · [Cost by clock share](tracks/price-by-height.md) ·
[Table stability](../../src/Transformer/TwoBases/TableAtRest.lean) · [The two routes](../../src/Transformer/TwoBases/TwoRoads.lean)

Other results describe which characters a product unit can carry, which simplified real factorisations
converge, and when small optimizer steps preserve correct answers. At the measured rate of 0.01 only two or
three of 4,096 AdamW steps per tested seed met the step certificate. Restarting at update 400,000 with a
common 300-update lead-in, we compared 1,000 further updates at the original rate and a tenth of it.
On 41,058 seen triples per seed, the **total** mistakes across ten seeds averaged 1,281.2 and 2.0
respectively over the last ten evaluations. The existing noise model misses the timing of those last errors.
[Units and waves](tracks/units-and-waves.md) · [Real factors](tracks/real-factors.md) ·
[Optimizer steps](tracks/optimizer-steps.md) · [Stability of correct answers](tracks/stays-right.md) ·
[Cooldown](tracks/cooldown.md)

The remaining question is what determines the pace of the additive rule in the real network. That pace
varies enough for some seeds to switch and others to keep their table for the full observation window,
even under the same schedule.
