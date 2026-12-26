# Track `feedback-loop`: is the ripening a loop between the table and the clock?

Hypothesis G of [`../task.md`](../task.md). The loop has two arms. *Arm 1:* a larger clock leaves the table less to do, and the table
ripens. *Arm 2:* a table that does less, or that is riper, leaves the clock more room. Arm 2 has been cut and driven before: a model of update 100,000
given the table of 118,000 has the clock of 116,000 within 1,000 updates, and switches 16,500 updates earlier (`capri_milli_mixed/README.md`,
*What ripens slowly*). Arm 1 has never been touched. This track cuts it.

## Design, written before any run

**The cut.** Read every row of scores by the distance `d = q − s` of the candidate from the answer. The clock is one function of `d`, the same for every
row; it is read off each batch of 2,048 triples: the mean score at each `d`, of that the 8 strongest frequencies, less the
background that all frequencies share (that is the spike at the answer, which a table makes too). The loss's gradient by the scores is taken
twice, `own` from the scores as they are and `shown` from the scores with the network's clock replaced by a clock of my choice, and the network is given

`shown + Π (own − shown)`, `Π` the projection of the batch on the clock's 8 waves, cosine and sine.

So the clock is pushed as ever, by the scores as they are, and arm 2 is whole. All the rest of the scores is pushed as if
the clock were the one shown. The clock shown is `κ` times the clock that the model had when the cut began, held there, while the network's own clock
does what it likes.

| Condition | What the table sees | Length of the cut |
| --- | --- | ---: |
| natural, two orders of the batches | the clock as it is | 0 |
| `clock:0` | no clock: it has to do all the work | 4,000 and 12,000 |
| `clock:1` | the clock of the start, for good: its work is held fixed | 12,000 |
| `clock:2` | twice the clock of the start | 4,000 and 12,000 |
| `shuffled:0`, `shuffled:2` | the clock as it is, and on top the numbers that `clock:0` or `clock:2` adds, on candidates shuffled once for each answer | 12,000 |

The last row is the control: at each step a change of the scores of the same size and the same values, in a direction that is no clock.

**The reading.** After the cut, plain training on the same batches until half of the hidden pairs are right. The *wait* is the time from the end of the cut
to 10% of the hidden pairs right. Training by itself takes 1 from the wait with each update. The *ripening rate* `ρ` of a cut is what it took
from the wait over its length: `ρ = (natural wait − wait after 12,000) / 12,000`, 1 if the cut did nothing to the ripening and 0 if it stopped it. As the sizes of the
clock and the table jump when a cut starts or ends and settle in some 4,000 updates (same section of the README), the *rate within the
cut* is also given, `(wait after 4,000 − wait after 12,000) / 8,000`, from which the jumps cancel.

**The models.** From `runs/why/cohort` and seed 8 of `runs/hidden-pairs`, every seed with a table stage and a switch in reach: 90% of the held-out triples right at `T₉₀`, 10% of
the hidden pairs at `T₁₀ ≤ 160,000`, and a saved update `U ≥ T₉₀`, a multiple of 10,000, with `T₁₀ − U` from 14,000 to 25,000; the largest such. The first six in the order in which they are made. Seed 100, which misses
the rule (12,250), is for the pilot: speed, stability of the cut, and `own:0:12000`, the same loss computed by this program with nothing changed.

**Predictions.** By the README's law the balance of clock and table moves at a rate in proportion to the clock's share, about the square of its size. If that is
the loop, `ρ` goes with the square of the clock *shown*:

| | loop | ripening by itself | my guess |
| --- | ---: | ---: | ---: |
| `ρ` of `clock:0` | 0 | 1 | 0.2 |
| `ρ` of `clock:1` | 0.5 to 1 | 1 | 0.7 |
| `ρ` of `clock:2` | over 1.5, or the switch comes during the cut | 1 | 2 |
| `ρ` of both shuffled | 1 | 1 | 1 |

**The rule.** G holds in this form if the mean over the models of `ρ` is below 0.5 with `clock:0` and above 1.5 with `clock:2`, and both shuffled are between 0.5 and 1.5.
It is refuted if `clock:0` is above 0.75 and `clock:2` below 1.25. Anything else is a mixed answer and will be called that. If the shuffled `:0` stops the ripening as `clock:0` does, what counts
is the work and not the clock. I give G 60%.
