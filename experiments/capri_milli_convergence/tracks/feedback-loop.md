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

## Changed after the first model (seed 106), before any other was run

Its natural wait is 19,878 and 19,638. After 12,000 updates of `clock:0`, `clock:1` and `clock:2` the wait is 15,815, 10,850 and 7,162, so `ρ` is 0.33, 0.74 and 1.05; after 4,000 of
`clock:0` and `clock:2` it is 21,058 and 13,523, so the rate within the cut is 0.66 and 0.80. Three things follow for the design.

1. **The control `shuffled:0` is no control.** The numbers that it adds go by the network's own clock, whose push it does not change, so the change grows with what it makes grow: clock and table
   went to 15 times their size by the end, and the hidden pairs passed 10% within the cut. It is replaced by `beside:1`: the clock of the start, whatever the network does,
   added on shuffled candidates for 12,000 updates. That is as much as `clock:0` takes away and `clock:2` puts in. `shuffled:2` (`ρ` = 1.15 in seed 106) is dropped with it.
2. **The network's clock goes to the clock shown**, within 2,000 updates: at 0.14, 0.62 and 1.16 after 4,000 updates of `clock:0`, `1`, `2`, where 0, 0.56 and 1.13 were shown and 0.80 is natural. So the
   cut also clamps the real clock, and a cut ends with a clock that is off its natural size. That is the jump, and it makes `ρ` over 12,000 updates a poor reading:
   the *rate within the cut* is the one that says whether the table goes on ripening.
3. **A longer cut decides it.** `clock:0:24000` takes the clock away for longer than the whole natural wait. If the table ripens at the 0.66 of seed 106, the wait after it is some 8,000. If G is
   right, it is no shorter than after 12,000. This goes to every model, seed 106 included.

**The rule for the rate within the cut**, on the mean over the models, for `clock:0` between 4,000 and 12,000 and between 12,000 and 24,000: below 0.25, G holds; above 0.5 the table ripens without the clock and G is
refuted as it is written. In between, the loop does a part. After seed 106 I expect 0.6 and that G fails.

**A second change of the control**, after seed 106 alone had run `beside:1` (the hidden pairs passed 10% at 11,410, 590 before its end: `ρ` = 1.70). The numbers beside the clock are a burden that only the table
is asked to undo, so the clock's own push sees the table's answer to them as an error, and grows: 1.1 after 2,000 updates, natural 0.6. That is arm 2 again and no control. `burden:1` adds the same numbers
for the clock's push too. Then the whole network sees one loss, whose scores are off by a change of the clock's size in a random direction. I expect `ρ` = 1, from 0.8 to 1.2. `beside:1` stays for three models.

## The cut leaks, found after eight runs under it, and what replaces it

`clock:0:24000` in seed 106 gave the wait foretold, 8,002, which would have been the end of G. But the weights saved at the end of the cut, read at all 48 frequencies (`why feedback-loop waves`), hold a clock
at frequencies that the cut does not cover: amplitudes 0.86 at 27, 0.58 at 38, 0.35 at 48, 0.33 at 11, while 26, held, is at 0.26. At the start 26 had 0.56 and nothing else over 0.3; after 12,000
updates of the cut the new ones are at 0.31, 0.27 and 0.21. So the network grew a second clock beside the hole, and the table saw that one. The runs under `clock:0` show that the ripening goes on
without the clock of the start, not that it goes on without a clock.

**The clamp.** `held:κ` is the plain loss and a spring, `λ/2` times the squared distance of the batch's clock from `κ` times the clock of the start, at all 48 frequencies, cosine and sine. The
background, the middle cosine of all 48, stays free, as a table needs a spike. Nothing is shown to anyone but the scores as they are, and in them no clock can grow at any frequency. As the network's
clock went to the clock shown within 2,000 updates, this is the same cut made whole. `λ` is the least of 0.01, 0.03, 0.1 and 0.3 that holds every amplitude to 0.08 in seed 100 after 1,500 updates of `held:0`
and `held:2`, chosen before any wait is seen.

**Its control.** `heldbeside:1` has the same spring on the scores by shuffled candidates, `α(d) + β(s)` for each answer `s`, a Latin square, so that nothing on it is a part of a clock or a spike. It puts numbers of the size of
the start's clock there and holds them: a constraint of the same kind, strength and size in a random direction, with the clock left free.

**Runs.** The same six models, by the rule above: seed 8 of `hidden-pairs` from 100,000, and of the cohort 106 from 70,000, 107 from 120,000, 111 from 50,000, 112 from 80,000 and 119 from 50,000. Each: natural, `held:0` for 4,000, 12,000 and 24,000, `held:1`, `held:2` and
`heldbeside:1` for 12,000. The natural wait is the mean of the run of order 1001 and of the saved run itself.

**Predictions for `held`.** The rule for the rate within the cut stands as above, now for `held:0`: below 0.25 G holds, above 0.5 it is refuted. Now I do not know: the new clock may have been what ripened the table. My
guess is 0.4, with even odds on either side of 0.375. The hidden pairs' answers tell the two apart as well: if the table alone ripens, the mean score of their answers rises in `held:0`. `heldbeside:1`: `ρ` from 0.7 to 1.2.

## A missing unit, added after `held:0:12000` was in for six models and `held:0:4000` for two

By the rule the spring's strength is 0.1. After `held:0` for 12,000 updates the wait is *longer* than the natural one in all six models, by 1,100 to 5,900 (seed 8 by more than 5,000: its run ended first). In seed 106 it is 25,186 after 4,000 and 22,178 after 12,000,
so the rate within the cut is 0.38.

That number has no unit yet. After `held:0` the clock has to grow again from nothing, and part of the wait is that growth, which a riper table may shorten by less than an update for each update of age. So the
same question has to be put to a table that aged *with* its clock: `held:0:4000` from the saved model 10,000 updates later, `U + 10,000`. Its wait against that of `held:0:4000` from `U` gives the rate of ripening with the
clock, `ρ₁`, both read after 4,000 updates without one. The rate without the clock, `ρ₀`, is that between 4,000 and 12,000 of `held:0`. **G is about `ρ₀ / ρ₁`:** 0 if the clock is needed, 1 if the table ripens by itself. **The rule:** below 0.35 on the mean of the
models G holds, above 0.65 it is refuted, in between the loop does a part. I expect `ρ₁` = 0.8, `ρ₀` = 0.3 and so 0.4. Seed 8 has no save at 110,000 and is left out of `ρ₁`.

To stay in the budget `held:0:24000` goes to seeds 106, 107 and 119 only, and the natural run of order 1001 to seeds 8, 106 and 107 (in these it is 100 to 900 off the saved run).

## Is it the table that did not ripen? Added after `held:0` was complete for 4,000 and 12,000

The waits after `held:0`: from `U` for 4,000 updates 25,186, 20,450, 20,408, 24,040, 19,239 (seeds 106, 107, 111, 112, 119), for 12,000 updates 22,178, 21,656, 19,048, 24,623, 18,860, and from `U + 10,000` for 4,000
updates 12,489, 9,235, 9,777, 13,770, 9,592. So `ρ₀` is 0.07 on the mean and `ρ₁` 1.09: by the rule G holds. One other reading is left. The spring takes the clock out of the *scores*. What makes its waves may live on in the lower
blocks, more of it in an older model, and die slowly under the spring. Then the wait would show the remains of the clock, and the table could ripen unseen.

**The test:** the table alone, moved by hand into the model of `U`, as in *What ripens slowly*: `cause refit DIR U OUT table OTHER:UPDATE` trains the model of `U` for 10,000 updates to give its own scores with the
table of another model, and then the plain wait is read. Seeds 106, 107 and 111, each with its own table (the control), the table of the run itself at `U + 10,000`, which aged with the clock, and the table of the end of `held:0:12000`, which aged 12,000 without.

**Predictions.** With the table of `U + 10,000` the wait is shorter than the control's by 6,000 or more. If G holds, the table that aged without a clock shortens it by less than a third of that; if the table ripened unseen, by more than two thirds. I expect G to hold.

To pay for it `held:0:24000` is dropped, whose question is answered.
