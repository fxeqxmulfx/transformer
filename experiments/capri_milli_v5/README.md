# Capri-Milli v5: v2 with a bounded SiLU

## Question

Capri-Milli v2 puts SiLU, `u σ(u)`, between Up and Down. It grows as `u` does, so nothing in the block bounds what a
unit passes to Down. Capri-Milli v3 replaced it by a function that never reaches 6, but v3 also runs its blocks
several times over. What does v2 do with the bounded function alone?

## The model

[Capri-Milli v2](../capri_milli_v2) with one change. Each of the L blocks runs once:

```text
x ← x + γ · RMSNorm(Out · attention(x))
x ← x + γ · RMSNorm(Down · f(Up · x)),      γ = 1/√(2L)

f(u) = c · tanh(u/c) · σ(u),      c = 6
```

with σ the logistic function. Near 0, `f` is SiLU: `|c tanh(u/c) − u| ≤ |u|³/(3c²)` and `σ < 1`, so the two differ by
at most `|u|³/108`. Far from 0 it stays inside `(−6, 6)`.

| | Blocks | Between Up and Down |
|---|---|---|
| v2 | each once | SiLU |
| [v3](../capri_milli_v3) | the same blocks 1 to 5 times over in training | `f` |
| [v4](../capri_milli_v4) | a recurrent core with gated messages | `f` |
| v5 | each once | `f` |

All else is v2's: RMSNorm on each head of Q and K, LeRoPE, SSMax, the RMS-normalized tied table, the first weights,
AdamW, the schedule. `f` has no parameter, so v5 has as many weights as v2, and a seed gives both the same first ones.

## The program

A Rust crate on the BF16 Kernite engine of [`capri_milli_mixed`](../capri_milli_mixed), which had `f` as
`--activation bounded-silu` already. This crate fixes it as the model, with short training and scoring loops. Its task is
`(a / b + c) mod 97` on windows of three tokens.

```sh
cargo build --release
target/release/capri-milli-v5 train [--width D] [--heads H] [--feed-forward F] [--layers L] [--windows B] \
    [--updates N] [--stop-at N] [--rate R] [--decay W] [--hide-pairs K] [--seed S] [--save DIRECTORY [--save-every N]]
target/release/capri-milli-v5 evaluate DIRECTORY UPDATE
```

The defaults are 4 blocks of width 128, 4 heads and feed-forward 128 (405,664 weights), 2,048 windows an update, rate
0.01, decay 0.01, a schedule of 441,047 updates and 500 pairs `(a / b, c)` hidden whole. `--save` writes what
`capri-milli-mixed recipe --save` does, so the programs there read v5's weights.

The engine takes windows of 3 or 6 tokens. The characters of Tiny Shakespeare and N-Hop Lookup, which v2 has in Python
and CUDA, need attention over 64 tokens and more, and v5 does not have them.

## The checks

`cargo test --release -- --include-ignored`:

- v5 and v2 have the same shape and the same first weights but for the function;
- `f` is within `|u|³/108` of SiLU for `|u| ≤ 0.1`, and inside `(−6, 6)` for `|u| ≤ 30`;
- on 64 windows, with Up four times its first size so that the two functions are far apart, the GPU's scores are within
  0.53% of the binary64 model with `f`, and 9.0% from the same model with SiLU.

The gradient of the engine with `f` is checked in `capri_milli_mixed`, against binary64. A whole schedule of 4,000
updates at seed 3 ends in the same weights, bit for bit, as `capri-milli-mixed recipe --activation bounded-silu
--trainer fused` with the same options, and prints the same scores.

## The runs

`./seeds.sh 100 101 102 103 104 105 106 107` trains v5 by the defaults to update 160,000 of 441,047, so at the peak rate and
before the cooldown. A seed takes 93 s on the RTX 5070 Ti. The runs of v2 are the `cohort` of
[`capri_milli_convergence`](../capri_milli_convergence): the same first weights, halves, hidden pairs, batches and
trainer. Only the function between Up and Down differs.

`./compare.sh 100 101 102 103 104 105 106 107` makes the table. The updates are those at which a sample of 16,384 triples
first passed the share, read every 250 updates. The last two columns are of whole sets, 403,632 held-out triples of pairs
that training has and 48,000 of hidden pairs.

| Seed | Model | Held-out 50% | Held-out 99% | Hidden pairs 10% | Hidden pairs 90% | Held-out at the end | Hidden pairs at the end |
|---|---|---|---|---|---|---|---|
| 100 | v2 | 39750 | 59500 | 62250 | 65000 | 99.84% | 99.51% |
| 100 | v5 | 38000 | 135750 | 157000 | 159250 | 99.26% | 96.91% |
| 101 | v2 | 108250 | 153750 | never | never | 98.73% | 1.25% |
| 101 | v5 | 39000 | never | never | never | 91.80% | 1.28% |
| 102 | v2 | 68750 | 152500 | never | never | 98.52% | 1.60% |
| 102 | v5 | 36000 | never | never | never | 89.21% | 0.86% |
| 103 | v2 | 35750 | 53250 | never | never | 98.82% | 7.87% |
| 103 | v5 | 47750 | 81750 | 142500 | 149250 | 99.78% | 99.20% |
| 104 | v2 | 17750 | never | never | never | 93.17% | 0.99% |
| 104 | v5 | 156750 | never | never | never | 51.61% | 0.80% |
| 105 | v2 | 30250 | 145500 | never | never | 91.82% | 1.01% |
| 105 | v5 | 31500 | never | never | never | 89.43% | 2.04% |
| 106 | v2 | 61500 | 84250 | 89500 | 93250 | 99.89% | 99.81% |
| 106 | v5 | 40250 | never | 40250 | 63750 | 97.55% | 96.23% |
| 107 | v2 | 48250 | 69500 | 135750 | 139000 | 99.81% | 99.68% |
| 107 | v5 | 17500 | never | never | never | 86.15% | 0.43% |

- **Hidden pairs: three seeds of eight for each model.** They are not the same seeds: 100, 106 and 107 for v2, and 100, 103
  and 106 for v5.
- **On the other held-out triples v5 is behind at update 160,000.** It ends lower on seven seeds of eight; if neither model
  were better, a split as uneven as that, either way, would come up 18 times in 256, or 7%. The sample passed 99% on seven
  seeds of v2 and on two of v5, both of which v2 passed too.

So there is no sign here that the bound helps at this recipe, and a hint that it slows the fit.

**An earlier run of nearly this model went all the way.** `divide` of [v3](../capri_milli_v3) runs its blocks once, so its
`bounded-silu` runs are v5 with `c = 6.0768` in place of 6, in CUDA. At rate 0.003, seed 0 went through the whole 441,047
updates and answered every one of the 48,000 hidden triples. At that rate and 100,000 updates without hidden pairs, also on
one seed, it answered 99.99% of the held-out half and SiLU 90.3%.

**What this does not settle.** Eight seeds are few, and v2 has 24 more to pair with, 108 to 131. The runs above stop before the
cooldown, and all have rate 0.01, where the order of the two functions may not be that at 0.003. How large `Up · x` gets, and so
whether the bound is ever reached, was not measured.

## AdamW search at update 160,000

How much does the answer on the hidden pairs depend on the peak rate and weight decay?
We crossed 0.1, 0.01, 0.001 and 0.0001 for each setting, with seeds 100, 101 and 102.
The split, first weights and batches are paired within a seed. AdamW keeps β₁ = 0.9,
β₂ = 0.98 and ε = 10⁻⁸. The default cohort above supplies the three runs at 0.01 and 0.01.
The schedule still spans 441,047 updates. Every comparison stops during its constant phase.

The search paused after 34 of 48 runs to try the strongest observed pair on
[v6](../capri_milli_v6). These are the means of the complete triples of runs, in percent,
on the full set of 48,000 hidden triples at the stop. Each run's printed share is rounded
to four decimal places before averaging.

| Rate ↓ / decay → | 0.1 | 0.01 | 0.001 | 0.0001 |
| ---: | ---: | ---: | ---: | ---: |
| 0.1 | 0.69 | 1.07 | 1.06 | 1.04 |
| 0.01 | 1.09 | 33.02 | 1.01 | 1.03 |
| 0.001 | **97.36** | 0.95 | 1.07 | incomplete |
| 0.0001 | — | — | — | — |

At rate 0.001 and decay 0.0001, only seed 100 finished (0.95%). Dashes mark unstarted
settings. The best of the eleven completed settings is **rate 0.001, decay 0.1**.
It is the only one to reach 90% on the hidden pairs on all three seeds at the stop.

| Seed | First sampled 90% on hidden pairs | Final hidden pairs | Final other held-out |
| ---: | ---: | ---: | ---: |
| 100 | 62,250 | 96.91% | 98.99% |
| 101 | 80,000 | 96.74% | 98.94% |
| 102 | 86,500 | 98.43% | 99.20% |
| Mean | | 97.36% | 99.04% |

For the selected setting the sampled hidden accuracy averaged 96.63% over the final 40,000
updates, compared with 2.83% for the defaults. These figures use the 160 reports from 120,250
to 160,000 inclusive. The defaults cross 90% only at update 159,250 on seed 100.
The same three seeds selected and scored the settings. This comparison says little about
unseen seeds or the effect of finishing the schedule.

Run from this directory. The first command after the build summarizes existing logs and
never trains. The last command starts or resumes the grid. Each completed log is checked
against the requested shape, seed, rate, decay, schedule and all 640 report steps.
Resuming starts the interrupted seed from its initial weights and skips completed runs.

```sh
cargo build --release --locked
cargo run --release --locked --example optimizer -- --completed-only
cargo test --release --locked --example optimizer
cargo run --release --locked --example optimizer
```
