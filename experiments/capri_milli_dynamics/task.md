# Research task — Forecast through changes in speed, amplitude and phase

Can one frozen model forecast the next 64 samples of a new waveform from 129 observations?
Try changing its speed, its amplitude and where in the cycle the observations end. Test each
change alone, then all three together. A second question is whether the model can follow a
speed that is already changing during the observations.

In [earlier seasonal runs](../capri/README.md#seasonal-forecasting-on-growing-grids), a small
Capri with MASH got 575 of 576 next levels right after training on the largest grid. At the
first increase in period, every frozen configuration scored below 37%. Those were one-step
forecasts on repeating templates. This study measures a full continuation without adaptation.

## Build the signal

Use time indices −128 through 0 for the history and 1 through 64 for the forecast. Measure
phase in turns. A shape is a fundamental wave and two smaller harmonics.

```math
f(p) = \frac{\sin(2\pi p) + u\sin(4\pi p + v) + w\sin(6\pi p + z)}{1+u+w}
```

Draw the two weights independently and uniformly from [0.1, 0.4] and the two angles independently
and uniformly from [0, 2π). Keep the fundamental's phase fixed so that shifting the waveform
has a common meaning across shapes. The denominator bounds the absolute value by one.

```math
p_t = \phi + s(t/128) + \tfrac12 d(t/128)^2, \qquad y_t = B + A f(p_t)
```

At the forecast boundary the speed is $s$ turns per 128 samples and the phase is $\phi$.
Amplitude $A$ multiplies the waveform. Draw one independent baseline $B$ uniformly from
[−1, 1] per shape. Set $d=0$ except in the final stress test. At speed 4, one turn takes
32 samples. At speed 6, the next peak may fall between samples.

## Keep the test independent

Use a fixed generator seed of 20261226. Draw 256 training, 32 validation and 64 test shapes
before making windows. Keep every version of a shape in its split. Save the generator version,
split hashes and counts. Reject duplicate histories across splits and report any token
collisions with different futures. Give the forecaster only the observations.

Index speeds [2, 3, 4, 5], amplitudes [0.75, 1, 1.25, 1.5] and phases [0, 1/8, …, 7/8] from
zero. Reserve a triple when the sum of its indices is divisible by four. This reserves two of
eight phases per speed and amplitude, or 32 of 128 triples. Train and select checkpoints on
the other 96 settings in their respective splits. Freeze the model before scoring any test shape.

| Test on each new shape | Settings per shape | What changes |
| --- | ---: | --- |
| Reference | 96 | Use the training settings |
| New combinations | 32 | Use the reserved triples of familiar values |
| Speed | 64 | Replace speed with 2.5 or 6, crossing both with all original amplitudes and phases |
| Amplitude | 64 | Replace amplitude with 0.5 or 2, crossing both with all original speeds and phases |
| Phase | 128 | Use the eight odd sixteenths of a turn with all original speeds and amplitudes |
| Joint | 32 | Cross both new speeds, both new amplitudes and all eight new phases |
| Changing speed | 192 | Repeat the 96 reference settings with $d=-0.5$ and $d=0.5$ |

Check for 256 × 96 = 24,576 training windows, 32 × 96 = 3,072 validation windows and
64 × 608 = 38,912 test windows. Report speed interpolation and extrapolation separately.
The last row continues a trend visible in the history. An unannounced change entirely in
the future would be unknowable.

## Test the two bases

Start from the [four-block Capri-Milli v2](../capri_milli_mixed/README.md#the-model) with width
128, four heads and 128 feed-forward units. Use Rust and Kernite. Extend the causal context
to cover the history and forecast. Train on next-token cross-entropy over the 64 future positions.

Follow the [existing Rust adapter](../capri/src/forecast_grid/data.rs) for the native DiffGPT codec at revision
`5a37c515639f23037d191b0659a5a0853984328d`, first-order MASH, vocabulary 512 and a fixed
difference domain [−4, 4]. The baseline cancels, so $|y_t-y_{t-1}|\le 2A\le4$.
Verify zero clipping and identical history tokens and grid when the future is appended.
With correct tokens, check reconstruction within half a grid step plus rounding error.
Check that replacing the future leaves the features and first prediction unchanged.

The [two-bases experiments](../capri_milli_bases) motivate a hypothesis. A time shift changes
Fourier phase. Doubling the speed doubles the underlying frequencies, moving them one octave
on a log-frequency axis. Test these two views of the 128 observed MASH differences, converted
back to signal units. Finite windows and quantization can spoil the ideal shift relations.

1. **Fourier view.** For frequency $r$ in turns per history, compute
   $C(r)=\sum_{t=-127}^{0}\Delta y_t\exp(-2\pi i r t/128)/128$.
   Keep real and imaginary parts at integer frequencies 1 through 20.
2. **Log-frequency view.** Sample the magnitudes $|C(2^{j/12})|$ for $j=0,\ldots,59$.
   Take the discrete Fourier transform along those 60 bins and keep real and imaginary parts
   of modes 1 through 20. This is a finite Mellin-style feature of speed. Amplitude scales
   the magnitudes and needs its own transfer test.

Project the two 40-number views into the last observed token before the first block. Compare
all four choices of spectral or fixed random features per view. For the random controls use
40 orthonormal projections of the same differences or the same 60 magnitudes, respectively.
Match feature energy using training data only. Include plain Capri with no added views.
A gain from supplied features alone cannot establish that plain Capri learned these bases.

Repeat the two-view model with two blocks of 512 feed-forward units at similar parameter count.
Also compare MASH with first-order level-grid tokenization (LGT) and uniformly quantized
levels on [−4, 4] at the same vocabulary size. Derive both views from differences of each
arm's reconstructed history. Match training windows, updates and optimizer schedule across
arms. Record parameter counts, runtime and peak memory.

## Decide what the forecasts show

Use paired training seeds 0 through 4. Fix the training budget, optimizer settings and validation
selection rule before opening the test set. Generate 64 tokens greedily, feeding predictions back.
Decode from the observed prefix. Measure the error against the original levels at horizons
1, 8, 32 and 64. Report the mean across windows of each window's root mean squared error
through that horizon divided by its true amplitude. Use amplitude only for scoring. Include
absolute error in signal units, error with correct future tokens and the share of targets whose
tokens never appeared in training.

Compare against repeating the last level, repeating a cycle estimated by history autocorrelation,
and fitting a constant plus three harmonics by least squares with speed searched on the history.
The last baseline knows the family of shapes. Give it no true speed, phase or amplitude.

For a direct check of timing, pair speeds 3 and 6 at identical shape, amplitude and phase.
At constant speed, the forecast at step 16 for speed 6 should match the forecast at step 32
for speed 3. Both advance $6 \times 16 / 128 = 3 \times 32 / 128 = 0.75$ turns.
Compare step $h$ at speed 6 with step $2h$ at speed 3 for $h=1,\ldots,32$. Report the mean
absolute difference alongside forecast error, since a flat forecast also agrees with itself.

Use these proposed targets to judge the hypotheses. A failed target is a valid result.

- **Transfer.** In at least four of five seeds, the full model's 64-step normalized error is at
  most 0.15 on every constant-speed row and rises by at most 0.05 over that seed's reference.
  Apply the limits separately at each new speed. Report changing speed as a separate challenge.
- **Value of both views.** On the joint test, check whether the full model reduces that error by
  at least 10% relative to plain Capri and each single-view replacement in at least four paired
  seeds. Report every difference, including any advantage of the classical baselines.

Record commands, split checks, per-seed results and example failures in the [README](README.md).
Keep code, tests and configuration in this directory and generated evidence under `runs/<label>/`.
Limit conclusions to the tested signals. Good forecasts here would still leave open how the
model works internally and how it performs on measurements from real sensors.
