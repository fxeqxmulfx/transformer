# Can Capri forecast a familiar motion at a new speed?

A wheel turns three times in 128 samples. A sensor records one large bump and two smaller ones
on each turn. If a second wheel turns six times in the same interval, can a model predict the
next 64 readings from its history, even if the bumps have different heights and the recording
starts halfway through a turn?

The [research task](task.md) tests deep Capri-Milli v2 with a MASH encoder and decoder.
Two views of the history describe phase and speed. The experiment asks whether either view
helps the model forecast a waveform it has never seen.

| Planned comparison | What changes | What it tests |
| --- | --- | --- |
| Plain Capri and four combinations of spectral and random features | Information supplied alongside the tokens | Contribution of each basis |
| Four blocks and two wider blocks | Depth at similar parameter count | Whether extra depth helps combine the two views |
| MASH, level-grid differences and direct levels | Encoding and decoding | Contribution of differencing and the MASH anchor |
| Persistence, cycle repetition and harmonic regression | Forecast rule | How much of the problem a simple rule already solves |

**Status** — Planned. No models have been trained for this study. Record results here by test
condition and seed, including failures. Keep generated evidence in `runs/<label>/`.
