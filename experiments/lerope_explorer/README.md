# LeRoPE explorer

**Question.** How do one-dimensional LeRoPE and its two-axis form encode positions,
decode a sequence with a cache, and predict with a table? How do the typed stream's
text and image segments, the window visit order and the pixel order change which row
sees which?

This is an interactive local site, not a training experiment: it has no `runs/`. The
figures are computed in the browser from the same functions the tests check. Nothing
is published.

## Run it

```
npm install
npm run dev        # http://127.0.0.1:8098
npm test           # math tests and a smoke test that mounts every chapter
npm run build      # typecheck, then bundle into dist/
npm run preview    # serves dist/ on http://127.0.0.1:8099
```

## Languages

The text is in English, Русский and 日本語. The switch sits at the top of the contents
list and remembers its choice; the first visit follows the browser language. The
dictionaries are `src/i18n/en.ts` (the source), `ru.ts` and `ja.ts`, each typed against
the English keys, so a missing key does not compile. Formulas and token words are not
translated.

## The chapters

| Chapter | What it shows | Controls |
| --- | --- | --- |
| 1 One pair turns | One rotation of a pair; the score depends only on `t − s` | sliders for `s`, `t`, `θ`, `φ`; shift buttons |
| 2 Many bands, one scale each | Band frequencies `θ_m`, learned log-scales `α_m` | band choice, `α` slider, head width `d_h` |
| 3 Encoding a sequence | `q`, `k`, `v`, rotation, scores, softmax, output for six tokens | token, stage, plain or Capri-Centi scoring, identical content |
| 4 Decoding, token by token | The KV cache; cached output equals full recomputation | step, play, scoring |
| 5 Prediction and the table | A hidden row against table rows; normalized or raw; temperature | angle, length, `T`, normalize, draw |
| 6 Two axes: a patch grid | Even bands follow `y`, odd bands follow `x`; the score is additive | band, view (full, split, one band), position dials |
| 7 From a line to a plane | The typed stream: text on the diagonal, IMAGE origin, windows, END_IMAGE | segments, window order |
| 8 Order changes who sees whom | Window order moves pixels through the prefix length; segment order shifts the image; pixel order changes visibility | window, segment and pixel order |

## What the site establishes

Each claim below is pinned by a test in `src/test/`, except the last one, whose mechanism is read from the source named under Sources.

- **Offsets only.** With rotation alone, `q^T R_{t-s} k` depends on `t − s` (chapter 1).
- **Cache equals recomputation.** Decoding with the cache gives the same rows as full
  causal attention, for the plain head and for Capri-Centi scoring (chapter 4).
- **Additive over axes.** In a head, the 2D score is `F(Δy) + G(Δx)` with no cross
  term (chapter 6). Capri-Centi then scales each row by one factor that does not
  depend on the offset.
- **Text uses the two-axis grid.** A text row sits at `(k, k)`, so its two bands per
  pair turn by the same amount. For `d_h = 8` the frequencies text sees are
  `1, 1, 0.01, 0.01`, not the paper's one-dimensional `1, 0.1, 0.01, 0.001`
  (chapter 7).
- **Normalization decides the length's role.** At the default settings, doubling the
  stored length of "mat" leaves its probability unchanged with normalized rows. With
  raw rows its probability falls from about 0.02 to under 0.01 (chapter 5).
- **Visit order moves pixels, not summaries.** A window's summary sits at its grid
  cell whatever its visit number. Its pixels take the prefix length at entry as their
  origin, so the visit order changes their offsets to earlier summaries. The example
  positions of the README (IMAGE at row 99, END_IMAGE at 106) are pinned by a test.

## Sources

A path written `598a48881:path` is in Git history (`git show 598a48881:path`): the prefix-stream program it names was removed from the repository.

- `598a48881:experiments/capri_centi_image_recognize/README.md`: "One typed stream", "Historical isolated
  encoder" (mask 675 and the normalized digit rows), "Historical typed reply".
- `598a48881:experiments/capri_centi_image_recognize/model.cpp`, `rotary_angles`: for the two-axis stream,
  band `j` uses base index `j − j mod 2`, so bands `2k` and `2k+1` share
  `10000^{−4k/d_h}`; each band multiplies it by a learned `e^{δ_j}`.
- `598a48881:experiments/capri_centi_image_recognize/prefix_tiles.cpp`, `tile_points`: local tile
  coordinates plus the number of global rows.
- `src/Transformer/CapriCenti/Stream.lean`: `globalPoint`, `tilePoint`, `openImage`,
  `commitTile`, `advance`.
- The LeRoPE paper, arXiv:2607.10134, for Eq. (1) and the learned log-scale.

## Not verified

- **The streamed readout's normalization.** The README states the RMS-normalized
  readout for the isolated digit classifier only. Chapter 5 says so and does not claim
  it for the streamed model.
- **The wording of the Russian and Japanese texts.** Both were written for this site and
  have not been read by a native reader. The tests check that every key exists, that
  each translation keeps the placeholders of its English text, and that every chapter
  mounts and shows its heading in each language. They do not check the prose.
- **Phone width.** The headless Chrome used for screenshots opens windows at least
  500 px wide, so the layout was not checked at 390 px. The figures scale down with
  `min-width: 0` on grid items, but that is by reading the CSS, not by a device test.
