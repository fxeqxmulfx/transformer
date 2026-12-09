# Capri-Centi image recognition

## One typed stream

How can a tile see a question that came before the image? Suppose the question is followed by a grayscale image with two tiles, containing bytes `a,b` and `c,d`. After the question and the opening marker, the first tile reads the intensity byte `a`, then the intensity byte `b`. Its last hidden row has seen both bytes in full. RMS-normalize that row and append it to the global prefix. The second tile now sees the question and the first tile's representation before it sees `c`. The same computation reads an input image or draws an output image.

A new stream starts with a supplied TEXT or IMAGE opener at (0,0). With an empty prefix, the caller supplies this opener before the first prediction. It contributes one conditioning row and zero loss. The first supervised or sampled event reads that row in both teacher forcing and cached generation. A call with neither a prefix nor a supplied opener fails before reading a hidden state.

Every image presented to one configured model has the same pixel height and width, across examples, input segments and generated segments. Set both dimensions once for the run. Every image opening reuses the same raster schedule: the window sizes depend on the raster, tile counts and overlap. After the final tile summary the model predicts the closing control. An RGB input adapter may resize an external file before it enters this stream. SD19 uses 128 × 128 grayscale images.

Suppose IMAGE occupies causal row 99. Immediately after appending it, the global prefix G has length 100. Save this length once as N_img. The six summaries of a 2 × 3 grid occupy causal rows 100 through 105. Their LeRoPE positions are (100,100), (100,102), (101,101), (100,101), (101,100), (101,102). Each coordinate is N_img plus the corresponding zero-based window index. Moving down one window changes only the row coordinate. END_IMAGE occupies row 106 and uses (106,106). If another IMAGE follows immediately at row 107, its first summary uses (108,108). [Typed stream](../../src/Transformer/CapriCenti/Stream.lean) · [Window grid](../../src/Transformer/CapriCenti/Raster.lean)

Every persistent entry holds one vector of width `FFN_DIM`. Text and control tokens enter as RMS-normalized table rows. At tile closure, RMSNorm of the final local hidden row (`PREDICT_TILE_EMBEDDING`) enters the global sequence at (N_img + tile_y, N_img + tile_x). Inside the open tile, pixel (y,x) uses (N+y,N+x), where N is the prefix length at tile entry. The three RGB channels share this position. SD19 has one intensity byte at this position. Even rotary bands use the first coordinate and odd bands the second. Padding is skipped, and sequence order determines causal visibility. The attention width satisfies `HEAD_COUNT * HEAD_DIM = FFN_DIM`. The FFN has a separate intermediate width.

A head of width D has D/4 bands per axis, so the typed stream requires D divisible by four. Bands 2k (y) and 2k+1 (x) both start at 10000^(−4k/D) radians per pixel. Each has its own learned multiplier exp(δ[j]). At D = 8, moving one pixel along either axis changes its two phases by 1 and 0.01 radians at initialization.

All RMSNorm denominators use ε = 1e-5 inside the square root, including the joint Q/K RMS and the RMS over visible attention scores. AdamW adds ε = 1e-8 after the square root of the bias-corrected second moment.

### Checkerboard scheduling and overlapping tiles

In a 15 × 15 image, a 2 × 2 checkerboard visits the upper left, lower right, upper right and lower left. With a one-pixel overlap the last window covers 8 × 8 pixels. Its top row and right column supply 15 known pixels, counting their corner once. The model reads those values before predicting the 7 × 7 interior. On a 16 × 16 image the final window covers 9 × 8 pixels and owns 8 × 7.

On the window grid, visit every tile with even (row + column), then every tile with odd (row + column). Read each color from left to right, top to bottom. Inside each tile, read the known border before predicting fresh pixels. Trace each layer clockwise. When a complete side meets a partial side, read all known pixels on this perimeter together if it contains a known pixel outside the complete sides whose row and column both contain fresh pixels in the original window. Inset all four sides after this lap. The end caps of solid strips stay with their strips. A layer containing only complete sides peels those sides, and a layer with no complete sides peels the entire perimeter. Keep shared arcs that cross the top-left corner together. On subsequent layers, enter a complete ring at the closest vertex and an open path at its closer endpoint. On a mixed layer with equally close endpoints, finish beside a known pixel of the remaining rectangle when only one endpoint allows it. Then choose the row snake whose first fresh pixel is closest to the last border pixel in Manhattan distance. Try top-down before bottom-up and the canonical row directions before their horizontal reflection. Ties keep the first candidate. Without a border, the snake starts at the top left. Skip known pixels and padding. Consecutive fresh pixels share a side across a rectangular interior. Skipping supplied cells can introduce gaps in an irregular region. Tile-local pixel offsets determine the rotary position. The first window to visit a pixel owns all its channels. Every subsequent window reads it from the canvas, even across a right or bottom edge. A fully supplied window still contributes a summary from its border and makes zero pixel predictions.

In the last even window of a 5 × 7 image on a 3 × 3 grid with two-pixel overlap, the known mask is `1111 / 1100 / 0000`. Start at the top right, trace the row to the left, then step down and right. All six known pixels are connected by five unit steps.

For a 6 × 7 tile with its top two rows and right two columns supplied, the first strip ends at (5,6). The next begins at (5,5), runs up column 5 and back along row 1 to (1,0). The first fresh pixel is (2,0). Each transition crosses one edge. Disconnected border fragments can still require a jump. [Executable Lean examples](../../src/Transformer/CapriCenti/RasterPath.lean)

Set `--tile-overlap O` in pixels (default 1, or 0 for a one-pixel tile). `--tile-rows R` and `--tile-cols C` independently fix the number of windows along either axis. Otherwise choose the smallest count fitting the maximum side `--tile S`. On an axis of length L with n windows, window i starts at floor(i(L−O)/n). Its exclusive end is the next start plus O, or L for the last window. A single window covers the axis. Starts on each axis must be distinct. With overlap zero and automatic counts, the archived fixed-stride tiling clips the final window. Use `--tile-overlap 0` for disjoint tiles. Each checkpoint identifies its grid settings.

During training the border comes from the supplied image. During generation it comes from the current canvas. The model reads each supplied channel byte once in both RGB and grayscale. At each visited pixel, read its intensity or its R, G and B bytes in order. Known addresses are neither sampled nor charged a loss. [Window geometry and generation](../../src/Transformer/CapriCenti/Raster.lean)

### One pass through an RGB tile

For a fresh red pixel `(255, 0, 0)`, the predecessor scores all 256 possible red values. The row for 255 enters the prefix before the model predicts green. The green row then enters before it predicts blue. All three channels share the same 256-row table for embedding and readout. A window with B known channel bytes and K fresh ones appends B supplied rows and makes K predictions. The first predictor is row N+B−1, and the hidden state after the last blue byte supplies the tile summary. [Native tile operations](prefix_tiles.cpp)

### One pass through a grayscale tile

Consider two fresh grayscale pixels with intensities 167 and 50. The first predictor scores 256 intensities. After row 167 enters the local prefix, the second predictor scores intensity 50 from the same table. A 128 × 128 digit contributes 16,384 byte predictions across all its tiles. [Causal replay in Lean](../../src/Transformer/CapriCenti/Planes.lean)

For STREAM training, sum the negative log probabilities of all supervised decisions in one example, then average those sums over the actual examples in the optimizer batch. Each fresh RGB channel byte contributes one 256-way cross-entropy. Each fresh SD19 pixel contributes one 256-way cross-entropy. Forced markers, unsupervised instruction text, known tile borders and padding contribute no additional terms. Splitting a batch into micro-batches preserves this denominator, including on a short final batch. Division reports losses in nats per equation. A uniform 128 × 128 RGB image costs 49,152 ln 256 nats for its bytes. More pixels add gradient vectors whose directions can reinforce or cancel. This count alone does not determine an AdamW learning-rate multiplier.

| Task | Conditioned input and supervised decisions |
| --- | --- |
| SD19 | IMAGE, 361 windows by default, END_IMAGE, TEXT, then the digit. The classifier reads the raw TEXT row. Each example contributes the sum of the source-byte losses, the five-way closure CE and the ten-way digit CE. With `--both-orders`, every second example instead reads TEXT, the digit and END_TEXT before IMAGE and contributes only its image losses. |
| Fixed RGB generation | [Formal RGB objective and edge geometry](../../src/Transformer/CapriCenti/ImageEdit/Stream.lean). The source image and instruction condition the output. The objective sums the fresh-byte losses and one closure CE for each source and target image. Generation writes the requested raster and reports the sampled closing marker; evaluation counts correct closures separately. |
| Division modulo 97 | The same image operation reads the expression or draws the quotient. Global controls choose text and image segments; CONTENT inside text also scores one of 97 numbers. Each fresh RGB byte contributes one 256-way loss. Training sums reply losses and adds summed source-byte CE + source-closure CE per equation (`source_loss`). At image weight zero the text-first task stops at the output image opener. [Formal event order](../../src/Transformer/CapriCenti/Division97/Stream.lean) |

SD19 training and evaluation report `class_ce` for the ten-way decision, `source_byte_loss` for the sum over fresh pixels and `end_image_ce` for the closing marker, all in nats per example. Their sum gives training `loss` or evaluation `mean_loss`. Dividing `source_byte_loss` by 16,384 gives the diagnostic `byte_ce` in nats per pixel. Evaluation also reports top-1 digit accuracy. Logs from the historical isolated encoder report only its supervised digit CE.

### Two-level KV cache

The typed decoder keeps a global cursor through all text, controls and completed tile summaries. At each execution visit it stores the normalized, rotated keys and the projected values. A tile forks that cursor, appends the fixed border as a batch, then extends its local cursor one channel byte at a time. The absolute query row still sets the visible count for score RMSNorm and the index for SSMax. Each middle-block visit has its own K/V buffers even when the projection weights are shared.

When the last local token enters the local stack, the decoder normalizes that hidden row and projects it into the global cache at (N_img + tile_y, N_img + tile_x). The global cursor advances by one. The tile and global cursors share allocated storage for this sequential decoder. The next append can reuse the discarded tile's slots. Every image has its own canvas for copying pixels at later seams.

The cache is on by default during typed generation. Pass `--no-kv-cache` for full recomputation on the same checkpoint. RGB and division training differentiate the full sequence. SD19 training computes each global row once. A forward pass without autograd keeps, for every execution visit, each global row's input, final state and projection. A reverse sweep then recomputes one global row or one tile at a time under autograd. The global rows keep their rotated keys and values per visit; a kernel reads them for the rows of one call, and its backward pass adds their gradients in place for the row that wrote them. A tile call has 49 to 64 new rows and a prefix of up to 363 global rows. At head widths 8 and 16 such a call gives each new row a lane and each warp a share of the keys, so every key load of a warp is a broadcast; a call of fewer than 16 rows gives each row a warp, and a call of one row, as a global row makes, gives it the whole block. `check-prefix` compares its loss and every parameter gradient with autograd through the full-sequence stream, and the kernels with the LibTorch reference on long prefixes. At width 64 with four 16-wide heads, four blocks and an FFN of 128, the full-sequence trainer ran out of 4 GiB at batch 32 and trained at most about 6.9 images per second (batch 24) on the RTX 3050 Laptop GPU. The sweep alone reached 9.9 images per second at batch 256. Reading cached keys raised that to 11.8, the lane-per-row kernels to 18.6 at a peak of 901 MiB of device memory, loading prefix keys from global memory in loops of their own, two keys ahead in the score pass, to 19.3, staging them for the tile calls through shared memory with asynchronous copies, one chunk of 64 keys ahead, to 22.4, and giving a one-row call the whole block to 22.9. The second and third of these changes keep the order of every sum; one update gave the same bits in every parameter and AdamW moment except those of the byte table, whose gradient is accumulated with atomics and differs between two runs of either build. These are three-update runs on a clock that is not pinned, alternating builds. With a warp per row, a one-row call read its keys from DRAM twice: the blocks in flight held about 6 MB of keys between a block's two passes, more than the 2 MB L2. With the block sharing the row, its two passes follow each other closely and the longest call reads 23.1 MB from DRAM instead of 34.6 MB. Its backward pass then spends its time adding the prefix gradients into memory. The tile-call kernels now take 47% of the kernel time and the one-row calls 10.5%, and the GPU is busy for about 97% of the wall time. SD19 evaluation and validation run the forward pass of the sweep alone and score about 88 images per second, where the generic KV cache scored 15.7. On 512 HSF 4 images of an FP32 checkpoint both paths printed the same losses to six digits; with BF16 projections they differ by about 2 × 10⁻⁴ relative, as the GEMMs see different shapes. Run `build/centi-recognize check-prefix` to compare cached RGB byte logits, SD19 intensity logits and tile summaries with teacher forcing across adjacent tiles, intervening text and reused middle blocks. In the earlier diagonal-summary run on a 6 × 4 RGB fixture with four overlapping windows, a width-16 two-turn FP32 model completed one training update, resumed for a second, and produced identical greedy PNGs with and without caching. Both paths selected END_IMAGE (267). With the earlier zero-origin 2D summaries and a 2 × 3 grid, the same fixture completed two updates including a resume. Cached and full decoding produced byte-identical PNGs and both selected END_ANSWER (268) at the image boundary. With the image-opening offset on the same 2 × 3 grid, both decoders produced identical PNGs and selected END_IMAGE (267) after the resumed second update. In that two-pass RGB run, flipping the last coarse target changed the first fine prediction. Flipping every fine target preserved every coarse prediction. In the earlier local checkerboard RGB check, a 6 × 6 image with a 4 × 4 grid and two-pixel overlaps had six windows entirely supplied by earlier windows. All 108 channel bytes had one owner. After a training update and a resumed update the cached and full decoders produced identical PNGs. With the earlier clockwise borders and fixed-entry serpentine pixels, the same fixture again produced byte-identical cached and full PNGs after two updates. Both paths selected END_ANSWER (268) at the boundary. A separate one-step run on synthetic 128 × 128 grayscale digits exercised the single-channel training and evaluation paths. [Cache equivalence in Lean](../../src/Transformer/CapriCenti/KVCache.lean)

### What crosses the boundary between turns?

Take four stored blocks numbered 0 through 3. With `--middle-loops 2`, a call runs **0 → 1 → 2 → 1 → 2 → 3**. On the fourth evaluation, block 1 takes exactly the matrix that block 2 just returned. Every row keeps its rotary position. A block receives the current residual matrix `X[T, FFN_DIM]` on every visit, including the first visit of the next turn.

`--middle-loops P` sets the total number of turns for both global and local calls. Training defaults to one turn. A one-block stack visits block 0 once. A two-block stack visits 0 then 1, once each. Both use E = B executions for every positive P. With B ≥ 3 stored blocks, the first and last run once and the B−2 interior blocks run P times, giving E = 2 + P(B−2). The model stores one set of weights per physical block. Backpropagation sums the contributions from every visit to those weights. At the start of each training stack, set γ = 1/√(2E) for both residual writes on every visit. The checkpoint stores γ. Inference defaults to the saved turn count and accepts a different positive `--middle-loops P` with the same γ. Four stored blocks trained with two turns use γ = 1/√12 even when inference runs one turn. Older compatible checkpoints recover their original gain 1/√(2B). [Schedule and one-turn equivalence in Lean](../../src/Transformer/CapriCenti/Ring.lean) · [Native stack](model.cpp)

Checkpoints record the turn count. Layouts that use the mixed-side peel have a separate stream version. Use revision `2104888f5` for older checkpoints on those layouts. Other layouts retain their checkpoint identity. Typed checkpoints record the tile checkerboard and the border and snake entry rules. Revision `1fda9547d` reads fixed-entry snake checkpoints with overlapping windows. Disjoint and single-window checkpoints keep their stream identity. Revision `46db2cf2f` reads the earlier single-pass checkpoints that used a local pixel checkerboard. Revision `76f466356` reads Hilbert checkpoints. Revision `30bc37db0` reads the preceding row-major checkpoints. The RGB prefix tag also identifies the single-pass byte alphabet and image-anchored grid. Revision `875cb3c15` loads the preceding two-pass RGB checkpoints. Revision `ea46fa5de` reads the preceding two-pass checkerboard SD19 checkpoints. Revision `18f4cc48c` reads checkpoints trained with a zero-origin grid. Revision `b0838e760` reads the earlier two-pass checkpoints with diagonal summary positions. Train a fresh prefix checkpoint for the 2D grid. Revision `b7633e028` loads the single-pass anchored 2D checkpoints, including their earlier staggered rotary convention. Prefix checkpoints from the four-axis stream use revision `aa377fce5`. Archived isolated SUMMARY checkpoints retain their original four-axis coordinates and attention epsilons. Archived multi-pass checkpoints that added a previous-pass row at each middle block use the historical implementation. The native CLI runs the prefix encoder for training, evaluation and prediction. Revision `643a7c301` contains the launcher and queues for single-traversal isolated SUMMARY checkpoints. The 98.49% HSF 4 result, the normalization ablation, throughput tables and division searches below belong to that earlier model. Prefix runs default to eager updates. The division trainer also accepts `--graph` to capture a micro-batch on the GPU. The full-sequence reference rebuilds the causal prefix at every sampled local token. The historical distinct-tile speedups and training schedules do not estimate its throughput.

From this directory, build as below with `-DBUILD_CENTI_ARITHMETIC=ON` to include division. These commands exercise the prefix stream on the native GPU trainer.

```bash
build/centi-recognize check-prefix
run=(--data data/nist-sd19 --checkpoint runs/prefix-digit/model.pt --width 16 --heads 2
     --depth 3 --ffn 32 --tile 8 --batch 1 --budget 10 --fp32)
build/centi-recognize digit-train "${run[@]}" --steps 1
build/centi-recognize digit-train "${run[@]}" --resume --steps 1
build/centi-recognize digit-eval "${run[@]}" --eval-batch 1 --limit 2
build/centi-recognize digit-predict "${run[@]}" --source data/nist-sd19/by_class/30/hsf_4/hsf_4_00000.png
build/centi-recognize digit-sample "${run[@]}" --limit 2 --eval-batch 2 --output runs/prefix-digit/samples.png
BATCH=1 PANEL_SIDE=9 ./train-arithmetic.sh smoke --depth 4 --middle-loops 2 --micro 1 --eval-batch 1 --text-first
```

For a prefix run started with `./train-digits.sh LABEL [options]`, repeating the label reuses its saved options and resumes the checkpoint. The wrapper appends to the log and marks the label complete at the end of its budget. A resumed chunk of `--steps N` stops at the remaining budget, including zero updates for a completed checkpoint.

In the earlier four-axis prefix pipeline check, the width-16 SD19 model saved, resumed and scored two HSF 4 digits (mean joint loss 11.3029). A separate width-16 model produced a 36 × 12 RGB file after two updates and selected TEXT_END at its image boundary. The closure metric reported zero. With anchored 2D positions, the earlier staggered frequencies and uniform RMSNorm epsilon, a width-32 text-first division check with four stored blocks and two middle turns saved after one update, resumed for a second update and evaluated two held-out equations with the historical three-number reply. It answered neither equation correctly. These runs exercise the paths and checkpoint format.

How well does the prefix stream classify after one pass over the data? The run `prefix-w64-e1` trained the width-64 profile of the size search below (four 16-wide heads, four blocks, an FFN of 128; 148,952 weights) for one epoch at seed 17: 1,076 updates of 256 images at a peak rate of 0.003, with a 10-update warmup and a cosine cooldown over the last 107. Training took 3.4 hours at 22.7 images per second on the RTX 3050 Laptop GPU, and validation and HSF 4 another 23 minutes at about 91. It classified 80.08% of the 68,861 validation images and 70.49% of the 58,646 HSF 4 images (digit CE 0.614 and 0.931 nats). The image dominates the joint loss: of the last update's 208.7 nats per example, 208.0 were byte loss (0.0127 nats per pixel) and 0.68 the digit. The logged digit CE, one batch per entry, did not fall below ln 10 ≈ 2.30 before update 400 (2.16), reached 1.20 at update 900 and 0.68 at the last, so the digit had not converged. The isolated encoder of the size search, trained on the digit alone, reached 96.56% on HSF 4 after three epochs at width 32 and 98.14% after ten at this width. It has no one-epoch run, so these numbers do not compare the two architectures at equal training.

Can the same checkpoint draw a digit that nobody wrote? `digit-sample` opens an empty stream with IMAGE and samples every fresh pixel at temperature 1, in the order teacher forcing reads them; it then appends END_IMAGE and TEXT and prints the digit the model names. It writes the drawings to `--output` in rows of eight, and `--seed` chooses the draws. The training pass then reads each drawing as an input: on 16 drawings of `prefix-w64-e1` at seed 17 its byte loss matched the sampler's to within 0.18 nats per image (0.05% relative; the drawings cost 112 to 423 nats, 227 on average, against 207 per validation image), and both named the same digit for all 16. Every drawing closed with END_IMAGE at a CE below 10⁻⁵. The drawings sit in the middle of the frame at the size and stroke width of a handwritten digit, but they are blots and broken strokes, not numerals: after one epoch the model has the texture of handwriting and not the shape of a digit. Sixteen drawings took 46 seconds on the RTX 3050 Laptop GPU.

Does the image drown out the digit? In `prefix-w64-e1` every example adds 16,384 byte losses to one digit CE, and every weight except the ten digit rows and the TEXT row is shared with the drawing. With `--modality-norm`, SD19 training splits the gradient by modality. After one forward pass it sweeps back twice, once from the digit CE alone and once from the image's byte and END_IMAGE losses. It divides each gradient by its L2 norm over all parameters and passes their sum to AdamW, so the digit and the image move the shared weights with equal weight. The drawing stays in the objective, and the model still generates. Training logs gain `digit_grad_norm` and `image_grad_norm`, the norms before scaling. `check-prefix` compares the result with autograd's two gradients, normalized and added by hand; a second sweep that kept the first sweep's key and value gradients, or a digit gradient divided by the image's norm, fails it. Without the option, one update reproduces the old build in every tensor in which two runs of the old build agree; only the table and its two AdamW moments differ, because the table's gradient uses atomic adds. The checkpoint records the option, and a resumed run must repeat it.

Can the model also draw the digit it is asked for? A stream that reads the image before the digit can only recognize it; to draw a chosen digit, the digit has to come first. With `--both-orders`, the even examples of each batch keep the recognition order. The odd ones open with TEXT, the digit and END_TEXT before IMAGE, and add their byte and END_IMAGE losses but no digit loss. Every image counts once at the same weight. With `--modality-norm` the digit gradient comes from the even examples and the image gradient from all of them. Training logs `given_byte_loss` and `given_end_image_ce` for the odd examples, and evaluation reads every image in both orders. Its `label_gain` is the number of nats per image that naming the digit first saves on the bytes and END_IMAGE; under the true distribution it is the mutual information of image and digit, at most the digit's entropy of about ln 10 ≈ 2.30. `digit-sample --given-digits` draws image k after the digit k mod 10, in rows of ten, rereads it in the same order to check the sampler, and lets the same model recognize it: `recognized_as_asked` counts the drawings it names as asked. `--updates N` ends the cosine schedule inside the last of `--epochs`, so a run can fit a wall-clock budget. `check-prefix` compares the two-order sweep, with and without normalization, against autograd through the paths that recompute every global row. It also checks that a drawing, with or without a given digit, reread in its own order costs what the sampler paid. A label-first tile at the image-first rotary offset, or label-first images at twice their weight, fails it. Without the option, one update of either earlier objective reproduces the old build except in the table and its two AdamW moments, as before. The checkpoint records the option and the update count, and a resumed run must repeat them.

The run `prefix-w64-both` trained the profile of `prefix-w64-e1` with `--both-orders --modality-norm` for a 12-hour budget. A 12-update benchmark measured 15.4 images per second, which set `--updates 2429` inside `--epochs 3`: 621,804 images, 2.26 passes over the training split. Training took 11.2 hours, and validation and HSF 4 in both orders another 47 minutes. It classified 97.57% of the validation images and 93.13% of HSF 4 (digit CE 0.080 and 0.232 nats), against 80.08% and 70.49% for `prefix-w64-e1`. Only the even half of each batch carries the digit loss, so recognition saw 310,912 examples, 1.13 passes, against 1.0. The run changed two things at once and does not separate them. A run with `--modality-norm` alone, `prefix-w64-e1-modnorm`, was stopped at update 500 to free the GPU; its logged digit CE there was 0.785, against 1.77 for `prefix-w64-e1` and 0.846 for this run, one batch each. The gain therefore comes mostly from the normalization, and drawing in the second order did not visibly slow recognition. The logged digit CE rose from 1.77 to 2.47 between updates 300 and 400 before falling to 0.85 at 500. On validation the byte CE was 0.01174 nats per pixel with the image first and 0.01158 with the digit first (0.01264 for `prefix-w64-e1`). `label_gain` was 2.62 nats per image on validation and 1.76 on HSF 4, about 1% of the roughly 190 nats an image costs. A validation gain above ln 10 does not contradict the bound, which holds for the true distribution. Nothing ties the image-first pixel model to the mixture of its own digit-first models, and the image-first model pays at least 0.32 nats per image more than that mixture would. Of 100 drawings at seed 17, ten of each digit, the same model named 29 as asked, where chance gives 10. It recognized five of ten for 2, 4 and 7, but one of ten for 0 and 5, and it named 8 eighteen times. Reread in its own order, each drawing cost within 0.34 nats of what the sampler paid, and every one closed with END_IMAGE at a CE below 10⁻³. Most drawings remain broken strokes; a few in the columns for 1, 2 and 7 read as the numeral. The model uses the digit when it draws, but at 148,952 weights and 2.26 passes it has not learned the shape of each digit. Sixteen unconditional drawings named the same digit when reread, within 0.19 nats. A hundred drawings took 47 seconds on the RTX 3050 Laptop GPU.

```bash
model=(--width 64 --heads 4 --depth 4 --ffn 128 --batch 256 --lr 0.003)
./train-digits.sh prefix-w64-both "${model[@]}" --epochs 3 --updates 2429 --test-each-epoch \
  --eval-every 100 --both-orders --modality-norm
run=(--checkpoint runs/prefix-w64-both/model.pt "${model[@]}" --epochs 3)
build/centi-recognize digit-sample "${run[@]}" --given-digits --limit 100 --eval-batch 100 \
  --output runs/prefix-w64-both/given-seed17.png
build/centi-recognize digit-sample "${run[@]}" --limit 16 --eval-batch 16 \
  --output runs/prefix-w64-both/samples-seed17.png
```

## Two passes over 9 × 9 tiles — the model of the capri_centi notes

Does a simpler reading of the image train as well? The pseudocode `model_en.md` of the capri_centi notes (revision `21a0a49`, its §13 lists the differences) keeps the block, LeRoPE, SSMax, the schedule and AdamW of the prefix stream above. It reads the image differently. The 128 × 128 digit is padded to 129 × 129 by repeating its last row and column and cut into 256 tiles of 9 × 9 that overlap by one pixel, in a snake over the tiles and over the pixels of each tile. Pass 1 reads every tile alone, and the RMS-normalized last output becomes the tile's row in the main stream. Pass 2 runs the main stream over IMAGE, the 256 tile rows and the text, and one fork per tile that reads its 81 pixels after the main rows before the tile. Each row of the main stream predicts the next token, the row before a tile predicting its first pixel; each fork pixel predicts the next pixel of its tile. All 20,736 tile pixels per image are targets, an overlap pixel in both tiles. In the prefix stream, a tile's summary comes from the same fork that sees the context, the border pixels already read carry no loss, and its 361 windows have sides of 7 or 8.

`centi-two-pass` implements that document in LibTorch with CUDA kernels ([header](two_pass.hpp), [attention](two_pass_attention.cpp) and [its kernels](two_pass_attention.cu), [projection and RMS](two_pass_rows.cpp) and [their kernels](two_pass_rows.cu), [model](two_pass_model.cpp), [sampler](two_pass_draw.cpp), [command line](two_pass_main.cpp)). The attention kernel gives each query row one thread, which reads its visible keys from shared memory twice, once for the RMS of its scores and once for the softmax, and stores no score. The backward pass recomputes the scores in three kernels: one per query row, which gets dq in a single pass over its keys, one per key of a tile's own rows and one per prefix key. Two more kernels turn the output of W_QKV into normalized, rotated heads, returning the gradient of θ and through it of δ, and normalize rows by their RMS. FP32 tensors on the GPU with heads of 8 or 16 channels take the kernels; everything else, FP64 included, takes a LibTorch path with the same definition. Pass 1 runs once per distinct tile of a batch, and the gradients of the tile rows return to it after pass 2. `check` compares, in FP64, the LibTorch attention with autograd through its definition and the whole batch gradient, with and without modality normalization, against plain autograd without deduplication, on a 20 × 20 image with repeated tiles. It compares the FP32 kernels with the FP64 definition (attention within 5e-6, projection within 4e-6, RMS within 2e-7, relative) and a whole FP32 update through every kernel with the FP64 LibTorch update (within 1.4e-6 of the largest gradient). Under `check`, compute-sanitizer's memcheck, racecheck, initcheck and synccheck find nothing in the kernels. `draw` follows §8: tile after tile, pixel by pixel through the tile's fork with a KV cache, taking a pixel that an earlier tile drew from the canvas, so that only pixel (0, 0) comes from the main stream; a finished tile is read alone and its row joins the main stream. `check` also draws on a random model in both orders, in FP64 on the CPU and in FP32 on the GPU, and rereads each drawing by teacher forcing: the predictions the sampler made cost what it paid, and every padded pixel is sampled once. Matrix products run in TF32 and everything else in FP32. The vocabulary has 270 rows (148,376 weights, against 148,952 in the prefix stream), and the data split, batch order, reshuffle at each epoch and seed are those of `digit-train`.

| run | model | updates of 256 | images | training | validation | HSF 4 | label gain, validation / HSF 4 | drawn as asked |
|---|---|---|---|---|---|---|---|---|
| `prefix-w64-both` | prefix stream, 361 windows, one pass | 2,429 | 621,804 | 11.2 h | 97.57% | 93.13% | 2.62 / 1.76 | 29 / 100 |
| `two-pass-w64-both` | `model_en.md`, 256 tiles, two passes | 1,650 | 422,390 | 3.9 h | 98.76% | 95.55% | 1.25 / 0.84 | 28 / 100 |

Both use width 64, four heads of 16, four blocks, an FFN of 128, batch 256, a peak rate of 0.003, `--both-orders` and `--modality-norm`. On the RTX 3050 Laptop GPU, `centi-two-pass` trains at 30.3 images per second with its kernels, against 6.5 through LibTorch alone and 15.4 for the prefix stream's kernels, which predict 16,384 pixels per image against 20,736 here and run their forward pass in BF16. Through LibTorch alone, an Nsight Systems profile of one update put about three quarters of the GPU time in elementwise passes over the score tensors of the fork attention. With the kernels, an update takes about 8.4 s of GPU time: 40% in the attention, a quarter in the projection and RMS kernels and a fifth in matrix products. A first run through LibTorch alone was stopped after 20 of its 330 updates; its log is kept as `two-pass-w64-both-unfused`. Evaluation reports accuracy over every validation and HSF 4 image, and the pixel and END_IMAGE losses in both orders over the first 4,096 of each.

The two-pass model recognizes better after a third of the time and two thirds of the images. Errors fall from 2.43% to 1.24% of the validation split and from 6.87% to 4.45% of HSF 4; the digit cross-entropy falls from 0.080 to 0.042 and from 0.232 to 0.145. With 68,861 and 58,646 images, the binomial standard error of each accuracy is at most 0.11 points, so the gap is no accident of the evaluated images. It may still be partly one of the training seed, since each design has one run. The runs also differ in tile geometry, targets, tile order and precision all at once, so they compare the two designs whole and credit no single difference. The run went past one epoch, and only its final checkpoint was evaluated; the digit cross-entropy of a training batch fell from 0.70 at update 190 to 0.04 at update 1,650.

Knowing the label helps the two-pass model draw less: its image loss falls by 1.25 nats on validation when the digit comes first, against 2.62 in the prefix stream. Neither model draws the asked digit well. With `--given-digits` at seed 17, the recognizing order of the same model reads 28 of 100 drawings as the asked digit, against 29 for the prefix stream, a difference far inside the binomial standard error of about 4.5 drawings on each count. Ones, twos and sevens come out as asked (7, 6 and 7 of 10); zeros, fours and fives never do. The strokes are more often connected, with fewer stray specks than in the prefix stream's sheet, but most drawings are no digit at all. Rereading each drawing by teacher forcing reproduces the cost the sampler paid within 0.053 nats per image, against 0.343 for the prefix stream, whose forward pass runs in BF16. Pixel losses are not comparable between the two: the two-pass model makes 20,736 predictions per image: 16,641 for the padded 129 × 129 image, 257 of them for its repeated last row and column, and 4,095 more for overlap pixels already drawn, while the prefix stream makes 16,384.

Evaluation took 146 s on validation and 134 s on HSF 4; drawing 100 digits took 32 s, against 47 s for the prefix stream. The first two attempts at the 100-digit sheet stopped on two faults in `centi-two-pass` that training never reached. Rereading 100 drawings encodes 25,600 tiles at once, which put 102,400 sequences of heads on the kernel grid's z dimension, whose limit is 65,535; batch × heads now runs on x, and `check` covers 66,000 sequences. The forks of 100 drawings also overflowed the 4 GB GPU, so `draw` now rereads 16 drawings at a time; the drawings themselves, and so their random draws, are unchanged.

```bash
build/centi-two-pass check
run=runs/two-pass-w64-both
mkdir -p $run && cp build/centi-two-pass $run/
$run/centi-two-pass train --data data/nist-sd19 --run $run --width 64 --heads 4 --depth 4 --ffn 128 \
  --batch 256 --lr 0.003 --updates 1650 --both-orders --modality-norm --micro 4 --log-every 10 \
  --save-every 50 --eval-batch 16 --eval-images 4096 >> $run/train.log
build/centi-two-pass draw --run $run --given-digits --limit 100 --eval-batch 100 --output $run/given-seed17.png
build/centi-two-pass draw --run $run --limit 16 --eval-batch 16 --output $run/samples-seed17.png
```

## Historical isolated encoder — recognizing a native 128 × 128 handwritten digit

Can Capri-Centi read a single handwritten digit and answer with one character? Each NIST Special Database 19 example supplies a grayscale PNG and a digit label from its class directory. The experiment keeps all 16,384 pixels. At the default tile size, 256 tiles of 8 × 8 pixels each become one regional embedding per tile. The regional sequence is `<SRC> tiles </SRC> <TEXT> <NEXT>`. The host fixes a one-character answer. The raw final row scores the ten RMS-normalized digit rows of the shared table, following Capri-Norm mask 675 (bit 64 off). The loss is cross-entropy over those ten scores. [Native isolated classifier](model.cpp)

Run this from the experiment directory to download and extract the data. The Bash script uses curl, sha256sum, flock and unzip. A second invocation can resume an interrupted transfer or reuse the completed dataset. An optional argument overrides the destination.

```sh
./fetch-sd19.sh
```

The official `by_class.zip` download is 1,031,576,378 bytes (984 MiB). The script verifies SHA-256 and extracts only the digit classes from the individual HSF partitions. NIST also ships aggregate directories that duplicate those samples. On the local filesystem the 402,953 extracted PNGs occupy 1.6 GiB, or 2.6 GiB including the ZIP. The loader indexes paths and decodes only the requested batch. [NIST distribution and documentation](https://www.nist.gov/srd/nist-special-database-19)

| Split | Writer partitions | Images |
| --- | --- | ---: |
| Train | HSF 0, 1, 2, 3, 6, 7 | 344,307 |
| Test | HSF 4 | 58,646 |

Build the digit classifier with CMake, CUDA LibTorch and the system libpng package. We used `-DCMAKE_CUDA_ARCHITECTURES=120` for the Blackwell GPU in these runs. Set `TORCH_ROOT` to the native LibTorch prefix.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_MASKEDIT_PREPARE=OFF \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DTORCH_ROOT="$TORCH_ROOT"
cmake --build build --target centi-recognize -j4
build/centi-recognize check
```

The prefix training, resume, evaluation and prediction commands appear under [One typed stream](#one-typed-stream).

Omit `--limit` to evaluate all 58,646 test images. Training uses the Centi AdamW schedule described below. The pilot peak learning rate is 0.001 and can be set with `--lr` on the first run.

The historical 16-wide check used an additional RMSNorm on the final hidden row. It completed 20 updates on 80 training examples and resumed from its first checkpoint. It recognized 15 of the 100 held-out images, with mean cross-entropy 3.11989 nats. The current FP32 check verifies the raw-state readout with a known hidden row and compares every parameter gradient from chunked tile replay with direct autograd.

### Width 128, eight layers, one pass

This compact profile keeps two 64-channel heads and a 512-wide FFN. Each local encoder and each regional readout visits all eight layers once. Epoch-mode training splits the six training partitions 80/20 by writer. The official HSF 4 test set is reserved for a separate final evaluation. The historical schedule used batches of eight over 10,000 epochs.

| Epoch-mode split | Images | Use |
| --- | ---: | --- |
| Train | 275,446 | Gradients and AdamW updates |
| Validation | 68,861 | Accuracy and cross-entropy after each complete epoch |
| Test (HSF 4) | 58,646 | Explicit `digit-eval` only |

The loader reads writer IDs from the archive's `.mit` manifests. It selects whole writers totaling the nearest integer to 20% of the training pool, using a fixed seed (17) to order writers. Changing the model seed changes the training order while preserving membership. Running the download script on an existing installation extracts the small manifests from the cached ZIP.

Each epoch visits the 275,446 training images once. It contains 34,430 batches of eight and one final batch of six. The 344,310,000-update schedule warms up for the first 100 epochs and cools down over the final 1,000. The peak LR is 0.001. With the first trainer on a Blackwell GPU, five consecutive training update intervals after startup averaged 1.49 seconds each, giving an estimated 14.2 hours of training per epoch at constant throughput, plus validation time. The section below measures the current trainer.

Add `--resume` to continue to the same epoch target. Add `--steps N` to run only N more updates within that schedule. In epoch mode the trainer saves and logs the first update, every 100th update, each epoch end and the final update of a bounded invocation. Use `digit-validation` with the saved profile to inspect a prefix checkpoint between epochs.

### Training at the speed of the GPU

How much of the first trainer's time was the model's arithmetic? Very little. At width 32 with four layers and an FFN of 64 (41,712 weights), the first trainer took 6.5 seconds per update of 64 images: about 10 images per second at 54–57 W. It decoded every PNG on demand, encoded tiles 128 at a time and launched thousands of small kernels per update. The same model and batch now train at about 1,550 images per second (81 W; this batch is bound by kernel launches). Batches of 256 reach 4,800 and batches of 1,024 reach 7,200, at a median of 192 W. An epoch of 275,446 images then takes about 38 seconds.

Five changes, none of which alters the function being trained:

1. **Decoded images stay in memory.** All 344,307 training-pool PNGs are decoded once in parallel at startup (4–7 s, 5.6 GB of RAM). Each batch is copied from there.
2. **Each distinct tile is encoded once.** The local call sees a tile's 64 pixel tokens at the in-tile positions only. Equal tiles therefore have equal summaries. The digits are bilevel and mostly background, so a batch of 256 images holds about 4,100 distinct tiles out of 65,536. A batch of 1,024 holds about 12,900 out of 262,144. The summaries are gathered back to every tile, and the backward pass sums the adjoints of each distinct tile. A 64-bit hash groups the tiles and a full comparison confirms each group. `--all-tiles` disables this.
3. **Raw CUDA for the block.** The attention sublayer is one kernel pair (`attention.cu`). It runs from the QKV projection through the shared QK RMS scale, the rotation, the row-normalized and gain-scaled scores, the softmax and the value sum, for head widths 8, 16, 32 and 64. Its backward pass recomputes the scores with a row pass (dq) and a column pass (dk, dv) and needs no atomics. Heads 32 and 64 wide give each row a warp, which splits the keys among its lanes and reduces with shuffles, for up to 288 rows. Heads 8 and 16 wide give each row one thread, which keeps its head vectors in registers while it reads the other rows from shared memory. The active lanes of a warp read the same row, so the reads are broadcasts and no shuffle is needed. At 8-wide heads on the 65-row tiles of a batch of 256, this cut the forward call from 3.46 to 0.56 ms and the backward call from 8.89 to 2.38 ms, measured with other trainings sharing the GPU (`build/centi-recognize bench-attention 4100 65 2 8 0 20`). W16/D3 training rose from about 2,000 to 2,900 images per second under the same sharing. `x + γ·rms(a)` and `rms(silu(h))` are row kernels (`rows.cu`). The three QKV matrices are multiplied as one, and the backward GEMMs pass transposes to cuBLAS instead of copying activations. `--unfused` restores the LibTorch reference.
4. **The final block computes one row.** The digit path reads only the SUMMARY row of each tile and the NEXT row of the regional call. In the final block every row still supplies keys and values, but the query, the output projection and the FFN run for the last row alone.
5. **One local call per batch.** `--chunk N` splits the distinct tiles of a batch into encoder calls of N tiles; by default there is one call. Each block is replayed in backward (`--store-blocks` keeps the activations instead).

`centi-recognize check` compares the fused block, including the last-row variant, with the LibTorch reference in value and in the gradients of the input, the weights and the frequency offsets. It also compares the digit loss and every parameter gradient across fused or reference kernels, replayed or stored blocks, one or several chunks, and distinct or all tiles.

| Option | Effect |
| --- | --- |
| `--precision fp32\|tf32\|bf16\|mixed` | GEMM operands, forward / backward: FP32 / FP32, TF32 / TF32, BF16 / BF16, BF16 / TF32 (the default, formerly `mixed`). All accumulate in FP32; attention and normalization stay FP32. `--fp32` is `--precision fp32`. |
| `--chunk N` | Distinct tiles per local encoder call. |
| `--eval-batch N` | Images per evaluation batch (default 256). |
| `--log-every N` | Save and print every N updates in epoch mode (default 100). |
| `--test-each-epoch` | Also evaluate HSF 4 whenever validation runs. |
| `--eval-every N` | Validate after every Nth epoch and after the last (default 1). |

### Toward 99% on HSF 4

What is the smallest model that classifies at least 99% of the 58,646 HSF 4 images correctly? The input stays the native 128 × 128 bitmap: compressing the digit is the model's job, not the host's. The historical search varied width, heads, depth, FFN, historical additive middle-block repetitions, batch, learning rate, number of updates, GEMM precision, chunk and tile size.

The target is demanding. HSF 4 was written by a different population of writers, which NIST describes as statistically harder to recognize ([NISTIR 5959](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=900805)). Cireşan et al. used this split (344,307 training and 58,646 test digits) for committees of convolutional networks trained on distorted copies of the images ([ICDAR 2011](https://www.academia.edu/13477964/Convolutional_Neural_Network_Committees_For_Handwritten_Character_Classification)). No distortion or other augmentation is used here.

Every run of the size search uses seed 17, batches of 256, the Centi AdamW profile and BF16 / TF32 projections. The learning rate and the SUMMARY normalization were chosen on writer-held-out validation at that one seed; the normalization choice did not survive a recheck with more seeds. Validation overstates HSF 4 accuracy, so later runs also log HSF 4 every fifth epoch, and those numbers were seen when the next widths and budgets were chosen. At 99%, one HSF 4 accuracy has a binomial standard error of 0.04 points. The records under `queues/` preserve each historical profile as a comment. The isolated-encoder queues are archived at revision `643a7c301`. The two operand-supervision runs are at `b92fb6b7c`. The command `./summarize-digits.sh` tabulates `runs/size`.

```bash
./summarize-digits.sh runs/size
```

The first comparison trained a width-32 model with four layers and an FFN of 64 (41,712 weights) for three epochs at seed 17. At each peak learning rate, one run applied RMSNorm to each tile’s SUMMARY row and the other passed the raw row onward.

| Peak LR | Validation, `rms` | Validation, `raw` | HSF 4, `rms` | HSF 4, `raw` |
| ---: | ---: | ---: | ---: | ---: |
| 0.001 | 97.94% | 98.13% | | |
| 0.003 | 98.82% | 99.10% | 95.82% | 96.56% |
| 0.01 | 98.79% | 98.96% | | |

At seed 17 alone, the classifier without the RMSNorm validated higher at every learning rate, by 0.18–0.29 points, and every later run of the search used the raw SUMMARY row. A recheck with four more seeds at the rate 0.003 does not support that choice (`queues/norm/norm.queue`):

| Seed | Epochs | Validation, `rms` | Validation, `raw` | HSF 4, `rms` | HSF 4, `raw` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 99.00% | 98.90% | 96.32% | 95.94% |
| 2 | 3 | 99.09% | 99.07% | 96.62% | 96.30% |
| 3 | 3 | 98.94% | 98.74% | 96.45% | 95.72% |
| 4 | 3 | 98.46% | 98.71% | 95.06% | 95.72% |
| 17 | 3 | 98.82% | 99.10% | 95.82% | 96.56% |
| Mean of the five | 3 | 98.86% | 98.90% | 96.05% | 96.05% |
| 17 | 15 | 99.54% | 99.46% | 97.95% | 97.80% |

Over the five seeds, dropping the norm changed validation accuracy by +0.04 points (standard error 0.10) and HSF 4 accuracy by −0.01 points (standard error 0.30), and the sign flips from seed to seed. The seed alone moves HSF 4 by 1.56 points after three epochs (95.06% to 96.62%). Rounding alone moves it: the same seed and options without the norm gave 97.93% for 15 epochs in the size search and 97.80% in the recheck, and in between only the summation order of the attention kernels changed. No difference between the two is measured, so the default stays `rms`, as in the Lean `encodeBlock`. The weights column counts the whole table; the digit task reads only 18 of its 279 rows (pixel values 0 and 255, since the PNGs are 1-bit, SUMMARY, PAST, SRC, /SRC, TEXT, NEXT and the ten digits), so the second count drops the other 261 rows.

| Width / heads / depth / FFN | Weights (read) | Epochs | Peak LR | Validation | HSF 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 / 1 / 3 / 16 | 3,775 (1,687) | 100 | 0.01 | 97.35% | 92.22% |
| 16 / 2 / 3 / 32 | 10,618 (6,442) | 100 | 0.01 | 99.45% | 97.77% |
| 32 / 2 / 4 / 64 | 41,712 (33,360) | 3 | 0.003 | 99.10% | 96.56% |
| 32 / 2 / 4 / 64 | 41,712 (33,360) | 15 | 0.003 | 99.47% | 97.93% |
| 32 / 2 / 4 / 64 | 41,712 (33,360) | 30 | 0.003 | 99.59% | 98.15% |
| 64 / 4 / 4 / 128 | 148,952 (132,248) | 10 | 0.003 | 99.56% | 98.14% |
| 64 / 4 / 4 / 128 | 148,952 (132,248) | 30 | 0.003 | 99.67% | **98.49%** |

No run reached 99%. The best, width 64 with four 16-wide heads, four layers and an FFN of 128, reached 98.49% after 30 epochs. The search was stopped while five more runs were still at their peak rate: width 32 for 100 epochs (epoch 90, 95.82% at the last HSF 4 evaluation), width 96 for 30 epochs (epoch 21, 97.04%), width 32 with four passes (epoch 18, 94.68%), width 32 with eight layers (epoch 23, 95.94%) and width 32 on 16 × 16 tiles (epoch 14, 94.38%). Their numbers precede the cooldown and are not comparable with the table.

What the finished runs show:

1. **Validation is not the target.** The HSF 4 error is 2.9 (width 8) to 4.6 (width 64, 30 epochs) times the validation error. The digits are not placed differently. In samples of 500 per partition, the trimmed bounding boxes of HSF 4, 6 and 7 are centered at (64.7, 64.7) to within 0.1 pixel, and HSF 0 at (61.8, 62.7). HSF 4 digits are 29.0 pixels wide on average against 31.8–34.0 elsewhere, at similar heights. The difference is in the writing.
2. **Most of a run's HSF 4 accuracy arrives in the cooldown.** At the constant peak rate, HSF 4 moves by about a point from one evaluation to the next. From the last evaluation before the cooldown (the final tenth of the schedule) to the end, HSF 4 rose by 1.4 to 3.8 points.
3. **Epochs help, with diminishing returns.** At width 32, going from 3 to 15 epochs gained 1.37 points on HSF 4, and from 15 to 30 another 0.22. At width 64, going from 10 to 30 epochs gained 0.35. Width 16 with three layers reached 97.77% after 100 epochs, close to width 32 after 15 (97.93%) with a quarter of the weights.
4. **Width helps about as much as tripling the epochs.** After 30 epochs, width 64 beat width 32 by 0.34 points (98.49% against 98.15%).
5. **Small widths learn slowly and want a higher rate.** After three epochs, width 16 and three layers reached 97.67% validation at 0.01 against 95.61% at 0.003. At 0.01, width 8 with four layers fell back to chance (loss 2.30 near update 1,000) before recovering to 60.48%.
6. **Power stays well under the cap.** Over five hours with three to seven trainings sharing the GPU, the board drew a median of 215 W while busy, 219 W at the 99th percentile and at most 224 W. Its limit is 300 W. The kernels are bound by latency, not by power.

## Historical RGB decoder — drawing the sum of two handwritten digits modulo a supplied number

Keep the same three pictures on the table: a handwritten 7, a drawn plus sign and a handwritten 8. What should change in the output when the instruction changes from `mod 10` to `mod 7`? The first target is a picture of 5. The second is a picture of 1. This task starts the shared Capri-Centi RGB model from random weights and trains it to draw the answer.

Each input consists of two SD19 scans and a separately generated 128 × 128 plus sign between them. The generator samples the length, thickness and slope of each of its two strokes independently. It fits the ink of each panel into a square, keeps its aspect ratio and joins the three squares from left to right. Each group of 100 triplets covers all 100 ordered digit pairs once. Every modulus gets the **same pixels** for a given triplet. The train and test pools use the HSF partitions listed above, with an independent sampling seed for each split.

The network reads the triptych as one RGB source and the modulus as text. Each source tile becomes one regional summary. At each output tile position the regional stack takes the instruction, the source summaries and the preceding output summaries and produces a drawing vector. The local decoder predicts the RGB bytes of that tile. Training supplies the true earlier bytes and tiles. During generation the next prediction sees the model's own drawing. Only the dataset builder reads the class labels, calculates the remainder and renders its one- or two-digit bitmap as supervision. An operator is always present, so this task alone cannot establish that the model recognizes addition among different operations.

To train the prefix model on this task, fetch SD19 and build `centi-recognize` as above. The Rust tool writes both native CEN1 splits, their provenance manifests and a held-out example with a target PNG for each modulus. The pilot used 12 × 12 pixels per panel and a 36 × 12 RGB reply. The panel side and comma-separated list of positive moduli are configurable.

```bash
cargo build --locked --release --manifest-path digit_sum/Cargo.toml
prep=digit_sum/target/release/centi-sum-data
run=runs/prefix-sd19-modsum
mkdir -p "$run"
# Arguments after the destination: train triplets, test triplets, panel side, seed, moduli.
"$prep" prepare data/nist-sd19 "$run/data" 600 100 12 17 2,7,10,97
model=(--data "$run/data" --checkpoint "$run/model.pt" --seed 17 --width 32 --heads 2
       --depth 3 --ffn 64 --tile 4 --budget 600 --batch 4)
build/centi-recognize train "${model[@]}" --steps 600 --lr 0.001
build/centi-recognize eval "${model[@]}"
build/centi-recognize eval-generated "${model[@]}" --limit 32
```

| Historical isolated encoder after 600 updates | Held-out examples | Result |
| --- | ---: | --- |
| Predict each byte given the true preceding bytes and tiles | 400 | Mean cross-entropy 0.033303 nats per RGB channel |
| Draw complete images from the source and instruction | First 32 of the same shuffled split | 0 exact images. Predicted ink covered 256 pixels across the batch, against 1,020 in the targets. Ink intersection over union was 0.1815. |

The ink score counts pixels with grayscale intensity below 128 and pools the intersection and union over all sampled images. On the article's 7 + 8 pair, both `mod 10` and `mod 7` produced the same eight black pixels. The low byte loss with true prefixes did not translate into correct drawings in this pilot.

To try the handwriting in the article, generate a fresh sign and compose the three PNGs. The same source can be passed to the trained checkpoint twice. Only the instruction changes.

```bash
scans=data/nist-sd19/by_class
"$prep" plus "$run/plus-17.png" 17
"$prep" compose "$scans/37/hsf_4/hsf_4_00000.png" "$run/plus-17.png" \
                "$scans/38/hsf_4/hsf_4_00000.png" "$run/seven-plus-eight.png" 12
for m in 10 7; do
  build/centi-recognize generate "${model[@]}" --source "$run/seven-plus-eight.png" \
    --instruction "mod $m" --output "$run/predicted-mod-$m.png"
done
```

## Image batches for Capri-Micro's division table modulo 97

What should the answer picture show for `7 / 2`? Doubling 52 gives 104, which leaves 7 modulo 97. The image generator therefore pairs the expression with the single text token `52` and a drawing of 52. In general the label is the unique number `q` from 0 through 96 for which `b × q mod 97 = a`. The numerator can be any of the 97 residues and the denominator any of the 96 nonzero residues.

The generator first selects equations, then selects handwriting or renders a synthetic numeral independently for each of the three numeric roles. A number with more scans has the same chance of entering a batch as any other occurrence in the shuffled equation list. Each handwritten decimal digit comes from a random scan of its class. A handwritten 52 joins a 5 and a 2 from the same partition pool. Synthetic numerals vary in slant and raster scale. The slash is a separate generated panel.

| Property | Training | Held-out evaluation |
| --- | --- | --- |
| Logical membership | First 4,656 equations of Capri-Micro's seeded split | Remaining 4,656 equations |
| Handwriting pool for operands and answers | HSF 0, 1, 2, 3, 6, 7 | HSF 4 |
| Seed-11 epoch checked at batch size 512 | 9 batches of 512, then 48 | 9 batches of 512, then 48 |
| Handwritten numerals in each role over that epoch | 2,328 each for `a`, `b`, and `q` | 2,328 each for `a`, `b`, and `q` |

Each pair appears once per epoch. Both seed-11 splits contain all 97 answers. Changing the batch size cuts the same permutation at different positions. Each role gets equal counts of printed and handwritten numerals in an even batch. For odd batches the extra example alternates between the two styles. At the next epoch the equations reshuffle and their pictures are drawn again.

From this experiment directory, export two batches of 64 examples per split to a new directory:

```bash
cargo run --release --locked --manifest-path digit_sum/Cargo.toml -- \
  division97 data/nist-sd19 runs/division97-preview \
  --batch-size 64 --batches 2 --split-seed 11 --render-seed 17
```

`--batch-size` defaults to 512. With that size, `--batches 10` exports a full epoch per split and `--start-batch 10` starts at the next epoch. `--render-seed` changes the pen strokes and scan choices. `--split-seed` controls logical membership and epoch order. The live Rust API takes the size on every call, so it can change even mid-epoch:

```rust
use centi_sum_data::division97::{Batches, Split};
use std::path::Path;

let mut train = Batches::open(Path::new("data/nist-sd19"), Split::Train, 32, 11, 17)?;
let first = train.next_batch(64)?;
let next = train.next_batch(128)?;
```

The export records split membership in `membership.tsv`. Each per-split manifest lists the equation, caption, source scan paths and slash seed. Its example directory contains the input panels, the assembled `source.png`, and both targets, `answer.txt` and `answer.png`. The CEN1 files carry the source and target RGB images with a zero-length instruction. The per-example text file stores the decimal spelling of the single numeric token. The generator check covered all 9,312 equations.

### Historical typed reply — drawing the quotient and emitting one number

For a picture of `7 / 2`, what should mark the end of the drawing of 52? The model learns that decision. The training reply has the following form. Each `b` is one RGB byte in tile order, and the final `52` is one token.

```text
IMAGE_BEGIN CONTENT(b₁) … CONTENT(bₙ) IMAGE_END TEXT_BEGIN CONTENT(52) TEXT_END
```

At every physical position the same classifier scores five controls. A sampled `CONTENT` emits a byte from the 256-way image distribution inside an image and one residue from the 97-way text distribution inside text. A delimiter needs only its control score. Three trainable tables store image embeddings (including raster and source markers), numeric text embeddings, and the five control embeddings.

For `CONTENT(52)` in a text block, the raw hidden vector `h` scores `CONTENT` against the other controls and scores 52 against the other numbers. The logit for 52 is `h · RMSNorm(E_text[52])`. Mask 675 normalizes each candidate row across its embedding coordinates. The next position receives that same normalized row for 52. An RGB byte uses its own row in the image table, and each delimiter uses its row in the control table. [Lean value rows](../../src/Transformer/CapriCenti/Division97/Protocol.lean) · [Lean classifier](../../src/Transformer/CapriCenti/Blocks.lean)

During training the model receives the true preceding tokens. For an image with N physical RGB bytes, the loss sums N + 5 control cross-entropies, N byte cross-entropies and one numeric cross-entropy. Padded slots have zero weight. The current optimizer and logs average these per-example sums over the actual batch size. The archived runs reported batch sums. For a standard 96 × 32 RGB drawing, N = 9,216. At uniform logits the expected loss per example is (N + 5) ln(5) + N ln(256) + ln(97). [Lean objective](../../src/Transformer/CapriCenti/Division97/Training.lean)

Generation samples the first control from the source context, then uses the tile decoder at the raster positions and the regional stack at the four trailing positions. Every position can select any control. The open segment follows the sampled delimiters across tile boundaries, and TEXT_END stops the stream. The limit is N + 5 decisions. A CONTENT between segments records a format error. If IMAGE_END arrives early, prediction reports the emitted byte count. A PNG requires a closed drawing with exactly N bytes. Evaluation scores the numeric answer and the exact drawing separately. A joint match also requires the correct segment order and a closed answer. [Control and vocabulary](../../src/Transformer/CapriCenti/Division97/Protocol.lean) · [Generation](../../src/Transformer/CapriCenti/Division97/Generation.lean)

Does the order of the two segments matter? In the reply above, the answer token comes after the drawing, and training gives it the true drawing. Reading a numeral off a drawing is much easier than dividing, so the answer's cross-entropy can fall without any division. Only the first strokes of the drawing depend on the quotient. They are worth at most ln 97 ≈ 4.6 nats of a drawing loss that is mostly handwriting style. `--text-first` swaps the segments:

```text
TEXT_BEGIN CONTENT(52) TEXT_END IMAGE_BEGIN CONTENT(b₁) … CONTENT(bₙ) IMAGE_END
```

Now the 97-way cross-entropy can fall only through division, and the drawing copies a number the reply has already named. The loss keeps the same N + 5 controls, N bytes and one number. The four tokens before the raster take regional positions, and IMAGE_END closes the reply. The checkpoint records the order, so `resume`, `eval` and `predict` need the flag as well. The typed stream in Lean specifies both segment orders. The historical protocol uses image first.

Each new reply has one numeric target, the quotient. `joint_exact` counts a reply only when its text contains exactly that one number, its RGB drawing matches byte for byte and both segments close in the requested order.

**Historical operand runs.** Searches six and seven used `--operands` and trained on `TEXT_BEGIN CONTENT(a) CONTENT(b) CONTENT(q) TEXT_END`. Their logs recorded `operand_loss` and `operands_read` separately. Their historical `joint_exact` required the three-number shape and correct quotient, drawing and segment structure, but allowed incorrect values of a and b. Use revision `b92fb6b7c` with the original flags to train, evaluate or predict with those checkpoints.

`--image-weight W` scales the drawing's share of the gradient: the RGB bytes and the controls at raster positions. The logs still report the unscaled losses. At W = 0 the drawing is neither computed nor sampled. The tile decoder is skipped, `image_loss` reads 0, and a sampled reply ends after its text and IMAGE_BEGIN. Weight 0 needs `--text-first`, because an image-first quotient follows the drawing. The checkpoint does not record the weight, so a run can resume with the drawing added back.

From the experiment directory, enable arithmetic in the CUDA LibTorch build and start from random weights:

```bash
cmake -S . -B build -DBUILD_CENTI_ARITHMETIC=ON
cmake --build build --target centi-recognize -j4
BATCH=4 EPOCHS=1 ./train-arithmetic.sh full
```

One epoch visits 4,656 training equations in 1,164 updates at batch four. The default profile uses width 32, two heads, depth three, one pass, 32-pixel panels and the prefix tile encoder. `./train-arithmetic.sh plan` prints the budget. `resume` continues from `runs/division97-typed-search/prefix/model.pt` using the original profile, including `BATCH` and `EPOCHS`. Set `RUN_DIR` to keep a separate run. The trainer checks the embedding convention when it loads a checkpoint. The earlier typed checkpoints with a shared CONTENT offset can be opened at commit `80ee1501d`.

The full command evaluates 32 held-out equations at the end. `./train-arithmetic.sh eval` covers all 4,656 unless `EVAL_LIMIT` is set. It measures correct numeric answers, exact RGB matches and exact joint replies. Each target drawing is one sampled rendering, so exact RGB is a stricter measure than numeral identity. Training options `--limit N --eval-every E` sample N held-out and N training equations every E epochs; the `heldout` and `trainsample` lines report them. Held-out accuracy stays at chance until the model computes quotients, and training accuracy tells memorization of the table apart from no learning. `./train-arithmetic.sh eval --train-split` scores training equations the same way. `./division-site.sh serve` serves a live monitor at http://127.0.0.1:8097/: the GPU's power against its limit, utilization, memory per run and two hours of power history, and for every run under `runs/division97-typed-search` its progress, sampled monitors and the answer loss of each logged training batch. It rereads `nvidia-smi` and the logs every 10 seconds (`REFRESH`). `./train-arithmetic.sh predict SOURCE.png NEW_ANSWER.png` uses the checkpoint and the source image, prints the sampled text and byte count, and writes a PNG for a complete drawing. Set `SAMPLE_SEED=19` to change the sampling stream for prediction or evaluation. Its default is 17. The sampling seed is independent of the checkpoint and the dataset split.

The native `check` replays the supervised stream against generation logits in both orders, including padded edge tiles and the numeric token 50. It checks that changing the CONTENT row changes the control logits while preserving every RGB and numeric logit on the supervised reply. It also exercises early image closure, gradients of all three tables, and the summed uniform loss on a batch of two. In the original shared-offset run at `80ee1501d` on the RTX 5070 Ti, `BATCH=2 PANEL_SIDE=12 ./train-arithmetic.sh smoke --micro 3 --eval-batch 2` trained for one update, resumed for a second, and evaluated two held-out equations. The drawings contained 13 and 85 of the required 1,296 bytes. Neither example produced the correct number.

### What does the model learn first?

The goal is 99% of the 4,656 held-out equations answered correctly, with the reply sampled at temperature 1. Before tuning toward that number, ask what the model must learn on the way, and how each piece would show up in a log.

Take `89 / 55`. No label ever tells the model that the first panel shows 89 and the third 55; it has to learn to read them from the only thing it is told, the quotient. It has to know that 55 × 51 = 2,805 = 28 × 97 + 89, so the answer is 51. Then it draws 51, and last it writes the token 51. Three measurements tell these steps apart:

- The **teacher-forced answer loss** on held-out equations. Before it writes the token, the model is shown the true drawing of 51. A model that can read that drawing scores well here even if it cannot divide.
- The **sampled held-out accuracy**. Now the model draws its own answer first. Only a model that divides scores here.
- The **sampled training accuracy** (`trainsample`, or `eval --train-split`). Grokking runs memorize the training half of the table before they generalize: in [`grok_division`](../grok_division/README.md) training accuracy passed 99% 1,000 to 3,600 updates before held-out accuracy did. Memorization would show up here first.

The historical training logs below reported sums over the last batch. The last batch of each epoch holds 48 equations instead of 128 (4,656 = 36 × 128 + 48), so the lines at epoch boundaries look almost three times better than their neighbours.

Every run below uses width 32, two heads, depth 3, one pass, batch 128, TF32 and the WSD schedule, and differs in its peak rate, weight decay and planned epochs. The 4,656-equation counts are the full evaluation after the last epoch. The rate-1e-2, decay-0.1 run stopped at epoch 40 when three runs together overflowed the GPU, and resumed from its checkpoint with micro-batches of 64; the summed update is the same. Chance is ln 97 ≈ 4.57 nats for the answer loss and about 5 of 512 for the accuracies.

| Run | Rate | Decay | Epochs | Held-out answer loss, teacher-forced (nats per equation) | Held-out correct, sampled | Training correct, sampled |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `w32-lr1e-3-wd1` | 1e-3 | 1 | 100, stopped | 4.69 at epoch 20, 4.66 at 80 | 3–5 of 512 | — |
| `w32-lr3e-3-wd1` | 3e-3 | 1 | 89, stopped | 4.71 at 20, 4.63 at 80 | 4–6 of 512 | — |
| `w32-lr3e-3-wd0.1` | 3e-3 | 0.1 | 180, stopped | 4.67 at 20, 3.71 at 80, 3.02 at 160 | 2–8 of 512 | 8 of 512 at epoch 154 |
| `w32-lr3e-3-wd0.01` | 3e-3 | 0.01 | 300 | 4.67 at 20, 3.42 at 80, 2.67 at 160, 2.13 at 300 | 1–10 of 512; 58 of 4,656 (1.2%) at the end | — |
| `w32-lr1e-2-wd0.1` | 1e-2 | 0.1 | 300 | 4.71 at 20, 3.12 at 80, 2.55 at 160, 1.60 at 300 | 0–6 of 512; 47 of 4,656 (1.0%) at the end | 3–10 of 512 |
| `w32-lr1e-2-wd0.01-e1000` | 1e-2 | 0.01 | 250 of 1,000, stopped | 3.26 at 50, 2.57 at 100, 1.92 at 200, 1.98 at 250 | 1–5 of 512 | 3–7 of 512 |

Before reading on, look at the last two columns against the answer loss. What has the model learned?

It has learned to read. With weight decay 1 nothing moved within 80 to 100 epochs, and those runs were stopped to free the GPU. With smaller decay, the teacher-forced answer loss fell steadily, and it fell on held-out equations almost as fast as on training ones. At epoch 60 the rate-1e-2, decay-0.1 run lost 3.10 nats per held-out equation and 3.01 per training equation; at epoch 300, 1.60 and 1.35. A memorized table cannot do that, because a held-out equation is not in it. What carries over from one equation to another is reading the drawing of a number. Yet no run answered more equations than chance when it had to draw its own answer, training equations included. Nothing connects the source picture to the quotient yet.

Why so slowly? Look at the order of the reply. The model draws the answer before it names it, and in training it draws over the true answer, one byte at a time. The name can be read off the finished drawing. And once the first strokes of a digit are down, which digit is being drawn can be read off them as well. Only those first strokes call for the quotient. So the signal that would teach division is at most the information that the quotient adds to the drawing, ln 97 ≈ 4.6 nats per equation. It sits beside a drawing loss of about 700 nats, most of it the unpredictable handwriting of the answer. The answer's style is chosen independently of the source, so no amount of dividing can reduce that part. Our explanation, which these runs do not measure directly: under AdamW the small, consistent signal shares each weight's step size with the large, noisy rest. It fits the table: a higher rate and a lower decay sped up the reading, the part with a strong signal, and neither started the division.

Sampling exposes a second obstacle. Asked four times for `89 / 55` (sample seeds 17, 19, 23 and 29), the decay-0.01 run at epoch 135 put a two-digit shape in the middle panel each time, mixing printed and handwritten strokes, and named it 25, 91, 60 and 29. The answer is 51. The answer token was trained to read clean drawings of the true answer; at evaluation it reads the model's own sampled one. Even a model that divided correctly would have to draw its quotient legibly at temperature 1 before its answers could reach 99%.

Both obstacles come from the order of the reply, so the fourth search (`queues/division97/fourth.queue`) changes the order. With `--text-first` the answer token comes before the drawing. It cannot be read off a drawing in training, and at evaluation it does not depend on the model's own sampled one. The same search asks whether size alone gets past the first obstacle in the original order: width 128, eight heads, depth 16 and FFN 512, whose blocks hold about 3.1M weights against 25K, in both orders.

The small text-first run answered this almost at once, and not the way we hoped. From epoch 20 to epoch 200 of `w32-text-lr3e-3-wd0.01` its logged training batches averaged 4.63 nats of answer loss per equation, just above ln 97 ≈ 4.57, and it named 6 or 7 of 512 held-out quotients right at every monitor: chance. Naming the answer first removed the shortcut, and nothing replaced it.

Before reading on, ask what a model that reads only one operand could gain. Take q = a · b⁻¹ mod 97 and fix b. As a runs over the 97 residues, so does q, so b alone says nothing about q. Fix a ≠ 0 instead: as b runs over the 96 nonzero residues, q runs over the 96 nonzero quotients. Only a = 0 pins the answer, to 0. Over the whole table that is ln 97 − (96/97) ln 96 ≈ 0.057 nats, and the run did not find even that. Reading one operand pays almost nothing; only reading both and combining them pays, and no small step leads there. In the image-first order the true drawing paid for reading the answer; in the text-first order nothing pays for reading the source.

The historical `--operands` ablation made reading pay on its own. Each operand gets a label, so its cross-entropy can fall to zero by reading alone, just as the image-first answer token fell by reading the drawing. Once a and b are tokens, the quotient is a lookup on two tokens: the setting in which [`grok_division`](../grok_division/README.md) memorized its table and then generalized. The hope is that the picture run inherits that path; `queues/division97/sixth.queue` tests it at width 32 and depth 3 in the text-first order.

Naming the operands removes one imbalance and leaves another. Look at what the training loss is made of. In its latest batches the operands run lost 1,097 nats per equation on the drawing and 16 on its three numbers, and the image-first run 525 against 2. About 99% of the objective is drawing, most of it handwriting style that no amount of dividing can predict, and the tile encoder, the regional stack and the tile decoder share one set of blocks. The two halves of the job also fare very differently. The same design at width 32 recognized single HSF 4 digits at 98.15% ([above](#toward-99-on-hsf-4)): compressing a picture into a number works. Its sampled drawings of `89 / 55` were not digits at all: decompressing a number into a picture does not. In the text-first order the quotient is named before anything is drawn, so accuracy does not depend on the drawing. `queues/division97/seventh.queue` therefore repeats the operands run at `--image-weight 0`, training only reading and division; the operands run at weight 1 is its control.

### Where does a division update spend its time?

Count the work before timing it. A micro-batch of 128 equations holds 128 source pictures and 128 answer drawings, each 96 × 32 RGB pixels. In 4 × 4 tiles a drawing is 192 tiles of 48 bytes. The tile decoder therefore runs 24,576 sequences of 48 rows through three blocks. Every one of its 1.18 million rows ends in a 256-way byte softmax and a 5-way control softmax. The regional stack, by comparison, sees 128 sequences of 392 rows.

A 48-row sequence at width 32 occupies about 6 KB. That fits in shared memory many times over. A block composed from LibTorch operations still writes every intermediate (QKV, scores, FFN activations) to global memory and reads it back in the next kernel. The historical phase benchmark averaged five forward and backward calls on a micro-batch of 128 with TF32 projections. It timed the encoders, regional stack, tile decoder with losses, and full update. On the RTX 5070 Ti these took 15, 13, 41 and 69 ms at commit `1b37d9f99`. Each row of the table below is one commit, and the times are the full step.

| Change | Full step (ms) |
| --- | ---: |
| Blocks composed from LibTorch operations | 125 |
| One CTA runs a whole block on one short sequence (`block.cu`) | 102 |
| Byte and control cross-entropies fused per decoder row (`loss.cu`) | 93 |
| Each backward thread keeps one weight-gradient tile in registers | 88 |
| Block projections and weight gradients on TF32 tensor cores | 81 |
| Rotary cos and sin read from a per-call table | 78 |
| Attention scores and value sums on TF32 tensor cores | 73 |
| Cross-entropy products on TF32 tensor cores | 71 |
| Embedding gradients summed per CTA instead of with global atomics (`gather.cu`) | 69 |

The first change carries the idea; the rest follow from it. One CTA loads a sequence into shared memory. There it runs the QKV projection, the shared RMS scale of queries and keys, the rotation, causal attention, the output projection and the FFN with their RMS normalizations. It writes back only the block's output. The backward CTA recomputes the block from its input instead of storing the activations. It accumulates the weight, rotary-angle and gain gradients over all of its sequences and writes them as one partial. The host sums the partials, so no float atomics are involved and the result does not depend on scheduling. The loss kernel follows the same pattern. Each decoder row computes its 261 logits and its softmax, then writes the gradient of its row. Each CTA sums the table gradient over its rows into one partial. The logits never reach global memory.

TF32 enters only under `--precision tf32`. TF32 keeps ten bits of mantissa, so a product with these operands carries a relative error of about 10⁻³. `centi-recognize check` compares each fused kernel with the FP32 LibTorch reference. With TF32 the tolerances are 10⁻³ relative error for values and 10⁻² for gradients. In FP32 they are at most 10⁻⁵ and 10⁻⁴. All accumulation stays in FP32, and so do softmax and normalization. Under `--precision fp32` the same kernels use CUDA cores.

The fused path covers what the search needs, and no more. It handles width 32 with an FFN of 64, two or four heads, and at most 52 rows. Tensor-core attention needs 16-wide heads, so it requires two heads. Every other shape, and the 392-row regional stack, runs on the earlier per-operation path: cuBLAS products, the attention kernel of `attention.cu` and the row kernels of `rows.cu`. A shape outside the fused range gives up the block rows of the table on top of paying for its extra arithmetic. A width other than 32 also gives up the loss and gather kernels.

What is left? The block backward takes more than half of the kernel time. An Nsight Compute profile of it finds warps waiting at a barrier in about half of all cycles. Several phases of a block have fewer work units than the CTA has warps, and no second CTA can fill the gaps. The 96 KB of shared memory per CTA would leave room for one CTA per SM even with registers to spare. There are none: the TF32 kernel takes 128 registers per thread for its 512 threads, the whole 64K-register file of an SM (`nvcc -Xptxas -v`). While the three runs of `queues/division97/first.queue` shared the GPU, `nvidia-smi` reported 100% utilization at about 178 W, well under the 300 W limit. Getting closer to the limit means removing barriers, or reorganizing the backward pass, both its activations in shared memory and the weight-gradient tiles that each thread keeps in registers, so that two CTAs fit on an SM.

## Historical MaskEdit inputs

Can Capri-Centi produce a requested local change and preserve the rest of an RGB image? A first run can use 96 training pairs and 96 held-out pairs from the natural-scene split of MaskEdit-10k. The two Parquet files together occupy 959,942,625 bytes. This is a pipeline and overfitting pilot. Generalization across natural scenes can be evaluated on the full scene split.

## Build the C++ and CUDA experiment

The two native programs use C++20, CMake 3.24+, a CUDA-enabled LibTorch distribution, cuBLAS, libpng and the Arrow/Parquet C++ libraries. The measured runs used CUDA 13.5, LibTorch 2.13.0+cu130, Arrow 25 and a Blackwell GPU. Point `TORCH_ROOT` at the directory containing `include/` and `lib/`. For a non-system Arrow installation, set `ARROW_ROOT` to the prefix containing its headers and shared libraries.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DTORCH_ROOT="$TORCH_ROOT" -DBUILD_MASKEDIT_PREPARE=ON -DARROW_ROOT="$ARROW_ROOT"
cmake --build build -j4
build/centi-recognize check
build/centi-prepare data/ReyChiaro/MaskEdit-10k/data/scene data/prepared-16x8 16 8
```

The preparation step reads the three required Parquet columns in batches, decodes both PNGs to RGB8, and samples both on the same nearest-neighbor grid. The positional arguments are output **width, height**. Sorted shards retain their published split and row order. Both prepared splits appear together under a new output directory. Build products, data and checkpoints are ignored by Git.

```sh
data=data/prepared-16x8
ckpt=runs/prefix-maskedit/checkpoint.pt
build/centi-recognize train --data "$data" --checkpoint "$ckpt" --steps 1 --budget 100
build/centi-recognize eval --data "$data" --checkpoint "$ckpt" --limit 1
build/centi-recognize train --data "$data" --checkpoint "$ckpt" --resume --steps 1
build/centi-recognize generate --data "$data" --checkpoint "$ckpt" --output runs/held-out.png
build/centi-recognize generate --data "$data" --checkpoint "$ckpt" \
  --source input.png --instruction 'make the car red' --output runs/my-edit.png
```

New runs use FP32 AdamW with β₁ = 0.9, β₂ = 0.98 and ε = 1e-8. Decoupled weight decay is 0.1 for the tied table, projection matrices and head gains. The frequency offsets have zero decay and their joint gradient norm is clipped to 1. Set the peak learning rate with `--lr`. The best peak for MaskEdit remains open. The CLI defaults to the pilot value of 0.001. For a budget B, the one-based schedule warms up linearly for max(1, floor(B/100)) updates and cools down to zero with a cosine over the last floor(B/10). The intervening updates use the peak. With fewer than ten updates the cooldown length is zero.

`--steps` counts additional AdamW updates. `--budget` sets the schedule horizon. Defaults are 100 budgeted updates, one update per invocation, seed 17 and one training example per update. The optimizer reads successive training rows cyclically. A batch larger than one accumulates per-example gradients before updating. Each completed update atomically saves the FP32 weights, both moments, step, alphabet, optimizer profile and peak rate. Resuming restores the optimizer profile from the prefix checkpoint. Repeat any nondefault training settings when loading a checkpoint. `--fp32` selects strict FP32 projections for a control run.

Evaluation without `--limit` visits the whole test split and reports mean summed source and target loss in nats per eligible example, the eligible count and the count of examples with unseen characters. Generation defaults to the first encodable held-out pair. An explicit source PNG is resized to the training geometry, and every character in the instruction must belong to the saved alphabet. The greedy decoder recomputes local prefixes one byte at a time. The two-tile geometry exercises both local and regional feedback on a single GPU.

## What happened on the Blackwell GPU?

The measurements below used a normalized planner output and the original pilot optimizer (β₂ = 0.95, weight decay 0.0001, warmup 2%, cooldown 20%, peak LR 0.001). Both 512-wide runs below used the same initialized weights, seed, first training pair, BF16 forward projections, TF32 backward projections and FP32 reductions. Only the pass count changed between them. The first training loss was measured before the optimizer changed the weights.

| Run | Image and model | Measured channel cross-entropy |
| --- | --- | ---: |
| Original recurrent pilot | 16 × 8 RGB, width 512, 16 layers, FFN 2,048, 32 passes | 1.29978 × 10¹⁵ on the first train pair. After one update, 1.16855 × 10¹⁵ on the first eligible test pair. |
| One-pass control | Same data and initialized weights, one visit per layer | 489.233 on the first train pair |
| Pipeline check | 3 × 1 RGB, width 16, 2 heads, 3 layers, FFN 32, 1 pass, 2 × 2 tiles. Two updates, budget 10 | 16.5909 across 90 eligible test pairs. Six instructions contained unseen characters. |

The full profile resumed from disk and completed a second update with finite weights and AdamW state. The loss entering that update was 1.20897 × 10¹⁵ on the second training pair. In the small profile, separate and uninterrupted runs printed the same losses on both steps (19.6572, 16.8492). The tied table and its moments differed at FP32 rounding scale across the two executions. Both a held-out instruction and a user-supplied PNG and instruction completed greedy decoding.

Uniform predictions cost ln(256) ≈ 5.54518 per channel. The original 32-pass pilot started far above that reference. Each of the 14 middle blocks adds the raw previous-pass row with gain 1/√32. The coefficient of that row along the direct additive path through one pass is 14/√32 ≈ 2.475. Across 31 replays this path contributes a factor of about 1.59 × 10¹². The local RGB head reads the raw final hidden row. The other learned writes also affect the logits, so this factor alone does not predict an exact loss. These checks measure initialization and execution. Image-edit quality after sustained training is still open.

To reproduce the historical one-pass control, use the [original pilot implementation](https://github.com/fxeqxmulfx/transformer/tree/a34819a55/experiments/capri_centi_image_edit) and train its one-pass control into a fresh checkpoint. For the pipeline check, prepare a second directory at width 3 and height 1. Use `--width 16 --heads 2 --depth 3 --ffn 32 --tile 2 --budget 10` for train, eval and generate. The built-in GPU checks compare BF16 and FP32 projections and their gradients to a reference, compare checkpointed block gradients to direct differentiation, and verify padded tile reassembly, causal RGB prediction, generated-tile feedback, Unicode scalar counting and the uniform-loss identity.

## Turn a record into a training pair

Use `source`, `edit_instruction` and `target` from MaskEdit. The instruction names the edit and its location. The alternative `prompt` contains a `[MASK_AREA]` placeholder. Keep the supplied `mask` for measuring change inside the edited region and preservation outside it. Preserve the published train/test split. Group any validation holdout taken from train by `source_id`, since several edits can share an original. MagicBrush supplies the analogous fields `source_img`, `instruction` and `target_img`. [MaskEdit dataset card](https://huggingface.co/datasets/ReyChiaro/MaskEdit-10k/blob/3e0c54f7a6aeca5fb3e12758cb93d0be14310f55/README.md) · [MagicBrush dataset card](https://huggingface.co/datasets/osunlp/MagicBrush/blob/6c254560879df7851233ea0fd2ae2a62764d0ef2/README.md)

Convert both images to RGB8 with matching height and width. Apply any paired crop or resize identically. Each example uses this regional sequence.

```text
<SRC> source tiles </SRC> <TEXT> instruction characters </TEXT> <TARGET> edited tiles </TARGET>
```

The Lean profile uses width 512, eight 64-channel heads, 16 layers, and an FFN of width 2,048. At the default of one turn each layer runs once. With P turns the same 16 layers provide 2 + 14P evaluations per call. An image tile of shape `1 × 8 × 8 × 3` holds up to 192 integer channel values from 0 to 255. Each source tile becomes one regional embedding. The table has 256 RGB rows, 13 marker rows (six grid markers, six segment delimiters, and end-of-answer), and one row per active text character. For the English experiment build the character inventory from the training instructions and save its exact order with the checkpoint. The compact encoder reports an unseen character. The formal Unicode profile accepts every scalar directly. For example, `한글` occupies two token positions, `日本語` three, and the decomposed jamo `한` three.

For each target tile, the first local decoder row is the sum of the raw regional `NEXT` row and the normalized `DRAW_LATENT` embedding. Teacher forcing and greedy generation use this same input. Training averages cross-entropy over the target's real RGB channels. Each channel competes among the 256 RGB rows of the same table that encodes the source. Uniform output therefore costs ln(256) per channel with either alphabet. At generation time, the local decoder emits RGB values, the local encoder reads those emitted values back into the regional context, and the planner predicts the next tile. The host closes the target segment after the requested extent. [Lean format](../../src/Transformer/CapriCenti/ImageEdit/Format.lean) · [Training](../../src/Transformer/CapriCenti/ImageEdit/Training.lean) · [Generation](../../src/Transformer/CapriCenti/ImageEdit/Inference.lean)

## When the model chooses the answer format

The mixed-reply model sees the source and instruction through `</TEXT>`. The next token is supervised. For format, text and boundary decisions, the raw regional query scores the eligible RMS-normalized rows of the shared embedding table. RGB values use the same rule at the local decoder output.

| Position | Candidates in the softmax |
| --- | --- |
| First answer position | `<TEXT>`, `<IMAGE>` |
| Inside text | Each active character and `</TEXT>` |
| Each physical RGB channel | Integers 0 through 255 |
| Between completed segments | `<TEXT>`, `<IMAGE>`, `<END_ANSWER>` |

`<IMAGE>` and `<TARGET>` name the same opening row, and `<TEXT>` reuses the instruction’s `<TEXT>` row. Each corresponding closing marker is also shared. Each image in an answer uses the declared height and width and a local coordinate grid. After the last channel the host closes the image and the model chooses whether to continue. Completed tiles, emitted characters and markers remain in the regional prefix for later segments.

For one text character followed by a one-pixel image, uniform logits give a total loss of **ln 2 + 2 ln(A + 1) + 3 ln 256 + 2 ln 3**, with A active text characters. The two three-way decisions start the image after the text and end the answer after the image. Lean proves this identity for arbitrary image dimensions and differentiates the full teacher-forced loss through the shared checkpoint. The mixed training objective averages total loss per reply. The greedy decoder uses the same legal candidates and returns a complete answer when it reaches end-of-answer within its control-step budget. [Protocol](../../src/Transformer/CapriCenti/ImageEdit/Reply/Protocol.lean) · [Loss](../../src/Transformer/CapriCenti/ImageEdit/Reply/Loss.lean) · [Mixed training](../../src/Transformer/CapriCenti/ImageEdit/Reply/Training.lean) · [Mixed generation](../../src/Transformer/CapriCenti/ImageEdit/Reply/Generation.lean)

MaskEdit supplies image targets for the fixed-format experiment. Learning when to answer with text or switch segments requires examples with those target formats.
