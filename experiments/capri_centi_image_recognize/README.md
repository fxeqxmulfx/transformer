# Capri-Centi image recognition

Can one small model read a handwritten digit at its native 128 × 128 pixels and, with the same weights, draw a digit it is asked for? `centi-two-pass` trains the two-pass model of the capri_centi notes on NIST Special Database 19 in both orders of one token stream: the picture before its digit, to recognize, and the digit before its picture, to draw. The Field Notes article [Capri-Centi: read a digit, then draw one](../rotate90_analytic/blog/src/capri-centi-explained.ts) explains the model step by step, and [`Transformer.CapriCenti.TwoPass`](../../src/Transformer/CapriCenti/TwoPass) states it in Lean.

## Data

Run this from the experiment directory to download and extract the data. The Bash script uses curl, sha256sum, flock and unzip. A second invocation can resume an interrupted transfer or reuse the completed dataset. An optional argument overrides the destination.

```sh
./fetch-sd19.sh
```

The official `by_class.zip` download is 1,031,576,378 bytes (984 MiB). The script verifies SHA-256 and extracts only the digit classes from the individual HSF partitions. NIST also ships aggregate directories that duplicate those samples. On the local filesystem the 402,953 extracted PNGs occupy 1.6 GiB, or 2.6 GiB including the ZIP. The loader indexes paths and decodes only the requested batch. [NIST distribution and documentation](https://www.nist.gov/srd/nist-special-database-19)

The [loader](sd19.hpp) holds out whole writers. It reads writer IDs from the archive's `.mit` manifests, orders the writers of the six training partitions with a Mersenne Twister seeded with 17, and selects whole writers totaling the nearest integer to 20% of the training pool. The training seed only shuffles the training order, so changing it preserves both memberships. Running the download script on an existing installation extracts the small manifests from the cached ZIP.

| Split | Writer partitions | Images | Use |
| --- | --- | ---: | --- |
| Train | HSF 0, 1, 2, 3, 6, 7, writers kept | 275,446 | Gradients and AdamW updates |
| Validation | HSF 0, 1, 2, 3, 6, 7, writers held out | 68,861 | Accuracy and losses |
| Test | HSF 4 | 58,646 | Accuracy and losses, never a gradient |

## Build

`centi-two-pass` needs C++20, CMake 3.24+, the CUDA toolkit, a CUDA-enabled LibTorch distribution and libpng. The recorded run used CUDA 13.5 and LibTorch 2.13.0+cu130 on an RTX 3050 Laptop GPU. Point `TORCH_ROOT` at the directory containing LibTorch's `include/` and `lib/`, and set `CMAKE_CUDA_ARCHITECTURES` to the GPU's compute capability: 86 for that GPU, 120 for Blackwell. Build products, data and runs are ignored by Git.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DTORCH_ROOT="$TORCH_ROOT"
cmake --build build -j4
build/centi-two-pass check
```

## Two passes over 9 × 9 tiles — the model of the capri_centi notes

Does a simpler reading of the image train as well? The pseudocode `model_en.md` of the capri_centi notes (revision `21a0a49`, its §13 lists the differences) keeps the block, LeRoPE, SSMax, the schedule and AdamW of the prefix stream that preceded it (see [History](#history)). It reads the image differently. The 128 × 128 digit is padded to 129 × 129 by repeating its last row and column and cut into 256 tiles of 9 × 9 that overlap by one pixel, in a snake over the tiles and over the pixels of each tile. Pass 1 reads every tile alone, and the RMS-normalized last output becomes the tile's row in the main stream. Pass 2 runs the main stream over IMAGE, the 256 tile rows and the text, and one fork per tile that reads its 81 pixels after the main rows before the tile. Each row of the main stream predicts the next token, the row before a tile predicting its first pixel; each fork pixel predicts the next pixel of its tile. All 20,736 tile pixels per image are targets, an overlap pixel in both tiles. In the prefix stream, a tile's summary comes from the same fork that sees the context, the border pixels already read carry no loss, and its 361 windows have sides of 7 or 8.

`centi-two-pass` implements that document in LibTorch with CUDA kernels ([header](two_pass.hpp), [attention](two_pass_attention.cpp) and [its kernels](two_pass_attention.cu), [projection and RMS](two_pass_rows.cpp) and [their kernels](two_pass_rows.cu), [model](two_pass_model.cpp), [sampler](two_pass_draw.cpp), [command line](two_pass_main.cpp)). The attention kernel gives each query row one thread, which reads its visible keys from shared memory twice, once for the RMS of its scores and once for the softmax, and stores no score. The backward pass recomputes the scores in three kernels: one per query row, which gets dq in a single pass over its keys, one per key of a tile's own rows and one per prefix key. Two more kernels turn the output of W_QKV into normalized, rotated heads, returning the gradient of θ and through it of δ, and normalize rows by their RMS. FP32 tensors on the GPU with heads of 8 or 16 channels take the kernels; everything else, FP64 included, takes a LibTorch path with the same definition. Pass 1 runs once per distinct tile of a batch, and the gradients of the tile rows return to it after pass 2. `check` compares, in FP64, the LibTorch attention with autograd through its definition and the whole batch gradient, with and without modality normalization, against plain autograd without deduplication, on a 20 × 20 image with repeated tiles. It compares the FP32 kernels with the FP64 definition (attention within 5e-6, projection within 4e-6, RMS within 2e-7, relative) and a whole FP32 update through every kernel with the FP64 LibTorch update (within 1.4e-6 of the largest gradient). Under `check`, compute-sanitizer's memcheck, racecheck, initcheck and synccheck find nothing in the kernels. `draw` follows §8: tile after tile, pixel by pixel through the tile's fork with a KV cache, taking a pixel that an earlier tile drew from the canvas, so that only pixel (0, 0) comes from the main stream; a finished tile is read alone and its row joins the main stream. `check` also draws on a random model in both orders, in FP64 on the CPU and in FP32 on the GPU, and rereads each drawing by teacher forcing: the predictions the sampler made cost what it paid, and every padded pixel is sampled once. Matrix products run in TF32 and everything else in FP32. The vocabulary has 270 rows (148,376 weights, against 148,952 in the prefix stream), and the data split, batch order, reshuffle at each epoch and seed are those of the prefix stream's `digit-train`.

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

## centi-v2 — the model of `model_v2.md`

`centi-v2` implements `model_v2.md` of the capri_centi notes (revision `f0e3f25`), which revises `model_en.md` in how the image is read and what each row predicts. The block, LeRoPE, SSMax, the two passes and the KV cache stay, and so do the CUDA kernels, which both programs share. The differences from `centi-two-pass`:

- **Vocabulary.** 271 tokens: TEXT 0, the digits 1–10, END_TEXT 11, IMAGE 12, the bytes 13–268, END_IMAGE 269 and MEDIUM_IMAGE 270, a size token after IMAGE that announces a 128 × 128 image.
- **Canvas.** The digit lies on a 137 × 137 canvas of background 255, with four rows and columns of padding above and on the left and five below and on the right, in place of repeating its last row and column. The canvas has 17 × 17 = 289 tiles of 9 × 9 that overlap by one pixel.
- **Snake.** One snake runs through the whole canvas, from its top left corner to its bottom right one. Each tile starts at the last pixel of the one before, so the walk inside a tile is one of four patterns, set by the parities of the tile's column and strip. Both tile counts are odd: with an even number of columns the snake breaks at the turns, and with an even number of strips it ends at the bottom left corner.
- **Positions.** A cursor places the rows. A token sits at it and moves it by (1, 1); the canvas starts at it and moves it by its size. So every row enters one diagonal step past where the one before left, and the positions after an image depend on its canvas, not on its number of tiles: in the recognition order END_IMAGE sits at (139, 139). A tile row sits at the tile's center, pixel 40 of its snake in every pattern, which no other tile holds. At the tile's last pixel, a corner of the tile grid where two diagonal neighbours often both end, the 289 tile rows would share 161 positions, and RoPE cannot tell apart two keys at one position.
- **FFN.** No RMSNorm between SiLU and W_down: OUT = Y + γ·rms(silu(Y·W_up)·W_down). That norm only changed the ε of the next one, from ε to ε·(ε + mean(a²)), as [`Transformer.CapriCenti.NormFloor`](../../src/Transformer/CapriCenti/NormFloor.lean) proves.
- **Targets.** Every target is a cross-entropy over all 271 tokens, in place of a softmax over the bytes, the digits or the controls. The row before a tile predicts the tile's first pixel: after the size token the first pixel of the canvas, after a tile the tile's own last pixel, where the next tile starts. A fork reads the first 80 pixels of its tile, and each predicts the next; the last pixel would predict nothing. So every pixel of every tile is the target of one term, and per image 23,409 predictions are pixels: 16,384 image pixels and 2,385 padding pixels, each seen for the first time, and 4,640 pixels already read.
- **Gradient.** The loss splits into L_text, whose targets lie between TEXT and END_TEXT (the digit), and L_img, all other targets. Modality normalization adds their unit-norm gradients.
- **Pass 1.** A tile is no longer read alone. It reads the rows before the first tile: IMAGE and the size token, and in the drawing order the text before them. Those rows are tokens, so all tiles still run at once. They run first, visit by visit, and keep their keys and values at every visit, KV_pre; at visit e every tile reads those of visit e, as a fork reads the main stream. Pixel k of a tile is row n + k of its sequence, with n = 2 in recognition and 5 in drawing, so its SSMax factor is κ_h·ln(n + k + e). The sampler keeps KV_pre from the rows it reads before the canvas. Through RoPE a tile's row now depends on where the tile lies, so equal tiles no longer share it: pass 1 runs for every tile, with no deduplication. Each micro-batch runs both passes with autograd, and the gradient of a tile row reaches the rows before the first tile through KV_pre.
- **AdamW.** δ's gradient is no longer clipped. Neither δ nor the SSMax gains κ decay. The cosine would reach 0 at update K + 1, not K.
- **Epochs.** Epoch e is shuffled with seed + e, epoch 0 included. A batch may span two epochs, so every batch holds B examples.
- **Recognition and drawing.** Recognition is the softmax over the whole vocabulary at the TEXT row. Accuracy takes the most probable of the ten digit tokens, and the digit cross-entropy is −ln p(D_c). `draw` reads in the drawing order only. It samples each image pixel once, from the softmax over the pixel tokens, and the padding is given.

The sources are the [header](v2.hpp), [model](v2_model.cpp), [sampler](v2_draw.cpp), [checks](v2_check.cpp) and [command line](v2_main.cpp). [`Transformer.CapriCenti.V2`](../../src/Transformer/CapriCenti/V2) states the model in Lean.

`check` covers the following, and each of twelve mutants makes it fail: tiles that do not read the rows before the first tile, pixel k of a tile at SSMax row k instead of n + k, no gradient through KV_pre, a sampler whose enc reads its whole main cache instead of KV_pre, no gradient through pass 1, resampling a shared pixel, a tile row at a wrong position, a fork that misses the last tile row, a cursor moved by (W_c, H_c), an even number of strips, a fork that reads pixels 1 to 80, and a main stream that does not predict the first pixels of the tiles.

- The kernels, as for `centi-two-pass`.
- The canvas, on 128 × 128 and five small images. The snake visits every pixel of the canvas and steps to a neighbour, each tile starts at the last pixel of the one before and covers a 9 × 9 square with pixel 40 at its center, and the snake ends at the bottom right corner. The pixels that `draw` samples are the image's, each once. In both orders the first row sits at (0, 0), every row enters one diagonal step past where the one before left, and each tile row sits at pixel 40 of its tile, no two at one position. The targets of the main stream match in both orders, and with Emb = 0, where every target costs ln 271, L_img of a 128 × 128 image is 23,413 ln 271 in both: every pixel of every tile once, and four tokens.
- Pass 1 in FP64 against its definition, on six 20 × 27 images in both orders: each tile's row equals the output at the last row of one sequence, the rows before the first tile and then its pixels, run as the sampler runs rows, one after another over a KV cache. Pass 1 takes two tiles of every example per call here, so the check also covers the chunks. The rows agree within 9.2e-15.
- The batch gradient in FP64 against plain autograd through those sequences, on the same images. Without modality normalization it agrees within 2.8e-11 of gradients up to 3,754; with it, within 7.0e-15.
- The sampler against teacher forcing. The pixel rows of Emb are first brought close together, so that the sampler draws from spread distributions (−5.3 to −5.4 nats per pixel). It agrees within 1.1e-15 in FP64 and within 6.9e-7 in FP32.
- A whole FP32 update through the kernels against FP64, within 3.7e-6 of gradients up to 0.35. The largest difference, 3.7e-6, is in the gradient of δ, itself the largest gradient, and it grows with the positions: after a 20 × 27 image, whose canvas is 25 × 41, the tokens reach column 46. Every other gradient agrees within 3.8e-7.

A one-off comparison outside `check` gave the same FP64 weights and images to this program and to the Python port of the notes (`capri_centi`, commit `2d10979`, at `f0e3f25`). On 20 × 27, 17 × 24 and 128 × 128 images both losses of each order agreed within a relative 6.1e-16, and the recognition probabilities within 2.3e-15. At `81f43af`, with deduplication, the same comparison had agreed within 1.2e-15 and 3e-15.

No full run exists yet. At revision `81f43af`, with deduplication, three updates of a smoke test ran at 26.7 images per second, against 30.3 for `centi-two-pass` with 256 tiles, and the initial digit cross-entropy was about 68 nats. Pass 1 now runs for every tile, and neither number has been measured since. At initialization a row's output stays close to its input embedding, so with tied output rows its own token's logit leads the others by about d = 64: over the whole vocabulary, the TEXT row first predicts TEXT.

```bash
build/centi-v2 check
run=runs/v2-w64
mkdir -p $run && cp build/centi-v2 $run/
$run/centi-v2 train --data data/nist-sd19 --run $run --width 64 --heads 4 --depth 4 --ffn 128 \
  --batch 256 --lr 0.003 --updates 1650 --modality-norm --micro 4 --log-every 10 --save-every 50 \
  --eval-batch 16 --eval-images 4096 >> $run/train.log
build/centi-v2 draw --run $run --limit 100 --eval-batch 100 --output $run/given-seed17.png
```

## centi-v3 — the two-pass model of `model_v3.md`

`centi-v3` implements the two-pass model of `model_v3.md` of the capri_centi notes (commit `20f247b`). It keeps the canvas, the snake, the positions, the size token, the targets over the whole vocabulary, the training and the kernels of `centi-v2`, and changes three things:

- **Pass 1.** A tile is read alone again, without KV_pre: pixel k of a tile is row k of its sequence. RoPE is relative, so a tile's row depends only on its bytes and its walk, one of four set by the parities of its strip and its column. Pass 1 therefore reads each distinct pair once, at positions counted from the tile's top left corner. In a batch of 256 SD19 digits, about 5,300 of the 73,984 tiles are distinct. As in `centi-two-pass`, pass 1 runs once per batch without autograd. Micro-batches then run pass 2 with autograd, and the gradients of the tile rows return through pass 1, recomputed `--encode-chunk` tiles at a time.
- **EOS.** The vocabulary has 272 tokens. EOS, 271, is the target of the last row of an example and never a row. Every row predicts the first token of the next row, with no exception. A fork reads all 81 pixels of its tile, and the row of the last one predicts what the row of the tile does: the pixel the next tile starts with, which is its own pixel, and END_IMAGE after the last tile. Per image the image loss has 23,703 targets: 23,697 pixels and six tokens. Up to `53445a5` of `model_v3.md`, on which `v3-cuda-w64` below trained, a fork read 80 pixels, the row of the last one predicted nothing, and an image had 23,414 targets.
- **Drawing.** Each step of a tile's fork takes the tile's pixels up to the next one to draw, and the fork stops at the last drawn pixel: the rows after it predict nothing drawn, and no other row sees the fork. A finished tile is read alone and its row joins the main stream, the last tile's too. Only the keys and values of a tile row are needed, for the rows after it: the row predicts the tile's last pixel, already on the canvas, or END_IMAGE, which the layout gives.

The sources are the [header](v3.hpp), [model](v3_model.cpp), [sampler](v3_draw.cpp), [checks](v3_check.cpp) and [command line](v3_main.cpp). `check` runs the kernel checks of `centi-v2` and the following:

- The canvas and the positions, as for `centi-v2`. Every tile follows the walk that its strip and column select, and the targets of both orders end with EOS. With Emb = 0, L_img of a 128 × 128 image is 23,703 ln 272 in both orders.
- The row of the last pixel of each fork against its target written out: the tile's own last pixel, and END_IMAGE after the last tile. On two 20 × 27 images in each order, what L_img loses when that row is zero agrees with the sum of its terms within 1.7e-12 in FP64.
- Pass 1 in FP64, each distinct tile once and three tiles a call, against its definition. The definition runs every tile as one sequence at its positions in either order, with the attention written out from its formula. On six 20 × 27 images, 34 of whose 90 tiles are distinct, the rows agree within 1.1e-14.
- The batch gradient in FP64 against plain autograd through that definition, with every tile read. It agrees within 1.1e-15 with modality normalization and within 1.3e-11 of gradients up to 3,319 without.
- The sampler against teacher forcing, as for `centi-v2`, also on 9 × 9 and 25 × 25 images. Their canvases have no padding, so the size row draws the first pixel. The sampler agrees within 7.9e-16 in FP64 and within 6.0e-7 in FP32.
- A whole FP32 update through the kernels against FP64, within 4.0e-6 of gradients up to 0.24.

A one-off comparison outside `check` gave the same FP64 weights and images to this program and to the code of `model_v3.md` at `53445a5`. The model had width 16, two heads, three blocks and two middle loops, and the batch held four 128 × 128 images and four 20 × 27 ones. The losses of each example in both orders agreed within a relative 7.1e-16, and the recognition log-probabilities within 1.4e-14. The batch gradient agreed within 1.1e-14 of its largest entry, with and without modality normalization. The comparison predates the target of the row of a fork's last pixel and was not repeated; `check` tests that target against its formula.

```bash
build/centi-v3 check
```

## centi-v3-cuda — the same model in plain CUDA

`centi-v3-cuda` trains and evaluates the model of `centi-v3` without LibTorch. The matrix products run through cuBLAS, in TF32 with FP32 accumulation as LibTorch ran them. The attention uses the kernels of `two_pass_attention.cu`, and with TF32 on, for the forks and pass 1, those of `two_pass_mma.cu` on the tensor cores; the RMS of Emb uses those of `two_pass_rows.cu`. The program's own kernels cover the projection, the residual RMS steps, SiLU, the cross-entropy over the vocabulary, the gathers and scatters of rows, and AdamW. Every backward pass is written out by hand. The options, batches, schedule and log are those of `centi-v3`. The checkpoint, `model.bin`, is a binary file of its own: the options, the step count, then the parameters and AdamW's moments as floats in the order of `centi-v3`. The program does not draw (§13). `centi-v3 import --run DIR` writes the same checkpoint as `DIR/model.pt`, from which `centi-v3` draws, evaluates or resumes training.

An update has the shape it has in `centi-v3`. Pass 1 runs once per distinct tile, micro-batches then run pass 2, and pass 1 runs again from the gradients of the tile rows. Each kind of row (the main stream, the forks, the tiles of pass 1) keeps the activations of every visit, and the backward pass recomputes only q, k and v. Three changes made it faster than a direct port:

- **Projection.** One thread holds one pair of bands of one head, so the threads of a warp read whole rows of W_qkv's output. The cosines and sines of the angles are computed once per update, not once per head and example, and the backward kernel sums dδ itself. The two projection kernels took a quarter of the GPU time and now take a tenth.
- **Pass 1 backward.** The two gradients of modality normalization return through pass 1 together, visit by visit, so q, k and v are recomputed once for both.
- **SiLU.** silu(U) is kept from the forward pass instead of being recomputed.

On the RTX 3050 Laptop GPU, with `--micro 8 --encode-chunk 2048`, an update of 256 images took 7.8 s when a fork read 80 pixels, 33.0 images per second against 27.5 for `centi-v3` with `--micro 4`, in 3.4 GB. In an Nsight Systems profile, the attention kernels take 47% of the GPU time, the matrix products 23%, elementwise kernels 17% and the projection 10%. The attention computes its scores in FP32 on the CUDA cores, one thread per query row, and was what to speed up next: see [Speed on this GPU](#speed-on-this-gpu).

The sources are the [header](v3_cuda.hpp), the [kernels and the update](v3_cuda.cu), the [command line](v3_cuda_main.cpp) and the [check](v3_cuda_check.cpp). `centi-v3-cuda-check` links `centi-v3` and gives both programs the same FP64 weights, with δ and κ perturbed, and the same images, whose top three quarters are background:

- The canvas, the tiles, the rows, positions and targets of both orders, and the number of image targets agree on 128 × 128 and five small images.
- The FP32 batch gradient, with TF32 off, against FP64, with and without modality normalization. The four cases are 20 × 27 at width 64, 20 × 27 at width 32 with three blocks and two middle loops, 128 × 128, and 9 × 9, a single tile. Without normalization the gradient agrees within 1.1e-6, 1.7e-6, 1.4e-5 and 5.7e-7 of its largest entry; with it, within 5.0e-6, 4.2e-6, 9.6e-5 and 1.4e-6. The losses of both orders agree within a relative 6.1e-7, the distinct tiles exactly. With TF32, the setting of training, in which the attention of the forks and of pass 1 also runs on the tensor cores, the gradient differs by up to about 0.2% of its largest entry, as it did with TF32 in the matrix products alone (0.21% and 0.18% of the largest entry at 20 × 27 with normalization, 0.071% and 0.078% without).
- The losses of both orders as evaluation computes them, and recognition: ln p within 1.3e-6 of the largest |ln p|.
- One AdamW step against its formula, without decay on δ and κ, and a checkpoint written and read back.

Each of six mutants makes the check fail: a fork that sees one row less of the main stream, dδ without its factor θ, a pixel scatter that drops its last run of rows, both gradients of modality normalization sharing one buffer in pass 1, a tile row that predicts the second pixel of the next tile, and the row of the last pixel of the last fork predicting EOS.

`centi-v3 import` was checked on the checkpoint of `v3-cuda-w64`. A one-off program outside the repository compared the `model.pt` it wrote with `model.bin`: the options, the step count and the 3 × 148,504 floats of the parameters and both moments agree bit for bit. `centi-v3 eval` of the imported model then counted 67,684 correct validation images and 55,560 on HSF 4, against 67,685 and 55,561 by `centi-v3-cuda` at the end of training. The digit cross-entropy agrees within a relative 1e-4 and the image losses of both orders within 1.2e-5: the two programs run their TF32 products and sums in different orders.

| run | model | updates of 256 | images | training | validation | HSF 4 | digit cross-entropy, validation / HSF 4 | label gain, validation / HSF 4 | drawn as asked |
|---|---|---|---|---|---|---|---|---|---|
| `two-pass-w64-both` | `model_en.md`, 256 tiles | 1,650 | 422,390 | 3.9 h | 98.76% | 95.55% | 0.042 / 0.145 | 1.25 / 0.84 | 28 / 100 |
| `v3-cuda-w64` | `model_v3.md` at `53445a5`, two passes, 289 tiles | 1,700 | 435,200 | 3.7 h | 98.29% | 94.74% | 0.057 / 0.171 | 1.47 / 1.17 | 16 / 100 |

`v3-cuda-w64` has the width, heads, blocks, FFN, batch, peak rate and modality normalization of `two-pass-w64-both`, and half of each batch is read in each order. It trained 1.58 epochs in 13,279 s, at 32.8 images per second from the first update to the last, and evaluation took 133 s on validation and 123 s on HSF 4. The rate held at 0.003 from update 18 to 1,530 and fell by the cosine over the last 170. A batch held 5,444 distinct tiles of 73,984 on average.

After as many images, this run makes more errors than `two-pass-w64-both`: 1.71% against 1.24% of the validation split and 5.26% against 4.45% of HSF 4. The gaps are 7.2 and 6.5 standard errors of their difference, but those errors count only the sampling of the evaluated images. Each design has one run and the spread between training seeds was not measured, so the gap may lie within it: these runs do not show that either design recognizes better. A real gap would still credit no single difference, since the two models differ in the canvas, the tiles, the vocabulary, the targets and the size token at once. The digit cross-entropy of a training batch fell from 55.7 at update 1 to 2.0 at update 100 and 0.29 at update 400. Until the cosine began, it then varied between 0.02 and 0.26, and over the last 170 updates between 0.02 and 0.19. In the drawing order the digit costs 2.303 and 2.302 nats, ln 10 = 2.3026: nothing before it tells which digit comes. Knowing the label lowers the image loss by 1.47 nats on validation and 1.17 on HSF 4, against 1.25 and 0.84. The image losses themselves, 253.3 and 250.3 nats per image in the recognition order, are not comparable with those of `two-pass-w64-both`: an image had 23,414 targets in this run against 20,736 there.

`centi-v3 draw` drew ten of each digit from the imported checkpoint at seed 17, 100 in 27 s. Its sheet puts the asked digit above each column and the number of the sample before each row. The same model reads 16 of the 100 drawings as the asked digit, against 28 for `two-pass-w64-both`, a gap of about two binomial standard errors of the difference, from one training run and one sampling seed each. Ones come out as asked 6 times of 10 and threes 3 times, and zeros, fives and sixes never do. One of the six ones has only 9 dark pixels, and one six is the empty canvas, which the sampler drew with ln p = −5.0. As in the sheets of the earlier models, most drawings are no digit: a small cluster of strokes near the center, often with specks beside it.

```bash
build/centi-attention-check && build/centi-attention-check --time
build/centi-v3-cuda-check
run=runs/v3-cuda-w64
mkdir -p $run && cp build/centi-v3-cuda $run/
$run/centi-v3-cuda train --data data/nist-sd19 --run $run --width 64 --heads 4 --depth 4 --ffn 128 \
  --batch 256 --lr 0.003 --updates 1700 --modality-norm --micro 8 --encode-chunk 2048 --log-every 10 \
  --save-every 50 --eval-batch 16 --eval-images 4096 >> $run/train.log
build/centi-v3 import --run $run
build/centi-v3 eval --data data/nist-sd19 --run $run --eval-batch 16 --eval-images 4096 > $run/import-eval.log
build/centi-v3 draw --run $run --limit 100 --eval-batch 100 --output $run/given-seed17.png > $run/draw.log
```

### Speed on this GPU

The time of an update below is the mean of updates 2 and 3 of the `v3-cuda-w64` command with `--steps 3`, and the median of three runs, the builds alternating run by run because the laptop's clock is not pinned. At the commit before this work an update took 7.73 s (7.69 to 7.75 in three runs). Nsight Systems then gave the four attention kernels of the forks 3.36 s of each update: their rows read their keys one row per thread, and Nsight Compute found the forward kernel limited by its shared-memory loads, one 16-byte load per four FMAs, with 81 rows in blocks of 96 threads.

- **Grouped attention.** Groups of at most 96 rows, the forks and pass 1, take kernels in which one warp reads one group and each lane holds three of its rows (keys in the backward kernels of dk and dv): rows l, l + 27 and l + 54 of a tile. A key read from shared memory serves three rows. The keys are swept in ranges with a fixed number of live slots, the slots interleaved without branches. A row that does not read a key adds exact zeros there, and every row and key runs the arithmetic of the one-row kernels in their order, so the outputs agree bit for bit. An update takes 7.15 s (7.12 to 7.16).
- **Attention in rows.** The attention writes its output and reads its gradient in the layout of the matrix products, rows of all heads, so the two kernels that permuted them per visit, 0.31 s of an update, are gone, and with them a scratch array of 48 MB. An update takes 7.00 s (6.99 to 7.01).
- **Attention on tensor cores.** With TF32 on, the setting of training, groups of at most 96 rows with heads of 16 channels take the kernels of `two_pass_mma.cu`: a warp takes 16 rows (16 keys in the kernels of dk and dv), and every product, the scores and the output as well as the four products of the backward pass, is an `mma.sync` of TF32 operands with FP32 sums. The scores reach the second product of a pair in registers: the first takes its 8 keys in the order 0, 4, 1, 5, 2, 6, 3, 7, so that each lane holds the columns of A that the second needs. The RMS of the scores, their extremes, the softmax and every sum over rows or keys stay in FP32, and D = do·o reads do in TF32 as da = do·v does, so that the two cancel as in FP32. A fork batch's forward pass takes 3.36 ms instead of 6.06, its backward pass 8.97 ms instead of 16.7. An update takes 5.52 s (5.51 to 5.53), and the image loss after three updates differs by a relative 3e-5.
`centi-attention-check` runs the one-row, grouped and tensor kernels on the shapes of a fork batch in both orders, on pass 1 and on edge cases (groups of 1, 2, 50, 95 and 96 rows, heads of 8 and 16 channels, 17 chunks of groups), with the output and its gradient heads first and in rows. The one-row and grouped kernels agree bit for bit, and the grouped and tensor kernels each across the two layouts. The tensor kernels stay within 1% of the largest value of each output of the grouped ones, lse and s2 within 0.1%; they reach 0.28%, 0.034% and 0.049%. f and ds are compared within 2% on the rows whose scores have an RMS of 0.1 or more, and reach 0.83% and 0.66%: f = g λ / RMS turns the rounding of scores near 0 into large changes of f, and the first row of a tile in pass 1, which sees one key, has an RMS of |r|. With `--time` it times the grouped and tensor kernels, alternating, on the shapes of training. compute-sanitizer's memcheck, racecheck, synccheck and initcheck find no error in it.

## History

This directory first held `centi-recognize`, a prefix-stream model that read each digit through 361 overlapping windows in one pass. The same program also drew sums of two digits modulo a supplied number, trained on image batches for Capri-Micro's division table modulo 97 and ran a MaskEdit image-edit pilot. It was removed after commit `598a48881` together with its README sections, scripts, queues and the `digit_sum` crate. `git show 598a48881:experiments/capri_centi_image_recognize/README.md` prints its record, and its runs stay untracked under `runs/`.
