# capri_centi_v5

Can Capri-Centi v5 at width 1024 train on NIST SD19 digits in hours rather than days? `centi-v5` of
[`capri_centi_image_recognize`](../capri_centi_image_recognize) runs the model of `model_v5.md` in C++ and CUDA, its
products in cuBLAS; its README estimates 3.5 days for 1,700 updates of 256 images at width 1024 on a laptop GPU. This
crate ports it to Rust and kernite 0.11.0 and makes the products FP16 ones on tensor cores, as `inkling-rs` does.

## What is here

- `random.rs`: `std::mt19937`, `std::shuffle` and `std::normal_distribution<float>` as GCC's libstdc++ draws them, so
  that the port holds out the same writers, reads the same order of digits and starts from the same weights. A test
  holds them to what a program built with GCC 15.2 printed.
- `layout.rs`, `data.rs`, `model.rs`: the canvas, its 289 tiles and the two orders of 295 rows; the writer holdout of
  `sd19.hpp`; the parameters in the order of `centi-v5`, their first values and the learning rate.
- `reference.rs`: the model in f64, forward and back, written out plainly. Its gradient agrees with central differences
  within 1e-5 at entries of every parameter, and with `centi-v5` itself in FP32 within 3.4e-6 of each parameter's
  gradient norm, at width 32 and at width 64 with four blocks; the first parameters are the same bit for bit.
- `gpu/gemm.rs`: the matrix products, `C = α Σ A B` of FP16 operands in the three layouts the model needs, with sums
  in FP16 that go to f32 every 128 products, or in f32. Blocks of 128 by 128 read 16 KB from L2 for each step of 32,
  and Nsight Compute finds L2 95% busy at 117 TFLOPS: the products are bound by what L2 delivers. Where the output
  has at least two blocks of 128 by 256 for each SM, `wide` takes those, which read a quarter less per product; its
  warps hold 64 by 64 of the output in 255 registers. The weights' gradients, whose outputs are too small for that,
  run in parts of the sum over rows that add up by atomic adds. An output added to f32 is loaded whole before the
  first store; loaded pair by pair behind the stores, it had cut those products to 68 and 78 TFLOPS. On the RTX
  5070 Ti, with random operands, the twelve products of a visit of the forks of one image at width 1024 (23,424
  rows) run at 117 to 139 TFLOPS and take 9.17 ms, against 11.52 ms on blocks of 128 by 128 alone.
- `gpu/attention.rs`: the attention of a stack of sequences, forward and back, on tensor cores with FP16 operands and
  f32 sums, heads of 16 channels: the main stream, its 289 forks reading its keys and values first, or the tiles of
  pass 1. The gradients of q, k and v are written in FP16: each is whole when stored, as what the forks give the main
  stream's keys and values comes in f32 buffers of its own and is added before the store. Halving those writes took
  `keys_backward` at the forks' shape from 560 to 415 µs. `prefix_backward` gives a warp two tiles of the main
  stream's keys and reads each tile of the forks' queries once for both, 782 to 541 µs; four tiles need 178
  registers and run at 726. A test holds it to an f64 version within 6e-4 of each output's norm, and the gradient of
  κ within 6e-3.
- `gpu/rows.rs`: the kernels of rows: Ê, the gather of a stack's first rows, `X + γ rms(B)` and its gradient, q, k and v
  with their rotation and its gradient (δ's too), the cross-entropy, the scatter of the input's gradient, the rows of
  the tiles, the checks of a gradient, and AdamW. A warp of `project` and `project_back` takes 8 rows of 4 heads, so
  that it reads 8 rows at once in the heads-first layout and writes 128 bytes of each row; with a thread per row and
  head they had taken 555 and 1054 µs at the forks' shape, and take 465 and 680; `project_back` takes 527 since it
  reads the gradients of q, k and v in FP16.
- `gpu/network.rs`: an update as `centi-v5` makes it: pass 1 over the distinct tiles of the batch, pass 2 an example
  at a time (the main stream forward, its forks forward and back, the main stream back), pass 1 again from the tile
  rows' gradients, then AdamW on the gradient of the mean. Activations are FP16; the residual stream, the gradients
  that kernels add up, and the logits with their products are f32.
- `main.rs`: `capri-centi-v5 train` and `eval`, with the options, the order of the examples, the log line and the
  evaluation of `centi-v5`; a checkpoint holds the parameters, AdamW's moments and steps, the updates done, the loss
  scale and the updates without a retry since it last changed, and `--resume` goes on from it; the FP16 weights are
  made again from the parameters at every update, and the order of the examples depends on the seed and the index
  alone.

## FP16 and the loss scale

The gradient of a batch is that of `Σ CE`, and at width 1024 its entries reach 10⁶ even in an ordinary update. FP16
ends at 65,504. The logits' gradient `softmax − onehot` is therefore multiplied by a loss scale, a power of two, and
each example of pass 2 and each chunk of pass 1 adds its gradient to buffers of its own first. A kernel counts the
values there that are not finite; only if there are none does a second kernel add them, divided by the scale, to the
batch's gradient. An example or chunk that overflowed is worked out again at a 16th of its scale. The scale starts at
1, halves after an update that needed a retry, and doubles, up to 1, after 20 that did not.

The third update of the run below shows why: its L_img is 3.9 million nats per image and its gradient norm 7 × 10⁷,
180 times the first's. At scale 1, 264 examples and chunks had to be redone, and the update took 39 s instead of 20.
Redoing the whole batch at half the scale each time had needed eight passes over the batch and 160 s.

## Checks

```bash
cargo test --release      # the reference, the libstdc++ draws, the products, the attention and a whole gradient on the GPU
cargo test --release time_products -- --ignored --nocapture
CENTI_V5_DRIVER=path/to/driver cargo test --release matches_cpp -- --ignored --nocapture
```

`matches_cpp` needs `tools/centi_v5_driver.cpp` built from `centi-v5`'s sources, as its first lines say: it writes the loss
sums, the first parameters and the gradient of one batch.

`gradient_matches_reference` runs the whole gradient of a batch of four 20 × 27 images, at width 128 with two blocks,
against `reference.rs`: the loss sums agree within 1.4e-4 and each parameter's gradient within 4.6e-3 of its norm.
`overflowing_examples_are_redone` starts that batch at a loss scale of 2²⁰, at which every example overflows. After 33
retries its gradient agrees within 4.9e-3.

Beyond the tests, the trainer repeats the probe of `centi-v5` in BF16 that the README of `capri_centi_image_recognize`
tabulates: batches of 8 images, seed 17, rate 0.003 reached over 17 updates. At updates 1, 2, 4, 6, …, 20 L_img is
220, 75, 407, 131, 185, 223, 194, 125, 140, 117 and 119 thousand nats per image; the table has 193 and 118 for
updates 12 and 20, and the others the same.

## Training

```bash
cargo build --release
run=runs/w1024-u750-lr0.0001-warmup2
mkdir -p $run && cp target/release/capri-centi-v5 $run/ && git rev-parse HEAD > $run/commit
$run/capri-centi-v5 train --data data/nist-sd19 --run $run --batch 256 --lr 0.0001 --warmup-percent 2 \
  --updates 750 --log-every 1 --save-every 10 >> $run/train.log
```

`data` is a link to `../capri_centi_image_recognize/data`. The defaults are those of `centi-v5`: width 1024, 64 heads,
four blocks, an FFN of 2048, seed 17, and a peak rate of 0.003 reached linearly over 1% of the updates
(`--warmup-percent`) and brought down by a cosine over the last 10%. The run above fits a budget of four hours, 750
updates of 16.3 s; its peak rate and warmup are the user's. At a peak of 0.0001 reached over 1% of 750 updates, L_img
fell from 162,445 to 21,608 nats per image in six updates and was 982,365 at the seventh, with a gradient norm of 47
million against 0.27; over 1% of 1,700 updates it fell to 19,455 in nine and was 272,598 at the tenth, at a rate of
6e-5. In both the gradient norm was back near 0.25 million within five updates, but L_img stayed between 57,000 and
115,000 for the twenty after (107,711 at update 23 of the first, 4.6 nats per pixel), against 132,876 for an even guess
over the 272 tokens. The run above, over 2%, fell to an L_img of 6,220 at update 71 and rose again, to 39,025 at
update 80 and 13,525 at update 98, while L_text fell steadily from 939 at update 10 to 518 at update 98. It was
stopped at update 98 to give the GPU to [`capri_milli_mnist`](../capri_milli_mnist); its checkpoint of update 90 is
kept. After the last update the run evaluates recognition on the whole validation split and on hsf_4;
`eval` does the same from a checkpoint, and `--limit N` takes the first N of each.

On the RTX 5070 Ti an update of 256 images takes 16.3 s (17.5 s before the kernels of attention and projection above
were reworked, 20.0 s before `wide`) at about 285 W of the card's 300, and 4.6 GB.
`centi-v5` takes about 3 minutes on the RTX 3050 Laptop GPU, by the estimate of its README.
