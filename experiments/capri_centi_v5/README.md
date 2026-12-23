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
  in FP16 that go to f32 every 128 products, or in f32. On the RTX 5070 Ti, at the shapes of the forks of one image at
  width 1024 (23,424 rows, 1,024 by 3,072), they run at 110 to 121 TFLOPS with FP16 sums and 82 to 89 with f32 sums.

## Checks

```bash
cargo test --release                                     # the reference, the libstdc++ draws, the products on the GPU
cargo test --release time_products -- --ignored --nocapture
CENTI_V5_DRIVER=path/to/driver cargo test --release matches_cpp -- --ignored --nocapture
```

`matches_cpp` needs `tools/centi_v5_driver.cpp` built from `centi-v5`'s sources, as its first lines say: it writes the loss
sums, the first parameters and the gradient of one batch.
