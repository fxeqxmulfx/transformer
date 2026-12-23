//! Capri-Centi v5 of `model_v5.md`, trained on NIST SD19 digits: `centi-v5` of `capri_centi_image_recognize` ported
//! from C++ and CUDA to Rust and kernite 0.11.0.

pub mod data;
pub mod gpu;
pub mod layout;
pub mod model;
pub mod random;
pub mod reference;
