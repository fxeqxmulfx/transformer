//! The BF16 engine of `capri-milli-mixed` for the crates that build on it, `capri_milli_v5` first: the
//! model in binary64 (`model`), its table, halves and draws (`data`), the schedule (`schedule`) and the
//! trainer (`recipe`) with its kernels. The program of `main.rs` compiles the same modules itself, with
//! the tests that need its other ones.

pub mod attend;
pub mod data;
pub mod model;
pub mod recipe;
pub mod rows;
pub mod schedule;
pub mod tensor;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
