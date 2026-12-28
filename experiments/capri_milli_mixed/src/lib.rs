//! Shared BF16 training engine for Capri-Milli v5 and v6. The division runner uses the
//! same data, schedule, projections and optimizer for both residual architectures.
//! The binary compiles the engine modules with its own reference implementations and tests.

pub mod attend;
pub mod data;
pub mod division;
pub mod model;
pub mod recipe;
pub mod rows;
pub mod schedule;
pub mod tensor;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
