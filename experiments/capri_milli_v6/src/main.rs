//! Capri-Milli v6. Read normalized writes by learned queries at fixed prior mass.
//! The first attention has only the embedding as input and needs no query.

use capri_milli_mixed::division::{self, Residual};

fn main() -> capri_milli_mixed::Result<()> {
    division::run(Residual::DepthAttention)
}

#[cfg(test)]
mod reference;
#[cfg(test)]
mod tests;
