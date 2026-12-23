//! Capri-Milli MNIST: Capri-Milli v3 without its loop, with the 2D LeRoPE of Capri-Centi v5, on black and white MNIST
//! digits, each read as one snake of 784 pixel tokens beside its digit, to recognize and to draw. The kernels are
//! those of `capri_centi_v5`.

pub mod data;
pub mod layout;
pub mod network;
