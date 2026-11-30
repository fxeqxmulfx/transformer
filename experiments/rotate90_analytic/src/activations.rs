//! Activation and gate choices for the fixed capri-mini stack.
use crate::Result;

/// IDs shared with the scalar device function in `stacks/program.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Activation(pub(crate) u32);

impl Activation {
    pub(crate) const RELU: Self = Self(0);
    pub(crate) const SIGMOID: Self = Self(9);
    pub(crate) const GELU: Self = Self(6);
    pub(crate) const SILU: Self = Self(7);
    pub(crate) const TANH: Self = Self(8);
    pub(crate) const IDENTITY: Self = Self(19);
    pub(crate) const SITU: Self = Self(20);
    pub(crate) const NAMES: [&str; 21] = [
        "relu",
        "leaky-relu",
        "relu6",
        "relu-squared",
        "elu",
        "selu",
        "gelu",
        "silu",
        "tanh",
        "sigmoid",
        "softplus",
        "softsign",
        "hard-tanh",
        "hard-sigmoid",
        "hard-swish",
        "mish",
        "sine",
        "gaussian",
        "abs",
        "identity",
        "situ",
    ];

    pub(crate) fn parse(name: &str) -> Result<Self> {
        Self::NAMES
            .iter()
            .position(|&value| value == name)
            .map(|id| Self(id as u32))
            .ok_or_else(|| format!("unknown activation {name}").into())
    }

    pub(crate) fn name(self) -> &'static str {
        Self::NAMES[self.0 as usize]
    }
}

pub(crate) const GATES: [(&str, Activation); 7] = [
    ("glu", Activation::SIGMOID),
    ("reglu", Activation::RELU),
    ("geglu", Activation::GELU),
    ("swiglu", Activation::SILU),
    ("tanglu", Activation::TANH),
    ("bilinear", Activation::IDENTITY),
    ("situ-glu", Activation::SITU),
];

#[cfg(test)]
pub(crate) mod tests;
