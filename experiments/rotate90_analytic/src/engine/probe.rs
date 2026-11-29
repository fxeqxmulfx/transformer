//! Reads the row buffers of the last backward pass, to compare another engine with this one.
use super::{BATCH, Engine, P};
use crate::{Placement, Result};

pub(crate) struct Rows {
    /// What the hidden matrix multiplies.
    pub input: Vec<f32>,
    /// What the readout multiplies.
    pub hidden: Vec<f32>,
    /// The gradient of the scores before their norm, 97 to a row.
    pub dlogits: Vec<f32>,
    /// The gradient of the preactivation before its norm.
    pub dpre: Vec<f32>,
    /// The gradient of the sum of the operands.
    pub draw: Vec<f32>,
}

impl Engine {
    pub(crate) fn rows(&self, n: usize) -> Result<Rows> {
        assert!(n <= BATCH);
        let dlogits = if self.arm.grid_site(Placement::LOGITS) {
            &self.raw_logit_grad
        } else {
            &self.dlogits
        };
        let width = self.arm.width();
        Ok(Rows {
            input: self.ffn_input().part(..n * width).unwrap().read()?,
            hidden: self.classifier_input().part(..n * width).unwrap().read()?,
            dlogits: dlogits.part(..n * P).unwrap().read()?,
            dpre: self.dpre.part(..n * width).unwrap().read()?,
            draw: self.draw.part(..n * width).unwrap().read()?,
        })
    }
}
