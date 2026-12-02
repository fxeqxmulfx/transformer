use super::{Engine, Result, Row, warps};

impl Engine {
    fn predict_loaded(&self, n: usize) -> Result<()> {
        self.forward_scores(n)?;
        // All n rows have their logits and one output slot each.
        unsafe {
            self.lookup.predict(
                warps(n),
                self.hits.ptr(),
                self.class_scores().ptr(),
                n as u32,
            )?;
        }
        Ok(())
    }

    /// Mean elapsed milliseconds for resident tokens to predicted class IDs on CUDA.
    pub fn prediction_ms(&mut self, rows: &[Row], repeats: usize) -> Result<f64> {
        let n = rows.len();
        self.upload_tokens(rows)?;
        self.predict_loaded(n)?;
        let predictions = self.hits.part(..n).unwrap().read()?;
        let logits = self.read_logits(n)?;
        for (scores, id) in logits.chunks_exact(self.vocabulary).zip(predictions) {
            let best = (1..self.vocabulary)
                .fold(0, |best, j| if scores[j] > scores[best] { j } else { best });
            if best != id as usize {
                return Err("min-argmax disagrees with host logits".into());
            }
        }
        let start = self.cuda.timed_event()?;
        let stop = self.cuda.timed_event()?;
        start.record()?;
        for _ in 0..repeats {
            self.predict_loaded(n)?;
        }
        stop.record()?;
        stop.sync()?;
        Ok(1000.0 * stop.duration_since(&start)?.as_secs_f64() / repeats as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Arm, data::P};

    #[test]
    #[ignore = "requires NVIDIA CUDA"]
    fn gpu_argmax_breaks_ties_across_lanes_and_class_groups() -> Result<()> {
        let mut engine = Engine::new(Arm::Abmod32, 11)?;
        let mut logits = [0.0; 3 * P];
        for j in [31, 32, 96] {
            logits[P + j] = 4.0;
        }
        logits[3 * P - 1] = 1.0;
        engine
            .logits
            .part_mut(..logits.len())
            .unwrap()
            .write(&logits)?;
        unsafe {
            engine
                .lookup
                .predict(warps(3), engine.hits.ptr(), engine.logits.ptr(), 3)?;
        }
        assert_eq!(engine.hits.part(..3).unwrap().read()?, [0, 31, 96]);
        Ok(())
    }
}
