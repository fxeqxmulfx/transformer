//! What the equations say of the network itself.

use crate::Result;
use crate::analysis::shape_of;
use crate::drift::saved;
use std::path::Path;

/// `scaled DIR OUT FACTOR`: the first weights of the run saved in `DIR`, the table and all matrices times `FACTOR`, the gains and offsets as they
/// are, as `OUT/weights-0.f32`, for `recipe --from OUT:0`.
pub fn scaled(args: &[String]) -> Result<()> {
    let [dir, out, factor] = args else { return Err("usage: why small-model scaled DIR OUT FACTOR".into()) };
    let (dir, out, factor): (&Path, &Path, f32) = (Path::new(dir), Path::new(out), factor.parse()?);
    let (shape, _) = shape_of(dir)?;
    let mut weights = saved(dir, shape, 0)?;
    weights[..shape.gains()].iter_mut().for_each(|weight| *weight *= factor);
    std::fs::create_dir_all(out)?;
    std::fs::copy(dir.join("shape.txt"), out.join("shape.txt"))?;
    let bytes: Vec<u8> = weights.iter().flat_map(|weight| weight.to_le_bytes()).collect();
    std::fs::write(out.join("weights-0.f32"), bytes)?;
    Ok(())
}
