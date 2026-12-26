//! `why roads apart DIR DIR UPDATE...`: how far two runs of one shape stand apart at the updates that both saved: the
//! norm of the difference of their weights over the root mean square of their two norms, of the whole table and
//! matrices, then of the table's rows, the attentions and the FFNs. Two runs that share nothing are about 1.41 apart.

use super::train::parts;
use crate::Result;
use crate::analysis::shape_of;
use crate::drift::saved;
use std::ops::Range;
use std::path::Path;

fn distance(first: &[f32], second: &[f32], ranges: &[Range<usize>]) -> f64 {
    let (mut difference, mut size) = (0.0, 0.0);
    for at in ranges.iter().cloned().flatten() {
        let (a, b) = (f64::from(first[at]), f64::from(second[at]));
        difference += (a - b).powi(2);
        size += (a * a + b * b) / 2.0;
    }
    (difference / size).sqrt()
}

pub fn run(args: &[String]) -> Result<()> {
    let [first, second, updates @ ..] = args else { return Err("usage: why roads apart DIR DIR UPDATE...".into()) };
    let (first, second) = (Path::new(first), Path::new(second));
    let shape = shape_of(first)?.0;
    if shape_of(second)?.0 != shape {
        return Err("why roads apart: two shapes".into());
    }
    println!("| update | all | rows | attention | ffn |");
    println!("| ---: | ---: | ---: | ---: | ---: |");
    for update in updates {
        let update = update.parse()?;
        let (a, b) = (saved(first, shape, update)?, saved(second, shape, update)?);
        let of = |name: &str| -> Result<f64> { Ok(distance(&a, &b, &parts(shape, name)?)) };
        let all = distance(&a, &b, std::slice::from_ref(&(0..shape.gains())));
        println!("| {update} | {all:.4} | {:.4} | {:.4} | {:.4} |", of("rows")?, of("attention")?, of("ffn")?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Random;

    #[test]
    fn strangers_are_the_root_of_two_apart_and_a_shaken_copy_its_shake() {
        let (first, second) = (Random(1).normals(100_000, 0.3), Random(2).normals(100_000, 0.3));
        let whole = std::slice::from_ref(&(0..100_000));
        assert!((distance(&first, &second, whole) - 2f64.sqrt()).abs() < 0.01);
        assert_eq!(distance(&first, &first, whole), 0.0);
        let shaken: Vec<f32> = first.iter().zip(&second).map(|(a, b)| a + 0.01 * b).collect();
        assert!((distance(&first, &shaken, whole) - 0.01).abs() < 2e-4);
        assert!(distance(&first, &shaken, &[0..10, 50..60]) > 0.0);
    }
}
