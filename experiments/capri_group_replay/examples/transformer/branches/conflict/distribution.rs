//! Count seeds independently of how often each seed produces a conflicting pair.
use super::{METHODS, Seed, geometry::Kind};
use std::io::{Result, Write};

pub(super) fn distribution(
    output: &mut impl Write,
    label: &str,
    records: &[Seed],
    window: usize,
) -> Result<()> {
    for (index, method) in METHODS.iter().enumerate() {
        let mut amounts = Vec::new();
        let mut differences = Vec::new();
        for seed in records {
            let pairs = &seed[0][window].pairs.0[Kind::Opposite as usize];
            let reference = pairs[0];
            let current = pairs[index];
            assert_eq!(reference.count, current.count);
            amounts.push(current.conflict);
            if reference.count > 0 {
                differences.push((reference.conflict - current.conflict) / reference.count as f64);
            }
        }
        let count = differences.len();
        if count == 0 {
            continue;
        }
        differences.sort_by(f64::total_cmp);
        let median = (differences[(count - 1) / 2] + differences[count / 2]) / 2.0;
        let lower = differences.iter().filter(|&&value| value < 0.0).count();
        let higher = differences.iter().filter(|&&value| value > 0.0).count();
        let ties = count - lower - higher;
        amounts.sort_by(|left, right| right.total_cmp(left));
        let largest = amounts.len().div_ceil(100);
        let total: f64 = amounts.iter().sum();
        write!(
            output,
            "{label},{method:?},{count},{lower},{ties},{higher},{median:.14e},{largest},"
        )?;
        if total > 0.0 {
            let share = amounts[..largest].iter().sum::<f64>() / total;
            write!(output, "{share:.14e}")?;
        }
        writeln!(output)?;
    }
    Ok(())
}
