//! A closed-choice readout on frozen next-token logits.
use crate::Result;

pub struct Choice {
    pub token: u32,
    pub probabilities: Vec<f64>,
}

/// Return probabilities in caller order and break ties by the lowest token ID.
pub fn read(logits: &[f32], candidates: &[u32]) -> Result<Choice> {
    let (&first, tail) = candidates
        .split_first()
        .ok_or("choice needs at least one option")?;
    let mut winner = first;
    let score = |token: u32| {
        logits
            .get(token as usize)
            .copied()
            .filter(|score| score.is_finite())
            .ok_or("invalid logit for a choice token")
    };
    let mut max = score(first)?;
    for (i, &token) in tail.iter().enumerate() {
        if candidates[..=i].contains(&token) {
            return Err("choice options must use distinct token IDs".into());
        }
        let next = score(token)?;
        if next > max || (next == max && token < winner) {
            winner = token;
            max = next;
        }
    }
    let mut probabilities: Vec<f64> = candidates
        .iter()
        .map(|&token| (f64::from(logits[token as usize]) - f64::from(max)).exp())
        .collect();
    let sum: f64 = probabilities.iter().sum();
    for p in &mut probabilities {
        *p /= sum;
    }
    Ok(Choice {
        token: winner,
        probabilities,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choice_normalizes_allowed_options_and_ignores_other_logits() -> Result<()> {
        let a = read(&[100.0, -1000.0, -999.0, -999.0, f32::NAN], &[3, 1, 2])?;
        let b = read(&[0.0, -1000.0, -999.0, -999.0, 0.0], &[1, 2, 3])?;
        assert_eq!(a.token, 2);
        assert_eq!(a.token, b.token);
        assert!((a.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        for (&x, &y) in a
            .probabilities
            .iter()
            .zip(b.probabilities.iter().cycle().skip(2))
        {
            assert!((x - y).abs() < 1e-12);
        }
        for invalid in [&[][..], &[1, 1], &[4], &[5]] {
            assert!(read(&[0.0, 1.0, 2.0, 3.0, f32::NAN], invalid).is_err());
        }
        Ok(())
    }
}
