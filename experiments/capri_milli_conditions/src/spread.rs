//! The condition SPREAD, a cell at a time. A cell is a pair `(a / b, c)`; its 96 triples have one answer.
//!
//! Write `h` for the final row of the stream at the summand and `e_q` for the normalized row `q` of the table, so
//! `h · e_q` is the logit of `q`. A seen triple of the cell with final row `h'` certifies another one with `h` when
//! for every wrong `q` its margin `h' · (e_answer - e_q)` is above
//! - `|(h - h') · (e_answer - e_q)|`, the exact form, or
//! - `|h - h'| |e_answer - e_q|`, the norm form, which implies the exact one by Cauchy and Schwarz.
//!
//! Either makes the margins of `h` positive, so a certified triple is answered right. The norm form asks that `h`
//! lie closer to `h'` than the least `margin / |e_answer - e_q|`, the distance from `h'` to the nearest row that is
//! answered wrong: that is the triple's `radius` here.

use crate::{
    model::{Real, WIDTH},
    split::{DENOMINATORS, MODULUS, Part},
};

/// What the condition says of the held-out and hidden triples of some cells.
#[derive(Default)]
pub struct Spread {
    /// The triples that some seen triple of their cell certifies, in the exact and in the norm form.
    pub exact: usize,
    pub norm: usize,
    /// The certified ones that are answered wrong: none, by the two lines above.
    pub certified_and_wrong: usize,
    /// The cells with a seen triple, and those of them in which the norm form certifies every triple not seen.
    pub cells: usize,
    pub cells_certified: usize,
    /// Of every held-out triple: the distance to the nearest seen triple of its cell, and the largest radius of one.
    pub nearest: Vec<Real>,
    pub radius: Vec<Real>,
}

impl Spread {
    pub fn add(&mut self, other: Self) {
        self.exact += other.exact;
        self.norm += other.norm;
        self.certified_and_wrong += other.certified_and_wrong;
        self.cells += other.cells;
        self.cells_certified += other.cells_certified;
        self.nearest.extend(other.nearest);
        self.radius.extend(other.radius);
    }

    /// Counts one cell. `scores` has 97 logits a triple, from the right answer's on; `separations` the distances
    /// from the right answer's table row to those of the 96 wrong ones, in the same order.
    pub fn count_cell(&mut self, rows: &[&[Real]], scores: &[&[Real]], separations: &[Real], parts: &[Part]) {
        debug_assert!(rows.len() == DENOMINATORS && rows[0].len() == WIDTH && separations.len() == MODULUS);
        let margins: Vec<Vec<Real>> =
            scores.iter().map(|scores| scores[1..].iter().map(|score| scores[0] - score).collect()).collect();
        // A seen triple that is answered wrong certifies nothing.
        let seen: Vec<(usize, Real)> = (0..rows.len())
            .filter(|&triple| parts[triple] == Part::Seen)
            .map(|triple| {
                let ratios =
                    margins[triple].iter().zip(&separations[1..]).map(|(margin, separation)| margin / separation);
                (triple, ratios.fold(Real::INFINITY, Real::min))
            })
            .collect();
        if seen.is_empty() {
            return;
        }
        self.cells += 1;
        let largest = seen.iter().fold(0.0, |largest: Real, &(_, radius)| largest.max(radius));
        let mut whole = true;
        for triple in (0..rows.len()).filter(|&triple| parts[triple] != Part::Seen) {
            let (mut nearest, mut norm) = (Real::INFINITY, false);
            for &(witness, radius) in &seen {
                let square: Real =
                    rows[triple].iter().zip(rows[witness]).map(|(left, right)| (left - right).powi(2)).sum();
                nearest = nearest.min(square.sqrt());
                norm |= square.sqrt() < radius;
            }
            let exact = seen.iter().any(|&(witness, _)| {
                let pairs = margins[triple].iter().zip(&margins[witness]);
                pairs.into_iter().all(|(margin, witnessed)| (margin - witnessed).abs() < *witnessed)
            });
            let right = margins[triple].iter().all(|&margin| margin > 0.0);
            self.exact += usize::from(exact);
            self.norm += usize::from(norm);
            self.certified_and_wrong += usize::from((exact || norm) && !right);
            self.nearest.push(nearest);
            self.radius.push(largest);
            whole &= norm;
        }
        self.cells_certified += usize::from(whole);
    }
}
