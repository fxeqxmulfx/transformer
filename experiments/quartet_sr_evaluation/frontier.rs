//! Unbiased encoder configurations compared on the speed–accuracy frontier.
use super::coupling::{self, Row};
use super::pivotal::{Brackets, Guide};
use super::regroup_evaluation::{Case, layouts};
use super::{G, Grids, Rng, sequential};
use std::array;

#[derive(Clone, Copy)]
pub(super) enum Encoder {
    Group(usize),
    Lane(usize),
    Pivot { scales: usize, lookahead: usize },
    SortedPivot,
    Tile1(usize),
    Tile4(usize),
    FixedSlots(usize),
    CodebookSlots(usize),
    FittedSlots(usize),
    Static,
}
use Encoder::*;

impl Encoder {
    pub fn name(self) -> String {
        match self {
            Group(k) => format!("group-{k}"),
            Lane(k) => format!("lane-{k}"),
            Pivot { scales, lookahead } => format!("pivot-{scales}x{lookahead}"),
            SortedPivot => "pivot-sorted".into(),
            Tile1(s) => format!("tile1-{s}"),
            Tile4(s) => format!("tile4-{s}"),
            FixedSlots(s) => format!("fixed-slots-{s}"),
            CodebookSlots(s) => format!("LP-slots-{s}"),
            FittedSlots(s) => format!("layout-LP-slots-{s}"),
            Static => "layout-LP-static-8".into(),
        }
    }
}

pub(super) fn candidates(sweep: &str) -> Vec<Encoder> {
    let mut out = vec![Group(1), Lane(1), Lane(8)];
    for scales in [1, 8] {
        for lookahead in [1, 8, 32] {
            out.push(Pivot { scales, lookahead });
        }
    }
    out.extend([
        SortedPivot,
        Tile4(2),
        Tile4(4),
        Tile4(8),
        Tile4(16),
        Tile4(32),
        FixedSlots(4),
        FixedSlots(16),
        FixedSlots(32),
        CodebookSlots(1),
        CodebookSlots(8),
        CodebookSlots(16),
        CodebookSlots(32),
    ]);
    if sweep == "fixed" {
        out.retain(|m| !matches!(m, CodebookSlots(_)));
    }
    if matches!(sweep, "full" | "extended" | "lanes") {
        out.extend([Static, FittedSlots(16), FittedSlots(32)]);
    }
    if matches!(sweep, "extended" | "lanes") {
        out.extend([
            Tile1(8),
            Tile1(16),
            FixedSlots(64),
            Tile4(64),
            CodebookSlots(64),
            FittedSlots(64),
        ]);
    }
    if sweep == "lanes" {
        out.extend([Tile1(32), Tile1(64)]);
    }
    out
}

fn peaks(rows: &[Row]) -> [f64; 2] {
    let n = rows.len() / 2;
    array::from_fn(|side| {
        rows[side * n..(side + 1) * n]
            .iter()
            .flatten()
            .map(|x| x.abs())
            .fold(0., f64::max)
    })
}

fn slots<const S: usize>(method: Encoder, rows: &[Row], rng: &mut Rng, grids: &Grids) -> Vec<Row> {
    let (coins, digits): (Vec<_>, Vec<_>) = rows
        .iter()
        .map(|_| {
            let bits: [u64; G] = array::from_fn(|_| rng.next_word());
            (bits.map(Rng::unit), bits.map(coupling::slot_bits))
        })
        .unzip();
    // Fitted modes use exactly the predecessor's data-dependent layout and cap
    // selection. Their timed path avoids computing losses for reporting.
    if matches!(method, Static | FittedSlots(_)) {
        let case = Case {
            rows: rows.to_vec(),
            coins,
            slots: digits,
        };
        let fitted = layouts(&case, grids);
        return slot_draw::<S>(
            method,
            fitted.selected(&case),
            &case.coins,
            &case.slots,
            fitted.peaks,
            fitted.caps,
            grids,
        );
    }
    slot_draw::<S>(method, rows, &coins, &digits, peaks(rows), [128.; 2], grids)
}

fn slot_draw<const S: usize>(
    method: Encoder,
    data: &[Row],
    coins: &[[f64; G]],
    digits: &[[usize; G]],
    peak: [f64; 2],
    cap: [f64; 2],
    grids: &Grids,
) -> Vec<Row> {
    let n = data.len() / 2;
    let panels: Vec<_> = data
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let side = i / n;
            if matches!(method, FixedSlots(_) | Tile4(_) | Tile1(_)) {
                Brackets::new(r, peak[side], 8, grids).pool::<S>(r, &coins[i])
            } else {
                coupling::pool::<S>(grids, r, peak[side], cap[side], &coins[i])
            }
        })
        .collect();
    if S == 1 {
        return panels.into_iter().map(|p| p[0]).collect();
    }
    if matches!(method, Static) {
        assert_eq!(S, 8);
        let eight: &[[Row; 8]] = panels.as_flattened().as_chunks::<8>().0;
        return coupling::round_product(eight, n, digits).rows;
    }
    let draw = if matches!(method, Tile1(_)) {
        sequential::round_tiled::<S, 128>(&panels, &data[n..], digits)
    } else if matches!(method, Tile4(_)) {
        sequential::round_tiled::<S, 32>(&panels, &data[n..], digits)
    } else {
        sequential::round(&panels, &data[n..], digits)
    };
    draw.left.into_iter().chain(draw.right).collect()
}

pub(super) fn encode(method: Encoder, rows: &[Row], seed: u64, grids: &Grids) -> Vec<Row> {
    let mut rng = Rng(seed);
    let scales = match method {
        Group(k) | Lane(k) | Pivot { scales: k, .. } => k,
        SortedPivot => 1,
        slot_method => {
            let count = match slot_method {
                Static => 8,
                FixedSlots(s) | Tile4(s) | Tile1(s) | CodebookSlots(s) | FittedSlots(s) => s,
                _ => unreachable!(),
            };
            return match count {
                1 => slots::<1>(method, rows, &mut rng, grids),
                2 => slots::<2>(method, rows, &mut rng, grids),
                4 => slots::<4>(method, rows, &mut rng, grids),
                8 => slots::<8>(method, rows, &mut rng, grids),
                16 => slots::<16>(method, rows, &mut rng, grids),
                32 => slots::<32>(method, rows, &mut rng, grids),
                64 => slots::<64>(method, rows, &mut rng, grids),
                _ => unreachable!("unsupported slot count"),
            };
        }
    };
    let peak = peaks(rows);
    let n = rows.len() / 2;
    let brackets: Vec<_> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| Brackets::new(r, peak[i / n], scales, grids))
        .collect();
    if matches!(method, Pivot { .. } | SortedPivot) {
        let lookahead = match method {
            Pivot { lookahead, .. } => lookahead,
            _ => 1,
        };
        let stage = |inputs: &[Row], intervals: &[Brackets], opposite: &[Row], rng: &mut Rng| {
            let guide = Guide::new(opposite, inputs.len(), lookahead);
            inputs
                .iter()
                .zip(intervals)
                .map(|(r, b)| guide.draw(b, r, rng, lookahead, matches!(method, SortedPivot)))
                .collect::<Vec<_>>()
        };
        let mut a = stage(&rows[..n], &brackets[..n], &rows[n..], &mut rng);
        let b = stage(&rows[n..], &brackets[n..], &a, &mut rng);
        a.extend(b);
        a
    } else {
        brackets
            .iter()
            .zip(rows)
            .map(|(b, r)| b.independent(r, &mut rng, matches!(method, Group(_))))
            .collect()
    }
}
