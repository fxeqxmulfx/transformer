//! `bases DIR STEP`: in which basis the scores of a trained model are simplest.
//!
//! The scores' function `G(x, c, q)` of the quotient, the shift and the candidate, the mean of
//! the centered scores over the 96 pairs `(a, b)` of each quotient, and `R(x, c, q)`, the same
//! mean of the ledger's rest, are written in every product of three real orthonormal bases of
//! the functions of a remainder modulo 97, one for each coordinate: the additive waves (the
//! constant, then `cos` and `sin` of `2π m v / 97` for `m` from 1 to 48), the Dirichlet
//! characters (on `v ≠ 0` the constant, `(−1)^log v`, then `cos` and `sin` of `2π k log v / 96`
//! for `k` from 1 to 47, and the indicator of 0), and the values themselves. The coordinates are
//! `(x, c, q)` and four changes of them, each a bijection of the table: `(x, c, q − c)`,
//! `(x, c, q − x − c)`, `(x, c, (q − c)/x)` and `(x/c, c, q/c)`, left as they are where `x` or
//! `c` is 0. As every basis is orthonormal, each writing keeps the power; a basis suits a
//! function when few of its terms hold most of the power. For each writing it prints the shares
//! of the power in the largest 10, 100, 1,000 and 10,000 terms, and the largest terms of the
//! best writings.

use crate::Result;
use crate::analysis::{Parts, hidden_of, index, logs, run, shape_of, weights_of};
use crate::data::{Divide, inverses};
use crate::model::{self, P, Shape};
use serde_json::{Value, json};
use std::f64::consts::TAU;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

const N: usize = P - 1;

/// The three bases of one coordinate.
#[derive(Clone, Copy, PartialEq)]
enum Basis {
    Waves,
    Characters,
    Values,
}

impl Basis {
    const ALL: [Basis; 3] = [Basis::Waves, Basis::Characters, Basis::Values];

    fn letter(self) -> char {
        match self {
            Basis::Waves => 'W',
            Basis::Characters => 'C',
            Basis::Values => 'V',
        }
    }

    /// The 97 rows of the basis, each a function of `v` from 0 to 96, as a `P × P` matrix.
    fn matrix(self, log: &[usize]) -> Vec<f64> {
        let mut m = vec![0.0; P * P];
        match self {
            Basis::Values => (0..P).for_each(|v| m[v * P + v] = 1.0),
            Basis::Waves => {
                (0..P).for_each(|v| m[v] = 1.0 / (P as f64).sqrt());
                for f in 1..=N / 2 {
                    for v in 0..P {
                        let theta = TAU * (f * v % P) as f64 / P as f64;
                        m[(2 * f - 1) * P + v] = (2.0 / P as f64).sqrt() * theta.cos();
                        m[2 * f * P + v] = (2.0 / P as f64).sqrt() * theta.sin();
                    }
                }
            }
            Basis::Characters => {
                for v in 1..P {
                    m[v] = 1.0 / (N as f64).sqrt();
                    m[P + v] = if log[v].is_multiple_of(2) { 1.0 } else { -1.0 } / (N as f64).sqrt();
                    for k in 1..N / 2 {
                        let theta = TAU * (k * log[v] % N) as f64 / N as f64;
                        m[2 * k * P + v] = (2.0 / N as f64).sqrt() * theta.cos();
                        m[(2 * k + 1) * P + v] = (2.0 / N as f64).sqrt() * theta.sin();
                    }
                }
                m[N * P] = 1.0;
            }
        }
        m
    }

    /// The name of row `j` of the basis.
    fn term(self, j: usize) -> String {
        match (self, j) {
            (Basis::Values, _) => format!("={j}"),
            (Basis::Waves, 0) | (Basis::Characters, 0) => "1".into(),
            (Basis::Waves, _) => format!("{}{}", if j % 2 == 1 { "cosψ" } else { "sinψ" }, j.div_ceil(2)),
            (Basis::Characters, 1) => "χ48".into(),
            (Basis::Characters, N) => "δ0".into(),
            (Basis::Characters, _) => format!("{}{}", if j.is_multiple_of(2) { "cosχ" } else { "sinχ" }, j / 2),
        }
    }
}

/// A coordinate change: the cell `(x, c, q)` goes to `(i, j, l)`.
type Change = fn(usize, usize, usize, &[u32]) -> (usize, usize, usize);

const CHANGES: [(&str, Change); 5] = [
    ("(x, c, q)", |x, c, q, _| (x, c, q)),
    ("(x, c, q−c)", |x, c, q, _| (x, c, (q + P - c) % P)),
    ("(x, c, q−x−c)", |x, c, q, _| (x, c, (q + 2 * P - x - c) % P)),
    ("(x, c, (q−c)/x)", |x, c, q, inv| {
        (x, c, if x == 0 { (q + P - c) % P } else { (q + P - c) * inv[x] as usize % P })
    }),
    (
        "(x/c, c, q/c)",
        |x, c, q, inv| if c == 0 { (x, c, q) } else { (x * inv[c] as usize % P, c, q * inv[c] as usize % P) },
    ),
];

/// `t` with each line along `axis` multiplied by the matrix `m`.
fn apply(t: &[f64], m: &[f64], axis: usize) -> Vec<f64> {
    let stride = [P * P, P, 1][axis];
    let mut out = vec![0.0; P * P * P];
    for base in 0..P * P * P {
        if !(base / stride).is_multiple_of(P) {
            continue;
        }
        let line: Vec<f64> = (0..P).map(|v| t[base + v * stride]).collect();
        for j in 0..P {
            out[base + j * stride] = m[j * P..(j + 1) * P].iter().zip(&line).map(|(a, b)| a * b).sum();
        }
    }
    out
}

/// The terms kept of each writing, largest first.
const KEPT: usize = 10_000;

/// One writing: the coordinate change, the three bases, its power, and its largest terms.
struct Writing {
    change: usize,
    bases: [Basis; 3],
    total: f64,
    terms: Vec<(f64, usize)>,
}

/// Writes the table `t` of `(x, c, q)` in coordinate change `change` and the bases `bases`.
fn write(t: &[f64], inverse: &[u32], matrices: &[Vec<f64>; 3], change: usize, bases: [Basis; 3]) -> Writing {
    let mut moved = vec![0.0; P * P * P];
    for x in 0..P {
        for c in 0..P {
            for q in 0..P {
                let (i, j, l) = CHANGES[change].1(x, c, q, inverse);
                moved[(i * P + j) * P + l] = t[(x * P + c) * P + q];
            }
        }
    }
    for (axis, &b) in bases.iter().enumerate() {
        moved = apply(&moved, &matrices[Basis::ALL.iter().position(|&a| a == b).unwrap()], axis);
    }
    let total = moved.iter().map(|v| v * v).sum();
    let mut terms: Vec<(f64, usize)> = moved.iter().enumerate().map(|(i, v)| (v * v, i)).collect();
    terms.select_nth_unstable_by(KEPT, |a, b| b.0.total_cmp(&a.0));
    terms.truncate(KEPT);
    terms.sort_by(|a, b| b.0.total_cmp(&a.0));
    Writing { change, bases, total, terms }
}

/// Writes the table `t` of `(x, c, q)` in every coordinate change and every product of bases.
fn writings(t: &[f64], inverse: &[u32], matrices: &[Vec<f64>; 3]) -> Vec<Writing> {
    let jobs: Vec<(usize, [Basis; 3])> = (0..CHANGES.len())
        .flat_map(|change| {
            Basis::ALL.into_iter().flat_map(move |b0| {
                Basis::ALL.into_iter().flat_map(move |b1| Basis::ALL.into_iter().map(move |b2| (change, [b0, b1, b2])))
            })
        })
        .collect();
    let next = AtomicUsize::new(0);
    let done = Mutex::new(Vec::new());
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get()).min(32);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                while let Some(&(change, bases)) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let w = write(t, inverse, matrices, change, bases);
                    done.lock().unwrap().push(w);
                }
            });
        }
    });
    done.into_inner().unwrap()
}

/// The share of the power in the largest `n` terms, `n` at most [`KEPT`].
fn top(w: &Writing, n: usize) -> f64 {
    w.terms[..n].iter().map(|t| t.0).sum::<f64>() / w.total
}

fn report(name: &str, t: &[f64], inverse: &[u32], matrices: &[Vec<f64>; 3]) -> Value {
    let mut all = writings(t, inverse, matrices);
    all.sort_by(|a, b| top(b, 1000).total_cmp(&top(a, 1000)));
    println!("\n{name}: shares of the power in the largest 10 / 100 / 1,000 / 10,000 terms, best first");
    for w in &all {
        let letters: String = w.bases.iter().map(|b| b.letter()).collect();
        let shares: Vec<String> =
            [10, 100, 1000, 10000].iter().map(|&n| format!("{:5.1}%", 100.0 * top(w, n))).collect();
        println!("  {:17} {letters}  {}", CHANGES[w.change].0, shares.join(" "));
    }
    for w in all.iter().take(3) {
        let letters: String = w.bases.iter().map(|b| b.letter()).collect();
        let total = w.total;
        let names: Vec<String> = w.terms[..16]
            .iter()
            .map(|&(power, i)| {
                let (i0, i1, i2) = (i / (P * P), i / P % P, i % P);
                format!(
                    "{}·{}·{} {:.1}%",
                    w.bases[0].term(i0),
                    w.bases[1].term(i1),
                    w.bases[2].term(i2),
                    100.0 * power / total
                )
            })
            .collect();
        println!("  largest terms of {} {letters}: {}", CHANGES[w.change].0, names.join(", "));
    }
    let best = |n: usize| {
        let w = all.iter().max_by(|a, b| top(a, n).total_cmp(&top(b, n))).unwrap();
        json!({"coordinates": CHANGES[w.change].0, "bases": w.bases.iter().map(|b| b.letter()).collect::<String>(), "share": top(w, n)})
    };
    json!({"top1000": best(1000), "top10000": best(10000)})
}

pub fn bases(args: &[String]) -> Result<()> {
    let (dir, step, out) = match args {
        [dir, step] => (dir, step, None),
        [dir, step, out] => (dir, step, Some(out)),
        _ => return Err("usage: bases DIR STEP [OUT.json]".into()),
    };
    let (dir, step): (&Path, usize) = (Path::new(dir), step.parse()?);
    let (shape, seed) = shape_of(dir)?;
    let w = weights_of(dir, step, shape)?;
    let (log, inverse) = (logs(), inverses());
    let (_, scores) = run(&w, shape);
    let parts = Parts::new(&scores, &inverse, &log);
    let (mut g, mut r) = (vec![0.0; P * P * P], vec![0.0; P * P * P]);
    for a in 0..P {
        for b in 1..P {
            let x = a * inverse[b] as usize % P;
            for c in 0..P {
                let values = [a, b, c, x, (x + c) % P];
                for (q, &z) in scores[index(a, b, c) * P..][..P].iter().enumerate() {
                    let z = f64::from(z);
                    g[(x * P + c) * P + q] += z / N as f64;
                    r[(x * P + c) * P + q] += parts.of(values, q, z, &log)[8] / N as f64;
                }
            }
        }
    }
    let mut held = vec![false; P * N * P];
    for &[a, b, c, _] in &Divide::hiding(seed, hidden_of(dir)?).held {
        held[index(a as usize, b as usize, c as usize)] = true;
    }
    let needed = needs(&scores, &parts, &held, &r, &log, &inverse);
    let written = writes(&w, shape, &log, &inverse);
    let units = neurons(&w, shape, &log, &inverse);
    let matrices = Basis::ALL.map(|b| b.matrix(&log));
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let data = json!({
        "seed": seed,
        "step": step,
        "restShare": dot(&r, &r) / dot(&g, &g),
        "scoresWritings": report("G(x, c, q), the scores", &g, &inverse, &matrices),
        "restWritings": report("R(x, c, q), the ledger's rest", &r, &inverse, &matrices),
        "scoresLearned": ranks("G(x, c, q), the scores", &g, &inverse, &matrices),
        "restLearned": ranks("R(x, c, q), the ledger's rest", &r, &inverse, &matrices),
        "needs": needed,
        "writes": written,
        "units": units,
    });
    if let Some(out) = out {
        std::fs::write(out, format!("{}\n", serde_json::to_string(&data)?))?;
    }
    Ok(())
}

/// The eigenvalues and eigenvectors (rows) of the symmetric `P × P` matrix `m`, largest first,
/// by cyclic Jacobi rotations.
fn eigen(mut m: Vec<f64>) -> Vec<(f64, Vec<f64>)> {
    let mut v = vec![0.0; P * P];
    (0..P).for_each(|i| v[i * P + i] = 1.0);
    for _ in 0..60 {
        let off: f64 = (0..P)
            .flat_map(|i| (0..P).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| m[i * P + j] * m[i * P + j])
            .sum();
        let diag: f64 = (0..P).map(|i| m[i * P + i] * m[i * P + i]).sum();
        if off <= 1e-24 * diag {
            break;
        }
        for p in 0..P {
            for q in p + 1..P {
                let apq = m[p * P + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (m[q * P + q] - m[p * P + p]) / (2.0 * apq);
                let t = theta.signum().max(0.0).mul_add(2.0, -1.0) / (theta.abs() + (theta * theta + 1.0).sqrt());
                let (c, s) = (1.0 / (t * t + 1.0).sqrt(), t / (t * t + 1.0).sqrt());
                for k in 0..P {
                    let (mkp, mkq) = (m[k * P + p], m[k * P + q]);
                    m[k * P + p] = c * mkp - s * mkq;
                    m[k * P + q] = s * mkp + c * mkq;
                }
                for k in 0..P {
                    let (mpk, mqk) = (m[p * P + k], m[q * P + k]);
                    m[p * P + k] = c * mpk - s * mqk;
                    m[q * P + k] = s * mpk + c * mqk;
                }
                for k in 0..P {
                    let (vpk, vqk) = (v[p * P + k], v[q * P + k]);
                    v[p * P + k] = c * vpk - s * vqk;
                    v[q * P + k] = s * vpk + c * vqk;
                }
            }
        }
    }
    let mut pairs: Vec<(f64, Vec<f64>)> = (0..P).map(|i| (m[i * P + i], v[i * P..(i + 1) * P].to_vec())).collect();
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    pairs
}

/// The Gram matrix of the lines of `t` along `axis`: `Σ t[..i..] t[..j..]` over the other two
/// coordinates.
fn gram(t: &[f64], axis: usize) -> Vec<f64> {
    let stride = [P * P, P, 1][axis];
    let mut m = vec![0.0; P * P];
    for base in (0..P * P * P).filter(|base| (base / stride).is_multiple_of(P)) {
        let line: Vec<f64> = (0..P).map(|v| t[base + v * stride]).collect();
        for i in 0..P {
            for j in 0..P {
                m[i * P + j] += line[i] * line[j];
            }
        }
    }
    m
}

/// `f`'s largest terms in the waves and in the characters, with their shares of its power.
fn looks(f: &[f64], matrices: &[Vec<f64>; 3]) -> String {
    let total: f64 = f.iter().map(|v| v * v).sum();
    [Basis::Waves, Basis::Characters]
        .iter()
        .map(|&b| {
            let m = &matrices[Basis::ALL.iter().position(|&a| a == b).unwrap()];
            let mut terms: Vec<(f64, usize)> = (0..P)
                .map(|j| (m[j * P..(j + 1) * P].iter().zip(f).map(|(a, b)| a * b).sum::<f64>().powi(2) / total, j))
                .collect();
            terms.sort_by(|a, b| b.0.total_cmp(&a.0));
            terms[..3].iter().map(|&(s, j)| format!("{} {:.0}%", b.term(j), 100.0 * s)).collect::<Vec<_>>().join(" ")
        })
        .collect::<Vec<_>>()
        .join(" | ")
}

/// For each coordinate of each change, the shares of the power held by the best 1, 2, 4, …, 64
/// functions of that coordinate, the eigenvalues of its Gram matrix, and what the best three
/// look like in the waves and the characters.
fn ranks(name: &str, t: &[f64], inverse: &[u32], matrices: &[Vec<f64>; 3]) -> Value {
    let mut curves = serde_json::Map::new();
    println!(
        "\n{name}: shares of the power held by the best 1 / 2 / 4 / 8 / 16 / 32 / 64 functions of each coordinate"
    );
    for (change, (label, map)) in CHANGES.iter().enumerate().filter(|(i, _)| [0, 1, 3].contains(i)) {
        let mut moved = vec![0.0; P * P * P];
        for x in 0..P {
            for c in 0..P {
                for q in 0..P {
                    let (i, j, l) = map(x, c, q, inverse);
                    moved[(i * P + j) * P + l] = t[(x * P + c) * P + q];
                }
            }
        }
        let names: Vec<&str> = label.trim_matches(|ch| ch == '(' || ch == ')').split(", ").collect();
        for (axis, name) in names.iter().enumerate() {
            let pairs = eigen(gram(&moved, axis));
            let total: f64 = pairs.iter().map(|p| p.0).sum();
            let shares: Vec<String> = [1, 2, 4, 8, 16, 32, 64]
                .iter()
                .map(|&r| format!("{:5.1}%", 100.0 * pairs[..r].iter().map(|p| p.0).sum::<f64>() / total))
                .collect();
            println!("  {label:17} {name:7} {}", shares.join(" "));
            if change == 0 {
                let curve: Vec<f64> = [1, 2, 4, 8, 16, 32, 64]
                    .iter()
                    .map(|&r| pairs[..r].iter().map(|p| p.0).sum::<f64>() / total)
                    .collect();
                curves.insert((*name).to_string(), json!(curve));
            }
            if change == 0 {
                for (i, (value, f)) in pairs.iter().take(3).enumerate() {
                    println!("      function {} ({:.1}%): {}", i + 1, 100.0 * value / total, looks(f, matrices));
                }
            }
        }
    }
    Value::Object(curves)
}

/// What the scores need: on the hidden half, the accuracy and mean loss of the scores with
/// parts of the ledger taken away, and where the rest's power lies, by how far the candidate's
/// score is below the answer's.
fn needs(scores: &[f32], parts: &Parts, held: &[bool], r: &[f64], log: &[usize], inverse: &[u32]) -> Value {
    const VARIANTS: [&str; 6] = [
        "the scores",
        "less the rest",
        "less R(x, c, q)",
        "less the parts of a, b, c, x, s",
        "less the Dirichlet part",
        "clock and rest",
    ];
    let (mut right, mut loss) = ([0usize; 6], [0f64; 6]);
    let (mut count, mut bands, mut cells) = (0usize, [0f64; 4], [0usize; 4]);
    for a in 0..P {
        for b in 1..P {
            let x = a * inverse[b] as usize % P;
            for c in (0..P).filter(|&c| held[index(a, b, c)]) {
                let (s, values) = ((x + c) % P, [a, b, c, x, (x + c) % P]);
                count += 1;
                let mut variants = [[0f64; P]; 6];
                for (q, &z) in scores[index(a, b, c) * P..][..P].iter().enumerate() {
                    let z = f64::from(z);
                    let p = parts.of(values, q, z, log);
                    variants[0][q] = z;
                    variants[1][q] = z - p[8];
                    variants[2][q] = z - r[(x * P + c) * P + q];
                    variants[3][q] = z - p[3..8].iter().sum::<f64>();
                    variants[4][q] = z - p[1];
                    variants[5][q] = p[0] + p[8];
                }
                for (v, z) in variants.iter().enumerate() {
                    let top = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let total: f64 = z.iter().map(|z| (z - top).exp()).sum();
                    loss[v] += top + total.ln() - z[s];
                    right[v] += usize::from((0..P).all(|q| q == s || z[q] < z[s]));
                }
                for q in (0..P).filter(|&q| q != s) {
                    let below = variants[0][s] - variants[0][q];
                    let band = [5.0, 10.0, 20.0].iter().position(|&t| below < t).unwrap_or(3);
                    let rest = variants[0][q] - variants[1][q];
                    bands[band] += rest * rest;
                    cells[band] += 1;
                }
            }
        }
    }
    println!("\nOn the {count} hidden triples: accuracy and mean loss");
    for (v, name) in VARIANTS.iter().enumerate() {
        println!("  {name:32} {:7.3}%  {:.4}", 100.0 * right[v] as f64 / count as f64, loss[v] / count as f64);
    }
    let total: f64 = bands.iter().sum();
    let all: usize = cells.iter().sum();
    println!("  the rest's power on the wrong candidates, by how far below the answer they score:");
    for (i, name) in ["under 5", "5 to 10", "10 to 20", "20 or more"].iter().enumerate() {
        println!(
            "    {name:10} {:5.1}% of the power on {:5.2}% of the cells",
            100.0 * bands[i] / total,
            100.0 * cells[i] as f64 / all as f64
        );
    }
    json!({
        "variants": VARIANTS,
        "accuracy": right.iter().map(|&r| r as f64 / count as f64).collect::<Vec<_>>(),
        "loss": loss.iter().map(|l| l / count as f64).collect::<Vec<_>>(),
        "bands": {"below": [5, 10, 20], "power": bands.iter().map(|b| b / total).collect::<Vec<_>>(), "cells": cells.iter().map(|&c| c as f64 / all as f64).collect::<Vec<_>>()},
    })
}

/// The rest of a function `G(x, c, q)`: `G` less the parts read from `G` itself, the clock
/// `F(q − x − c)`, the Dirichlet part `D(n)` by notch, the bias `h(q)`, and the parts
/// `C(c, q)`, `X(x, q)` and `S(x + c, q)` less the bias (`S` less the clock too). Linear in `G`.
fn rest_of(g: &[f64], log: &[usize]) -> Vec<f64> {
    let at = |x: usize, c: usize, q: usize| g[(x * P + c) * P + q];
    let cells = (P * P) as f64;
    let (mut clock, mut bias) = (vec![0.0; P], vec![0.0; P]);
    let (mut cpart, mut xpart, mut spart) = (vec![0.0; P * P], vec![0.0; P * P], vec![0.0; P * P]);
    for x in 0..P {
        for c in 0..P {
            for q in 0..P {
                let v = at(x, c, q);
                clock[(q + 2 * P - x - c) % P] += v / cells;
                bias[q] += v / cells;
                cpart[c * P + q] += v / P as f64;
                xpart[x * P + q] += v / P as f64;
                spart[(x + c) % P * P + q] += v / P as f64;
            }
        }
    }
    for v in 0..P {
        for q in 0..P {
            cpart[v * P + q] -= bias[q];
            xpart[v * P + q] -= bias[q];
            spart[v * P + q] -= bias[q] + clock[(q + P - v) % P];
        }
    }
    let notch = |x: usize, c: usize, q: usize| {
        let y = (q + P - c) % P;
        match (x, y) {
            (0, 0) => 0,
            (0, _) | (_, 0) => N,
            _ => (log[y] + N - log[x]) % N,
        }
    };
    let (mut dirichlet, mut count) = (vec![0.0; N + 1], vec![0.0; N + 1]);
    for x in 0..P {
        for c in 0..P {
            for q in 0..P {
                let n = notch(x, c, q);
                dirichlet[n] += at(x, c, q) - clock[(q + 2 * P - x - c) % P];
                count[n] += 1.0;
            }
        }
    }
    dirichlet.iter_mut().zip(&count).for_each(|(d, n)| *d /= n);
    let mut rest = vec![0.0; P * P * P];
    for x in 0..P {
        for c in 0..P {
            for q in 0..P {
                let parts = clock[(q + 2 * P - x - c) % P]
                    + dirichlet[notch(x, c, q)]
                    + bias[q]
                    + cpart[c * P + q]
                    + xpart[x * P + q]
                    + spart[(x + c) % P * P + q];
                rest[(x * P + c) * P + q] = at(x, c, q) - parts;
            }
        }
    }
    rest
}

/// Each write's share of the scores' function `G(x, c, q)` and of its rest: the scores are the
/// final stream at `c` against the rows, so they split exactly into the table row of `c` and the
/// sixteen writes; a write's share is its covariance with the whole over the whole's power.
fn writes(w: &[f64], shape: Shape, log: &[usize], inverse: &[u32]) -> Value {
    let rows = model::rows(w, shape);
    let count = 2 * shape.layers + 1;
    let next = AtomicUsize::new(0);
    let sums = Mutex::new(vec![vec![0.0; P * P * P]; count]);
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut local = vec![vec![0.0; P * P * P]; count];
                loop {
                    let a = next.fetch_add(1, Ordering::Relaxed);
                    if a >= P {
                        break;
                    }
                    for (b, &inv) in inverse.iter().enumerate().skip(1) {
                        let x = a * inv as usize % P;
                        for c in 0..P {
                            let t = model::trace(w, shape, &[a as u32, b as u32, c as u32]);
                            for i in 0..count {
                                let part: Vec<f64> = if i == 0 {
                                    t.states[0][2].clone()
                                } else {
                                    t.states[i][2].iter().zip(&t.states[i - 1][2]).map(|(n, o)| n - o).collect()
                                };
                                let z = model::scores(&rows, &part);
                                let mean = z.iter().sum::<f64>() / P as f64;
                                let cell = &mut local[i][(x * P + c) * P..][..P];
                                cell.iter_mut().zip(&z).for_each(|(o, z)| *o += (z - mean) / N as f64);
                            }
                        }
                    }
                }
                let mut all = sums.lock().unwrap();
                all.iter_mut().zip(&local).for_each(|(a, l)| a.iter_mut().zip(l).for_each(|(a, l)| *a += l));
            });
        }
    });
    let parts = sums.into_inner().unwrap();
    let whole: Vec<f64> = (0..P * P * P).map(|i| parts.iter().map(|p| p[i]).sum()).collect();
    let rests: Vec<Vec<f64>> = parts.iter().map(|p| rest_of(p, log)).collect();
    let rest: Vec<f64> = (0..P * P * P).map(|i| rests.iter().map(|r| r[i]).sum()).collect();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let (gg, rr) = (dot(&whole, &whole), dot(&rest, &rest));
    println!(
        "\nThe writes at c: share of G(x, c, q) / share of its rest / the write's own rest over its power (the rest is {:.1}% of G)",
        100.0 * rr / gg
    );
    let mut rowsout = Vec::new();
    for i in 0..count {
        let name = if i == 0 {
            "table row of c".to_string()
        } else {
            format!("{} {}", if i % 2 == 1 { "attention" } else { "FFN" }, i.div_ceil(2))
        };
        let own = dot(&rests[i], &rests[i]) / dot(&parts[i], &parts[i]).max(1e-300);
        println!(
            "  {name:15} {:6.1}%  {:6.1}%  {:6.1}%",
            100.0 * dot(&parts[i], &whole) / gg,
            100.0 * dot(&rests[i], &rest) / rr,
            100.0 * own
        );
        rowsout.push(json!({"write": name, "scores": dot(&parts[i], &whole) / gg, "rest": dot(&rests[i], &rest) / rr, "own": own}));
    }
    json!({"restShare": rr / gg, "writes": rowsout})
}

/// The largest share of `f`'s centered power in one frequency of the waves and of the
/// characters, each with its mirror: `(m, share, k, share)`.
fn best_frequencies(f: &[f64], log: &[usize]) -> (usize, f64, usize, f64) {
    let mean = f.iter().sum::<f64>() / P as f64;
    let total: f64 = f.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>().max(1e-300);
    let power = |values: &mut dyn Iterator<Item = (f64, f64)>| {
        let (mut re, mut im) = (0.0, 0.0);
        for (theta, v) in values {
            re += v * theta.cos();
            im += v * theta.sin();
        }
        re * re + im * im
    };
    let wave = (1..=N / 2)
        .map(|m| {
            (m, 2.0 * power(&mut (0..P).map(|v| (TAU * (m * v % P) as f64 / P as f64, f[v] - mean))) / P as f64 / total)
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    let character = (1..=N / 2)
        .map(|k| {
            (
                k,
                if k == N / 2 { 1.0 } else { 2.0 }
                    * power(&mut (1..P).map(|v| (TAU * (k * log[v] % N) as f64 / N as f64, f[v] - mean)))
                    / N as f64
                    / total,
            )
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    (wave.0, wave.1, character.0, character.1)
}

/// The units of the last feed-forward layer at `c`: how much of each unit's input is a function
/// of `x` plus a function of `c`, in which basis those two functions are simplest, and the
/// unit's share of the last layer's write to the scores and to their rest.
fn neurons(w: &[f64], shape: Shape, log: &[usize], inverse: &[u32]) -> Value {
    let (d, ffn, l) = (shape.width, shape.ffn, shape.layers - 1);
    let up = &w[shape.up(l)..shape.up(l) + ffn * d];
    let down = &w[shape.down(l)..shape.down(l) + d * ffn];
    let rows = model::rows(w, shape);
    // Each unit's score through the normalized write is its activation over the write's root mean
    // square, `α(x, c)` on the mean over the pairs, times `v(q)`, its column of Down against the
    // rows, centered: one function of (x, c) times one of q.
    let v: Vec<Vec<f64>> = (0..ffn)
        .map(|u| {
            let column: Vec<f64> = (0..d).map(|j| shape.gamma() * down[j * ffn + u]).collect();
            let z = model::scores(&rows, &column);
            let mean = z.iter().sum::<f64>() / P as f64;
            z.iter().map(|z| z - mean).collect()
        })
        .collect();
    let next = AtomicUsize::new(0);
    let empty = || (vec![0.0; ffn * P * P], vec![0.0; ffn * P * P], vec![0.0; ffn * P * P]);
    let total = Mutex::new(empty());
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get()).min(24);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let (mut pre, mut pre2, mut scores) = empty();
                loop {
                    let a = next.fetch_add(1, Ordering::Relaxed);
                    if a >= P {
                        break;
                    }
                    for (b, &inv) in inverse.iter().enumerate().skip(1) {
                        let x = a * inv as usize % P;
                        for c in 0..P {
                            let t = model::trace(w, shape, &[a as u32, b as u32, c as u32]);
                            let input = &t.states[2 * l + 1][2];
                            let act = &t.units[l][2];
                            let out: Vec<f64> =
                                (0..d).map(|j| (0..ffn).map(|u| down[j * ffn + u] * act[u]).sum()).collect();
                            let rms = (out.iter().map(|v| v * v).sum::<f64>() / d as f64 + 1e-12).sqrt();
                            for u in 0..ffn {
                                let p: f64 = up[u * d..(u + 1) * d].iter().zip(input).map(|(a, b)| a * b).sum();
                                pre[u * P * P + x * P + c] += p / N as f64;
                                pre2[u * P * P + x * P + c] += p * p / N as f64;
                                scores[u * P * P + x * P + c] += act[u] / rms / N as f64;
                            }
                        }
                    }
                }
                let mut all = total.lock().unwrap();
                all.0.iter_mut().zip(&pre).for_each(|(a, b)| *a += b);
                all.1.iter_mut().zip(&pre2).for_each(|(a, b)| *a += b);
                all.2.iter_mut().zip(&scores).for_each(|(a, b)| *a += b);
            });
        }
    });
    let (pre, pre2, alpha) = total.into_inner().unwrap();
    let unit = |u: usize| -> Vec<f64> { (0..P * P * P).map(|i| alpha[u * P * P + i / P] * v[u][i % P]).collect() };
    let whole: Vec<f64> =
        (0..P * P * P).map(|i| (0..ffn).map(|u| alpha[u * P * P + i / P] * v[u][i % P]).sum()).collect();
    let rest = rest_of(&whole, log);
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let (ww, rr) = (dot(&whole, &whole), dot(&rest, &rest));
    println!("\nThe last feed-forward write alone: its rest is {:.1}% of its power", 100.0 * rr / ww);
    let mut rowsout = Vec::new();
    let (mut additive_sum, mut quotient_sum, mut variance_sum) = (0.0, 0.0, 0.0);
    for u in 0..ffn {
        let cell = |x: usize, c: usize| pre[u * P * P + x * P + c];
        let mean = (0..P * P).map(|i| pre[u * P * P + i]).sum::<f64>() / (P * P) as f64;
        let fx: Vec<f64> = (0..P).map(|x| (0..P).map(|c| cell(x, c)).sum::<f64>() / P as f64 - mean).collect();
        let gc: Vec<f64> = (0..P).map(|c| (0..P).map(|x| cell(x, c)).sum::<f64>() / P as f64 - mean).collect();
        let cells: f64 =
            (0..P).flat_map(|x| (0..P).map(move |c| (x, c))).map(|(x, c)| (cell(x, c) - mean).powi(2)).sum();
        let left: f64 = (0..P)
            .flat_map(|x| (0..P).map(move |c| (x, c)))
            .map(|(x, c)| (cell(x, c) - mean - fx[x] - gc[c]).powi(2))
            .sum();
        // The variance over the triples, of which `cells` is the part that is a function of (x, c).
        let triples: f64 = (0..P * P).map(|i| pre2[u * P * P + i]).sum::<f64>() - (P * P) as f64 * mean * mean;
        additive_sum += cells - left;
        quotient_sum += cells;
        variance_sum += triples;
        let (fm, fw, fk, fc) = best_frequencies(&fx, log);
        let (gm, gw, gk, gcs) = best_frequencies(&gc, log);
        let fpow: f64 = fx.iter().map(|v| v * v).sum::<f64>() * P as f64;
        let gpow: f64 = gc.iter().map(|v| v * v).sum::<f64>() * P as f64;
        let g = unit(u);
        rowsout.push((
            dot(&rest_of(&g, log), &rest) / rr,
            dot(&g, &whole) / ww,
            (cells - left) / cells.max(1e-300),
            fpow / cells.max(1e-300),
            gpow / cells.max(1e-300),
            (fm, fw, fk, fc),
            (gm, gw, gk, gcs),
        ));
    }
    println!(
        "\nThe {ffn} units of FFN {}: of their inputs' variance over the triples, {:.1}% is a function of (x, c) and {:.1}% a function of x plus a function of c",
        l + 1,
        100.0 * quotient_sum / variance_sum,
        100.0 * additive_sum / variance_sum
    );
    rowsout.sort_by(|a, b| b.0.total_cmp(&a.0));
    let top_rest: f64 = rowsout[..16].iter().map(|r| r.0).sum();
    println!(
        "  the 16 units that carry most of the rest carry {:.1}% of it; units by their share of the rest:",
        100.0 * top_rest
    );
    println!(
        "    rest    scores  additive  f(x) / g(c) of the input   f(x): best wave, best character   g(c): best wave, best character"
    );
    for r in rowsout.iter().take(12) {
        println!(
            "    {:5.1}%  {:5.1}%  {:5.1}%    {:4.0}% / {:4.0}%            ψ{} {:.0}%, χ{} {:.0}%                   ψ{} {:.0}%, χ{} {:.0}%",
            100.0 * r.0,
            100.0 * r.1,
            100.0 * r.2,
            100.0 * r.3,
            100.0 * r.4,
            r.5.0,
            100.0 * r.5.1,
            r.5.2,
            100.0 * r.5.3,
            r.6.0,
            100.0 * r.6.1,
            r.6.2,
            100.0 * r.6.3
        );
    }
    json!({
        "lastRest": rr / ww,
        "quotient": quotient_sum / variance_sum,
        "additive": additive_sum / variance_sum,
        "top16": top_rest,
        "columns": ["rest", "scores", "additive", "xWave", "xCharacter", "cWave", "cCharacter"],
        "units": rowsout.iter().map(|r| json!([r.0, r.1, r.2, r.5.1, r.5.3, r.6.1, r.6.3])).collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_basis_is_orthonormal() {
        let log = logs();
        for b in Basis::ALL {
            let m = b.matrix(&log);
            for i in 0..P {
                for j in 0..P {
                    let dot: f64 = (0..P).map(|v| m[i * P + v] * m[j * P + v]).sum();
                    assert!(
                        (dot - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12,
                        "{} rows {i} and {j}: {dot}",
                        b.letter()
                    );
                }
            }
        }
    }

    #[test]
    fn an_additive_clock_is_simple_in_waves_after_the_shift() {
        let (log, inverse) = (logs(), inverses());
        let clock: Vec<f64> = (0..P * P * P)
            .map(|i| if (i % P + 2 * P - i / (P * P) - i / P % P).is_multiple_of(P) { 1.0 } else { 0.0 })
            .collect();
        let all = writings(&clock, &inverse, &Basis::ALL.map(|b| b.matrix(&log)));
        let best = all.iter().find(|w| w.change == 2 && w.bases[2] == Basis::Values).unwrap();
        assert!((top(best, P * P) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn eigen_finds_eigenpairs() {
        let m: Vec<f64> = (0..P * P).map(|i| 1.0 / (1.0 + (i / P).abs_diff(i % P) as f64)).collect();
        let pairs = eigen(m.clone());
        let trace: f64 = (0..P).map(|i| m[i * P + i]).sum();
        assert!((pairs.iter().map(|p| p.0).sum::<f64>() - trace).abs() < 1e-9);
        for (value, v) in pairs.iter().take(5) {
            let residual: f64 =
                (0..P).map(|i| ((0..P).map(|j| m[i * P + j] * v[j]).sum::<f64>() - value * v[i]).powi(2)).sum();
            assert!(residual.sqrt() < 1e-9, "{value}: {residual}");
        }
    }

    /// The baselines the note gives for noise: the largest 1,000 and 10,000 of 97³ terms hold
    /// about 1.4% and 9% of its power, the best 32 learned functions of one coordinate about 37%
    /// (the Marchenko–Pastur law with ratio 97 / 97²).
    #[test]
    fn noise_has_the_baselines_of_the_note() {
        let noise: Vec<f64> = crate::data::Random(7).normals(P * P * P, 1.0).into_iter().map(f64::from).collect();
        let total: f64 = noise.iter().map(|z| z * z).sum();
        let mut powers: Vec<f64> = noise.iter().map(|z| z * z).collect();
        powers.sort_by(|a, b| b.total_cmp(a));
        let largest = |n: usize| powers[..n].iter().sum::<f64>() / total;
        assert!((largest(1000) - 0.0137).abs() < 0.002, "{}", largest(1000));
        assert!((largest(10000) - 0.0906).abs() < 0.004, "{}", largest(10000));
        let pairs = eigen(gram(&noise, 1));
        let best = pairs[..32].iter().map(|p| p.0).sum::<f64>() / pairs.iter().map(|p| p.0).sum::<f64>();
        assert!((best - 0.369).abs() < 0.01, "{best}");
    }
}
