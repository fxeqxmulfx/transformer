#![forbid(unsafe_code)]

mod additive_spectrum;
mod big;
mod cert;
mod comparison;
mod coverage;
mod data;
mod discovery;
mod edge;
mod grid;
mod harmonics;
mod initialization;
mod kernels;
mod mechanism;
mod model;
mod radius;
mod rows;
mod search;
mod sensitivity;
mod smoothness;
mod train;

use kernite_cpu::{SPIN, launch};
use kernite_graph_engine::{Engine, nodes};
use std::error::Error;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use train::*;

type Outcome<Value = ()> = Result<Value, Box<dyn Error + Send + Sync>>;

/// Runs `task(0), task(1), ...` until one gives false or `tasks` are taken, on a place per NUMA node.
pub fn on_engine(tasks: u64, task: impl Fn(u64) -> bool + Send + Sync + 'static) -> Outcome {
    let mut e = Engine::on(nodes::<2>()?, SPIN)?;
    let (next, task) = (Arc::new(AtomicU64::new(0)), Arc::new(task));
    let mut taken = e.graph.memory(vec![0u64; e.cpus.len()])?;
    for (p, cpu) in e.cpus.into_iter().enumerate() {
        let threads = e.nodes[p].cpus().len();
        let (next, task) = (next.clone(), task.clone());
        cpu.call(&mut e.graph, taken.part_mut(p..p + 1), move |count| {
            let mine = AtomicU64::new(0);
            launch(cpu.grid(threads, 1), |_| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= tasks || !task(i) {
                        break;
                    }
                    mine.fetch_add(1, Ordering::Relaxed);
                }
            })?;
            count[0] = mine.into_inner();
            Ok::<(), kernite_cpu::Error>(())
        });
    }
    e.run()?;
    Ok(())
}

fn list<T: std::str::FromStr>(args: &[String], key: &str, default: &str) -> Vec<T> {
    let find = |a: &String| a.strip_prefix(&format!("{key}=")).map(str::to_string);
    let text = args.iter().find_map(find).unwrap_or(default.to_string());
    text.split(',').map(|v| v.parse().unwrap_or_else(|_| panic!("cannot read {key}={v}"))).collect()
}

/// `key=v1,v2,...` arguments; the sweep is their Cartesian product.
fn configs(args: &[String]) -> Vec<Cfg> {
    let mut out = vec![Cfg::default()];
    let mut by = |key: &str, default: &str, set: &dyn Fn(&mut Cfg, &str)| {
        let values: Vec<String> = list(args, key, default);
        out = out
            .iter()
            .flat_map(|c| {
                values.iter().map(|v| {
                    let mut c = c.clone();
                    set(&mut c, v);
                    c
                })
            })
            .collect();
    };
    by("d", "12", &|c, v| c.d = v.parse().unwrap());
    by("depth", "8", &|c, v| c.depth = v.parse().unwrap());
    by("seed", "11", &|c, v| {
        c.split = v.parse().unwrap();
        c.seed = c.split;
    });
    by("budget", "6000", &|c, v| c.budget = v.parse().unwrap());
    by("schedule", "wsd", &|c, v| c.schedule = v.to_string());
    by("peak", "0.12", &|c, v| c.peak = v.parse().unwrap());
    by("b1", "0.9", &|c, v| c.b1 = v.parse().unwrap());
    by("b2", "0.95", &|c, v| c.b2 = v.parse().unwrap());
    by("eps", "1e-8", &|c, v| c.eps = v.parse().unwrap());
    by("wd", "1e-4", &|c, v| c.wdf = v.parse().unwrap());
    by("wde", "1e-4", &|c, v| c.wde = v.parse().unwrap());
    out
}

/// Train each configuration to its first perfect held-out score or its budget.
fn sweep(list: Vec<Cfg>) -> Outcome {
    on_engine(list.len() as u64, move |i| {
        let c = &list[i as usize];
        let mut r = Run::new(c);
        let first = r.first_perfect(|_, _| true);
        let (a, b, m) = r.score();
        println!("{c} first={first:?} train={a} held={b} margin={m:.3}");
        true
    })
}

/// Largest coordinate distance between a run and a copy moved by `delta`.
fn growth(c: &Cfg, delta: f64, every: usize) {
    let (mut a, mut b) = (Run::new(c), Run::new(c));
    for (i, x) in b.w.iter_mut().enumerate() {
        *x += if i % 2 == 0 { delta } else { -delta };
    }
    for t in 1..=c.budget {
        a.step();
        b.step();
        if t % every == 0 {
            let dist = a.w.iter().zip(&b.w).fold(0f64, |m, (x, y)| m.max((x - y).abs()));
            println!("t={t} dist={dist:.3e}");
            if dist > 1e-3 {
                break;
            }
        }
    }
}

fn main() -> Outcome {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("compare") => comparison::run(&args),
        Some("kl0") => comparison::audit(&args),
        Some("verify-solutions") => comparison::verify_solutions(&args),
        Some("match-loss") => comparison::match_loss(&args),
        Some("basis-growth") => comparison::basis_growth(&args),
        Some("solution-set") => comparison::solution_set(&args),
        Some("verify-rates") => comparison::verify_rates(&args[1..]),
        Some("split-coverage") => coverage::report(&args),
        Some("split-correlation") => coverage::correlation::report(&args),
        Some("additive-spectrum") => additive_spectrum::report(&args),
        Some("smoothness") => smoothness::run(&args),
        Some("sweep") => sweep(configs(&args)),
        Some("growth") => {
            growth(&configs(&args)[0], list(&args, "delta", "1e-14")[0], list(&args, "every", "50")[0]);
            Ok(())
        }
        Some("edge") => {
            let c = &configs(&args)[0];
            edge::report(c, list(&args, "until", "467")[0], list(&args, "lanczos", "40")[0], &list(&args, "rows", "0"));
            Ok(())
        }
        Some("sensitivity") => {
            sensitivity::report(&configs(&args)[0], &list(&args, "at", "2,10,50,150,250,300,350,420,466"));
            Ok(())
        }
        Some("radius") => {
            radius::report(&configs(&args)[0], list(&args, "every", "25")[0], list::<String>(&args, "pairing", "group")[0] == "coordinate");
            Ok(())
        }
        Some("cert") => {
            let p: usize = list(&args, "p", "0")[0];
            let dir = list::<String>(&args, "dir", "runs/cert")[0].clone();
            let until = list(&args, "until", "467")[0];
            cert::run(list(&args, "seed", "421")[0], &dir, (p > 0).then_some(p), until, list(&args, "every", "1")[0])
        }
        Some("wrong") => cert::wrong(list(&args, "seed", "421")[0], &list::<String>(&args, "dir", "runs/cert")[0]),
        Some("harmonics") => harmonics::run(
            list(&args, "seed", "421")[0],
            &list::<String>(&args, "dir", "runs/cert")[0],
            list(&args, "select", "465")[0],
            &list(&args, "steps", "465,466,467"),
        ),
        Some("mechanism") => mechanism::run(
            list(&args, "seed", "421")[0],
            &list::<String>(&args, "dir", "runs/cert")[0],
            &list(&args, "steps", "0,100,200,300,350,400,430,450,465,466,467"),
            list(&args, "reference", "467")[0],
            list(&args, "controls", "true")[0],
            list(&args, "updates", "false")[0],
        ),
        Some("search") => search::search(&args),
        Some("rare-splits") => search::rare_splits(&args),
        Some("initial-radius") => search::initial_radius(&args),
        Some("initial-groups") => initialization::report(&args),
        Some("discovery") => {
            let seed = list(&args, "seed", "421")[0];
            let growth = match list::<String>(&args, "growth", "none")[0].as_str() {
                "none" => None,
                "radial" => Some(discovery::Growth::Radial),
                "initial" => Some(discovery::Growth::Initial(seed)),
                "grid" => Some(discovery::Growth::Grid { seed, export: list(&args, "export", "false")[0] }),
                "margin" => Some(discovery::Growth::Margin {
                    seed,
                    witness: list(&args, "witness", "300")[0],
                    validate: list(&args, "validate", "false")[0],
                }),
                "transport" => Some(discovery::Growth::Transport(discovery::TransportOptions {
                    seed,
                    witness: list(&args, "witness", "300")[0],
                    fraction: list(&args, "fraction", "0.25")[0],
                    validate: list(&args, "validate", "false")[0],
                })),
                "affine" => Some(discovery::Growth::Affine(discovery::AffineOptions {
                    seed,
                    refresh: list(&args, "refresh", "20")[0],
                    check: if args.iter().any(|arg| arg.starts_with("check=")) {
                        list(&args, "check", "")
                    } else {
                        Vec::new()
                    },
                    approximation: match list::<String>(&args, "approx", "both")[0].as_str() {
                        "both" => model::Approximation::Both,
                        "logits" => model::Approximation::Logits,
                        "pullback" => model::Approximation::Pullback,
                        "masks" => model::Approximation::Masks,
                        "smooth-pullback" => model::Approximation::SmoothPullback,
                        _ => return Err("approx must be both, logits, pullback, masks or smooth-pullback".into()),
                    },
                })),
                _ => return Err("growth must be none, radial, initial, affine, margin, transport or grid".into()),
            };
            let last = match growth {
                Some(discovery::Growth::Affine(_)) => "20",
                Some(
                    discovery::Growth::Grid { .. } | discovery::Growth::Margin { .. } | discovery::Growth::Transport(_),
                ) => "300",
                _ => "467",
            };
            discovery::run(
                &list::<String>(&args, "dir", "runs/cert")[0],
                list(&args, "from", "0")[0]..=list(&args, "to", last)[0],
                list::<bool>(&args, "pressure", "false")[0].then_some(seed),
                list(&args, "damping", "false")[0],
                list(&args, "tangent", "false")[0],
                growth,
            )
        }
        Some("fast") => search::fast(&args),
        _ => Err(
            "usage: capri-nano compare|kl0|verify-solutions|match-loss|basis-growth|solution-set|verify-rates|initial-radius|initial-groups|rare-splits|split-coverage|split-correlation|additive-spectrum|smoothness|sweep|search|fast|growth|radius|sensitivity|edge|cert|wrong|harmonics|mechanism|discovery key=value..."
                .into(),
        ),
    }
}
