//! The six tasks of Xu (2026, §2.1), shared by the two programs of this experiment.

/// A task: its name and `f(a, b, p)`, the answer for operands `a, b < p`.
pub type Task = (&'static str, fn(usize, usize, usize) -> usize);

/// The six tasks, in the paper's order; the first four grok there.
pub const TASKS: [Task; 6] = [
    ("a + b", |a, b, p| (a + b) % p),
    ("a − b", |a, b, p| (a + p - b) % p),
    ("a b", |a, b, p| a * b % p),
    ("a² + b²", |a, b, p| (a * a + b * b) % p),
    ("a² + a b + b²", |a, b, p| (a * a + a * b + b * b) % p),
    ("a³ + a b", |a, b, p| (a * a % p * a + a * b) % p),
];
