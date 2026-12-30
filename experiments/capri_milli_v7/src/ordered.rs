//! Ordered adjoints for the shared gradients that otherwise use atomic adds.
//! Reuse these two scratch ranges only after a complete reduction on the stream.
use crate::{
    device::{Command, kernel},
    dimensions::{ROWS, SAMPLES, VOCABULARY},
    model::{SCRATCH, WIDTH},
};

const GROUP: usize = 32;
pub const VALUES: usize = SCRATCH;
const PARTIALS: usize = VALUES + ROWS * WIDTH;
pub const END: usize = PARTIALS + ROWS / GROUP * VOCABULARY * WIDTH;

fn finish(destination: usize, columns: usize, groups: usize) -> Command {
    assert_eq!(columns % 4, 0);
    assert!(PARTIALS + groups * columns <= END);
    kernel("sum_groups", &[], columns / 4, &[PARTIALS, destination], &[columns as u32, groups as u32])
}

fn reduce(input: usize, destination: usize, rows: usize, columns: usize) -> [Command; 2] {
    let groups = rows / GROUP;
    assert_eq!(rows % GROUP, 0);
    assert_eq!(groups * columns % 128, 0);
    assert!(input >= VALUES && input + rows * columns <= PARTIALS);
    [
        kernel("sum_rows", &[], groups * columns / 128, &[input, PARTIALS], &[columns as u32]),
        finish(destination, columns, groups),
    ]
}

pub fn classifier(table_gradient: usize) -> [Command; 2] {
    reduce(VALUES, table_gradient, SAMPLES, 5 * WIDTH)
}

/// Commands in execution order. The planner reverses the adjoint list once.
pub fn adjoint(
    name: &str,
    instance: &[usize],
    blocks: usize,
    addresses: &[usize],
    scalars: &[u32],
) -> Option<Vec<Command>> {
    match (name, instance) {
        ("embedding", []) => {
            let &[tokens, _, _, gradient, incoming] = addresses else { unreachable!() };
            Some(vec![
                Command::Clear(PARTIALS, END - PARTIALS),
                kernel(
                    "embedding_groups",
                    &[],
                    ROWS / GROUP,
                    &[tokens, incoming, PARTIALS],
                    &[(VOCABULARY * WIDTH) as u32],
                ),
                finish(gradient, VOCABULARY * WIDTH, ROWS / GROUP),
            ])
        }
        ("read", &[count]) => {
            let mut arguments = addresses.to_vec();
            let gradient = std::mem::replace(&mut arguments[6], VALUES);
            let mut commands = vec![kernel(name, &[2, count], blocks, &arguments, scalars)];
            commands.extend(reduce(VALUES, gradient, ROWS, WIDTH));
            Some(commands)
        }
        ("heads", &[role]) if role < 2 => {
            let mut arguments = addresses.to_vec();
            let gains = std::mem::replace(&mut arguments[6], VALUES);
            let bands = VALUES + ROWS * 4;
            let offsets = std::mem::replace(&mut arguments[7], bands);
            let mut commands = vec![kernel(name, &[2, role], blocks, &arguments, scalars)];
            if role == 0 {
                commands.extend(reduce(VALUES, gains, ROWS, 4));
            }
            commands.extend(reduce(bands, offsets, ROWS * 4, 16));
            Some(commands)
        }
        _ => None,
    }
}
