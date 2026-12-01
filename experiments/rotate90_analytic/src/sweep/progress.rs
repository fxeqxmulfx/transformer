//! The progress bar of a sweep in a terminal: how much of the work is done, and about how long the
//! rest takes.
use std::{
    fmt::Write as _,
    io::{self, IsTerminal, Write as _},
    time::Instant,
};

#[cfg(test)]
mod tests;

const WIDTH: usize = 30;

/// Masks that train with the same settings, each for at most `cap` updates.
pub(super) struct Cell {
    pub name: String,
    /// What an update of a mask costs next to those of the other cells.
    pub cost: f64,
    pub masks: usize,
    pub finished: usize,
}

/// Where a cell stands. A mask that has stopped counts for the whole budget, as it has nothing left
/// to train.
#[derive(Clone, Copy, Default)]
struct Mark {
    seconds: f64,
    /// The updates of all masks, in the units of `Cell::cost`.
    done: f64,
    /// The updates that the masks took together.
    updates: f64,
    /// The most updates that a mask which trains now has left.
    longest: f64,
}

pub(super) struct Progress {
    cap: f64,
    cells: Vec<Cell>,
    /// The cell that trains.
    at: usize,
    start: Instant,
    /// The cell when this run began to train it, and now.
    begun: Mark,
    now: Mark,
    /// The seconds per unit of work in the cell before.
    before: Option<f64>,
    terminal: bool,
    shown: bool,
}

impl Progress {
    pub fn new(cells: Vec<Cell>, cap: u32) -> Self {
        Self {
            cap: cap.into(),
            cells,
            at: 0,
            start: Instant::now(),
            begun: Mark::default(),
            now: Mark::default(),
            before: None,
            terminal: io::stdout().is_terminal(),
            shown: false,
        }
    }

    /// The progress of a sweep whose masks all train with the same settings.
    pub fn single(masks: usize, cap: u32) -> Self {
        let cell = Cell { name: String::new(), cost: 1.0, masks, finished: 0 };
        Self::new(vec![cell], cap)
    }

    /// Go to a cell. Lines that are not of `Progress` may be printed until its first chunk.
    pub fn enter(&mut self, cell: usize) {
        self.clear();
        self.before = self.rate();
        self.at = cell;
        self.mark_begin(self.cells[cell].finished, self.start.elapsed().as_secs_f64());
    }

    /// The cell trains its masks but for the `finished` ones.
    pub fn begin(&mut self, finished: usize) {
        self.mark_begin(finished, self.start.elapsed().as_secs_f64());
    }

    /// The running masks, which are at `steps`, have taken `updates` since the last call. A call
    /// before the first update, when the GPU is set up, starts the time of the cell.
    pub fn chunk(&mut self, updates: u32, finished: usize, steps: impl Iterator<Item = u32>) {
        self.advance(self.start.elapsed().as_secs_f64(), updates, finished, steps);
        if self.terminal {
            let erase = if self.shown { ERASE } else { "" };
            // No line wraps, so the bar is one row of the terminal however narrow. The cursor waits
            // below it for what else is printed, as at an interrupt.
            let text = format!("{erase}\x1b[?7l{}\x1b[?7h\n", self.line());
            print!("{text}");
            let _ = io::stdout().flush();
            self.shown = true;
        }
    }

    /// Erase the bar until the next chunk, before another line is printed.
    pub fn clear(&mut self) {
        if std::mem::take(&mut self.shown) {
            print!("{ERASE}");
        }
    }

    fn mark_begin(&mut self, finished: usize, seconds: f64) {
        let cell = &mut self.cells[self.at];
        cell.finished = finished;
        self.begun = Mark {
            seconds,
            done: cell.cost * self.cap * finished as f64,
            ..Mark::default()
        };
        self.now = self.begun;
    }

    fn advance(
        &mut self,
        seconds: f64,
        updates: u32,
        finished: usize,
        steps: impl Iterator<Item = u32>,
    ) {
        let cell = &mut self.cells[self.at];
        cell.finished = finished;
        let (mut trained, mut longest) = (0.0, 0.0f64);
        for step in steps {
            trained += f64::from(step);
            longest = longest.max(self.cap - f64::from(step));
        }
        self.now = Mark {
            seconds,
            done: cell.cost * (self.cap * finished as f64 + trained),
            updates: self.now.updates + f64::from(updates),
            longest,
        };
        if self.now.updates == 0.0 {
            self.begun = self.now;
        }
    }

    /// Seconds per unit of `of` in the cell.
    fn per(&self, of: fn(&Mark) -> f64) -> Option<f64> {
        let units = of(&self.now) - of(&self.begun);
        (units > 0.0).then(|| (self.now.seconds - self.begun.seconds) / units)
    }

    /// Seconds per unit of work, or those of the cell before while this one has none.
    fn rate(&self) -> Option<f64> {
        self.per(|mark| mark.done).or(self.before)
    }

    /// The work of the sweep that is done, and all of it.
    fn work(&self) -> (f64, f64) {
        let mut work = (0.0, 0.0);
        for (at, cell) in self.cells.iter().enumerate() {
            work.0 += if at == self.at {
                self.now.done
            } else {
                cell.cost * self.cap * cell.finished as f64
            };
            work.1 += cell.cost * self.cap * cell.masks as f64;
        }
        work
    }

    /// About the seconds that the rest takes: its work at the rate of the cell, where masks stop
    /// early as often as they did. Slots without a mask do not make the last updates of the others
    /// faster, so the cell takes at least those of its longest mask.
    fn left(&self) -> Option<f64> {
        let rate = self.rate()?;
        let (done, all) = self.work();
        let cell = &self.cells[self.at];
        let here = cell.cost * self.cap * cell.masks as f64 - self.now.done;
        let longest = self.now.longest * self.per(|mark| mark.updates).unwrap_or_default();
        Some((rate * here).max(longest) + rate * (all - done - here))
    }

    fn line(&self) -> String {
        let (done, all) = self.work();
        let share = (done / all).clamp(0.0, 1.0);
        let full = (share * WIDTH as f64) as usize;
        let elapsed = clock(self.now.seconds);
        let mut text = format!(
            "[{}{}] {:.1}%, ",
            "█".repeat(full),
            "░".repeat(WIDTH - full),
            // Not rounded up: the whole is when nothing is left.
            (share * 1000.0).floor() / 10.0
        );
        let _ = match self.left() {
            _ if done >= all => write!(text, "done in {elapsed}"),
            Some(left) => write!(text, "about {} left, {elapsed} elapsed", clock(left)),
            None => write!(text, "estimating the time left, {elapsed} elapsed"),
        };
        let cell = &self.cells[self.at];
        let _ = write!(text, ", {}/{} masks", cell.finished, cell.masks);
        if self.cells.len() > 1 {
            let _ = write!(text, " of {} (cell {}/{})", cell.name, self.at + 1, self.cells.len());
        }
        text
    }
}

/// From the row below the bar, remove it.
const ERASE: &str = "\x1b[1A\r\x1b[J";

fn clock(seconds: f64) -> String {
    let seconds = seconds.round() as u64;
    let (hours, minutes) = (seconds / 3600, seconds / 60 % 60);
    if hours != 0 {
        format!("{hours}h {minutes:02}m")
    } else if minutes != 0 {
        format!("{minutes}m {:02}s", seconds % 60)
    } else {
        format!("{seconds}s")
    }
}
