//! A stream's share of the grid: the queue's cases in a batch of places, those of one depth at a
//! time. A case takes a free place at the start of a block of ten updates and leaves it at its
//! end, so that its curve, log and summary are those that `train` writes for it alone.
use super::Queue;
use crate::engine::Result;
use crate::engine::milli_division::{Case, Run, batch::Batch};
use std::{
    fs::File,
    io::{LineWriter, Write},
    path::PathBuf,
    sync::atomic::Ordering::Relaxed,
};

/// A case in a place of the batch.
struct Placed {
    run: Run,
    log: LineWriter<File>,
    path: PathBuf,
}

impl Queue {
    /// The queue's next case, if one is left.
    fn take(&self) -> Option<Case> {
        self.cases.get(self.next.fetch_add(1, Relaxed)).copied()
    }

    /// Counts a case that failed, with its log at `path`.
    fn failed(&self, path: &PathBuf) {
        self.failures.fetch_add(1, Relaxed);
        eprintln!("Failed: {}", path.display());
    }

    /// Serves the queue on `stream` until no case is left, `self.places` cases of one depth at a
    /// time, each depth in a batch of its own.
    pub(super) fn serve_batches(&self, stream: &kernite_cuda::Stream) -> Result<()> {
        let mut next = self.take();
        while let Some(case) = next {
            let mut batch = match Batch::new(stream, case.depth, self.places, self.silu) {
                Ok(batch) => batch,
                Err(error) => {
                    self.failures.fetch_add(1, Relaxed);
                    return Err(error);
                }
            };
            next = self.serve_batch(&mut batch, case)?;
        }
        Ok(())
    }

    /// Trains `first` and the next cases of its depth in `batch` until none is left, and gives
    /// the case of another depth that it took. If the batch fails, every case it holds fails.
    fn serve_batch(&self, batch: &mut Batch, first: Case) -> Result<Option<Case>> {
        let mut places: Vec<Option<Placed>> = (0..batch.cases()).map(|_| None).collect();
        let mut waiting = Some(first);
        let served = self.blocks(batch, &mut places, &mut waiting);
        if served.is_err() {
            for placed in places.iter_mut().filter_map(Option::take) {
                self.failed(&placed.path);
            }
            if waiting.is_some() {
                self.failures.fetch_add(1, Relaxed);
            }
        }
        served
    }

    /// The blocks of ten updates of `batch` until none of its places is taken, a block at a time:
    /// the free places take the next cases of the batch's depth, then every case is scored, and
    /// those not done have their next updates.
    fn blocks(
        &self,
        batch: &mut Batch,
        places: &mut [Option<Placed>],
        waiting: &mut Option<Case>,
    ) -> Result<Option<Case>> {
        loop {
            for place in 0..places.len() {
                while places[place].is_none() {
                    let Some(case) = waiting.take().or_else(|| self.take()) else {
                        break;
                    };
                    if case.depth != batch.depth() {
                        *waiting = Some(case);
                        break;
                    }
                    places[place] = self.start(batch, place, case);
                }
            }
            let live: Vec<usize> = (0..places.len()).filter(|&i| places[i].is_some()).collect();
            if live.is_empty() {
                return Ok(waiting.take());
            }
            batch.ready()?;
            let due: Vec<_> = live
                .iter()
                .filter_map(|&i| Some((i, places[i].as_ref()?.run.held_out.as_slice())))
                .collect();
            let scores = batch.score(&due)?;
            batch.clear();
            let start = batch.launches();
            let mut staged = Vec::new();
            for (&i, score) in live.iter().zip(scores) {
                let Some(placed) = places[i].as_mut() else {
                    continue;
                };
                match placed.run.scored(score, &mut placed.log) {
                    Ok(false) => {
                        let (first, work) = placed.run.work();
                        for (j, (examples, rate)) in work.iter().enumerate() {
                            batch.stage(i, start + j, first + j as u32, examples, *rate)?;
                        }
                        staged.push((i, first, work.len()));
                    }
                    done => self.close(batch, &mut places[i], done.map(|_| ())),
                }
            }
            let longest = staged.iter().map(|&(.., count)| count).max();
            if let Some(longest) = longest {
                batch.run(longest)?;
            }
            for (i, first, count) in staged {
                let outcomes: Vec<_> = (0..count).map(|j| batch.outcome(i, start + j)).collect();
                let Some(placed) = places[i].as_mut() else {
                    continue;
                };
                match placed.run.updated(first, count, &outcomes) {
                    Ok(false) => {}
                    done => self.close(batch, &mut places[i], done.map(|_| ())),
                }
            }
        }
    }

    /// Starts `case` in place `place` of `batch`: its log, its directory and its initial state.
    fn start(&self, batch: &mut Batch, place: usize, case: Case) -> Option<Placed> {
        let name = case.name();
        println!("{name}");
        let path = self.out.join(format!("{name}.log"));
        let mut log = match File::create(&path) {
            Ok(file) => LineWriter::new(file),
            Err(_) => {
                self.failed(&path);
                return None;
            }
        };
        let started = Run::new(case, self.run, &self.out.join(&name))
            .and_then(|run| batch.load(place, case).map(|()| run));
        match started {
            Ok(run) => Some(Placed { run, log, path }),
            Err(error) => {
                let _ = writeln!(log, "Error: {error}");
                self.failed(&path);
                None
            }
        }
    }

    /// Frees the place of a case that is done, with its summary, or that failed, with the error
    /// in its log.
    fn close(&self, batch: &Batch, place: &mut Option<Placed>, done: Result<()>) {
        let Some(mut placed) = place.take() else {
            return;
        };
        let activation = if batch.silu() { "silu" } else { "relu" };
        let finished = done.and_then(|()| placed.run.finish(Some(batch.gpu().into()), activation));
        if let Err(error) = finished {
            let _ = writeln!(placed.log, "Error: {error}");
            self.failed(&placed.path);
        }
    }
}
