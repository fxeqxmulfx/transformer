//! Append completed method measurements outside the timed interval.
//! Whole matrix pairs can run on separate workers; each retains all methods.
use super::Observation;
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
};

pub(super) fn directory(root: &str, args: &[String]) -> PathBuf {
    let binary = fs::read(std::env::current_exe().unwrap()).unwrap();
    let fingerprint = binary.iter().fold(0xcbf29ce484222325u64, |x, b| {
        (x ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    });
    let path = Path::new(root).join(format!("{}-{fingerprint:016x}", args[..4].join("-")));
    fs::create_dir_all(&path).unwrap();
    path
}

pub(super) struct Record {
    file: File,
    pub values: Vec<Option<Observation>>,
}
impl Record {
    pub fn open(dir: &Path, trial: usize, methods: usize, report: bool) -> Self {
        let path = dir.join(format!("pair-{trial}.tsv"));
        let mut file = OpenOptions::new()
            .read(true)
            .append(true)
            .create(!report)
            .open(&path)
            .unwrap();
        file.try_lock()
            .expect("another worker owns this matrix pair");
        let mut raw = String::new();
        file.read_to_string(&mut raw).unwrap();
        // A process can be interrupted in the middle of the last append.
        let complete = raw.rfind('\n').map_or(0, |i| i + 1);
        if complete < raw.len() {
            assert!(!report, "incomplete checkpoint: resume the worker first");
            file.set_len(complete as u64).unwrap();
        }
        let mut values = vec![None; methods];
        for line in raw[..complete].lines() {
            let mut fields = line.split_whitespace();
            let m: usize = fields.next().unwrap().parse().unwrap();
            let us: f64 = fields.next().unwrap().parse().unwrap();
            let loss: f64 = fields.next().unwrap().parse().unwrap();
            assert!(
                fields.next().is_none()
                    && us.is_finite()
                    && us > 0.
                    && loss.is_finite()
                    && loss >= 0.
            );
            assert!(
                values[m].replace(Observation { us, loss }).is_none(),
                "duplicate method record"
            );
        }
        Self { file, values }
    }
    pub fn save(&mut self, m: usize, v: Observation) {
        writeln!(self.file, "{m}\t{}\t{}", v.us, v.loss).unwrap();
        self.values[m] = Some(v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resume_retains_completed_methods_and_discards_a_torn_last_append() {
        let dir = std::env::temp_dir().join(format!(
            "quartet-record-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir(&dir).unwrap();
        {
            let mut record = Record::open(&dir, 1, 2, false);
            record.save(
                1,
                Observation {
                    us: 1.25,
                    loss: 0.03125,
                },
            );
            record.file.write_all(b"0\t1.").unwrap();
        }
        {
            let mut record = Record::open(&dir, 1, 2, false);
            assert!(record.values[0].is_none());
            assert_eq!(record.values[1].unwrap().loss, 0.03125);
            record.save(
                0,
                Observation {
                    us: 2.5,
                    loss: 0.125,
                },
            );
        }
        let record = Record::open(&dir, 1, 2, true);
        assert_eq!(record.values[0].unwrap().us, 2.5);
        drop(record);
        fs::remove_file(dir.join("pair-1.tsv")).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}
