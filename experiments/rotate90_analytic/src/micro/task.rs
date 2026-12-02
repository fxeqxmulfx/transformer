//! A stress-test case with a fixed split, as `convex-stress-arithmetic-data export` writes it:
//! a line `vocabulary P`, then a line `train a b answer` or `heldout a b answer` for each row.
//! Every seed trains on the same half; only its weights and minibatches change. The engine has a
//! loss for 2, 4, 17, 97 and 193 tokens.
use crate::Result;
use crate::data::{P, Row};
use std::collections::HashSet;
use std::path::Path;

pub(crate) struct Task {
    pub vocabulary: usize,
    pub train: Vec<Row>,
    pub heldout: Vec<Row>,
}

impl Task {
    pub fn read(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        Self::parse(&text).map_err(|error| format!("{}: {error}", path.display()).into())
    }

    pub fn parse(text: &str) -> Result<Self> {
        let mut lines = text.lines();
        let vocabulary = lines
            .next()
            .and_then(|line| line.strip_prefix("vocabulary "))
            .ok_or("expected a first line `vocabulary P`")?
            .parse()?;
        if ![2, 4, 17, P, 193].contains(&vocabulary) {
            return Err(format!("no loss for {vocabulary} tokens").into());
        }
        let (mut train, mut heldout, mut pairs) = (Vec::new(), Vec::new(), HashSet::new());
        for line in lines {
            let fields: Vec<_> = line.split(' ').collect();
            let [split, a, b, answer] = fields[..] else {
                return Err(format!("expected SPLIT A B ANSWER, not {line}").into());
            };
            let row: Row = [a.parse()?, b.parse()?, answer.parse()?];
            if row.iter().any(|&value| value as usize >= vocabulary) {
                return Err(format!("a value of {line} is not below {vocabulary}").into());
            }
            if !pairs.insert([row[0], row[1]]) {
                return Err(format!("the pair of {line} repeats").into());
            }
            match split {
                "train" => train.push(row),
                "heldout" => heldout.push(row),
                _ => return Err(format!("expected train or heldout, not {split}").into()),
            }
        }
        if train.is_empty() || heldout.is_empty() {
            return Err("both halves need rows".into());
        }
        Ok(Self {
            vocabulary,
            train,
            heldout,
        })
    }
}
