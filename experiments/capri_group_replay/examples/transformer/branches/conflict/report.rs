use super::distribution::distribution;
use super::geometry::{KINDS, Kind};
use super::statistics::{Estimate, METRICS, Ratio, correlation};
use super::{CHECKPOINTS, METHODS, Seed, TaskFamily};
use std::fs::{File, create_dir_all};
use std::io::{BufWriter, Result, Write};
use std::ops::Range;
use std::path::PathBuf;

type Writer = BufWriter<File>;

pub(super) struct Output {
    seeds: Writer,
    geometry: Writer,
    rewards: Writer,
    associations: Writer,
    distribution: Writer,
}

fn estimate(output: &mut Writer, label: &str, value: Estimate) -> Result<()> {
    assert!(value.mean.is_finite() && value.error.is_finite());
    writeln!(output, "{label},{:.14e},{:.14e}", value.mean, value.error)
}

fn contrasts(
    output: &mut Writer,
    label: &str,
    series: [Option<Ratio>; METHODS.len()],
) -> Result<()> {
    for (index, method) in METHODS.iter().enumerate() {
        if let Some(ratio) = &series[index] {
            estimate(output, &format!("{label},{method:?}"), ratio.estimate(None))?;
            if index > 0
                && let Some(reference) = &series[0]
            {
                estimate(
                    output,
                    &format!("{label},NegativeMinus{method:?}"),
                    reference.estimate(Some(ratio)),
                )?;
            }
        }
    }
    Ok(())
}

impl Output {
    pub fn open(directory: PathBuf) -> Result<Self> {
        create_dir_all(&directory)?;
        let open = |name: &str, header: &str| -> Result<Writer> {
            let mut writer = BufWriter::new(File::create(directory.join(name))?);
            writeln!(writer, "{header}")?;
            Ok(writer)
        };
        Ok(Self {
            seeds: open(
                "seeds.csv",
                "family,seed,through,trajectory,score,kind,reward,pairs,comparable,signed_sum,negative_part_sum,norm_product_sum,negative_count,cosine_sum,disagreements_with_negative",
            )?,
            geometry: open(
                "geometry.csv",
                "family,through,trajectory,kind,metric,contrast,mean,standard_error",
            )?,
            rewards: open("rewards.csv", "family,through,contrast,mean,standard_error")?,
            associations: open(
                "associations.csv",
                "family,through,baseline,outcome,correlation,jackknife_error",
            )?,
            distribution: open(
                "distribution.csv",
                "family,through,score,eligible_seeds,lower_for_negative,ties,higher_for_negative,median_difference_per_pair,largest_seeds,share_of_conflict",
            )?,
        })
    }

    pub fn record(&mut self, family: TaskFamily, start: u64, records: &[Seed]) -> Result<()> {
        self.record_seeds(family, start..start + records.len() as u64, records)?;
        for (window, through) in CHECKPOINTS.into_iter().enumerate() {
            let rounds = through
                - if window == 0 {
                    0
                } else {
                    CHECKPOINTS[window - 1]
                };
            let label = format!("{family:?},{through}");
            let series = std::array::from_fn(|method| {
                Ratio::new(
                    records
                        .iter()
                        .map(|seed| (seed[method][window].reward, 1.0)),
                )
            });
            contrasts(&mut self.rewards, &label, series)?;
            distribution(&mut self.distribution, &label, records, window)?;
            if window > 0 {
                self.record_associations(&label, records, window)?;
            }
            // Fixed trajectories let all scores see exactly the same weights and draws.
            // Own compares each training algorithm on its own evolving distribution.
            for anchor in (0..METHODS.len()).map(Some).chain([None]) {
                let trajectory =
                    anchor.map_or("Own".to_string(), |index| format!("{:?}", METHODS[index]));
                for kind in KINDS {
                    for metric in METRICS {
                        let key = format!("{label},{trajectory},{kind:?},{metric:?}");
                        let series = std::array::from_fn(|score| {
                            Ratio::new(records.iter().map(|seed| {
                                let pairs = &seed[anchor.unwrap_or(score)][window].pairs;
                                metric.terms(pairs.0[kind as usize][score], rounds)
                            }))
                        });
                        contrasts(&mut self.geometry, &key, series)?;
                    }
                }
            }
        }
        self.geometry.flush()?;
        self.distribution.flush()?;
        self.associations.flush()?;
        self.seeds.flush()?;
        self.rewards.flush()
    }

    fn record_seeds(
        &mut self,
        family: TaskFamily,
        seeds: Range<u64>,
        records: &[Seed],
    ) -> Result<()> {
        for (seed, trajectories) in seeds.zip(records) {
            for (anchor, trajectory) in METHODS.iter().zip(trajectories) {
                for (through, window) in CHECKPOINTS.iter().zip(trajectory) {
                    for (kind, scores) in KINDS.iter().zip(&window.pairs.0) {
                        for (method, totals) in METHODS.iter().zip(scores) {
                            writeln!(
                                self.seeds,
                                "{family:?},{seed},{through},{anchor:?},{method:?},{kind:?},{:.14e},{},{},{:.14e},{:.14e},{:.14e},{},{:.14e},{}",
                                window.reward,
                                totals.count,
                                totals.comparable,
                                totals.product,
                                totals.conflict,
                                totals.magnitude,
                                totals.negative,
                                totals.cosine,
                                totals.flips
                            )?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn record_associations(&mut self, label: &str, records: &[Seed], window: usize) -> Result<()> {
        for (baseline, method) in METHODS.iter().enumerate().skip(1) {
            for outcome in ["RewardGap", "ChangeInGap"] {
                let points: Vec<_> = records
                    .iter()
                    .map(|seed| {
                        let early = &seed[0][0].pairs.0[Kind::Opposite as usize];
                        let saving =
                            (early[baseline].conflict - early[0].conflict) / CHECKPOINTS[0] as f64;
                        let gap = seed[0][window].reward - seed[baseline][window].reward;
                        let initial = seed[0][0].reward - seed[baseline][0].reward;
                        (
                            saving,
                            if outcome == "ChangeInGap" {
                                gap - initial
                            } else {
                                gap
                            },
                        )
                    })
                    .collect();
                if let Some(value) = correlation(&points) {
                    estimate(
                        &mut self.associations,
                        &format!("{label},{method:?},{outcome}"),
                        value,
                    )?;
                }
            }
        }
        Ok(())
    }
}
