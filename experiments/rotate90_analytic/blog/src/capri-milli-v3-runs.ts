/**
 * The runs behind the Capri-Milli v3 note, as `collect.sh` of `experiments/capri_milli_v3` gathers them
 * into `capri-milli-v3-runs.json`: v3 and six other activations on N-Hop Lookup at up to five seeds,
 * three early runs without one part of the recipe or another, the seven activations on
 * `(a / b + c) mod 97`, and v3 on it with pairs `(a / b, c)` hidden whole.
 */
import data from "./capri-milli-v3-runs.json";

/** The test after `passes` passes: windows of one question each, as many of every hop count from 1 to 10. */
export interface LookupTest {
  readonly passes: number;
  readonly loss: number;
  /** The right answers of 1, 2, …, 10 hops, of `asked` questions each. */
  readonly right: readonly number[];
  readonly asked: number;
  /** The root mean square of the residual stream at the start and after each pass, over all tokens. */
  readonly rms: readonly number[];
  /** The same at the token where the answer is read. */
  readonly rmsAtTheAnswer: readonly number[];
}

export interface LookupTrace {
  /**
   * After the embedding and after each visit of a block, the share of names whose letter the classifier reads.
   * Column j is a name that j lookups lead to the options, and the last column is the question.
   */
  readonly solved: readonly (readonly number[])[];
  /**
   * At each visit, the share of its attention that a name pays to the row 1, 2, …, 10 lookups ahead on its
   * own chain, by the head that pays it the most, on average over the names.
   */
  readonly ahead: readonly (readonly number[])[];
}

export interface LookupRun {
  readonly label: string;
  readonly layers: number;
  readonly width: number;
  readonly heads: number;
  readonly feedForward: number;
  readonly parameters: number;
  /** The fewest and the most passes of an update. */
  readonly least: number;
  readonly most: number;
  readonly seed: number;
  readonly updates: number;
  /** The function between Up and Down, by its name on the command line. */
  readonly activation: string;
  /** The peak learning rate and the weight decay. */
  readonly rate: number;
  readonly decay: number;
  /** Whether the options and the last table stand first; otherwise the tables run from the first to the last and the options follow. */
  readonly optionsFirst: boolean;
  /** Whether a training question starts at any table; otherwise always at the first. */
  readonly startsAnywhere: boolean;
  /** `[hops, update]`: the update at which the run answered 90% of the validation questions of that many hops. */
  readonly learned: readonly (readonly [number, number])[];
  /** `[update, …]`: at every report, the chains followed, as `reach` counts them, at 1, 2, 3, 5 and 10 passes, from 128 questions a length. */
  readonly climb: readonly (readonly number[])[];
  /** The mean training loss of the last 1,000 updates, by the passes 1 to 5. */
  readonly trainLoss: readonly number[];
  readonly test: readonly LookupTest[];
  /** By the passes run, what the names of windows of ten tables hold; none for the early runs. */
  readonly traces: Readonly<Record<string, LookupTrace>>;
}

/** One run of `divide`: (a / b + c) mod 97 at one pass, on half of the 903,264 triples. */
export interface DivisionRun {
  readonly label: string;
  readonly activation: string;
  readonly feedForward: number;
  readonly parameters: number;
  readonly rate: number;
  readonly decay: number;
  readonly updates: number;
  readonly seed: number;
  /** The share answered at the end of the half trained on, and of the half held out. */
  readonly seen: number;
  readonly held: number;
  /** The first reports to answer 4%, 50%, 90% and 99% of the held-out sample, or null. */
  readonly first: readonly (number | null)[];
}

/** A run of `divide --hide-pairs`: no triple of `hide` pairs (a / b, c) is trained on, and `held` leaves them out. */
export interface PairRun extends DivisionRun {
  readonly hide: number;
  readonly hiddenTriples: number;
  /** The share answered at the end of all the triples of the hidden pairs. */
  readonly hidden: number;
  /** `[update, held, hidden]`: at every report, the shares of a sample of the other held-out triples and of the hidden pairs'. */
  readonly path: readonly (readonly [number, number, number])[];
}

const file = data as unknown as { readonly runs: readonly LookupRun[]; readonly divisions: readonly (DivisionRun | PairRun)[] };
export const lookupRuns = file.runs;
export const pairRuns = file.divisions.filter((run): run is PairRun => "hide" in run);
export const divisionRuns: readonly DivisionRun[] = file.divisions.filter((run) => !("hide" in run));

/** The run of `label`; a missing one is an error in the article, not a case to draw. */
export function lookupRun(label: string): LookupRun {
  const run = lookupRuns.find((candidate) => candidate.label === label);
  if (!run) throw new Error(`capri-milli-v3-runs.json has no run ${label}`);
  return run;
}

/** The test of `run` after `passes` passes. */
export function testAt(run: LookupRun, passes: number): LookupTest {
  const test = run.test.find((candidate) => candidate.passes === passes);
  if (!test) throw new Error(`${run.label} was not tested at ${passes} passes`);
  return test;
}

/** The share of right answers over all ten hop counts. */
export const accuracy = (test: LookupTest) => test.right.reduce((sum, right) => sum + right, 0) / (test.right.length * test.asked);

/** The longest chain such that it and every shorter one is answered at least `share` of the time; 0 when even one hop is not. */
export function reach(test: LookupTest, share = 0.9): number {
  const missed = test.right.findIndex((right) => right < share * test.asked);
  return missed < 0 ? test.right.length : missed;
}

/** Whether a run has the recipe of the note: the options first, questions from any table, 30,000 updates, rate 10⁻³, decay 10⁻². */
const hasRecipe = (run: LookupRun) => run.optionsFirst && run.startsAnywhere && run.updates === 30000 && run.rate === 0.001 && run.decay === 0.01;

/** The runs of one activation under the recipe, by seed. */
export const runsWith = (activation: string) => lookupRuns.filter((run) => hasRecipe(run) && run.activation === activation);
/** The seeds of v3, in order. */
export const v3Runs = runsWith("bounded-silu");
