import { afterResidualGain, combinedInputNorm, downOutputNorm, embeddingNormBits, ffnInputNorm, finalStateNorm, logitsNorm, noResidualGain, postAdditionNorm, postReluNorm, skipNorm, sweepDepths } from "../mask-settings.ts";
import { compareMaskBit } from "../mask-results.ts";

const number = new Intl.NumberFormat("en")

const maximumRms = 4

const epsilon = 1e-5

interface ValueControl {
  value: number;
  onChange: (value: number) => void;
}

function normalizedRms(rms: number) {
  return rms / Math.sqrt(rms ** 2 + epsilon);
}

function normalizeCoordinate(value: number) {
  return value / Math.sqrt(epsilon + value ** 2 / 32);
}

const additionOperands = {
  write: {
    caption: "How large is the update at the addition?",
    input: "RMS entering post-scale RMSNorm",
    output: "RMS at addition",
  },
  skip: {
    caption: "How large is the skip at the addition?",
    input: "Incoming state RMS",
    output: "Skip RMS at addition",
  },
  sum: {
    caption: "What RMS does the next block receive?",
    input: "Residual sum RMS",
    output: "State RMS after addition",
  },
}

function classProbabilities(scores: readonly number[]) {
  const peak = Math.max(...scores);
  const weights = scores.map((score) => Math.exp(score - peak));
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  return weights.map((weight) => weight / total);
}

type Cell = ReturnType<typeof compareMaskBit>[number]

function count(cells: readonly Cell[]) {
  const totals = { pairs: 0, onlyClear: 0, onlySet: 0, both: 0 };
  for (const cell of cells) {
    totals.pairs += cell.pairs;
    totals.onlyClear += cell.onlyClear;
    totals.onlySet += cell.onlySet;
    totals.both += cell.both;
  }
  return totals;
}

function fullSweep(bit: number) {
  const cells = compareMaskBit(bit, { on: 0, off: 0 });
  return {
    totals: count(cells),
    byDepth: sweepDepths.map((depth) => ({ depth, ...count(cells.filter((cell) => cell.depth === depth)) })),
  };
}

const comparisons = {
  scale: {
    ...fullSweep(noResidualGain),

    heading: "Residual scaling results by depth",
    clear: "With scale",
    set: "Without scale",
    clearText: "with scale",
    setText: "without scale",
    rank: "the largest gap among the switches",
  },
  afterScale: {
    ...fullSweep(afterResidualGain),

    heading: "Post-scale RMSNorm results by depth",
    clear: "RMSNorm off",
    set: "RMSNorm on",
    clearText: "with RMSNorm off",
    setText: "with RMSNorm on",
    rank: "the second-largest gap among the switches",
  },
  beforeScale: {
    ...fullSweep(downOutputNorm),

    heading: "Down output RMSNorm results by depth",
    clear: "RMSNorm off",
    set: "RMSNorm on",
    clearText: "with RMSNorm off",
    setText: "with RMSNorm on",
    rank: "the third-largest gap among the switches",
  },
  skip: {
    ...fullSweep(skipNorm),

    heading: "Skip RMSNorm results by depth",
    clear: "RMSNorm off",
    set: "RMSNorm on",
    clearText: "with RMSNorm off",
    setText: "with RMSNorm on",
    rank: "the fourth-largest gap among the switches",
  },
  afterAddition: {
    ...fullSweep(postAdditionNorm),

    heading: "Post-addition RMSNorm results by depth",
    clear: "RMSNorm off",
    set: "RMSNorm on",
    clearText: "with RMSNorm off",
    setText: "with RMSNorm on",
    rank: "the fifth-largest gap among the switches",
  },
  logits: {
    ...fullSweep(logitsNorm),

    heading: "Logit RMSNorm results by depth",
    clear: "RMSNorm off",
    set: "RMSNorm on",
    clearText: "with RMSNorm off",
    setText: "with RMSNorm on",
    rank: "the sixth-largest gap among the switches",
  },
  finalState: {
    ...fullSweep(finalStateNorm),

    heading: "Final-state RMSNorm results by depth",
    clear: "RMSNorm off",
    set: "RMSNorm on",
    clearText: "with RMSNorm off",
    setText: "with RMSNorm on",
    rank: "the seventh-largest gap among the switches",
  },
  embeddingRows: {
    ...fullSweep(embeddingNormBits),

    heading: "Embedding-row RMSNorm results by depth",
    clear: "RMSNorm off",
    set: "RMSNorm on",
    clearText: "with RMSNorm off",
    setText: "with RMSNorm on",
    rank: "the eighth-largest gap among the switches",
  },
  ffnInput: {
    ...fullSweep(ffnInputNorm),

    heading: "FFN-input RMSNorm results by depth",
    clear: "RMSNorm off",
    set: "RMSNorm on",
    clearText: "with RMSNorm off",
    setText: "with RMSNorm on",
    rank: "the ninth-largest gap among the switches",
  },
  operandSum: {
    ...fullSweep(combinedInputNorm),

    heading: "Operand-sum RMSNorm results by depth",
    clear: "RMSNorm off",
    set: "RMSNorm on",
    clearText: "with RMSNorm off",
    setText: "with RMSNorm on",
    rank: undefined,
  },
  afterRelu: {
    ...fullSweep(postReluNorm),

    heading: "Post-ReLU RMSNorm results by depth",
    clear: "RMSNorm off",
    set: "RMSNorm on",
    clearText: "with RMSNorm off",
    setText: "with RMSNorm on",
    rank: undefined,
  },
}

export { number, maximumRms, epsilon, type ValueControl, normalizedRms, normalizeCoordinate, additionOperands, classProbabilities, comparisons };
