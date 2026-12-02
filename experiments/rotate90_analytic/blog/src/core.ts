import { articles, findArticle, topics } from "./articles.ts";
import type { Topic } from "./articles.ts";
import { checkDivision97 } from "./division-proof.ts";
import { capriNormMask, embeddingNormBits, noResidualGain, sweepCap } from "./mask-results.ts";
import type { SweepDepth } from "./mask-results.ts";
import type { CurveSample } from "./normalization-data.ts";

export type Filter = Topic | "all";
export type Route =
  | { readonly page: "journal"; readonly filter: Filter }
  | { readonly page: "article"; readonly id: string };

const comparisonValues = {
  scale: 2,
  afterScale: 0.125,
  beforeScale: 2,
  skip: 2,
  afterAddition: 2,
  logits: 1,
  finalState: 0,
  embeddingRows: 3,
  ffnInput: 0.5,
  operandSum: 0.5,
  afterRelu: 0.01,
};

export type ResidualComparisonKind = keyof typeof comparisonValues;
type DepthComparison = "scale" | "beforeScale";
export type CurveMetric = "correct" | "loss";

interface CurveSelection {
  readonly comparison: number;
  readonly depth: SweepDepth;
  readonly seed: number;
}

interface TrainingState extends CurveSelection {
  readonly metric: CurveMetric;
  readonly update: number;
  readonly playing: boolean;
  readonly loaded?: { readonly key: string; readonly curves: CurveSample[][] };
}

export interface State {
  readonly route: Route;
  readonly maskGrid: { readonly bits: number; readonly depth: SweepDepth };
  readonly division: { readonly numerator: number; readonly denominator: number };
  readonly divisionTraceColumn: number;
  readonly divisionProofResult: ReturnType<typeof checkDivision97> | null;
  readonly comparisonValues: Readonly<Record<ResidualComparisonKind, number>>;
  readonly comparisonDepths: Readonly<Record<DepthComparison, SweepDepth>>;
  readonly training: TrainingState;
}

export type Message =
  | { type: "show-journal"; filter?: Filter }
  | { type: "location-changed"; hash: string }
  | { type: "toggle-mask-bit"; bits: number }
  | { type: "select-mask-layout"; layout: number }
  | { type: "reset-mask" }
  | { type: "set-mask-depth"; depth: SweepDepth }
  | { type: "set-division"; operands: Partial<State["division"]> }
  | { type: "set-division-trace-column"; column: number }
  | { type: "run-division-proof" }
  | { type: "set-comparison-value"; kind: ResidualComparisonKind; value: number }
  | { type: "set-comparison-depth"; kind: DepthComparison; depth: SweepDepth }
  | { type: "select-training-curve"; selection: Partial<CurveSelection> }
  | { type: "set-curve-metric"; metric: CurveMetric }
  | { type: "seek-training-curve"; update: number }
  | { type: "toggle-curve-playback" }
  | { type: "advance-training-curve"; update: number }
  | { type: "training-curves-loaded"; key: string; curves: CurveSample[][] };

export type Send = (message: Message) => void;

const journal: Route = { page: "journal", filter: "all" };
const initialInteractions: Omit<State, "route"> = {
  maskGrid: { bits: capriNormMask, depth: 64 },
  division: { numerator: 1, denominator: 2 },
  divisionTraceColumn: 2,
  divisionProofResult: null,
  comparisonValues,
  comparisonDepths: { scale: 128, beforeScale: 128 },
  training: { comparison: 0, depth: 64, seed: 11, metric: "correct", update: sweepCap, playing: false },
};

export function maskForLayout(bits: number, layout: number): number {
  return (bits & (embeddingNormBits | noResidualGain)) | layout;
}

export function routeFromHash(hash: string): Route {
  const match = /^#\/(notes|topic)\/([a-z0-9-]+)$/.exec(hash);
  if (!match) return journal;
  const [, kind, name] = match;
  if (kind === "notes" && findArticle(name)) return { page: "article", id: name };
  if (kind === "topic" && Object.hasOwn(topics, name)) {
    return { page: "journal", filter: name as Topic };
  }
  return journal;
}

export function routeToHash(route: Route): string {
  switch (route.page) {
    case "journal":
      return route.filter === "all" ? "#/" : "#/topic/" + route.filter;
    case "article":
      return "#/notes/" + route.id;
  }
}

export function initialState(hash: string): State {
  return { ...initialInteractions, route: routeFromHash(hash) };
}

function navigate(state: State, route: Route): State {
  if (routeToHash(state.route) === routeToHash(route)) return state;
  return { ...initialInteractions, route };
}

export function transition(state: State, message: Message): State {
  switch (message.type) {
    case "show-journal":
      return navigate(state, { page: "journal", filter: message.filter ?? "all" });
    case "location-changed":
      return navigate(state, routeFromHash(message.hash));
    case "toggle-mask-bit":
      return { ...state, maskGrid: { ...state.maskGrid, bits: state.maskGrid.bits ^ message.bits } };
    case "select-mask-layout":
      return { ...state, maskGrid: { ...state.maskGrid, bits: maskForLayout(state.maskGrid.bits, message.layout) } };
    case "reset-mask":
      return { ...state, maskGrid: { ...state.maskGrid, bits: capriNormMask } };
    case "set-mask-depth":
      return { ...state, maskGrid: { ...state.maskGrid, depth: message.depth } };
    case "set-division":
      return { ...state, division: { ...state.division, ...message.operands } };
    case "set-division-trace-column":
      return { ...state, divisionTraceColumn: message.column };
    case "run-division-proof":
      return { ...state, divisionProofResult: checkDivision97() };
    case "set-comparison-value":
      return { ...state, comparisonValues: { ...state.comparisonValues, [message.kind]: message.value } };
    case "set-comparison-depth":
      return { ...state, comparisonDepths: { ...state.comparisonDepths, [message.kind]: message.depth } };
    case "select-training-curve":
      return { ...state, training: { ...state.training, ...message.selection } };
    case "set-curve-metric":
      return { ...state, training: { ...state.training, metric: message.metric } };
    case "seek-training-curve":
      return { ...state, training: { ...state.training, update: message.update, playing: false } };
    case "toggle-curve-playback":
      return {
        ...state,
        training: state.training.playing
          ? { ...state.training, playing: false }
          : { ...state.training, update: 0, playing: true },
      };
    case "advance-training-curve":
      if (!state.training.playing) return state;
      return {
        ...state,
        training: { ...state.training, update: message.update, playing: message.update < sweepCap },
      };
    case "training-curves-loaded":
      return { ...state, training: { ...state.training, loaded: { key: message.key, curves: message.curves } } };
  }
}

export function articlesFor(filter: Filter) {
  return filter === "all" ? articles : articles.filter((article) => article.topic === filter);
}
