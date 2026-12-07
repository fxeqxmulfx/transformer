import { articles, findArticle, topics } from "./articles.ts";
import type { Topic } from "./articles.ts";
import { checkDivision97 } from "./division-proof.ts";
import { digitSteps } from "./figures/centi-digit.ts";
import { framesPerStage, moduli, replyStages } from "./figures/centi-reply.ts";
import type { ReplyKind } from "./figures/centi-reply.ts";
import { clampDigitStep } from "./figures/digit-order.ts";
import type { DigitOrder } from "./figures/digit-order.ts";
import { clampFrame, explainerIds, playbackStep } from "./figures/explainers.ts";
import type { ExplainerId, Playback, PlaybackAction } from "./figures/explainers.ts";
import { defaultGap, isGap } from "./figures/ssmax-fade.ts";
import type { SsmaxGap } from "./figures/ssmax-fade.ts";
import { capriNormMask, embeddingNormBits, noResidualGain } from "./mask-settings.ts";
import type { SweepDepth } from "./mask-settings.ts";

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
export type AttentionNormDepth = "all" | SweepDepth;
export type DivisionAttentionBit = 2 | 4 | 32 | 64 | 128 | 256 | 1536 | 1537 | 16384;
export type DivisionAttentionMode =
  | { site: "projected-qk"; choice: 0 | 24 | 4096 }
  | { site: "scores"; choice: 0 | 2048 | 8192 | 32768 };
export const divisionScoreModes = 2048 | 8192 | 32768;
type DivisionRun = readonly [bestCorrect: number, firstPerfect: number | null, cpu: boolean];
export type DivisionResults = Readonly<Record<number, Readonly<Record<number, Readonly<Record<number, DivisionRun>>>>>>;
type DepthComparison = "scale" | "beforeScale";
export interface State {
  readonly route: Route;
  readonly digitTrace: { readonly step: number; readonly playing: boolean };
  readonly replyTraces: Readonly<Record<ReplyKind, { readonly frame: number; readonly playing: boolean }>>;
  readonly replyModulus: number;
  readonly maskGrid: { readonly bits: number; readonly depth: SweepDepth };
  readonly division: { readonly numerator: number; readonly denominator: number };
  readonly divisionTraceColumn: number;
  readonly attentionNormDepth: AttentionNormDepth;
  readonly divisionAttention: { readonly mask: number; readonly depth: SweepDepth };
  readonly divisionResults: DivisionResults | null | undefined;
  readonly divisionProofResult: ReturnType<typeof checkDivision97> | null;
  readonly comparisonValues: Readonly<Record<ResidualComparisonKind, number>>;
  readonly comparisonDepths: Readonly<Record<DepthComparison, SweepDepth>>;
  readonly digitOrder: { readonly order: DigitOrder; readonly step: number };
  readonly explainers: Readonly<Record<ExplainerId, Playback>>;
  readonly ssmaxGap: SsmaxGap;
}

export type Message =
  | { type: "control-reply"; kind: ReplyKind; action: "toggle" | "previous" | "next" | "tick" | "tick-stage" }
  | { type: "set-reply-modulus"; modulus: number }
  | { type: "select-digit-step"; step: number }
  | { type: "toggle-digit-playback" }
  | { type: "advance-digit-playback" }
  | { type: "show-journal"; filter?: Filter }
  | { type: "location-changed"; hash: string }
  | { type: "toggle-mask-bit"; bits: number }
  | { type: "select-mask-layout"; layout: number }
  | { type: "reset-mask" }
  | { type: "set-mask-depth"; depth: SweepDepth }
  | { type: "set-division"; operands: Partial<State["division"]> }
  | { type: "set-division-trace-column"; column: number }
  | { type: "set-attention-norm-depth"; depth: AttentionNormDepth }
  | { type: "toggle-division-attention-bit"; bit: DivisionAttentionBit }
  | ({ type: "set-division-attention-mode" } & DivisionAttentionMode)
  | { type: "set-division-attention-depth"; depth: SweepDepth }
  | { type: "load-division-results"; results: DivisionResults | null }
  | { type: "run-division-proof" }
  | { type: "set-comparison-value"; kind: ResidualComparisonKind; value: number }
  | { type: "set-comparison-depth"; kind: DepthComparison; depth: SweepDepth }
  | { type: "set-digit-order"; order: DigitOrder }
  | { type: "set-digit-step"; step: number }
  | { type: "control-explainer"; id: ExplainerId; action: PlaybackAction }
  | { type: "set-explainer-step"; id: ExplainerId; step: number }
  | { type: "set-ssmax-gap"; gap: number };

export type Send = (message: Message) => void;

const journal: Route = { page: "journal", filter: "all" };
const initialInteractions: Omit<State, "route" | "divisionResults"> = {
  digitTrace: { step: 0, playing: false },
  replyTraces: { image: { frame: 0, playing: false }, mixed: { frame: 0, playing: false } },
  replyModulus: 10,
  maskGrid: { bits: capriNormMask, depth: 64 },
  division: { numerator: 1, denominator: 2 },
  divisionTraceColumn: 2,
  attentionNormDepth: "all",
  divisionAttention: { mask: 0, depth: 64 },
  divisionProofResult: null,
  comparisonValues,
  comparisonDepths: { scale: 128, beforeScale: 128 },
  digitOrder: { order: "recognize", step: 0 },
  explainers: Object.fromEntries(explainerIds.map((id) => [id, { step: 0, playing: false }])) as Record<ExplainerId, Playback>,
  ssmaxGap: defaultGap,
};

export function maskForLayout(bits: number, layout: number): number {
  return (bits & (embeddingNormBits | noResidualGain)) | layout;
}

export function routeFromHash(hash: string): Route {
  const match = /^#\/(notes|topic)\/([a-z0-9-]+)$/.exec(hash);
  if (!match) return journal;
  const [, kind, name] = match;
  if (kind === "notes") {
    const id = name === "capri-nvfp4" ? "capri-four-bit-training" : name;
    if (findArticle(id)) return { page: "article", id };
  }
  if (kind === "topic" && Object.hasOwn(topics, name)) {
    return { page: "journal", filter: name as Topic };
  }
  return journal;
}

export function pagePath(route: Route): string {
  switch (route.page) {
    case "journal":
      return route.filter === "all" ? "/" : "/topic/" + route.filter + "/";
    case "article":
      return "/notes/" + route.id + "/";
  }
}

export function routeToHash(route: Route): string {
  return "#" + (pagePath(route).replace(/\/$/, "") || "/");
}

export function initialState(hash: string): State {
  return { ...initialInteractions, route: routeFromHash(hash), divisionResults: undefined };
}

function navigate(state: State, route: Route): State {
  if (pagePath(state.route) === pagePath(route)) return state;
  return { ...state, ...initialInteractions, route };
}

export function transition(state: State, message: Message): State {
  switch (message.type) {
    case "set-reply-modulus":
      return moduli.includes(message.modulus) ? { ...state, replyModulus: message.modulus } : state;
    case "control-reply": {
      const { action, kind } = message;
      let { frame, playing } = state.replyTraces[kind];
      const last = replyStages[kind].length * framesPerStage - 1;
      const step = Math.floor(frame / framesPerStage);
      if (action === "toggle") {
        if (frame === last) frame = 0;
        playing = !playing;
      } else if (action === "next" || action === "previous") {
        const target = Math.max(0, step + (action === "next" ? 1 : -1));
        frame = Math.min(last, (target + 1) * framesPerStage - 1);
        playing = false;
      } else {
        if (!playing) return state;
        frame = Math.min(last, action === "tick" ? frame + 1 : (step + 2) * framesPerStage - 1);
        playing = frame < last;
      }
      return { ...state, replyTraces: { ...state.replyTraces, [kind]: { frame, playing } } };
    }
    case "select-digit-step":
      if (!Number.isInteger(message.step) || !digitSteps[message.step]) return state;
      return { ...state, digitTrace: { step: message.step, playing: false } };
    case "toggle-digit-playback": {
      const { step, playing } = state.digitTrace;
      return { ...state, digitTrace: { step: step === digitSteps.length - 1 ? 0 : step, playing: !playing } };
    }
    case "advance-digit-playback": {
      if (!state.digitTrace.playing) return state;
      const step = state.digitTrace.step + 1;
      return { ...state, digitTrace: { step, playing: step < digitSteps.length - 1 } };
    }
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
    case "set-attention-norm-depth":
      return { ...state, attentionNormDepth: message.depth };
    case "toggle-division-attention-bit": {
      const division = state.divisionAttention;
      return { ...state, divisionAttention: { ...division, mask: division.mask ^ message.bit } };
    }
    case "set-division-attention-mode": {
      const division = state.divisionAttention;
      const groupBits = message.site === "projected-qk" ? 24 | 4096 : divisionScoreModes;
      return { ...state, divisionAttention: { ...division, mask: (division.mask & ~groupBits) | message.choice } };
    }
    case "set-division-attention-depth":
      return { ...state, divisionAttention: { ...state.divisionAttention, depth: message.depth } };
    case "load-division-results":
      return { ...state, divisionResults: message.results };
    case "run-division-proof":
      return { ...state, divisionProofResult: checkDivision97() };
    case "set-comparison-value":
      return { ...state, comparisonValues: { ...state.comparisonValues, [message.kind]: message.value } };
    case "set-comparison-depth":
      return { ...state, comparisonDepths: { ...state.comparisonDepths, [message.kind]: message.depth } };
    case "set-digit-order":
      return { ...state, digitOrder: { order: message.order, step: 0 } };
    case "set-digit-step":
      return { ...state, digitOrder: { ...state.digitOrder, step: clampDigitStep(message.step, state.digitOrder.order) } };
    case "control-explainer": {
      const current = state.explainers[message.id];
      const next = playbackStep(message.id, current, message.action);
      return next === current ? state : { ...state, explainers: { ...state.explainers, [message.id]: next } };
    }
    case "set-explainer-step":
      return { ...state, explainers: { ...state.explainers, [message.id]: { step: clampFrame(message.id, message.step), playing: false } } };
    case "set-ssmax-gap":
      return isGap(message.gap) ? { ...state, ssmaxGap: message.gap } : state;
  }
}

export function articlesFor(filter: Filter) {
  return filter === "all" ? articles : articles.filter((article) => article.topic === filter);
}

/** A relative link works at the domain root and under the GitHub Pages project prefix. */
export function pageHref(nested: boolean, route: Route) {
  return (nested ? "../../" : "./") + pagePath(route).slice(1);
}
