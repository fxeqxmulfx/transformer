import { articles, findArticle, topics } from "./articles.ts";
import type { Topic } from "./articles.ts";
import { checkDivision97 } from "./division-proof.ts";
import { isLang } from "./i18n.ts";
import type { Lang } from "./i18n.ts";
import { capriNormMask, embeddingNormBits, noResidualGain } from "./mask-settings.ts";
import type { SweepDepth } from "./mask-settings.ts";
import type { BasisKind } from "./two-bases-math.ts";
import type { CompositionGroup } from "./figures/two-bases-composition.ts";
import type { WaitExperiment } from "./figures/two-bases-waits.ts";
import type { CrossingCriterion } from "./figures/two-bases-entropy.ts";
import { divisionSeeds, type DivisionSeed, type DivisionPasses } from "./figures/paired-division.ts";

export type Filter = Topic | "all";
/** A page; an article without `lang` is the English original. */
export type Route =
  | { readonly page: "journal"; readonly filter: Filter }
  | { readonly page: "article"; readonly id: string; readonly lang?: Lang };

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

/** The animated figures: where each one ends and how many frames it runs a second. */
export const motionSpans = {
  roots: { end: 96, speed: 16 },
  walk: { end: 96, speed: 8 },
  order: { end: 1, speed: 0.6 },
  training: { end: 3, speed: 0.8 },
  table: { end: 1, speed: 0.5 },
} as const;
export type MotionId = keyof typeof motionSpans;
/** An animation at `frame`, running toward `target`; it stands still when the two are equal. */
export interface Motion {
  readonly frame: number;
  readonly target: number;
}
type Motions = Readonly<Record<MotionId, Motion>>;
/** The frequencies Figure 1 of the Dirichlet note offers. */
export const rootsFrequencies = [0, 1, 3, 32] as const;
export type RootsFrequency = (typeof rootsFrequencies)[number];
/** Figure 3 of the Dirichlet note: a numerator and denominator from 1 to 96 and a frequency from 0 to 95. */
export interface CharacterChoice {
  readonly a: number;
  readonly b: number;
  readonly k: number;
}
export interface State {
  readonly route: Route;
  readonly writeAngle: number;
  readonly pairedDivision: { readonly seeds: readonly DivisionSeed[]; readonly passes: DivisionPasses };
  readonly maskGrid: { readonly bits: number; readonly depth: SweepDepth };
  readonly division: { readonly numerator: number; readonly denominator: number };
  readonly divisionTraceColumn: number;
  readonly attentionNormDepth: AttentionNormDepth;
  readonly divisionAttention: { readonly mask: number; readonly depth: SweepDepth };
  readonly divisionResults: DivisionResults | null | undefined;
  readonly divisionProofResult: ReturnType<typeof checkDivision97> | null;
  readonly comparisonValues: Readonly<Record<ResidualComparisonKind, number>>;
  readonly comparisonDepths: Readonly<Record<DepthComparison, SweepDepth>>;
  readonly motions: Motions;
  readonly dirichlet: {
    readonly rootsFrequency: RootsFrequency;
    readonly characters: CharacterChoice;
    /** The frequencies of Figure 4's clock, increasing, from 1 to 48, at weight 1 each. */
    readonly clock: readonly number[];
    /** Whether Figure 4 shows seed 11's trained clock instead. */
    readonly clockTrained: boolean;
    /** Which of the four traced units Figure 5 shows. */
    readonly unit: number;
    /** The cell of Figure 6: a row from 0 to 96 and a column from 1 to 96. */
    readonly cell: { readonly a: number; readonly b: number };
    /** The seed whose held-out loss Figure 8 brings forward. */
    readonly lossSeed: number;
  };
  readonly twoBases: {
    /** The function Figure 1 of the two-bases note writes in both bases, and its frequency from 1 to 48. */
    readonly kind: BasisKind;
    readonly k: number;
    /** The seed Figure 2 shows. */
    readonly seed: number;
    /** The seed Figure 3 shows. */
    readonly unitsSeed: number;
    /** The peak rate and weight decay, `rate/decay`, whose runs Figure 4 brings forward. */
    readonly pairsSetting: string;
    /** The paired intervention in Figure 5. */
    readonly waitExperiment: WaitExperiment;
    /** Which operation pairs were absent from training in Figure 6. */
    readonly compositionGroup: CompositionGroup;
    /** How Figure 7 counts the first 90% on the intersection. */
    readonly crossingCriterion: CrossingCriterion;
    /** Overlay the product of the two empirical marginals in Figure 7. */
    readonly showPairingGrid: boolean;
  };
  readonly selectiveReplay: {
    readonly branch: "root" | "zero" | "one";
    readonly logit: number;
  };
  readonly initialReplayMethod: "selective" | "ordinary" | "full";
  readonly lookup: {
    /** The seed whose test Figure 1 of the Capri-Milli v3 note shows, by its label in the runs. */
    readonly accuracyRun: string;
    /** The seed and the number of passes Figure 2 shows. */
    readonly waveRun: string;
    readonly wavePasses: number;
    /** The seed whose climb Figure 3 brings forward. */
    readonly ladderRun: string;
  };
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
  | { type: "set-attention-norm-depth"; depth: AttentionNormDepth }
  | { type: "toggle-division-attention-bit"; bit: DivisionAttentionBit }
  | ({ type: "set-division-attention-mode" } & DivisionAttentionMode)
  | { type: "set-division-attention-depth"; depth: SweepDepth }
  | { type: "load-division-results"; results: DivisionResults | null }
  | { type: "run-division-proof" }
  | { type: "set-comparison-value"; kind: ResidualComparisonKind; value: number }
  | { type: "set-comparison-depth"; kind: DepthComparison; depth: SweepDepth }
  | { type: "play-motion"; id: MotionId }
  | { type: "pause-motion"; id: MotionId }
  | { type: "seek-motion"; id: MotionId; frame: number }
  | { type: "advance-motions"; seconds: number }
  | { type: "set-roots-frequency"; k: RootsFrequency }
  | { type: "set-walk-order"; byLog: boolean }
  | { type: "set-character"; choice: Partial<CharacterChoice> }
  | { type: "toggle-clock-frequency"; k: number }
  | { type: "set-clock-frequencies"; frequencies: readonly number[] }
  | { type: "show-trained-clock" }
  | { type: "set-traced-unit"; index: number }
  | { type: "set-table-order"; byLog: boolean }
  | { type: "set-table-cell"; cell: Partial<State["dirichlet"]["cell"]> }
  | { type: "set-loss-seed"; seed: number }
  | { type: "set-two-bases-function"; kind?: BasisKind; k?: number }
  | { type: "set-two-bases-seed"; seed: number }
  | { type: "set-two-bases-units-seed"; seed: number }
  | { type: "set-two-bases-pairs-setting"; setting: string }
  | { type: "set-two-bases-composition-group"; group: CompositionGroup }
  | { type: "set-two-bases-wait-experiment"; experiment: WaitExperiment }
  | { type: "set-two-bases-crossing"; criterion: CrossingCriterion }
  | { type: "toggle-two-bases-grid" }
  | { type: "set-replay-branch"; branch: State["selectiveReplay"]["branch"] }
  | { type: "set-replay-logit"; logit: number }
  | { type: "set-initial-replay-method"; method: State["initialReplayMethod"] }
  | { type: "set-lookup-accuracy-run"; label: string }
  | { type: "set-lookup-wave"; label?: string; passes?: number }
  | { type: "set-lookup-ladder-run"; label: string }
  | { type: "set-write-angle"; degrees: number }
  | { type: "toggle-division-seed"; seed: DivisionSeed }
  | { type: "set-division-passes"; passes: DivisionPasses };

export type Send = (message: Message) => void;

const journal: Route = { page: "journal", filter: "all" };
const initialInteractions: Omit<State, "route" | "divisionResults"> = {
  writeAngle: 90,
  pairedDivision: { seeds: divisionSeeds, passes: 5 },
  maskGrid: { bits: capriNormMask, depth: 64 },
  division: { numerator: 1, denominator: 2 },
  divisionTraceColumn: 2,
  attentionNormDepth: "all",
  divisionAttention: { mask: 0, depth: 64 },
  divisionProofResult: null,
  comparisonValues,
  comparisonDepths: { scale: 128, beforeScale: 128 },
  motions: {
    roots: { frame: motionSpans.roots.end, target: motionSpans.roots.end },
    walk: { frame: motionSpans.walk.end, target: motionSpans.walk.end },
    order: { frame: 0, target: 0 },
    training: { frame: motionSpans.training.end, target: motionSpans.training.end },
    table: { frame: 0, target: 0 },
  },
  dirichlet: { rootsFrequency: 1, characters: { a: 68, b: 52, k: 1 }, clock: [1], clockTrained: false, unit: 0, cell: { a: 68, b: 52 }, lossSeed: 23 },
  twoBases: {
    kind: "wave", k: 1, seed: 1, unitsSeed: 0, pairsSetting: "0.01/0",
    waitExperiment: "decay", compositionGroup: "both", crossingCriterion: "first", showPairingGrid: false,
  },
  selectiveReplay: { branch: "zero", logit: Math.log(4) },
  initialReplayMethod: "selective",
  lookup: { accuracyRun: "v3-bounded-silu-decay0.01-seed0", waveRun: "v3-bounded-silu-decay0.01-seed4", wavePasses: 5, ladderRun: "v3-bounded-silu-decay0.01-seed1" },
};

export function maskForLayout(bits: number, layout: number): number {
  return (bits & (embeddingNormBits | noResidualGain)) | layout;
}

export function routeFromHash(hash: string): Route {
  const match = /^#\/(notes|topic)\/([a-z0-9-]+)(?:\/([a-z]+))?$/.exec(hash);
  if (!match) return journal;
  const [, kind, name, lang] = match;
  if (kind === "notes") {
    const id = name === "capri-nvfp4" ? "capri-four-bit-training" : name;
    if (lang === undefined && findArticle(id)) return { page: "article", id };
    if (lang !== undefined && lang !== "en" && isLang(lang) && findArticle(id, lang)) return { page: "article", id, lang };
  }
  if (kind === "topic" && lang === undefined && Object.hasOwn(topics, name)) {
    return { page: "journal", filter: name as Topic };
  }
  return journal;
}

export function pagePath(route: Route): string {
  switch (route.page) {
    case "journal":
      return route.filter === "all" ? "/" : "/topic/" + route.filter + "/";
    case "article":
      return "/notes/" + route.id + "/" + (route.lang && route.lang !== "en" ? route.lang + "/" : "");
  }
}

/** How many directories below the site root a page sits: 0 for the journal, 3 for a translation. */
export function pageDepth(route: Route): number {
  return pagePath(route).split("/").filter(Boolean).length;
}

export function routeToHash(route: Route): string {
  return "#" + (pagePath(route).replace(/\/$/, "") || "/");
}

export function initialState(hash: string): State {
  return { ...initialInteractions, route: routeFromHash(hash), divisionResults: undefined };
}

function setMotion(state: State, id: MotionId, motion: Motion): State {
  return { ...state, motions: { ...state.motions, [id]: motion } };
}

/**
 * Moves every running animation toward its target by `seconds` of its speed; Infinity finishes
 * them. Time that is not positive moves nothing: a display frame can report a moment before the
 * animation was woken, and a step backward from frame 0 would leave a frame no figure draws.
 */
function advance(motions: Motions, seconds: number): Motions {
  if (!(seconds > 0)) return motions;
  let next = motions;
  for (const id of Object.keys(motionSpans) as MotionId[]) {
    const { frame, target } = motions[id];
    if (frame === target) continue;
    const step = motionSpans[id].speed * seconds;
    const moved = frame < target ? Math.min(target, frame + step) : Math.max(target, frame - step);
    next = { ...next, [id]: { frame: moved, target } };
  }
  return next;
}

export function moving(state: State) {
  return Object.values(state.motions).some(({ frame, target }) => frame !== target);
}

function navigate(state: State, route: Route): State {
  if (pagePath(state.route) === pagePath(route)) return state;
  return { ...state, ...initialInteractions, route };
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
    case "play-motion": {
      const { end } = motionSpans[message.id];
      const { frame } = state.motions[message.id];
      return setMotion(state, message.id, { frame: frame >= end ? 0 : frame, target: end });
    }
    case "pause-motion": {
      const { frame } = state.motions[message.id];
      return setMotion(state, message.id, { frame, target: frame });
    }
    case "seek-motion": {
      const frame = Math.min(Math.max(message.frame, 0), motionSpans[message.id].end);
      return setMotion(state, message.id, { frame, target: frame });
    }
    case "advance-motions": {
      const motions = advance(state.motions, message.seconds);
      return motions === state.motions ? state : { ...state, motions };
    }
    case "set-roots-frequency":
      return { ...state, dirichlet: { ...state.dirichlet, rootsFrequency: message.k } };
    case "set-character":
      return { ...state, dirichlet: { ...state.dirichlet, characters: { ...state.dirichlet.characters, ...message.choice } } };
    case "toggle-clock-frequency": {
      const { clock } = state.dirichlet;
      const next = clock.includes(message.k) ? clock.filter((k) => k !== message.k) : [...clock, message.k].sort((p, q) => p - q);
      return { ...state, dirichlet: { ...state.dirichlet, clock: next, clockTrained: false } };
    }
    case "set-clock-frequencies": {
      const clock = [...new Set(message.frequencies)].sort((p, q) => p - q);
      return { ...state, dirichlet: { ...state.dirichlet, clock, clockTrained: false } };
    }
    case "show-trained-clock":
      return { ...state, dirichlet: { ...state.dirichlet, clockTrained: true } };
    case "set-traced-unit":
      return { ...state, dirichlet: { ...state.dirichlet, unit: message.index } };
    case "set-walk-order":
      return setMotion(state, "order", { frame: state.motions.order.frame, target: message.byLog ? 1 : 0 });
    case "set-table-order":
      return setMotion(state, "table", { frame: state.motions.table.frame, target: message.byLog ? 1 : 0 });
    case "set-table-cell":
      return { ...state, dirichlet: { ...state.dirichlet, cell: { ...state.dirichlet.cell, ...message.cell } } };
    case "set-loss-seed":
      return { ...state, dirichlet: { ...state.dirichlet, lossSeed: message.seed } };
    case "set-two-bases-function": {
      const k = message.k === undefined ? state.twoBases.k : Math.min(48, Math.max(1, Math.round(message.k)));
      return { ...state, twoBases: { ...state.twoBases, kind: message.kind ?? state.twoBases.kind, k } };
    }
    case "set-two-bases-seed":
      return { ...state, twoBases: { ...state.twoBases, seed: message.seed } };
    case "set-two-bases-units-seed":
      return { ...state, twoBases: { ...state.twoBases, unitsSeed: message.seed } };
    case "set-two-bases-pairs-setting":
      return { ...state, twoBases: { ...state.twoBases, pairsSetting: message.setting } };
    case "set-two-bases-composition-group":
      return { ...state, twoBases: { ...state.twoBases, compositionGroup: message.group } };
    case "set-two-bases-wait-experiment":
      return { ...state, twoBases: { ...state.twoBases, waitExperiment: message.experiment } };
    case "set-two-bases-crossing":
      return { ...state, twoBases: { ...state.twoBases, crossingCriterion: message.criterion } };
    case "toggle-two-bases-grid":
      return { ...state, twoBases: { ...state.twoBases, showPairingGrid: !state.twoBases.showPairingGrid } };
    case "set-replay-branch":
      return { ...state, selectiveReplay: { ...state.selectiveReplay, branch: message.branch } };
    case "set-initial-replay-method":
      return { ...state, initialReplayMethod: message.method };
    case "set-replay-logit": {
      if (!Number.isFinite(message.logit)) return state;
      const logit = Math.max(-3, Math.min(3, message.logit));
      return { ...state, selectiveReplay: { ...state.selectiveReplay, logit } };
    }
    case "set-lookup-accuracy-run":
      return { ...state, lookup: { ...state.lookup, accuracyRun: message.label } };
    case "set-lookup-wave":
      return { ...state, lookup: { ...state.lookup, waveRun: message.label ?? state.lookup.waveRun, wavePasses: message.passes ?? state.lookup.wavePasses } };
    case "set-lookup-ladder-run":
      return { ...state, lookup: { ...state.lookup, ladderRun: message.label } };
    case "toggle-division-seed": {
      const selected = state.pairedDivision.seeds;
      const seeds = divisionSeeds.filter(seed => selected.includes(seed) !== (seed === message.seed));
      if (!seeds.length) return state;
      return { ...state, pairedDivision: { ...state.pairedDivision, seeds } };
    }
    case "set-division-passes":
      return { ...state, pairedDivision: { ...state.pairedDivision, passes: message.passes } };
    case "set-write-angle":
      if (!Number.isFinite(message.degrees)) return state;
      return { ...state, writeAngle: Math.max(0, Math.min(180, Math.round(message.degrees))) };
  }
}

export function articlesFor(filter: Filter) {
  return filter === "all" ? articles : articles.filter((article) => article.topic === filter);
}

/** A link from a page `depth` directories below the root; it works at the domain root and under the GitHub Pages project prefix. */
export function relativeHref(depth: number, route: Route) {
  return (depth ? "../".repeat(depth) : "./") + pagePath(route).slice(1);
}

/** A link from the journal, or from a page two directories below it when `nested`. */
export function pageHref(nested: boolean, route: Route) {
  return relativeHref(nested ? 2 : 0, route);
}
