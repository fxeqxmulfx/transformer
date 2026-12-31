import { capriCentiExplained } from "./capri-centi-explained.ts";
import { capriRL } from "./capri-rl.ts";
import { selectiveCentering } from "./selective-centering.ts";
import { capriMilliV2 } from "./capri-milli-v2.ts";
import { capriMilliV3 } from "./capri-milli-v3.ts";
import { capriMilliV7 } from "./capri-milli-v7.ts";
import { dirichletClocks } from "./dirichlet-clocks.ts";
import { dirichletClocksFr } from "./dirichlet-clocks-fr.ts";
import { dirichletClocksJa } from "./dirichlet-clocks-ja.ts";
import { dirichletClocksRu } from "./dirichlet-clocks-ru.ts";
import { twoBases } from "./two-bases.ts";
import { embeddingScale } from "./embedding-scale.ts";
import { attentionNormOrder } from "./attention-norm-order.ts";
import { capriMilli } from "./capri-milli.ts";
import { capriMilliSilu } from "./capri-milli-silu.ts";
import { capriFourBitTraining } from "./capri-four-bit-training.ts";
import { modularDivision } from "./modular-division.ts";
import { normalizationOrder } from "./normalization-order.ts";
import { normAfterSilu } from "./norm-after-silu.ts";
import { normalizeOnWrite } from "./normalize-on-write.ts";
import type { ResidualComparisonKind } from "./core.ts";
import { languages } from "./i18n.ts";
import type { Lang } from "./i18n.ts";

export const topics = {
  experiments: "Experiments",
  methods: "Methods",
} as const;

export type Topic = keyof typeof topics;
/** The figures of the Dirichlet note, in reading order. */
export type DirichletFigure = "roots" | "walk" | "characters" | "clock" | "neurons" | "table" | "margins" | "loss";
/** The figures of the two-bases note, in reading order. */
export type TwoBasesFigure = "spectra" | "route" | "units" | "pairs" | "waits" | "composition" | "entropy";
/** The figures of the Capri-Milli v3 note, in reading order. */
export type LookupFigure = "accuracy" | "wave" | "ladder";
type UtcTimestamp = `${number}-${number}-${number}T${number}:${number}:${number}Z`;

export interface Article {
  readonly id: string;
  readonly title: string;
  readonly lead: string;
  readonly topic: Topic;
  readonly createdAt: UtcTimestamp;
  readonly updatedAt: UtcTimestamp;
  readonly minutes: number;
  readonly sectionNavigationTitle?: string;
  readonly sections: readonly {
    readonly title: string;
    readonly jump?: { readonly anchor: string; readonly label: string };
    readonly paragraphs: readonly string[];
    readonly pseudocode?: string;
    readonly equation?: string;
    readonly listing?: { readonly label: string; readonly text: string };
    readonly closingParagraphs?: readonly string[];
    /** Notes printed at the end of the section; the text marks each with ¹, ², …, and so does its note. */
    readonly footnotes?: readonly string[];
    readonly residualComparison?: ResidualComparisonKind;
    readonly maskGrid?: boolean;
    readonly capriMilliGraph?: true | "division";
    readonly attentionNormEffects?: boolean;
    readonly divisionTable?: boolean;
    readonly divisionProof?: boolean;
    readonly divisionTrace?: boolean;
    readonly dirichlet?: DirichletFigure;
    readonly twoBases?: TwoBasesFigure;
    readonly lookup?: LookupFigure;
    readonly readGeometry?: boolean;
    readonly pairedDivision?: boolean;
    readonly selectiveReplay?: boolean;
    readonly replayContinuation?: boolean;
    readonly relatedArticle?: string;
    readonly table?: {
      readonly caption: string;
      readonly headings: readonly string[];
      readonly rows: readonly (readonly string[])[];
    };
    readonly sources?: readonly { readonly label: string; readonly href: string }[];
  }[];
}

export const articles: readonly Article[] = [
  capriMilliV7,
  selectiveCentering,
  normalizeOnWrite,
  capriRL,
  capriMilliV3,
  twoBases,
  dirichletClocks,
  capriMilliV2,
  normAfterSilu,
  capriCentiExplained,
  capriFourBitTraining,
  capriMilli,
  capriMilliSilu,
  attentionNormOrder,
  embeddingScale,
  normalizationOrder,
  modularDivision,
];

/** The translations of the notes that have them, by note id. */
const translations: Readonly<Record<string, Readonly<Partial<Record<Lang, Article>>>>> = {
  [dirichletClocks.id]: { ru: dirichletClocksRu, fr: dirichletClocksFr, ja: dirichletClocksJa },
};

/** A note in `lang`: the original in English, a translation in any other language. */
export function findArticle(id: string, lang: Lang = "en"): Article | undefined {
  return lang === "en" ? articles.find((article) => article.id === id) : translations[id]?.[lang];
}

/** The languages a note can be read in, English first. */
export function articleLanguages(id: string): Lang[] {
  return languages.filter((lang) => findArticle(id, lang));
}
