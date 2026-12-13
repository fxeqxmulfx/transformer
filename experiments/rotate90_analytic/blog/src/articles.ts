import { capriCentiExplained } from "./capri-centi-explained.ts";
import { capriMilliV2 } from "./capri-milli-v2.ts";
import { dirichletClocks } from "./dirichlet-clocks.ts";
import { embeddingScale } from "./embedding-scale.ts";
import { attentionNormOrder } from "./attention-norm-order.ts";
import { capriMilli } from "./capri-milli.ts";
import { capriMilliSilu } from "./capri-milli-silu.ts";
import { capriFourBitTraining } from "./capri-four-bit-training.ts";
import { modularDivision } from "./modular-division.ts";
import { normalizationOrder } from "./normalization-order.ts";
import { normAfterSilu } from "./norm-after-silu.ts";
import type { ResidualComparisonKind } from "./core.ts";

export const topics = {
  experiments: "Experiments",
  methods: "Methods",
} as const;

export type Topic = keyof typeof topics;
/** The figures of the Dirichlet note, in reading order. */
export type DirichletFigure = "roots" | "walk" | "characters" | "clock" | "neurons" | "table" | "margins" | "loss";
type UtcTimestamp = `${number}-${number}-${number}T${number}:${number}:${number}Z`;

export interface Article {
  readonly id: string;
  readonly title: string;
  readonly lead: string;
  readonly topic: Topic;
  readonly createdAt: UtcTimestamp;
  readonly updatedAt: UtcTimestamp;
  readonly minutes: number;
  readonly sections: readonly {
    readonly title: string;
    readonly paragraphs: readonly string[];
    readonly pseudocode?: string;
    readonly listing?: { readonly label: string; readonly text: string };
    readonly closingParagraphs?: readonly string[];
    readonly residualComparison?: ResidualComparisonKind;
    readonly maskGrid?: boolean;
    readonly capriMilliGraph?: true | "division";
    readonly attentionNormEffects?: boolean;
    readonly divisionTable?: boolean;
    readonly divisionProof?: boolean;
    readonly divisionTrace?: boolean;
    readonly dirichlet?: DirichletFigure;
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

export function findArticle(id: string) {
  return articles.find((article) => article.id === id);
}
