import { modularDivision } from "./modular-division.ts";
import { normalizationOrder } from "./normalization-order.ts";

export const topics = {
  experiments: "Experiments",
  methods: "Methods",
  architecture: "Architecture",
} as const;

export type Topic = keyof typeof topics;

export interface Article {
  readonly id: string;
  readonly title: string;
  readonly lead: string;
  readonly topic: Topic;
  readonly date: string;
  readonly minutes: number;
  readonly sections: readonly {
    readonly title: string;
    readonly paragraphs: readonly string[];
    readonly figure?: boolean;
    readonly maskGrid?: boolean;
    readonly divisionTable?: boolean;
    readonly relatedArticle?: string;
    readonly table?: {
      readonly caption: string;
      readonly headings: readonly string[];
      readonly rows: readonly (readonly string[])[];
    };
    readonly source?: { readonly label: string; readonly href: string };
  }[];
}

export const articles: readonly Article[] = [
  normalizationOrder,
  modularDivision,
  {
    id: "where-rmsnorm-changes-the-outcome",
    title: "Where RMSNorm changes the outcome",
    lead: "What a sweep of 1,024 normalization masks reveals about training a 256-layer residual network.",
    topic: "experiments",
    date: "2026-12-01",
    minutes: 3,
    sections: [
      {
        title: "Change one switch at a time",
        figure: true,
        paragraphs: [
          "Rotate90 predicts the result of modular division. The sweep fixed the model at 256 layers and an FFN width of 64. Every mask used seed 11, the same train and held-out split, and a budget of 10,000 updates.",
          "The ten switches placed RMSNorm at different points in the model. At fixed weights and activations, the switch after Down changes the magnitude of the residual addition. The figure isolates that change by doubling a projection with a fixed input.",
        ],
      },
      {
        title: "The same switch across 512 pairs",
        paragraphs: [
          "Without the post-Down norm, 22 of 512 masks solved all 4,656 held-out equations. With the norm, 146 did. In 125 pairs, adding the norm took the mask to 100%. In one pair, the mask reached 100% only with the norm disabled.",
          "Masks 614 and 625 were the fastest at 410 updates. These times are first observed scores at ten-update intervals. The exact ordering is a result for seed 11.",
        ],
      },
    ],
  },
  {
    id: "small-writes-in-deep-stacks",
    title: "A small write in a deep residual stack",
    lead: "Follow the magnitude of a single residual addition from the projection to the next layer.",
    topic: "methods",
    date: "2026-12-01",
    minutes: 2,
    sections: [
      {
        title: "Hold the input fixed",
        figure: true,
        paragraphs: [
          "Start with an activation whose Down projection has RMS 1. Doubling the Down matrix doubles the projected vector in real arithmetic. The direction is unchanged.",
          "At depth 256, the residual gain is 1/√512. Without the normalization switch, the RMS of the addition therefore rises from roughly 0.044 to 0.088.",
        ],
      },
      {
        title: "The write after RMSNorm",
        paragraphs: [
          "With RMSNorm after Down, the projected vector is divided by the square root of its mean square plus epsilon. The residual gain then bounds the RMS of the write at 1/√512 in the mathematical model.",
          "Normalizing the skip acts on the accumulated state itself. Placement matters even when both switches use the same scalar normalization function.",
        ],
      },
    ],
  },
  {
    id: "an-event-driven-blog",
    title: "Events in a blog with a pure core",
    lead: "A small TypeScript state machine drives the articles, saved notes, browser history, and animated figures.",
    topic: "architecture",
    date: "2026-12-01",
    minutes: 2,
    sections: [
      {
        title: "Start with a transition",
        paragraphs: [
          "A button sends a typed message such as “open this article” or “advance the figure.” A pure transition takes the current state and that message and returns the next state.",
          "The store publishes the new snapshot to subscribers. React renders it, the history adapter updates the page URL, and the persistence adapter saves bookmarks to browser storage.",
        ],
      },
      {
        title: "Time is an input",
        paragraphs: [
          "The same model supports manual steps and replay. During replay a browser timer sends the next tick to the store. The core decides which stage that tick should display.",
          "The figure animates between states as an ordinary part of the article. Its controls are available to keyboard users, and the styles respect reduced-motion preferences.",
        ],
      },
    ],
  },
];

export const featured = articles[0];

export function findArticle(id: string) {
  return articles.find((article) => article.id === id);
}
