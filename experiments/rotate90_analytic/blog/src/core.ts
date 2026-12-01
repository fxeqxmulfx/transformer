import { articles, findArticle, topics } from "./articles.ts";
import type { Topic } from "./articles.ts";

export type Filter = Topic | "all";
export type Route =
  | { readonly page: "journal"; readonly filter: Filter }
  | { readonly page: "article"; readonly id: string };

export const stages = ["input", "projection", "residual"] as const;
export type Stage = (typeof stages)[number];

export interface Demo {
  readonly scale: 1 | 2;
  readonly stage: Stage;
  readonly playing: boolean;
}

export interface State {
  readonly route: Route;
  readonly demo: Demo;
}

export type Message =
  | { type: "show-journal"; filter?: Filter }
  | { type: "location-changed"; hash: string }
  | { type: "set-scale"; scale: Demo["scale"] }
  | { type: "show-stage"; stage: Stage }
  | { type: "play-demo" }
  | { type: "pause-demo" }
  | { type: "tick-demo" };

const journal: Route = { page: "journal", filter: "all" };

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
  return {
    route: routeFromHash(hash),
    demo: { scale: 1, stage: "residual", playing: false },
  };
}

function navigate(state: State, route: Route): State {
  if (routeToHash(state.route) === routeToHash(route)) return state;
  return {
    ...state,
    route,
    demo: state.demo.playing ? { ...state.demo, playing: false } : state.demo,
  };
}

export function transition(state: State, message: Message): State {
  const { demo } = state;
  switch (message.type) {
    case "show-journal":
      return navigate(state, { page: "journal", filter: message.filter ?? "all" });
    case "location-changed":
      return navigate(state, routeFromHash(message.hash));
    case "set-scale":
      return message.scale === demo.scale ? state : {
        ...state,
        demo: { ...demo, scale: message.scale },
      };
    case "show-stage":
      return message.stage === demo.stage && !demo.playing ? state : {
        ...state,
        demo: { ...demo, stage: message.stage, playing: false },
      };
    case "play-demo":
      return { ...state, demo: { ...demo, stage: "input", playing: true } };
    case "pause-demo":
      return demo.playing ? { ...state, demo: { ...demo, playing: false } } : state;
    case "tick-demo": {
      if (!demo.playing) return state;
      const stage = stages[stages.indexOf(demo.stage) + 1] ?? "residual";
      return { ...state, demo: { ...demo, stage, playing: stage !== "residual" } };
    }
  }
}

export function articlesFor(filter: Filter) {
  return filter === "all" ? articles : articles.filter((article) => article.topic === filter);
}

const gain = 1 / Math.sqrt(512);
const epsilon = 1e-5;

export function figureValues(demo: Demo) {
  switch (demo.stage) {
    case "input":
      return { raw: 1, normalized: 1, max: 2, label: "Input RMS" };
    case "projection":
      return { raw: demo.scale, normalized: demo.scale, max: 2, label: "Output RMS of Down" };
    case "residual":
      return {
        raw: demo.scale * gain,
        normalized: demo.scale * gain / Math.sqrt(demo.scale ** 2 + epsilon),
        max: 2 * gain,
        label: "RMS added to the residual",
      };
  }
}
