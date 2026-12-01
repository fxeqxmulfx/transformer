import { articles, findArticle, topics } from "./articles.ts";
import type { Topic } from "./articles.ts";

export type Filter = Topic | "all";
export type Route =
  | { readonly page: "journal"; readonly filter: Filter }
  | { readonly page: "article"; readonly id: string }
  | { readonly page: "saved" };

export const stages = ["input", "projection", "residual"] as const;
export type Stage = (typeof stages)[number];

export interface Demo {
  readonly scale: 1 | 2;
  readonly stage: Stage;
  readonly playing: boolean;
}

export interface State {
  readonly route: Route;
  readonly saved: readonly string[];
  readonly demo: Demo;
}

export type Message =
  | { type: "show-journal"; filter?: Filter }
  | { type: "open-article"; id: string }
  | { type: "show-saved" }
  | { type: "location-changed"; hash: string }
  | { type: "toggle-bookmark"; id: string }
  | { type: "set-scale"; scale: Demo["scale"] }
  | { type: "show-stage"; stage: Stage }
  | { type: "play-demo" }
  | { type: "pause-demo" }
  | { type: "tick-demo" };

const journal: Route = { page: "journal", filter: "all" };

export function routeFromHash(hash: string): Route {
  if (hash === "#/saved") return { page: "saved" };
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
    case "saved":
      return "#/saved";
  }
}

export function initialState(hash: string, saved: unknown): State {
  const bookmarks: string[] = [];
  if (Array.isArray(saved)) {
    for (const item of saved) {
      if (typeof item === "string" && findArticle(item) && !bookmarks.includes(item)) {
        bookmarks.push(item);
      }
    }
  }
  return {
    route: routeFromHash(hash),
    saved: bookmarks,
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
    case "show-saved":
      return navigate(state, { page: "saved" });
    case "open-article":
      return findArticle(message.id)
        ? navigate(state, { page: "article", id: message.id })
        : state;
    case "location-changed":
      return navigate(state, routeFromHash(message.hash));
    case "toggle-bookmark":
      if (!findArticle(message.id)) return state;
      return {
        ...state,
        saved: state.saved.includes(message.id)
          ? state.saved.filter((id) => id !== message.id)
          : [...state.saved, message.id],
      };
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

export function articlesFor(route: Route, saved: readonly string[]) {
  if (route.page === "saved") return articles.filter((article) => saved.includes(article.id));
  if (route.page !== "journal" || route.filter === "all") return articles;
  return articles.filter((article) => article.topic === route.filter);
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
