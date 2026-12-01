import { articles, findArticle, topics } from "./articles.ts";
import type { Topic } from "./articles.ts";

export type Filter = Topic | "all";
export type Route =
  | { readonly page: "journal"; readonly filter: Filter }
  | { readonly page: "article"; readonly id: string };

export interface State {
  readonly route: Route;
}

export type Message =
  | { type: "show-journal"; filter?: Filter }
  | { type: "location-changed"; hash: string };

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
  return { route: routeFromHash(hash) };
}

function navigate(state: State, route: Route): State {
  if (routeToHash(state.route) === routeToHash(route)) return state;
  return { route };
}

export function transition(state: State, message: Message): State {
  switch (message.type) {
    case "show-journal":
      return navigate(state, { page: "journal", filter: message.filter ?? "all" });
    case "location-changed":
      return navigate(state, routeFromHash(message.hash));
  }
}

export function articlesFor(filter: Filter) {
  return filter === "all" ? articles : articles.filter((article) => article.topic === filter);
}
