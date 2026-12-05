import { initialState } from "./core.ts";
import type { DivisionResults, Message } from "./core.ts";
import { createStore } from "./store.ts";

let activeStore: ReturnType<typeof createStore> | undefined;

export function browserStore() {
  if (!activeStore) {
    const page = document.documentElement.dataset.route ?? "/";
    activeStore = createStore(initialState("#" + page));
  }
  return activeStore;
}

export function send(message: Message) {
  browserStore().send(message);
}

let divisionRequest: Promise<void> | undefined;

export function loadDivisionResults() {
  return divisionRequest ??= fetch(import.meta.env.BASE_URL + "milli-division-results.json")
    .then(response => response.ok ? response.json() as Promise<DivisionResults> : null)
    .catch(() => null)
    .then(results => send({ type: "load-division-results", results }));
}
