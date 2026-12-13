import { initialState, moving } from "./core.ts";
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

let animating = false;

/**
 * Drives the animated figures: while one runs, each display frame sends the time since the last
 * one. With reduced motion, a started animation jumps to its end.
 */
export function startMotions() {
  if (animating) return;
  animating = true;
  const store = browserStore();
  const reduce = matchMedia("(prefers-reduced-motion: reduce)");
  let request = 0;
  let last = 0;
  const step = (time: number) => {
    request = 0;
    const seconds = reduce.matches ? Infinity : Math.min(time - last, 100) / 1000;
    last = time;
    send({ type: "advance-motions", seconds });
  };
  const wake = () => {
    if (request || !moving(store.getState())) return;
    if (!last || performance.now() - last > 100) last = performance.now();
    request = requestAnimationFrame(step);
  };
  store.subscribe(wake);
  wake();
}
