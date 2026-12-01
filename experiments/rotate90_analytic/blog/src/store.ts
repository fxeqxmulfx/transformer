import { createStore as createZustandStore } from "zustand/vanilla";
import { transition } from "./core.ts";
import type { Message, State } from "./core.ts";

export function createStore(initial: State) {
  const { getState, getInitialState, setState, subscribe } = createZustandStore<State>(() => initial);
  return {
    getState,
    getInitialState,
    subscribe,
    send(message: Message) {
      setState((state) => transition(state, message), true);
    },
  };
}

export type Store = ReturnType<typeof createStore>;
