// The kernel: one store that owns all state. Views subscribe to the slices they show, and
// controls only send messages. The reducer is pure: it never reads the clock or the DOM.
// Timing (requestAnimationFrame) and the URL hash are effects that live in driver.ts.

import { createStore } from 'zustand/vanilla';
import { initialState, reduce, type RootState } from './root';
import type { Msg } from './messages';

export interface Kernel {
  getState(): RootState;
  send(msg: Msg): void;
  /** Call the listener now with the current value, then on every change of the selected value. */
  select<T>(selector: (s: RootState) => T, listener: (value: T) => void): () => void;
  /** Like select, for several values: the listener runs when any of them changes identity. */
  watch<T extends readonly unknown[]>(selector: (s: RootState) => T, listener: (values: T) => void): () => void;
}

export function createKernel(): Kernel {
  const store = createStore<RootState>()(() => initialState());

  return {
    getState: () => store.getState(),
    send(msg) {
      const prev = store.getState();
      const next = reduce(prev, msg);
      if (next !== prev) store.setState(next, true);
    },
    select(selector, listener) {
      let last = selector(store.getState());
      listener(last);
      return store.subscribe((state) => {
        const value = selector(state);
        if (!Object.is(value, last)) {
          last = value;
          listener(value);
        }
      });
    },
    watch(selector, listener) {
      let last = selector(store.getState());
      listener(last);
      return store.subscribe((state) => {
        const next = selector(state);
        if (next.some((value, i) => !Object.is(value, last[i]))) {
          last = next;
          listener(next);
        }
      });
    },
  };
}
