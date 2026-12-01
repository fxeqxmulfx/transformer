import { transition } from "./core.ts";
import type { Message, State } from "./core.ts";

type Subscriber = (state: State, message: Message) => void;

export function createStore(initial: State) {
  let current = initial;
  const subscribers = new Set<Subscriber>();
  return {
    getSnapshot: () => current,
    subscribe(listener: Subscriber) {
      subscribers.add(listener);
      return () => { subscribers.delete(listener); };
    },
    send(message: Message) {
      const next = transition(current, message);
      if (next === current) return;
      current = next;
      for (const listener of [...subscribers]) listener(next, message);
    },
  };
}

export type Store = ReturnType<typeof createStore>;
