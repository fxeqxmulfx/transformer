// Effects that live outside the reducer: the animation clock and the URL hash. Both only send
// messages to the kernel, and read the kernel's state to know what to do.

import type { Kernel } from './kernel';
import { CHAPTER_IDS, type ChapterId } from './messages';

const MAX_STEP = 0.1; // seconds; a background tab must not jump the animations ahead

export function startClock(kernel: Kernel): () => void {
  let previous: number | null = null;
  let frame = 0;
  const loop = (now: number) => {
    if (previous !== null) {
      kernel.send({ type: 'tick', dt: Math.min(MAX_STEP, (now - previous) / 1000) });
    }
    previous = now;
    frame = requestAnimationFrame(loop);
  };
  frame = requestAnimationFrame(loop);
  return () => cancelAnimationFrame(frame);
}

function chapterFromHash(hash: string): ChapterId | null {
  const id = hash.replace(/^#/, '');
  return (CHAPTER_IDS as readonly string[]).includes(id) ? (id as ChapterId) : null;
}

/** Keep the hash and the navigation state in step, in both directions. */
export function linkHash(kernel: Kernel): () => void {
  const fromHash = () => {
    const chapter = chapterFromHash(location.hash);
    if (chapter) kernel.send({ type: 'nav', chapter });
  };
  // Read the hash before subscribing, so the initial state cannot overwrite a deep link.
  window.addEventListener('hashchange', fromHash);
  fromHash();
  const unsubscribe = kernel.select(
    (s) => s.nav.chapter,
    (chapter) => {
      if (location.hash !== `#${chapter}`) history.replaceState(null, '', `#${chapter}`);
    },
  );
  return () => {
    window.removeEventListener('hashchange', fromHash);
    unsubscribe();
  };
}
