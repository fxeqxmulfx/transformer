// The page frame: the chapter list, the article, and previous and next links. It mounts exactly
// one chapter at a time, and remounts when the navigation slice names another one.

import type { Kernel } from '../kernel/kernel';
import type { ChapterId } from '../kernel/messages';
import { CHAPTERS, type ChapterSpec } from '../chapters';
import { button, clear, h } from './dom';

export function mountShell(root: HTMLElement, kernel: Kernel): () => void {
  const links = new Map<ChapterId, HTMLAnchorElement>();
  const toc = h(
    'nav',
    { className: 'toc', attrs: { 'aria-label': 'Chapters' } },
    h('div', { className: 'brand' }, 'LeRoPE explorer'),
    h('ol', null, CHAPTERS.map((c, i) => {
      const link = h(
        'a',
        {
          attrs: { href: `#${c.id}` },
          on: {
            click: (e) => {
              e.preventDefault();
              kernel.send({ type: 'nav', chapter: c.id });
            },
          },
        },
        h('span', { className: 'num' }, String(i + 1).padStart(2, '0')),
        h('span', null, c.title),
      );
      links.set(c.id, link);
      return h('li', null, link);
    })),
    h('p', { className: 'toc-note' }, 'Local explainer. The math behind every figure is tested in vitest.'),
  );
  const article = h('main', { className: 'article' });
  root.append(toc, article);

  let dispose: () => void = () => {};
  let current: ChapterId | null = null;

  const unsubscribe = kernel.select(
    (s) => s.nav.chapter,
    (id) => {
      if (id === current) return;
      dispose();
      clear(article);
      current = id;
      const index = CHAPTERS.findIndex((c) => c.id === id);
      const spec: ChapterSpec = CHAPTERS[index];
      for (const [key, link] of links) link.classList.toggle('active', key === id);
      dispose = spec.mount(article, kernel);
      article.append(pager(index, kernel));
      document.title = `${spec.title} · LeRoPE explorer`;
      window.scrollTo({ top: 0 });
    },
  );
  return () => {
    dispose();
    unsubscribe();
  };
}

function pager(index: number, kernel: Kernel): HTMLElement {
  const prev = CHAPTERS[index - 1];
  const next = CHAPTERS[index + 1];
  return h(
    'footer',
    { className: 'pager' },
    prev
      ? button(`← ${prev.title}`, () => kernel.send({ type: 'nav', chapter: prev.id }), 'ghost')
      : h('span'),
    next
      ? button(`${next.title} →`, () => kernel.send({ type: 'nav', chapter: next.id }), 'ghost')
      : h('span'),
  );
}
